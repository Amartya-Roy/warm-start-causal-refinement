#!/usr/bin/env python3
"""Run our method and the baselines on the six benchmark networks.

    python benchmark.py                                          # everything: 6 networks, 13 methods, 5 seeds
    python benchmark.py --datasets Child --methods GES WS-GES    # a subset
    python benchmark.py --datasets Child --seeds 1 --budget 2000 # a quick check
    python benchmark.py --summary                                # print the table from finished runs

Each (network, method, seed) runs in its own process and writes one JSON file to new_results/benchmark/.
Finished cells are skipped, so an interrupted run can be continued. NC marks a cell that hit the time
limit or failed; its JSON file gives the reason.
"""
import argparse, json, logging, math, os, random, subprocess, sys, time, warnings
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.abspath(__file__))
DATASETS = ["Sachs", "Child", "Alarm", "Hepar2", "DREAM", "Andes"]
METHODS = ["NOTEARS", "GOLEM", "RL-BIC", "ICA-LiNGAM", "DirectLiNGAM", "PC", "CORL", "GraN-DAG", "GES",
           "GES+C", "WS+HC", "WS-GD", "WS-GES"]
# These give the same output on every run with fixed data, so one run is enough.
DETERMINISTIC = {"NOTEARS", "DirectLiNGAM", "PC", "GES", "GES+C", "WS+HC"}


# ---------------------------------------------------------------- data and metrics
def load(name):
    import numpy as np, pandas as pd
    d = pd.read_csv(f"{ROOT}/data/{name.lower()}.csv")
    cols = list(d.columns)
    truth = np.zeros((len(cols), len(cols)), int)
    # References are matched to the data by variable name.
    for a, b in pd.read_csv(f"{ROOT}/data/{name.lower()}_edges.csv", dtype=str).itertuples(index=False):
        truth[cols.index(a), cols.index(b)] = 1
    return d.to_numpy(float), truth


def metrics(pred, truth):
    """Directed TPR and FDR; SHD counts variable pairs whose state differs (a reversal costs one)."""
    import numpy as np
    pred = (np.asarray(pred) != 0).astype(int)
    np.fill_diagonal(pred, 0)
    p = len(pred)
    shd = sum((pred[i, j], pred[j, i]) != (truth[i, j], truth[j, i]) for i in range(p) for j in range(i + 1, p))
    tp, fp = int((pred & truth).sum()), int((pred & (1 - truth)).sum())
    return dict(TPR=tp / int(truth.sum()), FDR=fp / max(tp + fp, 1), SHD=int(shd), edges=int(pred.sum()))


# ---------------------------------------------------------------- baselines (settings of the paper's appendix)
def baseline(method, x, seed, device):
    import numpy as np, castle.algorithms as ca
    from warmup.scoring import FrozenRankTransform
    logging.disable(logging.CRITICAL)
    dev = "gpu" if device == "cuda" else "cpu"
    if method == "GES+C":  # BIC on normal scores
        x, method = FrozenRankTransform(x).train(x), "GES"
    model = {
        "NOTEARS": lambda: ca.Notears(lambda1=.1, loss_type="l2", max_iter=100, h_tol=1e-8, rho_max=1e16, w_threshold=.3),
        "GOLEM": lambda: ca.GOLEM(lambda_1=.02, lambda_2=5., equal_variances=True, learning_rate=1e-3, num_iter=int(1e5),
                                  graph_thres=.3, seed=1 + seed, device_type=dev),
        "RL-BIC": lambda: ca.RL(nb_epoch=20000, lambda_iter_num=1000, seed=8 + seed, device_type=dev),
        "ICA-LiNGAM": lambda: ca.ICALiNGAM(random_state=seed, max_iter=1000, thresh=.3),
        "DirectLiNGAM": lambda: ca.DirectLiNGAM(measure="pwling", thresh=.3),
        "PC": lambda: ca.PC(variant="original", alpha=.05, ci_test="fisherz"),
        "CORL": lambda: ca.CORL(iteration=10000, lambda_iter_num=500, random_seed=seed, device_type=dev),
        "GraN-DAG": lambda: ca.GraNDAG(input_dim=x.shape[1], hidden_num=2, hidden_dim=16, batch_size=64, lr=5e-4,
                                       iterations=1000, h_threshold=1e-6, mu_init=1e-3, random_seed=42 + seed, device_type=dev),
        "GES": lambda: ca.GES(criterion="bic", method="scatter", k=.001, N=10),
    }[method]()
    model.learn(x)
    out = (np.asarray(model.causal_matrix) != 0).astype(np.uint8)
    np.fill_diagonal(out, 0)
    return out


def to_dag(g):
    """Consistent DAG extension of a partially directed graph (Dor and Tarsi, 1992)."""
    import numpy as np, networkx as nx
    und, out, w, left = (g & g.T).astype(bool), (g & ~(g & g.T).astype(bool)).astype(np.uint8), g.astype(bool).copy(), set(range(len(g)))
    while left:
        for v in sorted(left):
            adj = w[v] | w[:, v]
            if (w[v] & ~w[:, v]).any():  # v still has a directed child
                continue
            if all((w[y] | w[:, y])[u] for y in np.flatnonzero(w[v] & w[:, v]) for u in np.flatnonzero(adj) if u != y):
                for y in np.flatnonzero(w[v] & w[:, v]):
                    out[y, v] = 1
                w[v] = w[:, v] = False
                left.remove(v)
                break
        else:  # no consistent extension: orient the remaining edges in any acyclic direction
            for i, j in zip(*np.nonzero(np.triu(und))):
                if not out[i, j] and not out[j, i]:
                    out[i, j] = 1
                    if not nx.is_directed_acyclic_graph(nx.DiGraph(out)):
                        out[i, j], out[j, i] = 0, 1
            break
    if not nx.is_directed_acyclic_graph(nx.DiGraph(out)):
        raise RuntimeError("the initializer has no acyclic orientation")
    return out


# ---------------------------------------------------------------- refinement (ours)
class Edits:
    """Feasible single-edge edits as a mask over slots (i, j, add/delete/reverse), with a small cache."""
    def __init__(self, p):
        import numpy as np
        self.off, self.cache = ~np.eye(p, dtype=bool), OrderedDict()
        self.pairs = np.argwhere(self.off)

    def mask(self, g):
        import numpy as np
        from warmup.graph import _reachability
        key = np.packbits(g).tobytes()
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        a, reach = g.astype(bool), _reachability(g)
        indirect = (g.astype(np.float32) @ reach.astype(np.float32)) > 0  # a path i -> k => j that avoids edge i -> j
        m = np.stack([~a & ~a.T & ~reach.T, a, a & ~indirect], -1)[self.off].reshape(-1)
        self.cache[key] = m
        if len(self.cache) > 512:
            self.cache.popitem(last=False)
        return m

    def apply(self, g, slot):
        (i, j), op, b = self.pairs[slot // 3], slot % 3, g.copy()
        b[i, j] = op == 0
        if op == 2:
            b[j, i] = 1
        return b, ((j,) if op < 2 else (i, j))  # changed nodes


class Score:
    """Copula-BIC as a sum of cached node terms, with the frozen held-out version."""
    def __init__(self, train, held=None):
        from warmup.scoring import ScoreModel
        self.m, self.cache = ScoreModel(train), {}
        self.zh = None if held is None else self.m.transform.heldout(held)

    def node(self, g, j):
        import numpy as np
        pa = np.flatnonzero(g[:, j])
        return self.m.fit(j, pa).log_likelihood - .5 * (2 + len(pa)) * math.log(self.m.n)

    def held_node(self, g, j):
        import numpy as np
        pa = np.flatnonzero(g[:, j])
        key = (j, pa.tobytes())
        if key not in self.cache:
            f = self.m.fit(j, pa)
            r = self.zh[:, j] - f.alpha - (self.zh[:, pa] @ f.beta if len(pa) else 0.)
            self.cache[key] = float(np.mean(-.5 * (np.log(2 * np.pi * f.variance) + r * r / f.variance))
                                    - (len(pa) + 2) * math.log(self.m.n) / (2 * self.m.n))
        return self.cache[key]


def refine(train, held, g0, budget, seed, no_repeat=False):
    """Warm-started Double DQN search; returns the held-out winner of the archive and the training-score winner."""
    import numpy as np, torch
    from warmup.search import DQNLearner, SearchConfig
    p, cfg = len(g0), SearchConfig(method="ddqn", proposal_budget=budget, seed=seed)
    edits, sc = Edits(p), Score(train, held)

    class Learner(DQNLearner):
        """Same updates as DQNLearner, with bit-packed replay and vectorized masks for large graphs."""
        def choose(self, g, m):
            if rng.random() < cfg.epsilon:
                ids = np.flatnonzero(m)
                return int(ids[int(rng.integers(len(ids)))])
            with torch.no_grad():
                q = self.online(torch.tensor(g.reshape(1, -1), dtype=torch.float32, device=self.device)).squeeze(0)
                q[torch.tensor(~m, device=self.device)] = -torch.inf
                return int(q.argmax().item())

        def store(self, g, slot, reward, nxt, end):
            self.steps += 1
            self.mem.append((np.packbits(g), slot, float(reward), np.packbits(nxt), bool(end)))
            if self.steps % cfg.update_every == 0 and len(self.mem) >= cfg.batch_size:
                self.learn()

        def learn(self):
            b, dev = random.sample(self.mem, cfg.batch_size), self.device
            un = lambda k: np.stack([np.unpackbits(t[k], count=p * p) for t in b])
            nxt = un(3)
            s, ns = (torch.tensor(v, dtype=torch.float32, device=dev) for v in (un(0), nxt))
            a = torch.tensor([t[1] for t in b], device=dev).reshape(-1, 1)
            r = torch.tensor([t[2] for t in b], dtype=torch.float32, device=dev).reshape(-1, 1)
            live = torch.tensor([not t[4] for t in b], device=dev).float().reshape(-1, 1)
            ok = torch.tensor(np.stack([edits.mask(v.reshape(p, p)) for v in nxt]), device=dev)
            with torch.no_grad():
                best = self.online(ns).masked_fill(~ok, -torch.inf).argmax(1, keepdim=True)
                y = r + cfg.gamma * live * self.target(ns).gather(1, best)
            loss = torch.nn.functional.mse_loss(self.online(s).gather(1, a), y)
            self.optimizer.zero_grad(); loss.backward(); self.optimizer.step()
            with torch.no_grad():
                for u, v in zip(self.target.parameters(), self.online.parameters()):
                    u.mul_(1 - cfg.target_tau).add_(v, alpha=cfg.target_tau)

    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    rng, net = np.random.default_rng(seed), Learner(p, cfg)
    g = g0.astype(np.uint8).copy()
    terms = [sc.node(g, j) for j in range(p)]
    val, archive, rejected = sum(terms), {np.packbits(g).tobytes(): None}, set()
    for step in range(1, budget + 1):
        m = edits.mask(g)
        if no_repeat and rejected:
            m = m.copy(); m[list(rejected)] = False
            if not m.any():
                break  # every edit was rejected here: local optimum
        slot = net.choose(g, m)
        b, changed = edits.apply(g, slot)
        new = list(terms)
        for j in changed:
            new[j] = sc.node(b, j)
        w = sum(new)
        archive.setdefault(np.packbits(b).tobytes())
        up, src = w - val > 1e-10, g
        reward = (w - val) / p - cfg.density_lambda * int(b.sum()) - cfg.step_cost
        if up:
            g, val, terms = b, w, new
            rejected.clear()
        else:
            rejected.add(slot)
        net.store(src, slot, reward, g, step % cfg.horizon == 0)
    best, best_val = None, -math.inf
    for k in archive:
        c = np.unpackbits(np.frombuffer(k, np.uint8), count=p * p).reshape(p, p)
        v = sum(sc.held_node(c, j) for j in range(p))
        if v > best_val:
            best, best_val = c, v
    return best, g, len(archive)


def hill_climb(x, g):
    """First-improvement hill climbing in Copula-BIC until no single edit improves."""
    import numpy as np
    edits, sc, g = Edits(len(g)), Score(x), g.copy()
    improved = True
    while improved:
        improved = False
        for slot in np.flatnonzero(edits.mask(g)):
            b, changed = edits.apply(g, slot)
            if sum(sc.node(b, j) - sc.node(g, j) for j in changed) > 1e-10:
                g, improved = b, True
                break
    return g


# ---------------------------------------------------------------- one cell
def run_cell(a):
    import numpy as np, torch
    warnings.filterwarnings("ignore")
    ds, method, seed = a.cell[0], a.cell[1], int(a.cell[2])
    torch.set_num_threads(a.threads)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    x, truth = load(ds)
    t, info = time.time(), {}
    if method in ("WS-GD", "WS-GES"):  # 80/20 split; the initializer sees the training part only
        order = np.random.default_rng(10_000 + seed).permutation(len(x))
        cut = int(.8 * len(x))
        train, held = x[order[:cut]], x[order[cut:]]
        g0 = to_dag(baseline("GraN-DAG" if method == "WS-GD" else "GES", train, seed, a.device))
        torch.set_default_dtype(torch.float32)
        out, best_train, size = refine(train, held, g0, a.budget, seed, a.no_repeat)
        info = dict(initial=metrics(g0, truth), train_winner=metrics(best_train, truth), archive=size,
                    budget=a.budget, no_repeat=a.no_repeat)
    elif method == "WS+HC":
        out = hill_climb(x, to_dag(baseline("GES+C", x, seed, a.device)))
    else:
        out = baseline(method, x, seed, a.device)
    write(a, ds, method, seed, dict(status="ok", **metrics(out, truth), **info, seconds=round(time.time() - t, 1)))


def path(a, ds, method, seed):
    return os.path.join(a.out, f"{ds}_{method}_{seed}.json")


def write(a, ds, method, seed, d):
    with open(path(a, ds, method, seed), "w") as f:
        json.dump(dict(dataset=ds, method=method, seed=seed, **d), f, indent=1)


def launch(a, job):
    ds, method, seed = job
    cmd = [sys.executable, os.path.abspath(__file__), "--cell", ds, method, str(seed), "--budget", str(a.budget),
           "--device", a.device, "--threads", str(a.threads), "--out", a.out] + (["--no-repeat"] if a.no_repeat else [])
    env = dict(os.environ, OMP_NUM_THREADS=str(a.threads))
    t = time.time()
    try:
        r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=a.timeout * 3600)
        if r.returncode:
            write(a, ds, method, seed, dict(status="error", reason=(r.stderr.strip().splitlines() or [f"exit code {r.returncode}"])[-1][:300]))
    except subprocess.TimeoutExpired:
        write(a, ds, method, seed, dict(status="timeout", reason=f"time limit of {a.timeout} h"))
    s = json.load(open(path(a, ds, method, seed)))
    res = f"TPR {s['TPR']:.2f}  FDR {s['FDR']:.2f}  SHD {s['SHD']}" if s["status"] == "ok" else "NC: " + s["reason"]
    print(f"{ds:7s} {method:13s} seed {seed}  {res}  ({time.time() - t:.0f} s)", flush=True)


# ---------------------------------------------------------------- table
def summary(a):
    import numpy as np
    from scipy.stats import t as student
    print("\nMeans over runs, +- 95% Student-t half-width. Score = (TPR + 1 - FDR + 1/(1+SHD)) / 3 at the means.")
    print(f"{'':7s} {'':13s} {'runs':>4s} {'TPR':>12s} {'FDR':>12s} {'SHD':>15s} {'Score':>6s}")
    for ds in a.datasets:
        for m in a.methods:
            r = [json.load(open(path(a, ds, m, s))) for s in range(a.seeds) if os.path.exists(path(a, ds, m, s))]
            ok = [v for v in r if v["status"] == "ok"]
            if not ok:
                if r:
                    print(f"{ds:7s} {m:13s}   NC  {r[0]['reason'][:60]}")
                continue
            mean = {k: float(np.mean([v[k] for v in ok])) for k in ("TPR", "FDR", "SHD")}
            half = {k: student.ppf(.975, len(ok) - 1) * np.std([v[k] for v in ok], ddof=1) / len(ok) ** .5 if len(ok) > 1 else None for k in mean}
            f = lambda k, d: f"{mean[k]:.{d}f}" + ("" if half[k] is None else f"+-{half[k]:.{d}f}")
            score = (mean["TPR"] + 1 - mean["FDR"] + 1 / (1 + mean["SHD"])) / 3
            print(f"{ds:7s} {m:13s} {len(ok):4d} {f('TPR', 2):>12s} {f('FDR', 2):>12s} {f('SHD', 1):>15s} {score:6.2f}")


def main():
    q = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    q.add_argument("--datasets", nargs="+", default=DATASETS, choices=DATASETS, metavar="NAME", help=", ".join(DATASETS))
    q.add_argument("--methods", nargs="+", default=METHODS, choices=METHODS, metavar="NAME", help=", ".join(METHODS))
    q.add_argument("--seeds", type=int, default=5)
    q.add_argument("--budget", type=int, default=100_000, help="edge proposals per run of our method (1,000 episodes of 100)")
    q.add_argument("--no-repeat", action="store_true", help="never propose a rejected edit twice at the same graph")
    q.add_argument("--jobs", type=int, default=1, help="cells run in parallel")
    q.add_argument("--threads", type=int, default=1, help="CPU threads per cell")
    q.add_argument("--timeout", type=float, default=12, help="hours per cell")
    q.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    q.add_argument("--out", default=os.path.join(ROOT, "new_results", "benchmark"))
    q.add_argument("--summary", action="store_true", help="only print the table")
    q.add_argument("--cell", nargs=3, help=argparse.SUPPRESS)
    a = q.parse_args()
    a.out = os.path.abspath(a.out)
    os.makedirs(a.out, exist_ok=True)
    if a.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    if a.cell:
        return run_cell(a)
    if not a.summary:
        jobs = [(d, m, s) for d in a.datasets for m in a.methods for s in range(1 if m in DETERMINISTIC else a.seeds)
                if not os.path.exists(path(a, d, m, s))]
        print(f"{len(jobs)} cells to run, {a.jobs} at a time; results in {a.out}", flush=True)
        with ThreadPoolExecutor(a.jobs) as ex:
            list(ex.map(lambda j: launch(a, j), jobs))
    summary(a)


if __name__ == "__main__":
    main()
