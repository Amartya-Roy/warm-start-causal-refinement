"""Matched-budget causal search controls and masked DDQN.

The budget counts proposed valid graph edits, not full-score calls. Cache hits and
new node-local fits are recorded separately. All arms reuse the same score object,
action mask, indegree bound, G0, and archiving convention.
"""
from __future__ import annotations
from collections import deque
from dataclasses import dataclass,asdict
from pathlib import Path
import json,math,random,time
import numpy as np
from .graph import action_slots,as_dag,feasible_actions,apply_action,graph_hash,structural_metrics

@dataclass
class SearchConfig:
    method: str = "rp"
    proposal_budget: int = 100_000
    horizon: int = 100
    epsilon: float = .10
    gamma: float = .99
    density_lambda: float = .5
    step_cost: float = .001
    replay_capacity: int = 10_000
    batch_size: int = 64
    update_every: int = 4
    target_tau: float = .01
    learning_rate: float = .001
    hidden: int = 256
    max_indegree: int|None = None
    tabu_tenure: int = 100
    beam_width: int = 10
    seed: int = 0
    ablation: str = "none"
    max_seconds: float|None = None

class DQNLearner:
    def __init__(self,p,cfg):
        import torch
        from torch import nn
        self.torch=torch;self.p=p;self.cfg=cfg
        self.device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.slots=action_slots(p)
        self.lookup={a:i for i,a in enumerate(self.slots)}
        def network():return nn.Sequential(nn.Linear(p*p,cfg.hidden),nn.ReLU(),
                                            nn.Linear(cfg.hidden,cfg.hidden),nn.ReLU(),
                                            nn.Linear(cfg.hidden,len(self.slots)))
        self.online=network().to(self.device);self.target=network().to(self.device)
        self.target.load_state_dict(self.online.state_dict())
        self.optimizer=torch.optim.Adam(self.online.parameters(),lr=cfg.learning_rate)
        self.mem=deque(maxlen=cfg.replay_capacity);self.steps=0;self.updates=0
    def mask_indices(self,actions):return [self.lookup[a] for a in actions]
    def select(self,a,feasible,rng):
        ids=self.mask_indices(feasible)
        if rng.random()<self.cfg.epsilon:return feasible[int(rng.integers(len(feasible)))]
        torch=self.torch
        with torch.no_grad():
            s=torch.tensor(a.reshape(1,-1),dtype=torch.float32,device=self.device)
            out=self.online(s).squeeze(0)
            mask=torch.full_like(out,-torch.inf)
            mask[ids]=out[ids]
            idx=int(mask.argmax().item())
        return self.slots[idx]
    def add(self,state,action,reward,next_state,terminal):
        self.steps+=1
        self.mem.append((state.astype(np.float32).reshape(-1).copy(), self.lookup[action],float(reward),
                         next_state.astype(np.float32).reshape(-1).copy(),bool(terminal)))
        if self.steps % self.cfg.update_every==0 and len(self.mem)>=self.cfg.batch_size:self.update()
    def update(self):
        torch=self.torch
        batch=random.sample(self.mem,self.cfg.batch_size)
        s=torch.tensor(np.stack([b[0] for b in batch]),device=self.device); a=torch.tensor([b[1] for b in batch],device=self.device).long().reshape(-1,1)
        r=torch.tensor([b[2] for b in batch],dtype=torch.float32,device=self.device).reshape(-1,1)
        ns=torch.tensor(np.stack([b[3] for b in batch]),device=self.device); d=torch.tensor([b[4] for b in batch],dtype=torch.bool,device=self.device)
        with torch.no_grad():
            qa=self.online(ns)
            target_idx=[]
            for t,row in enumerate(batch):
                if d[t]:target_idx.append(0);continue
                nstate=row[3].reshape(self.p,self.p).astype(np.uint8)
                valid=feasible_actions(nstate,self.cfg.max_indegree)
                if not valid:target_idx.append(0);d[t]=True;continue
                ids=self.mask_indices(valid)
                idx=ids[int(torch.argmax(qa[t,ids]).item())]
                target_idx.append(idx)
            a_next=torch.tensor(target_idx,dtype=torch.long,device=self.device).reshape(-1,1)
            qnext=self.target(ns).gather(1,a_next)
            y=r+self.cfg.gamma*(~d).float().reshape(-1,1)*qnext
        pred=self.online(s).gather(1,a)
        loss=torch.nn.functional.mse_loss(pred,y)
        self.optimizer.zero_grad();loss.backward();self.optimizer.step()
        with torch.no_grad():
            for a,b in zip(self.target.parameters(),self.online.parameters()):
                a.mul_(1-self.cfg.target_tau).add_(b,alpha=self.cfg.target_tau)
        self.updates+=1

def _neighborhood_best(graph,score,max_indegree=None,exclude=None):
    actions=feasible_actions(graph,max_indegree)
    candidate=None;best=-math.inf
    for a in actions:
        trial=apply_action(graph,a)
        h=graph_hash(trial)
        if exclude and h in exclude:continue
        val=score.score(trial)
        if val>best:best=val;candidate=(a,trial)
    return candidate,best

def run_search(x, g0, cfg, truth=None, log_file=None, archive_file=None, score=None, certify_after_accept=False):
    """Run one actual search. Results/logs are measurements of supplied data, not placeholders."""
    from .scoring import ScoreModel
    g0=as_dag(g0);p=len(g0);score=score or ScoreModel(x)
    if cfg.method not in {"rp","hc","sahc","tabu","beam","ddqn"}:raise ValueError(cfg.method)
    if cfg.ablation not in {"none","reset_g0","accept_all","return_last","reward_empty"}:raise ValueError(cfg.ablation)
    if cfg.method!="ddqn" and cfg.ablation!="none":raise ValueError("Ablations apply to DDQN")
    if cfg.max_indegree is not None and np.any(g0.sum(0)>cfg.max_indegree):raise ValueError("G0 violates indegree bound")
    random.seed(cfg.seed);np.random.seed(cfg.seed)
    try:
        import torch
        torch.manual_seed(cfg.seed)
        torch.set_num_threads(min(torch.get_num_threads(),2))
    except ImportError:pass
    rng=np.random.default_rng(cfg.seed)
    learner=DQNLearner(p,cfg) if cfg.method=="ddqn" else None
    champ=g0.copy();current=g0.copy();best_score=float(score.score(g0)); initial_score=best_score
    empty_score=float(score.score(np.zeros_like(g0)))
    seen={graph_hash(g0):np.packbits(g0).tobytes()}
    attempted=accepted=0; improving=0;stop_reason="budget"; start=time.perf_counter()
    verification_evals=0
    episode=0;step=0;tabu=deque(maxlen=cfg.tabu_tenure)
    beam=[(best_score,g0.copy())];beam_candidates=[]
    log_handle=None
    if log_file:
        Path(log_file).parent.mkdir(parents=True,exist_ok=True)
        log_handle=open(log_file,"w",encoding="utf8")
        log_handle.write(json.dumps({"type":"start","status":"real_execution","config":asdict(cfg),
                                     "g0_hash":graph_hash(g0),"p":p,"n":len(x),"initial_score":initial_score})+"\n")
    def log(obj):
        if log_handle:log_handle.write(json.dumps(obj,default=str)+"\n")
    def offer(a,b,src,oldscore,accept_rule="monotone"):
        nonlocal attempted,accepted,improving,champ,best_score,current,step
        val=float(score.score(b));attempted+=1;step+=1
        diff=val-oldscore;is_improve=diff>1e-10
        if is_improve:improving+=1
        key=graph_hash(b)
        if key not in seen:seen[key]=np.packbits(b).tobytes()
        if cfg.ablation=="reward_empty":reward=(val-empty_score)/p-cfg.density_lambda*int(b.sum())-cfg.step_cost
        else:reward=diff/p-cfg.density_lambda*int(b.sum())-cfg.step_cost
        do_accept=(is_improve or accept_rule=="any" or cfg.ablation=="accept_all")
        if do_accept:
            current=b.copy();accepted+=1
        else:current=src.copy()
        if val>best_score+1e-10:
            champ=b.copy();best_score=val
        if learner is not None:
            # d = episode horizon or no feasible edit (paper Alg. 1 line 14).
            terminal=(step%cfg.horizon==0 or len(feasible_actions(current,cfg.max_indegree))==0)
            learner.add(src,a,reward,current,terminal)
        log({"type":"proposal","proposal":attempted,"episode":episode,"slot":a,"from":graph_hash(src),
             "to":key,"source_score":oldscore,"proposed_score":val,"score_delta":diff,
             "reward":reward,"improving":is_improve,"accepted":do_accept,"champion_score":best_score})
        return is_improve,val
    try:
        if certify_after_accept:
            from .exact import certify_one_optimal
            first=certify_one_optimal(current,score,cfg.max_indegree)
            verification_evals+=first["tested"]
            if first["verified"]: stop_reason="verified_1_optimal"
        while attempted<cfg.proposal_budget and stop_reason!="verified_1_optimal":
            if cfg.max_seconds is not None and time.perf_counter()-start>cfg.max_seconds:
                stop_reason="wallclock_limit";break
            if cfg.method in ("rp","ddqn"):
                if step%cfg.horizon==0:
                    current=(g0 if cfg.ablation=="reset_g0" else champ).copy();episode+=1
                valid=feasible_actions(current,cfg.max_indegree)
                if not valid:stop_reason="no_feasible_edits";break
                a=(learner.select(current,valid,rng) if learner else valid[int(rng.integers(len(valid)))])
                src=current.copy();sc=float(score.score(src))
                was_improving, _=offer(a,apply_action(src,a),src,sc)
                if certify_after_accept and was_improving:
                    from .exact import certify_one_optimal
                    c=certify_one_optimal(current,score,cfg.max_indegree)
                    verification_evals+=c["tested"]
                    if c["verified"]:
                        stop_reason="verified_1_optimal";break
                continue
            if cfg.method in ("hc","sahc","tabu"):
                valid=feasible_actions(current,cfg.max_indegree)
                if not valid:stop_reason="no_feasible_edits";break
                src=current.copy();orig_score=float(score.score(src))
                if cfg.method=="sahc":
                    bestaction=None;besttrial=None;bs=-math.inf; scanned=0
                    for action in valid:
                        if attempted>=cfg.proposal_budget:break
                        candidate=apply_action(src,action)
                        val=float(score.score(candidate));attempted+=1;scanned+=1
                        key=graph_hash(candidate)
                        if key not in seen:seen[key]=np.packbits(candidate).tobytes()
                        if val>bs:bs=val;bestaction=action;besttrial=candidate
                        if val>orig_score+1e-10:improving+=1
                        log({"type":"proposal","proposal":attempted,"episode":episode,"slot":action,
                             "from":graph_hash(src),"to":key,"source_score":orig_score,"proposed_score":val,
                             "score_delta":val-orig_score,"improving":val>orig_score+1e-10,
                             "accepted":False,"scan_only":True})
                    if scanned<len(valid):stop_reason="budget_mid_neighborhood";break
                    if bs<=orig_score+1e-10:stop_reason="verified_1_optimal";break
                    current=besttrial.copy();accepted+=1
                    if bs>best_score:champ=current.copy();best_score=bs
                    log({"type":"commit","method":"sahc","action":bestaction,"champion_score":best_score})
                    continue
                if cfg.method=="hc":
                    found=False;scan_count=0
                    for a in valid:
                        if attempted>=cfg.proposal_budget:break
                        b=apply_action(src,a);v=float(score.score(b));attempted+=1;scan_count+=1
                        h=graph_hash(b)
                        if h not in seen:seen[h]=np.packbits(b).tobytes()
                        is_improve=v>orig_score+1e-10
                        if is_improve:improving+=1
                        log({"type":"proposal","proposal":attempted,"episode":episode,"slot":a,
                             "from":graph_hash(src),"to":h,"source_score":orig_score,"proposed_score":v,
                             "score_delta":v-orig_score,"improving":is_improve,"accepted":is_improve})
                        if is_improve:
                            current=b.copy();accepted+=1;found=True
                            if v>best_score:champ=b.copy();best_score=v
                            break
                    if not found:
                        stop_reason="verified_1_optimal" if scan_count==len(valid) else "budget_mid_neighborhood"
                        break
                    continue
                # Tabu may accept a score-decreasing move, but returns the archived champion.
                choices=[];scanned=0
                for a in valid:
                    if attempted>=cfg.proposal_budget:break
                    b=apply_action(src,a);h=graph_hash(b)
                    v=float(score.score(b));attempted+=1;scanned+=1
                    if h not in seen:seen[h]=np.packbits(b).tobytes()
                    if v>orig_score+1e-10:improving+=1
                    log({"type":"proposal","proposal":attempted,"episode":episode,"slot":a,"from":graph_hash(src),
                         "to":h,"source_score":orig_score,"proposed_score":v,"score_delta":v-orig_score,
                         "improving":v>orig_score+1e-10,"accepted":False,"scan_only":True})
                    if (h not in tabu) or (v>best_score+1e-10):choices.append((v,a,b,h))
                if not choices:stop_reason="tabu_exhausted";break
                if scanned<len(valid):stop_reason="budget_mid_neighborhood";break
                val,a,b,h=max(choices,key=lambda v:v[0]);current=b.copy();tabu.append(graph_hash(src));accepted+=1
                if val>best_score:champ=b.copy();best_score=val
                log({"type":"commit","method":"tabu","action":a,"champion_score":best_score})
                continue
            if cfg.method=="beam":
                previous_keys={graph_hash(b) for _,b in beam}
                pool=[];scanned_all=True
                for _,base in beam:
                    valid=feasible_actions(base,cfg.max_indegree)
                    base_score=float(score.score(base))
                    for a in valid:
                        if attempted>=cfg.proposal_budget:scanned_all=False;break
                        b=apply_action(base,a);v=float(score.score(b));attempted+=1
                        h=graph_hash(b)
                        if h not in seen:seen[h]=np.packbits(b).tobytes()
                        if v>base_score+1e-10:improving+=1
                        pool.append((v,b))
                        log({"type":"proposal","proposal":attempted,"episode":episode,"slot":a,
                             "from":graph_hash(base),"to":h,"source_score":base_score,"proposed_score":v,
                             "score_delta":v-base_score,"improving":v>base_score+1e-10,
                             "accepted":False,"scan_only":True})
                    if not scanned_all:break
                if not scanned_all:stop_reason="budget_mid_neighborhood";break
                merged={graph_hash(b):(v,b) for v,b in beam+pool}
                beam=sorted(merged.values(),key=lambda item:item[0],reverse=True)[:cfg.beam_width]
                if not beam:stop_reason="empty_beam";break
                accepted+=1
                v,b=beam[0];current=b.copy()
                if v>best_score+1e-10:champ=b.copy();best_score=v
                # Eliminate loops when best beam unchanged after a full expansion.
                if {graph_hash(b) for _,b in beam}==previous_keys:stop_reason="beam_plateau";break
                continue
        output=current.copy() if cfg.ablation=="return_last" else champ.copy()
        result={"status":"real_execution","method":cfg.method,"ablation":cfg.ablation,"seed":cfg.seed,
                "n":len(x),"p":p,"initial_graph_hash":graph_hash(g0),"final_graph_hash":graph_hash(output),
                "initial_score":initial_score,"final_score":float(score.score(output)),
                "champion_score":best_score,"proposals":attempted,"unused_budget":cfg.proposal_budget-attempted,
                "accepted":accepted,"proposed_improvements":improving,
                "proposal_improvement_rate":improving/max(1,attempted),"acceptance_rate":accepted/max(1,attempted),
                "wall_seconds":time.perf_counter()-start,"stopping_reason":stop_reason,"archive_size":len(seen),
                "updates":learner.updates if learner else 0,"ddqn_device":str(learner.device) if learner else None,"verification_evaluations":verification_evals,
                "score_diagnostics":score.diagnostics()}
        if truth is not None:result.update(structural_metrics(output,truth))
        log({"type":"finish","result":result})
        if archive_file:
            Path(archive_file).parent.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(archive_file,hashes=np.array(list(seen)),packed=np.array(list(seen.values()),dtype=f"S{math.ceil(p*p/8)}"),p=p)
        return result, output,seen
    finally:
        if log_handle:log_handle.close()
