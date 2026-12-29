"""no_repeat.py P INSTANCE START POLICY MASK(0/1) : three seeds of one cell."""
import sys,json,os,time,warnings,logging; warnings.filterwarnings("ignore"); sys.dont_write_bytecode=True
HERE=os.path.dirname(os.path.abspath(__file__))
ROOT=os.path.dirname(HERE); sys.path.insert(0,ROOT); OUT=os.path.join(os.environ.get("OUT",os.path.join(ROOT,"new_results")),"no_repeat"); os.makedirs(OUT,exist_ok=True)
import numpy as np, networkx as nx, torch; torch.set_num_threads(1)
from warmup import graph,search,exact
from warmup.scoring import ScoreModel
from warmup.synthetic import dag,linear_sem
p,inst,start,pol=int(sys.argv[1]),int(sys.argv[2]),sys.argv[3],sys.argv[4]
T=dag(p,3/(p-1),inst); X=linear_sem(T,1000,inst)
class S(ScoreModel):
    def score(self,a): return round(super().score(a),6)
sc=S(X); orig=graph.feasible_actions; cache={}
def feas(a,m=None):
    """Same list and order as graph.feasible_actions, using path counts instead of one search per edge."""
    k=np.asarray(a,np.uint8).tobytes()
    if k in cache: return cache[k]
    A=np.asarray(a)!=0; R=graph._reachability(np.asarray(a,np.uint8)); out=[]
    two=(A.astype(int)@R.astype(int))>0   # i -> k => j with k != j: an indirect path
    for i in range(p):
        for j in range(p):
            if i==j: continue
            if A[i,j]:
                out.append(("delete",i,j))
                if not two[i,j]: out.append(("reverse",i,j))
            elif not A[j,i] and not R[j,i]: out.append(("add",i,j))
    if len(cache)>50000: cache.clear()
    cache[k]=out; return out
rr=np.random.default_rng(1)
for q in range(10):
    g=dag(p,rr.uniform(.05,.4),100+q); assert feas(g)==orig(g)
for mod in (graph,search,exact): mod.feasible_actions=feas
if start=="Empty": g=np.zeros((p,p),np.uint8)
else:
    from castle.algorithms import GraNDAG; logging.disable(logging.CRITICAL)
    m=GraNDAG(input_dim=p,hidden_dim=16,hidden_num=2,lr=5e-4,iterations=1000,h_threshold=1e-6,mu_init=1e-3,random_seed=42)
    m.learn((X-X.mean(0))/X.std(0)); g=(np.asarray(m.causal_matrix)!=0).astype(np.uint8); np.fill_diagonal(g,0); graph.as_dag(g)
mask=sys.argv[5]=="1"; seeds=int(sys.argv[6]) if len(sys.argv)>6 else 3
import random
def run(seed,cap=20000):
    """The rp/ddqn branch of warmup.search.run_search with optional no-repeat masking."""
    cfg=search.SearchConfig(method="rp" if pol=="uniform" else "ddqn",proposal_budget=cap,seed=seed,update_every=10**9 if pol=="untrained" else 4)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); rng=np.random.default_rng(seed)
    L=search.DQNLearner(p,cfg) if cfg.method=="ddqn" else None
    cur=g.copy(); v=float(sc.score(cur)); tried=set(); n=0; imp=0
    if exact.certify_one_optimal(cur,sc)["verified"]: return dict(n=0,hit=True,imp=0)
    while n<cap:
        valid=feas(cur)
        if mask: valid=[a for a in valid if a not in tried]
        a=L.select(cur,valid,rng) if L else valid[int(rng.integers(len(valid)))]
        src=cur; b=graph.apply_action(src,a); w=float(sc.score(b)); n+=1; up=w-v>1e-10
        r=(w-v)/p-cfg.density_lambda*int(b.sum())-cfg.step_cost
        if up: cur=b.copy(); v=w; imp+=1; tried.clear()
        else: tried.add(a)
        if L: L.add(src,a,r,cur,n%cfg.horizon==0 or len(feas(cur))==0)
        if up and exact.certify_one_optimal(cur,sc)["verified"]: return dict(n=n,hit=True,imp=imp/n)
    return dict(n=n,hit=False,imp=imp/n)
torch.set_default_dtype(torch.float32); t=time.time(); out=[run(s) for s in range(seeds)]
json.dump(dict(p=p,inst=inst,start=start,pol=pol,mask=mask,edges0=int(g.sum()),sec=round(time.time()-t,1),runs=out),open(f"{OUT}/{p}_{inst}_{start}_{pol}_{int(mask)}.json","w"))
