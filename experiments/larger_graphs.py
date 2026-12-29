"""larger_graphs.py P INSTANCE START POLICY : three seeds of one cell."""
import sys,json,os,time,warnings,logging; warnings.filterwarnings("ignore"); sys.dont_write_bytecode=True
HERE=os.path.dirname(os.path.abspath(__file__))
ROOT=os.path.dirname(HERE); sys.path.insert(0,ROOT); OUT=os.path.join(os.environ.get("OUT",os.path.join(ROOT,"new_results")),"larger_graphs"); os.makedirs(OUT,exist_ok=True)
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
torch.set_default_dtype(torch.float32); out=[]; t=time.time()
for s in range(3):
    c=search.SearchConfig(method="rp" if pol=="uniform" else "ddqn",proposal_budget=20000,seed=s,update_every=10**9 if pol=="untrained" else 4)
    r,_,_=search.run_search(X,g,c,score=sc,certify_after_accept=True)
    out.append(dict(n=r["proposals"],hit=r["stopping_reason"]=="verified_1_optimal",imp=r["proposal_improvement_rate"],s0=r["initial_score"],s1=r["final_score"]))
json.dump(dict(p=p,inst=inst,start=start,pol=pol,edges0=int(g.sum()),sec=round(time.time()-t,1),runs=out),open(f"{OUT}/{p}_{inst}_{start}_{pol}.json","w"))
