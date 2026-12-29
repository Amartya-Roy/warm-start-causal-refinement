"""five_node_untrained.py SETTING INSTANCE NSEEDS : the same with network updates switched off."""
import sys,json,os,time,itertools,functools,warnings,logging; warnings.filterwarnings("ignore")
HERE=os.path.dirname(os.path.abspath(__file__)); sys.dont_write_bytecode=True
ROOT=os.path.dirname(HERE); sys.path.insert(0,ROOT); OUT=os.path.join(os.environ.get("OUT",os.path.join(ROOT,"new_results")),"five_node_untrained"); os.makedirs(OUT,exist_ok=True)
import numpy as np, networkx as nx, torch; torch.set_num_threads(1)
from warmup import graph,search,exact
from warmup.scoring import ScoreModel
from warmup.synthetic import dag,linear_sem
from castle.algorithms import PC,GES,GraNDAG; logging.disable(logging.CRITICAL)
setting,inst,ns=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); p=5
T=dag(p,.5,inst); rng=np.random.default_rng(5000+inst)
if setting=="code": X=linear_sem(T,1000,inst)
else:
    w=T*rng.uniform(.5,2,(p,p))*rng.choice([-1,1],(p,p)); X=np.zeros((1000,p))
    for j in nx.topological_sort(nx.DiGraph(T)): X[:,j]=rng.normal(size=1000)+X@w[:,j]
class S(ScoreModel):
    def score(self,a): return round(super().score(a),6)
sc=S(X)
# memoized feasibility (same function, cached)
_f=graph.feasible_actions; cache={}
def feas(a,m=None):
    k=np.asarray(a,np.uint8).tobytes()
    if k not in cache: cache[k]=_f(a,m)
    return cache[k]
for mod in (graph,search,exact): 
    if hasattr(mod,"feasible_actions"): mod.feasible_actions=feas
key=lambda a:np.asarray(a,np.uint8).tobytes(); E=np.zeros((p,p),np.uint8)
# all DAGs by insertion closure
allg={key(E):E}; fr=[E]
while fr:
    nx_=[]
    for a in fr:
        for act in feas(a):
            if act[0]=="add":
                b=graph.apply_action(a,act)
                if key(b) not in allg: allg[key(b)]=b; nx_.append(b)
    fr=nx_
assert len(allg)==29281,len(allg)
val={k:sc.score(a) for k,a in allg.items()}; depth={}; reach={}
for k in sorted(val,key=val.get,reverse=True):
    depth[k]=max((1+depth[key(b)] for b in (graph.apply_action(allg[k],x) for x in feas(allg[k])) if val[key(b)]>val[k]),default=0)
reach={key(E)}; fr=[key(E)]
while fr:
    k=fr.pop()
    for x in feas(allg[k]):
        if x[0]=="add":
            b=key(graph.apply_action(allg[k],x))
            if val[b]>val[k] and b not in reach: reach.add(b); fr.append(b)
def orient(P):
    P=(np.asarray(P)!=0).astype(int); np.fill_diagonal(P,0); U=P&P.T; D=P-U; ok=nx.is_directed_acyclic_graph(nx.DiGraph(D))
    for i in range(p):
        for j in range(i+1,p):
            if U[i,j]:
                for a,b in ((i,j),(j,i)):
                    D[a,b]=1
                    if nx.is_directed_acyclic_graph(nx.DiGraph(D)): break
                    D[a,b]=0
    return D.astype(np.uint8) if nx.is_directed_acyclic_graph(nx.DiGraph(D)) else None
Z=(X-X.mean(0))/X.std(0); starts={"Empty":E}
for nm,mk in (("PC",lambda:PC(variant="original",alpha=.05,ci_test="fisherz")),("GES",lambda:GES(criterion="bic",method="scatter")),
              ("GraN-DAG",lambda:GraNDAG(input_dim=p,hidden_dim=16,hidden_num=2,lr=5e-4,iterations=1000,h_threshold=1e-6,mu_init=1e-3,random_seed=42))):
    try: m=mk(); m.learn(Z); starts[nm]=orient(m.causal_matrix)
    except Exception as e: starts[nm]=None; print(nm,repr(e)[:200],file=sys.stderr)
torch.set_default_dtype(torch.float32)
out=dict(setting=setting,inst=inst,true_edges=int(T.sum()),n_opt=sum(d==0 for d in depth.values()),starts={})
for nm,g in starts.items():
    if g is None: out["starts"][nm]=None; continue
    k=key(g); o=dict(depth=depth[k],edges=int(g.sum()),reachable=k in reach,shd=graph.structural_metrics(g,T)["SHD"],hits={})
    for meth in ("frozen",):
        r=[]
        for s in range(ns):
            if depth[k]==0: r.append((0,True)); continue
            res,_,_=search.run_search(X,g,search.SearchConfig(method="ddqn",proposal_budget=100000,seed=s,update_every=10**9),score=sc,certify_after_accept=True)
            r.append((res["proposals"],res["stopping_reason"]=="verified_1_optimal"))
        o["hits"][meth]=r
    out["starts"][nm]=o
json.dump(out,open(f"{OUT}/{setting}_{inst}.json","w"))
