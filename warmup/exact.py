"""Exact improving-path potential for small p (up to 5)."""
from __future__ import annotations
from itertools import product
from functools import lru_cache
import numpy as np
from .graph import as_dag,feasible_actions,apply_action,graph_hash


def enumerate_dags(p):
    if not 1<=p<=5:raise ValueError("Exact enumeration supported for 1 <= p <= 5")
    pairs=[(i,j) for i in range(p) for j in range(i+1,p)]
    for bits in product((0,1,2),repeat=len(pairs)):
        A=np.zeros((p,p),dtype=np.uint8)
        for (i,j),b in zip(pairs,bits):
            if b==1:A[i,j]=1
            elif b==2:A[j,i]=1
        try:yield as_dag(A)
        except ValueError:pass


def exact_depths(score,p,max_indegree=None):
    """Dynamic programming on strictly score-increasing graph edges; no tie edges."""
    dags=list(enumerate_dags(p));lookup={graph_hash(g):i for i,g in enumerate(dags)}
    scores=np.array([score.score(g) for g in dags])
    depths=np.zeros(len(dags),dtype=np.int32)
    for idx in np.argsort(-scores,kind="stable"):
        a=dags[idx];val=scores[idx];best=0
        for action in feasible_actions(a,max_indegree):
            to=apply_action(a,action);other=lookup[graph_hash(to)]
            if scores[other]>val+1e-10:best=max(best,int(depths[other])+1)
        depths[idx]=best
    return {"count":len(dags),"by_hash":{graph_hash(g):int(depths[i]) for i,g in enumerate(dags)},
            "max_depth":int(depths.max()),"mean_depth":float(depths.mean())}


def improving_insertion_order(g0,score,node_budget=500_000):
    """Exact DFS for modest |E|; return 'unknown' on bounded search, never false 'no'."""
    a=as_dag(g0);edges=list(zip(*np.nonzero(a)));m=len(edges);count=0;memo=set()
    empty=np.zeros_like(a); score0=score.score(empty)
    def dfs(mask,current,old_score):
        nonlocal count
        count+=1
        if count>node_budget:raise TimeoutError
        if mask==(1<<m)-1:return []
        if mask in memo:return None
        for k,(i,j) in enumerate(edges):
            if mask>>k&1:continue
            b=current.copy();b[i,j]=1
            v=score.score(b)
            if v>old_score+1e-10:
                r=dfs(mask|(1<<k),b,v)
                if r is not None:return [(int(i),int(j))]+r
        memo.add(mask);return None
    try:
        order=dfs(0,empty,score0)
        return {"result":"yes" if order is not None else "no","order":order,"states_visited":count,
                "exhaustive":True}
    except TimeoutError:
        return {"result":"unknown","order":None,"states_visited":count,"exhaustive":False}


def certify_one_optimal(a,score,max_indegree=None):
    s=score.score(a);tested=0
    for action in feasible_actions(a,max_indegree):
        tested+=1
        if score.score(apply_action(a,action))>s+1e-10:
            return {"verified":False,"tested":tested,"improving_action":action}
    return {"verified":True,"tested":tested,"improving_action":None}
