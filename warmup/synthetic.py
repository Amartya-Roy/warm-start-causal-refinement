"""Clearly separated real generated synthetic SEM experiments (not benchmark reruns)."""
from __future__ import annotations
import numpy as np
import networkx as nx
from .graph import as_dag

def dag(p,prob=.25,seed=0):
    rng=np.random.default_rng(seed);a=np.zeros((p,p),dtype=np.uint8)
    order=rng.permutation(p)
    for u in range(p):
        for v in range(u+1,p):
            if rng.random()<prob:a[order[u],order[v]]=1
    return a

def linear_sem(a,n,seed=0,nonparanormal=False):
    a=as_dag(a);rng=np.random.default_rng(seed);p=len(a)
    w=np.zeros((p,p),dtype=float)
    for i,j in zip(*np.nonzero(a)):
        w[i,j]=rng.uniform(.2,.5)*rng.choice([-1,1])/max(1,np.sqrt(int(a[:,j].sum())))
    x=np.zeros((n,p),dtype=float)
    for j in nx.topological_sort(nx.DiGraph(a)):
        x[:,j]=rng.normal(size=n)+x@w[:,j]
    if nonparanormal:
        # Strictly increasing invertible transformations, variable-specific.
        for j in range(p):
            x[:,j]=np.sinh(x[:,j]/(2+j%3)) if j%2 else np.exp(x[:,j]/(3+j%3))
    return x

def perturbed_initializer(truth,seed=0,n_deletions=1,n_additions=1):
    # Used only for small synthetic smoke runs, explicitly NOT a GES/GraN-DAG result.
    rng=np.random.default_rng(seed);a=truth.copy()
    edges=list(zip(*np.nonzero(a)))
    rng.shuffle(edges)
    for i,j in edges[:n_deletions]:a[i,j]=0
    from .graph import feasible_actions,apply_action
    for _ in range(n_additions):
        choices=[z for z in feasible_actions(a) if z[0]=="add"]
        if choices:a=apply_action(a,choices[int(rng.integers(len(choices)))])
    return a
