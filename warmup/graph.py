"""Single-edge action space, exact DAG validity and structural metrics."""
from __future__ import annotations
import numpy as np
import networkx as nx

OPS = ("add", "delete", "reverse")

def as_dag(a):
    a = np.asarray(a)
    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError("Adjacency must be square")
    a = (a != 0).astype(np.uint8)
    if np.any(np.diag(a)) or not nx.is_directed_acyclic_graph(nx.DiGraph(a)):
        raise ValueError("Initializer must be an acyclic, loop-free adjacency")
    return a

def action_slots(p):
    return tuple((op, i, j) for i in range(p) for j in range(p) if i != j for op in OPS)

def _reachability(a):
    p = a.shape[0]
    # A full transitive closure computed once per graph, not once per proposed edit.
    reach = a.astype(bool).copy()
    for k in range(p):
        reach |= reach[:, k, None] & reach[None, k, :]
    return reach

def feasible_actions(a, max_indegree=None):
    """Return exactly feasible edit slots in the paper's 3p(p-1) action space."""
    a = as_dag(a)
    p = len(a); indegree = a.sum(axis=0)
    reach = _reachability(a)
    out=[]
    for i in range(p):
        for j in range(p):
            if i == j: continue
            if a[i,j]:
                out.append(("delete",i,j))
                if (max_indegree is None or indegree[i] < max_indegree):
                    # Reverse i->j only if no other directed path i⇒j exists.
                    other = a.copy(); other[i,j] = 0
                    if not nx.has_path(nx.DiGraph(other), i, j):
                        out.append(("reverse",i,j))
            elif not a[j,i] and not reach[j,i] and (max_indegree is None or indegree[j] < max_indegree):
                out.append(("add",i,j))
    return out

def apply_action(a, action):
    op, i, j = action
    b = np.array(a, copy=True)
    if op == "add": b[i,j] = 1
    elif op == "delete": b[i,j] = 0
    elif op == "reverse": b[i,j], b[j,i] = 0, 1
    else: raise ValueError("Unknown operation")
    return b

def graph_hash(a):
    import hashlib
    return hashlib.blake2b(np.packbits(np.asarray(a, dtype=np.uint8)).tobytes(),digest_size=16).hexdigest()

def structural_metrics(pred, truth):
    pred = as_dag(pred); truth = as_dag(truth)
    if pred.shape != truth.shape: raise ValueError("Shape mismatch")
    # Reversal counts one SHD, not two.
    p=len(pred); shd=0
    for i in range(p):
        for j in range(i+1,p):
            v=(int(pred[i,j])-int(pred[j,i]))
            t=(int(truth[i,j])-int(truth[j,i]))
            if v != t: shd += 1
    tp=int(np.sum((pred==1)&(truth==1)))
    fp=int(np.sum((pred==1)&(truth==0)))
    fn=int(np.sum((pred==0)&(truth==1)))
    return {"SHD":shd, "TPR":tp/max(1,tp+fn),"FDR":fp/max(1,tp+fp),
            "TP":tp,"FP":fp,"FN":fn,"edges":int(pred.sum())}
