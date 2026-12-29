"""Paper Eq. (1)-(3), frozen held-out Eq. (13), and categorical BDeu alternative."""
from __future__ import annotations
from dataclasses import dataclass
import math
import numpy as np
from scipy.stats import rankdata, norm
from scipy.special import gammaln

class FrozenRankTransform:
    def __init__(self,x):
        x=np.asarray(x,dtype=float)
        if x.ndim!=2 or not np.isfinite(x).all():raise ValueError("X must be finite n×p")
        self.n,self.p=x.shape
        self.sorted=np.sort(x,axis=0)
    def train(self,x):
        x=np.asarray(x,dtype=float)
        z=np.column_stack([norm.ppf(rankdata(x[:,j],method="average")/(len(x)+1)) for j in range(x.shape[1])])
        return z
    def heldout(self,x):
        """Frozen training CDF; held-out rows never re-ranked or used to refit the map."""
        x=np.asarray(x,dtype=float)
        if x.shape[1]!=self.p:raise ValueError("Dimension mismatch")
        z=np.empty_like(x)
        for j in range(self.p):
            left=np.searchsorted(self.sorted[:,j],x[:,j],side="left")
            right=np.searchsorted(self.sorted[:,j],x[:,j],side="right")
            # Empirical CDF at observed values, with clipping η=1/(n+1).
            u=np.clip(right/self.n, 1/(self.n+1),self.n/(self.n+1))
            z[:,j]=norm.ppf(u)
        return z

@dataclass
class NodeFit:
    parents: tuple
    alpha: float
    beta: np.ndarray
    variance: float
    log_likelihood: float

class ScoreModel:
    def __init__(self,x,kind="copula",variance_floor=1e-8):
        x=np.asarray(x,dtype=float)
        self.n,self.p=x.shape;self.kind=kind;self.variance_floor=variance_floor
        self.transform=FrozenRankTransform(x) if kind=="copula" else None
        if kind not in ("copula","gaussian"):raise ValueError("Use copula or gaussian")
        self.z=self.transform.train(x) if self.transform else x.copy()
        self.node_cache={};self.graph_cache={}
        self.local_computations=0;self.local_cache_hits=0;self.graph_cache_hits=0
    def fit(self,j,parents):
        parents=tuple(sorted(int(q) for q in parents));key=(int(j),parents)
        if key in self.node_cache:
            self.local_cache_hits+=1;return self.node_cache[key]
        z=self.z;y=z[:,j]
        if parents:
            xp=np.column_stack((np.ones(self.n),z[:,list(parents)]))
            co=np.linalg.lstsq(xp,y,rcond=None)[0]
            alpha=float(co[0]);beta=co[1:]
            resid=y-xp@co
        else:
            alpha=float(y.mean());beta=np.zeros(0);resid=y-alpha
        var=float(max(np.mean(resid**2),self.variance_floor))
        ll=float(-0.5*self.n*(math.log(2*math.pi*var)+np.mean(resid**2)/var))
        f=NodeFit(parents,alpha,beta,var,ll)
        self.node_cache[key]=f;self.local_computations+=1
        return f
    def score(self,a):
        key=np.asarray(a,dtype=np.uint8).tobytes()
        if key in self.graph_cache:
            self.graph_cache_hits+=1;return self.graph_cache[key]
        total=0.
        for j in range(self.p):
            parents=np.flatnonzero(a[:,j])
            f=self.fit(j,parents)
            # Paper k(G) = |E| + 2p; intercept and variance per node.
            total+=f.log_likelihood-0.5*(2+len(parents))*math.log(self.n)
        self.graph_cache[key]=float(total)
        return float(total)
    def frozen_per_sample(self,a,x_eval):
        z=self.transform.heldout(x_eval) if self.transform else np.asarray(x_eval,float)
        result=np.zeros(len(z),dtype=float)
        for j in range(self.p):
            f=self.fit(j,np.flatnonzero(a[:,j]))
            residual=z[:,j]-f.alpha
            if f.parents:residual-=z[:,list(f.parents)]@f.beta
            result+=-0.5*(np.log(2*np.pi*f.variance)+(residual**2)/f.variance)
        return result
    def heldout_score(self,a,x_eval):
        # Exactly paper Eq. (13): frozen training penalty, not held-out BIC.
        penalty=(int(np.sum(a))+2*self.p)*math.log(self.n)/(2*self.n)
        return float(np.mean(self.frozen_per_sample(a,x_eval))-penalty)
    def diagnostics(self):
        return {"local_score_computations":self.local_computations,"local_cache_hits":self.local_cache_hits,
                "graph_cache_hits":self.graph_cache_hits,"distinct_graph_scores":len(self.graph_cache)}

class BDeuScore:
    """Native categorical BDeu, Dirichlet ESS=1 by default; same decomposable interface."""
    def __init__(self,x,ess=1.0,max_family_cells=5_000_000):
        x=np.asarray(x)
        if x.ndim!=2:raise ValueError("Data must be n×p")
        self.x=np.column_stack([np.unique(x[:,j],return_inverse=True)[1] for j in range(x.shape[1])])
        self.n,self.p=self.x.shape
        self.r=[int(self.x[:,j].max())+1 for j in range(self.p)]
        self.ess=float(ess);self.cache={};self.graph_cache={}
        self.local_computations=0;self.local_cache_hits=0;self.graph_cache_hits=0
        self.max_family_cells=max_family_cells
    def fit(self,j,parents):
        ps=tuple(sorted(int(i) for i in parents));key=(j,ps)
        if key in self.cache:self.local_cache_hits+=1;return self.cache[key]
        r=self.r[j];q=math.prod(self.r[k] for k in ps)
        if q*r>self.max_family_cells:raise ValueError(f"BDeu family {j}/{ps} exceeds max_family_cells")
        if ps:
            parent_codes=np.ravel_multi_index(self.x[:,ps].T,tuple(self.r[k] for k in ps))
        else:parent_codes=np.zeros(self.n,dtype=int)
        cells=parent_codes*r+self.x[:,j]
        counts=np.bincount(cells,minlength=q*r).reshape(q,r).astype(float)
        alpha=self.ess/(q*r);alpha_q=self.ess/q
        vals=(gammaln(alpha_q)-gammaln(alpha_q+counts.sum(1))+
              (gammaln(alpha+counts)-gammaln(alpha)).sum(1))
        self.cache[key]=float(vals.sum());self.local_computations+=1
        return self.cache[key]
    def score(self,a):
        key=np.asarray(a,dtype=np.uint8).tobytes()
        if key in self.graph_cache:self.graph_cache_hits+=1;return self.graph_cache[key]
        s=sum(self.fit(j,np.flatnonzero(a[:,j])) for j in range(self.p))
        self.graph_cache[key]=float(s);return float(s)
    def diagnostics(self):
        return {"local_score_computations":self.local_computations,"local_cache_hits":self.local_cache_hits,
                "graph_cache_hits":self.graph_cache_hits,"distinct_graph_scores":len(self.graph_cache)}

def bernstein_m_required(archive_size, gap, variance, range_bound, delta=.05):
    if archive_size<1 or gap<=0 or variance<0 or range_bound<0:raise ValueError("Invalid values")
    return math.ceil((2*variance/gap**2+2*range_bound/(3*gap))*math.log(archive_size/delta))
