"""Reference implementation of the two profiles for a finite label set.
All arrays are finite-dimensional. Results are in ordinary floating point.
The exhaustive pilot aggregation favors transparency over speed.
"""
from dataclasses import dataclass
from math import inf, log, sqrt, floor
import numpy as np


@dataclass(frozen=True)
class Label:
    p: float
    scale: float
    e: float
    b: float

    def f(self, x):
        return self.scale*x**(1-1/self.p)


def profiles(n, m, labels, weights=None, delta=.05):
    if n < 1 or m < 0 or not labels or not 0 < delta <= 1/8:
        raise ValueError('Invalid sizes, labels or confidence.')
    for i in labels:
        if not (1 < i.p <= 2 and 0 <= i.scale < inf and 0 <= i.b <= i.e <= 1/64):
            raise ValueError('Invalid label.')
    L = log(128/delta)
    t = L/max(n,m)
    if t > 1/64:
        raise ValueError('The larger sample must have at least 64 log(128/delta) observations.')
    u = L/m if m else inf
    q = [max(t,min(i.e,u)) for i in labels]
    d = [max(t,min(i.b,u)) for i in labels]
    h = max(q)
    H = lambda x: max(i.f(x) for i in labels)
    deletion = max(i.f(x) for i,x in zip(labels,d))
    D = [max(H(x),i.f(h),deletion) for i,x in zip(labels,q)]
    if weights is None:
        weights = [1.]*len(labels)
    if len(weights)!=len(labels) or not all(0 < w < inf for w in weights):
        raise ValueError('Supply a positive weight for each label.')
    multiplier = max(i.f(y)/(v+w) for i,v in zip(labels,weights)
                     for y,w in zip(q,weights))
    grid = []
    r = t
    while r < h:
        grid.append(r)
        r *= 2
    grid.append(h)
    return dict(t=t,u=u,q=q,d=d,h=h,H=H,deletion=deletion,
                diameter=D,multiplier=multiplier,grid=grid)


def _arrays(x,y):
    x = np.asarray(x,dtype=float)
    if x.ndim==1:
        x=x[:,None]
    if x.ndim!=2 or not x.shape[0] or not x.shape[1]:
        raise ValueError('The untrusted data must be a nonempty vector or matrix.')
    if len(y)==0:
        y=np.empty((0,x.shape[1]))
    else:
        y=np.asarray(y,dtype=float)
        if y.ndim==1:
            y=y[:,None]
    if y.ndim!=2 or y.shape[1]!=x.shape[1] or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError('Inconsistent dimensions or nonfinite values.')
    return x,y


def _dist(a,b):
    return np.linalg.norm(a-b,axis=-1)


def majority(centers,radii=None):
    """Order statistics with an index tie break. Chunk rows to bound memory."""
    n = len(centers)
    scores=np.empty(n)
    chunk=max(1,min(n,2000000//(n*centers.shape[1])))
    for p in range(0,n,chunk):
        distances=_dist(centers[p:p+chunk,None,:],centers[None,:,:])
        if radii is not None:
            distances=np.maximum(distances/2,radii[None,:])
        scores[p:p+len(distances)]=np.partition(distances,n//2,axis=1)[:,n//2]
    best=np.min(scores)
    if not np.isfinite(best):
        raise ArithmeticError('Nonfinite distances. Rescale the data.')
    # In exact arithmetic ties are broken by index. Near ties occur frequently
    # on integer-valued samples after a change of origin. Compare at relative
    # precision 1e-12 and retain the radius of the selected center.
    index=int(np.flatnonzero(scores<=best*(1+1e-12))[0])
    return centers[index].copy(),float(scores[index])


def _blocks(x,size):
    if size<1 or len(x)<size:
        raise ValueError('Invalid block size.')
    return x[:len(x)//size*size].reshape(-1,size,x.shape[1]).mean(axis=1)


def _grid_center(x,y,g,u):
    src=y if g==u else x
    means=_blocks(src,floor(1/(12*g)))
    if x.shape[1]==1:
        return np.median(means,axis=0)
    return majority(means)[0]


def point(x,y,labels,weights,delta=.05):
    """Theorem 1. Return a one-dimensional array, including for scalar data."""
    x,y=_arrays(x,y)
    par=profiles(len(x),len(y),labels,weights,delta)
    scalar=x.shape[1]==1
    A=2*sqrt(2)*(24 if scalar else 72)*par['multiplier']
    if not A:
        return _grid_center(x,y,par['h'],par['u'])
    bins={}
    for q,w in zip(par['q'],weights):
        g=next(g for g in par['grid'] if g>=q)
        bins[g]=min(w,bins.get(g,inf))
    levels=sorted(bins)
    z=np.stack([_grid_center(x,y,g,par['u']) for g in levels])
    pad=A*np.array([bins[g] for g in levels])
    radii=np.array([max(pad[k],np.max(_dist(z[k],z[k:])-pad[k:]))
                    for k in range(len(z))])
    if scalar:
        lower,upper=np.max(z[:,0]-radii),np.min(z[:,0]+radii)
        if lower>upper:
            return np.array([lower/2+upper/2])
        return np.array([np.clip(z[-1,0],lower,upper)])
    return z[np.argmin(radii)]


def ball(x,y,labels,delta=.05):
    """Theorem 2. Return a center vector and the radius (half the diameter)."""
    x,y=_arrays(x,y)
    par=profiles(len(x),len(y),labels,delta=delta)
    h,H=par['h'],par['H']
    if not H(par['t']) or len(y)>=len(x):
        return _grid_center(x,y,h,par['u']),72*H(h)
    trusted=h==par['u']
    active=y if trusted else x
    split=len(active)//2
    k=floor(1/(32*h))
    pilots=active[:split//k*k].reshape(-1,k,x.shape[1])
    validate=active[split:]
    tail=x if trusted else validate
    grid=np.array(par['grid'])
    J=17*np.array([H(r) for r in grid])
    caps=J/grid
    centers=[]
    radii=[]
    for pilot in pilots:
        Z=pilot[0]
        B=float(np.max(_dist(pilot[1:],Z)))
        lengths=_dist(validate,Z)
        shrink=np.ones_like(lengths)
        np.divide(B,lengths,out=shrink,where=lengths>B)
        W=(validate-Z)*shrink[:,None]
        V=np.mean(np.sum(W**2,axis=1))
        M,_=majority(_blocks(W,floor(1/(24*h))))
        Rc=80*sqrt(h*V)+216*h*B
        excess=np.maximum(0,_dist(tail,Z)-B)
        U=np.minimum(excess[:,None],caps[None,:]).mean(axis=0)
        Rt=min(334*H(h),334*par['deletion']+np.min(2*U+5*J))
        centers.append(Z+M)
        radii.append(Rc+Rt)
    center,r=majority(np.stack(centers),np.array(radii))
    return center,3*r


def example_interval(x):
    """The fixed scalar 95 percent interval of the finite-sample proposition.
    The exact proof assumes real arithmetic. The bisection here is illustrative.
    """
    x=np.asarray(x,dtype=float)
    if x.shape!=(3072,) or not np.isfinite(x).all():
        raise ValueError('This illustration requires exactly 3072 finite scalars.')
    a,b,lam,e=.99,.01,.07,1/64
    cutoff=log(40)/len(x)+np.log1p((1-e)*lam**2/(4*a)+e*b)
    endpoints=[]
    for sign in [1,-1]:
        vals=sign*x
        lo,hi=vals.min()-a/lam,vals.max()+b/lam
        for _ in range(65):
            mid=lo/2+hi/2
            if np.log1p(np.clip(lam*(mid-vals),-a,b)).mean()>cutoff:
                hi=mid
            else:
                lo=mid
        endpoints.append(sign*hi)
    right,left=endpoints
    return (left,right) if left<=right else (0.,0.)
