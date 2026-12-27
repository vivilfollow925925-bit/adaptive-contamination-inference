"""Offline tests of the finite-menu Euclidean implementation. NumPy required."""
from math import log, sqrt
from itertools import product
import numpy as np
from inference import Label, profiles, point, majority, ball, example_interval

rng=np.random.default_rng(274211)


def check_profiles():
    count=0
    for n,m in product([512,1024,10003,99999],[0,1,17,501,907,50000,200000]):
        labels=[Label(p,s,e,0) for p,s,e in product([1.1,4/3,2],[0,1,3],[0,.001,1/64])]
        w=np.arange(1,len(labels)+1,dtype=float)**.75
        H=profiles(n,m,labels,w)
        for fraction in [0,.02,.5,1]:
            changed=[Label(i.p,i.scale,i.e,i.e*fraction) for i in labels]
            A=profiles(n,m,changed,w)
            assert H['multiplier']==A['multiplier']
            assert all(x<=y for x,y in zip(H['diameter'],A['diameter']))
            for k,i in enumerate(changed):
                q=max(A['t'],min(i.e,A['u']))
                g=next(r for r in A['grid'] if r>=q)
                assert q<=g<=2*q and g<=A['u']
                if g<A['u']:
                    assert i.e<=g
                d=max(max(j.f(q) for j in changed),
                      max(i.f(t) for t in A['q']),
                      max(j.f(x) for j,x in zip(changed,A['d'])))
                assert d==A['diameter'][k]
                assert i.f(q)<=2*A['multiplier']*w[k]*(1+1e-12)
            count+=1
    print('Profile and source selection scenarios',count)


def check_aggregation():
    # Adversarial centers with small, huge or zero reported radii.
    trials=0
    for d,k in product([1,3,9],[3,4,6,21,64]):
        for _ in range(12):
            target=rng.normal(size=d)
            good=k//2+1
            centers=rng.normal(size=(k,d))
            centers[:good]+=target
            centers[good:]*=1e4
            radii=np.linalg.norm(centers-target,axis=1)
            radii[good:]=rng.choice([0.,1e7],k-good)
            z,r=majority(centers,radii)
            assert np.linalg.norm(z-target)<=3*r+1e-9
            assert r<=max(radii[:good])+1e-9
            trials+=1
    print('Aggregation trials',trials)


def check_estimates():
    menu=[Label(2,1,0,0),Label(4/3,1.7,1/64,1/128),Label(1.5,2,.004,.003)]
    w=[1,.5,3]
    cases=0
    for n,m,d in [(512,0,1),(526,7,2),(1031,3,1),(1031,516,2),(1031,1031,3),
                  (2048,1200,1),(513,0,6)]:
        x=rng.choice([-.25,.25],(n,d))/sqrt(d)
        trusted=rng.choice([-.25,.25],(m,d))/sqrt(d)
        altered=x.copy()
        marks=rng.random(n)<1/64
        altered[marks]=1e3
        altered[np.argsort(-x[:,0])[:n//128]]=-2e4
        shift=np.arange(d,dtype=float)+1.4
        p=point(altered,trusted,menu,w)
        z,r=ball(altered,trusted,menu)
        assert np.linalg.norm(z)<=r+1e-9
        p1=point(altered+shift,trusted+shift,menu,w)
        assert np.allclose(p1,p+shift)
        doubled=[Label(i.p,i.scale*2,i.e,i.b) for i in menu]
        z2,r2=ball(altered*2,trusted*2,doubled)
        assert np.allclose(z2,2*z) and np.isclose(r2,2*r)
        cases+=1
    for n,m in [(513,0),(1100,524),(600,900)]:
        menu0=[Label(1.1,0,1/64,1/64)]
        x=np.full(n,7.)
        x[:n//64]=.4
        y=np.full(m,7.)
        z,r=ball(x,y,menu0)
        assert r==0 and z[0]==7. and point(x,y,menu0,[.5])[0]==7.
        cases+=1
    print('End-to-end estimator settings',cases)


def check_interval():
    # Exhaust all 3073 counts via weighted bisection and cross-check the public
    # raw-data interface at representative counts, including the two endpoints.
    n=3072
    a,b,lam,e=.99,.01,.07,1/64
    cut=log(40)/n+np.log1p((1-e)*lam**2/(4*a)+e*b)
    count=np.arange(n+1)
    values=np.array([-.05,.05])
    hist=np.column_stack([n-count,count])
    lo=np.full(n+1,-.05-a/lam)
    hi=np.full(n+1,.05+b/lam)
    for _ in range(60):
        mid=(lo+hi)/2
        score=np.log1p(np.clip(lam*(mid[:,None]-values),-a,b))
        reject=(hist*score).sum(axis=1)>n*cut
        hi=np.where(reject,mid,hi)
        lo=np.where(reject,lo,mid)
    assert np.max(hi+hi[::-1]) < .074
    for k in [0,1,2,16,57,1000,1535,1536,1537,n-1,n]:
        interval=example_interval(np.repeat(values,hist[k]))
        assert np.allclose(interval,(-hi[n-k],hi[k]),atol=1e-10)
    print('Widths by bisection. Cases',n+1,'maximum',round(float(np.max(hi+hi[::-1])),8))


if __name__=='__main__':
    check_profiles()
    check_aggregation()
    check_estimates()
    check_interval()
