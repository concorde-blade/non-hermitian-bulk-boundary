"""Only chain A has IID real potential U[-W,W]; still only B1->A1.
No dense diagonalization: recursive surface Green function at each B eigenvalue.
"""
import numpy as np
from check_termination import scan, J, r, width

def trial(L,W,g,u):
    # each row of u represents a separate disorder realization
    k = np.arange(1,L+1)*np.pi/(L+1)
    E = 2*np.cos(k)
    x=np.arange(min(256,L))[:,None]
    v=r**x*np.sin((x+1)*k)
    v/=np.linalg.norm(v,axis=0)
    src=(g*v[0])**2
    B4=(v[:width]**2).sum(axis=0)
    G=0.
    N=0.
    front=[]
    for i in range(L-1,-1,-1):
        G=1./((E-W*u[:,i:i+1])-J*J*G)
        N=G**2*(1.+J*J*N)
        if i<width: front.append(G)
    near=0.
    for j in front: near=j**2*(1+J**2*near)
    p4=(B4+src*near)/(1.+src*N)
    assert np.all((0<=p4)&(p4<=1+1.e-9))
    return p4

if __name__=='__main__':
    rng=np.random.default_rng(20261213)
    g=0.3
    print('L  W   mean(P4)   s.e.m.samples   median(P4)')
    for L in (64,256,1024,4096):
        u=rng.uniform(-1.,1.,size=(32,L))
        assert abs(trial(L,0,g,u[:1]).mean()-scan(L,g)[0])<1e-10
        for W in (0.25,0.5,1.):
            p=np.concatenate([trial(L,W,g,row) for row in np.array_split(u,4)])
            print(L,W,'%.7f %.7f %.7f'%(p.mean(),p.mean(axis=1).std(ddof=1)/np.sqrt(len(u)),np.median(p)),flush=True)
