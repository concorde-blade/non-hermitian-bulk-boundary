"""Two open chains, coupled only as B1 -> A1. Dimensionless hoppings.
Use analytic right eigenpairs to avoid a non-normal dense eigensolve.
"""
import numpy as np
J = 1.5
r = 0.5
width=4

def scan(L,g):
    n = np.arange(1,L+1,dtype=float)[:,None]
    sites = np.arange(1, min(512,L)+1, dtype=float)[:,None]  # B tail beyond this length is negligible
    k = np.arange(1,L+1)*np.pi/(L+1)
    E = 2*np.cos(k)
    q = np.arccos(E/(2*J))
    den=np.sin((L+1)*q)
    assert np.min(np.abs(den))>1.e-10
    v = np.sin(sites*k)*r**(sites-1)
    v /= np.linalg.norm(v,axis=0)
    f=g*v[0]/(J*den)
    # sum_{n=1}^L sin^2(n q)
    S=0.5*(L-np.sin(L*q)*np.cos((L+1)*q)/np.sin(q))
    A=S*f**2
    edgeA=f**2 * np.sum(np.sin((L+1-n[:width])*q)**2,axis=0)
    edge=(edgeA+np.sum(v[:width]**2,axis=0))/(1+A)
    if L <= 256:
        u=f*np.sin((L+1-n)*q)
        Au=J*(np.vstack((u[1:],u[:1]*0))+np.vstack((u[:1]*0,u[:-1])))
        Au[0]+=g*v[0]
        Bv=2*np.vstack((v[1:],v[:1]*0))+.5*np.vstack((v[:1]*0,v[:-1]))
        residual=np.max(np.sqrt((np.sum((Au-u*E)**2,axis=0)+np.sum((Bv-v*E)**2,axis=0))/(1+A)))
        assert residual < 1e-12 and np.allclose(A,np.sum(u*u,axis=0)), residual
    return np.mean(edge),np.median(edge),np.max(edge),np.mean(1/(1+A)),np.min(np.abs(den))

if __name__=='__main__':
    print('L  g  meanP4  medianP4  maxP4  meanPB   min-denom')
    for L in [16,64,256,1024,4096,16384]:
        for g in [0.,0.3]:
            print(L,g,' '.join(f'{x:.7f}' for x in scan(L,g)))
    for L in [4,8,16,32]:
        t=np.eye(L,k=1)
        B=2*t+0.5*t.T
        A=J*(t+t.T)
        P=np.diag(np.arange(L)==0)
        H=np.block([[A,.3*P],[0*B,B]])
        G=np.linalg.inv(1j*np.eye(2*L)-H)
        a,b=0,1
        for j in range(L):
            a,b=b,a+b
        assert np.isclose(abs(G[L,-1]),2**(L-1)/b)
        assert np.allclose(G[L:,L:],np.linalg.inv(1j*np.eye(L)-B))
        print(L,'abs[G_B(1,L; i)] =',abs(G[L,-1]))
