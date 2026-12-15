"""Conditional linear response for a gain/loss chain. Dimensionless units: rates in gamma, t in gamma^{-1}.
C_ij=<c^dagger_j c_i>. Bloch eigenvectors exp(ikj).
"""
import numpy as np
from scipy import linalg as la

def chain(L,J=4.,a=4.,b=2.,c=1.):
    I=np.eye(L); T=np.eye(L,k=1)
    H=J*(T+T.T); A=a*I; B=b*I+0.5j*c*(T.T-T)
    return H,A,B

def solve(H,A,B,eta):
    L=len(H)
    M=-1j*H-0.5*(A+(1-2*eta)*B)
    R=eta*(A-B); Q=(1-eta)*B
    # 0 = M C + C M^dagger + Q + C R C.
    # The stable graph [I;C] of [[M^dagger,R],[-Q,-M]] selects the attracting conditional state.
    Z=np.block([[M.T.conj(),R],[-Q,-M]])
    _,U,n=la.schur(Z,output='complex',sort='lhp')
    assert n==L
    C=la.solve(U[:L,:L].T,U[L:,:L].T).T
    C=(C+C.conj().T)/2
    res=la.norm(M@C+C@M.conj().T+Q+C@R@C,ord=np.inf)
    assert res<1e-10
    assert np.all((np.linalg.eigvalsh(C)>-1e-11)&(np.linalg.eigvalsh(C)<1+1e-11))
    X=M+C@R
    cost=eta*np.trace(B+(A-B)@C).real/L
    return C,X,cost,res

def response(X,t):
    E=la.expm(X*t)
    r,l=abs(E[-1,0])**2,abs(E[0,-1])**2
    return r,l,np.log(r/l)/(len(X)-1)

def bulk(eta,J=4.,a=4.,b=2.,c=1.,N=32768):
    k=np.arange(N)*2*np.pi/N
    B=b+c*np.sin(k)
    d=np.sqrt((a-B)**2+4*(1-eta)**2*a*B)
    h=2*J*np.cos(k)-0.5j*d
    z=(h[N//4]+h[3*N//4])/2
    W=round(np.angle((np.roll(h,-1)-z)/(h-z)).sum()/(2*np.pi)) if np.min(abs(h-z))>1e-9 else None
    return (a+B-d).mean()/2,W,z

if __name__=='__main__':
    print('L eta W bulk_cost obc_cost chi_R chi_L R/L log(r/l)/(L-1) log10P residual')
    for L in [12,24,32,48,64,96,128]:
        t=(L-1)/8
        for eta in (0,0.25,0.45,0.50,0.55,0.75,1):
            C,X,Xcost,res=solve(*chain(L),eta); cost,W,z=bulk(eta)
            r,l,alpha=response(X,t)
            print('%3d %.3f %2s %.7f %.7f %.5e %.5e %.6g %.6g %.5g %.1e'%(L,eta,str(W),cost,Xcost,r,l,r/l,alpha,-Xcost*L*t/np.log(10),res),flush=True)
