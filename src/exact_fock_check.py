"""Independent small-system test against the entire Fock-space no-detection Liouvillian."""
from conditional_response import chain, solve, response
import numpy as np
from scipy import linalg as la
from functools import reduce
L=4; d=2**L; t=0.31
z=np.diag([1,-1]); c=np.array([[0,1],[0,0.]])
I=np.eye(d)
f=[reduce(np.kron,[z]*i+[c]+[np.eye(2)]*(L-i-1)) for i in range(L)]
fd=[x.T for x in f]
def bilinear(h): return sum(h[i,j]*fd[i]@f[j] for i in range(L) for j in range(L))
def gaussian(C):
    ev,U=np.linalg.eigh(C)
    if ev.max()<1e-12: return np.diag([1.]+[0.]*(d-1))
    rho=la.expm(bilinear((U*np.log(np.maximum(ev,1.e-30)/(1-ev)))@U.conj().T));return rho/np.trace(rho)
def cor(rho): return np.array([[np.trace(rho@fd[j]@f[i]) for j in range(L)] for i in range(L)])/np.trace(rho)
H,A,B=chain(L)
jumps=[2*x for x in f]+[x for x in fd]+[(fd[i]+1j*fd[i+1])/np.sqrt(2) for i in range(L-1)]+[fd[0]/np.sqrt(2),fd[-1]/np.sqrt(2)]
Heff=bilinear(H)-0.5j*sum(x.conj().T@x for x in jumps)
for eta in [0,0.25,0.5,0.75,1.]:
    C,X,cost,res=solve(H,A,B,eta)
    liouv=-1j*(np.kron(I,Heff)-np.kron(Heff.conj(),I))+(1.-eta)*sum(np.kron(x.conj(),x) for x in jumps)
    rho=gaussian(C)
    y=rho.reshape(-1,order='F')
    err=la.norm(liouv@y+cost*L*y)
    assert err<1e-10 and la.norm(cor(rho)-C)<1.e-11
    P=la.expm(liouv*t)
    def end_response(j,i):
        def evolved(e):
            cp=C.copy();cp[j,j]+=e
            r=gaussian(cp)
            return cor((P@r.flatten(order='F')).reshape((d,d),order='F'))[i,i].real
        eps=1e-5
        if eta==1.: return (evolved(eps)-evolved(0))/eps
        return (evolved(eps)-evolved(-eps))/(2*eps)
    right,left,alpha=response(X,t)
    er,el=end_response(0,-1),end_response(-1,0)
    print(f'eta={eta:4.2f}  eigenoperator residual={err:8.1e}  R:{right:.9f} vs {er:.9f}  L:{left:.9f} vs {el:.9f}')
    assert max(abs(er-right),abs(el-left))<(1.e-5 if eta==1 else 1.e-8)
