"""Conservative Hermite, Hammett--Perkins, and damped memory generators."""
import numpy as np
from scipy.linalg import eig
from kinetic import MODES, g0


def model(k, kind, size):
    if kind == "memory":
        r = size
        if r<3 or r%2 != 1:
            raise ValueError("Odd r>=3 required")
        m = (r-1)//2
        step = np.sqrt(8*np.log(r+1))/m
        x = step*np.arange(-m,m+1)
        nu = 2*step*np.log(r+1)/np.pi
        s = -1j*x
        # Telescoping G0*G1*G2=((1+s^2)*G0-s)/2 avoids reciprocal cancellation.
        density = np.exp(-x*x/2)/np.sqrt(2*np.pi)
        product = ((1+s*s)*g0(s)-s)/2
        wt = density/(6*abs(product)**2)
        wt /= wt.sum()
        n = 3+2*r
    else:
        n = size
    a = np.zeros((n,n),complex)
    init = np.zeros((n,len(MODES)),complex)
    damp = np.zeros(n)
    fluid_n = 3 if kind=="memory" else n
    for j in range(1,fluid_n):
        a[j-1,j] = a[j,j-1] = -1j*np.sqrt(j)
    a[1,0] = -1j*(1+k**-2)
    for j,index in enumerate(MODES):
        if index<fluid_n:
            init[index,j] = 1
    if kind=="HP":
        # HP 1990 Eqs. 6-7, Gamma=3, chi1=2/sqrt(pi), T=sqrt(2)*a2.
        damp[2] = np.sqrt(8/np.pi)
        a[2,2] = -damp[2]
    elif kind=="memory":
        u = np.arange(3,3+r)
        v = u+r
        a[2,u] = a[u,2] = -1j*np.sqrt(3*wt)
        a[u,u] = -1j*x
        a[u,v],a[v,u] = nu,-nu
        a[v,v] = -1j*x-2*nu
        damp[v]=2*nu
        init[u,2]=np.sqrt(wt)
    elif kind!="Hermite":
        raise ValueError(kind)
    metric = np.ones(n)
    metric[0] += k**-2
    defect = a.conj().T*metric[None,:]+metric[:,None]*a+2*np.diag(damp)
    if np.max(abs(defect))>3e-12:
        raise ArithmeticError("Energy identity")
    return a, init, metric, damp


def transfer_data(a,k,omega,signals):
    # Density input and output. Count residue-visible poles only; negative-
    # frequency partner is fixed by the initial density and real symmetry.
    vals,left,right=eig(a,left=True,right=True)
    overlap=np.einsum("ij,ij->j",left.conj(),right)
    residues=right[0]*left[0].conj()/overlap
    wanted=omega/ (1j*k)  # s=-i omega/k
    good=(vals.imag < -1e-10)&(abs(residues)>1e-7)
    eligible=np.flatnonzero(good)
    if len(eligible)==0 or np.max(vals.real)>5e-10:
        raise ArithmeticError("No visible positive frequency or unstable discrete spectrum")
    j=eligible[np.argmin(abs(vals[eligible]-wanted))]
    # All transfer samples use a direct solve, avoiding biorthogonality errors.
    ident=np.eye(len(a))
    samples=np.array([np.linalg.solve(s*ident-a,ident[:,0])[0] for s in signals])
    return 1j*k*vals[j],residues[j],np.max(vals.real),samples

