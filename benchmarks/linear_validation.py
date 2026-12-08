"""Independent checks of small errors and the kicked propagator."""
import csv

import numpy as np
from scipy.linalg import eigh_tridiagonal, expm
from scipy.special import roots_legendre

from benchmark import TAU
from kinetic import MODES
from linear_revision import KS, P, HISTORY, DIMS, DT, csvout
from models import model


def spectral_reference(k,n):
    # Similarity transform W^(1/2) A W^(-1/2)=-iJ gives symmetric Jacobi
    # offdiagonal sqrt(1+1/k^2), sqrt(2), ..., sqrt(n-1).
    velocity=np.sqrt(np.arange(1,n,dtype=float))
    root=np.sqrt(1+k**-2)
    velocity[0]=root
    lam,V=eigh_tridiagonal(np.zeros(n),velocity,lapack_driver="stemr")
    coeff=(V[0]*V[list(MODES)]).T
    coeff[:,1:]/=root
    return np.exp(-1j*np.outer(TAU,lam))@coeff


def audit(out):
    resolution=[]
    kicks_err=[]
    with np.load(HISTORY/"traces.npz") as history,np.load(out/"traces.npz") as current:
        for k in KS:
            small=spectral_reference(k,1600)
            fine=spectral_reference(k,2112)
            ref=history[f"k{k:g}_ref"]
            for n in DIMS:
                wave=current[f"k{k:g}_grid_filter{n}_density"]
                for j,h in enumerate(MODES):
                    maxabs=lambda v:float(np.max(abs(v)))
                    for end in (12,64):
                        sl=slice(0,round(end/DT)+1)
                        denom=maxabs(ref[sl,j])
                        diff=maxabs(small[sl,j]-fine[sl,j])/denom
                        if diff>4e-10: raise ArithmeticError((k,h,diff))
                        resolution.append(dict(k=k,N=n,H=h,end=end,denominator=denom,
                           Jacobi1600_vs_2112=diff,Volterra_vs_2112=maxabs(ref[sl,j]-fine[sl,j])/denom,
                           filter_vs_2112=maxabs(wave[sl,j]-fine[sl,j])/denom))
            # A single sampling interval crosses fractional kick times at k=.3,.8.
            n=69
            a,init,metric,_=model(k,"Hermite",n)
            cfg=P["frozen"]["kick36"]
            kick_dt=k*cfg["dt_physical"]
            f=np.exp(-cfg["chi"]*(np.arange(n)/(n-1))**cfg["p"])
            f[:3]=1
            U=expm(kick_dt*a)
            Q=f[:,None]*U
            trace=current[f"k{k:g}_fixed_kick36{n}_density"]
            err=0
            for ix in (0,1,2,11,240,791,1280):
                m=int(np.floor(TAU[ix]/kick_dt+1e-11))
                remainder=TAU[ix]-m*kick_dt
                y=expm(remainder*a)@np.linalg.matrix_power(Q,m)@init
                err=max(err,float(np.max(abs(y[0]-trace[ix]))))
            # Continuous-output impulse transform from Gauss--Legendre
            # integration over one kick interval, summed over all periods.
            s=.5+1j
            st=np.linalg.solve(np.eye(n)-np.exp(-s*kick_dt)*Q,init[:,0])
            nodes,weights=roots_legendre(8)
            transform=sum(w*np.exp(-s*t)*(expm(t*a)@st)[0] for t,w in
                          zip(.5*kick_dt*(1+nodes),.5*kick_dt*weights))
            with (out/"transfers.csv").open() as fdata:
                row=next(r for r in csv.DictReader(fdata)
                         if float(r["k"])==k and int(r["N"])==n and r["model"]=="fixed_kick36"
                         and float(r["s_real"])==s.real and float(r["s_imag"])==s.imag)
            tferr=abs(transform-complex(float(row["real"]),float(row["imag"])))
            if err>3e-11 or tferr>1e-11: raise ArithmeticError((k,err,tferr))
            kicks_err.append(dict(k=k,trace_difference=err,transform_difference=tferr))
    csvout(out/"reference_resolution.csv",resolution)
    csvout(out/"kick_validation.csv",kicks_err)

