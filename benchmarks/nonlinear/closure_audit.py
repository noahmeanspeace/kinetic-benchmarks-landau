"""Independent signed Fourier convolution and DOP853 verification of closures.

python closure_audit.py --jobs 3         # short and all 18 long replays, CSV and gate
python closure_audit.py --short-only     # production closure class and step only
Only the calls explicitly marked as production below use closures.py.
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import csv
import json
import os

for var in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[var] = "1"

import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import dawsn

HERE = Path(__file__).resolve().parent
K0 = .5
L = 4*np.pi
MODELS = [("hp",3)] + [(kind,n) for n in (69,133)
                        for kind in ("hermite","lb","filter","memory")]
T = np.arange(201)/5


class SignedSystem:
    """Raw perturbation coefficients, indices -K,...,K, zero mode real."""
    def __init__(self,kind,n,K):
        self.K,self.n,self.kind = K,n,kind
        self.k = K0*np.arange(-K,K+1)[:,None]
        self.fluid = 3 if kind in ("hp","memory") else n
        self.links = np.sqrt(np.arange(1,self.fluid))
        self.damping = np.zeros((2*K+1,n))
        j = np.arange(3,n)
        if kind == "hp":
            self.damping[:,2] = np.sqrt(8/np.pi)*abs(self.k[:,0])
        elif kind == "lb":
            self.damping[:,3:] = 1e-3*j
        elif kind == "filter":
            self.damping[:,3:] = 7.56 * (j/(n-1))**36
        elif kind == "memory":
            r = (n-3)//2
            radius = np.sqrt(8*np.log1p(r))
            self.nodes = np.linspace(-radius,radius,r)
            self.nu = 2*(2*radius/(r-1))*np.log1p(r)/np.pi
            g = (np.sqrt(np.pi/2)*np.exp(-self.nodes**2/2)
                 + 1j*np.sqrt(2)*dawsn(self.nodes/np.sqrt(2)))
            # Derive positive weights from the three separate Jacobi resolvents.
            for degree in (1,2,3):
                g = (1/g+1j*self.nodes)/degree
            if np.min(g.real)<=0:
                raise ArithmeticError("Nonpositive Jacobi density")
            self.coupling = np.sqrt(3*g.real/g.real.sum())
            self.damping[:,3+r:] = 2*self.nu*abs(self.k)
        elif kind != "hermite":
            raise ValueError(kind)

    def field(self,a):
        field = np.zeros(len(a),complex)
        nonzero = self.k[:,0]!=0
        field[nonzero] = a[nonzero,0]/(1j*self.k[nonzero,0])
        return field

    def evaluate(self,a):
        E = self.field(a)
        nf,K = self.fluid,self.K
        # Sum E_p a_(m-p) over the actual signed support, without any FFT.
        # Restrict m so that both m and m-p belong to [-K,K].
        products = np.zeros_like(a[:,:nf-1])
        for p in range(-K,K+1):
            lo=max(-K,-K+p)+K
            hi=min(K,K+p)+K+1
            products[lo:hi] += E[K+p]*a[lo-p:hi-p,:nf-1]
        forcing = products*self.links
        da = -self.damping*a
        da[:,1:nf] += forcing - 1j*self.k*a[:,:nf-1]*self.links
        da[:,:nf-1] -= 1j*self.k*a[:,1:nf]*self.links
        da[:,1] += E
        if self.kind == "memory":
            r=len(self.nodes)
            u,v = a[:,3:3+r],a[:,3+r:]
            da[:,2] -= 1j*self.k[:,0]*np.sum(u*self.coupling,axis=1)
            da[:,3:3+r] += (-1j*self.k*(self.nodes*u+a[:,2,None]*self.coupling)
                           + self.nu*abs(self.k)*v)
            da[:,3+r:] += -1j*self.k*self.nodes*v-self.nu*abs(self.k)*u
        work = np.vdot(a[:,1:nf],forcing).real
        diss = np.sum(self.damping*abs(a)**2)
        return da,work,diss

    def rhs(self,t,z):
        a=z[:-2].reshape(len(self.k),self.n)
        da,w,d = self.evaluate(a)
        return np.r_[da.ravel(),w,d]

    def observe(self,a):
        e = self.field(a)
        # Direct Parseval sum over signed modes, without multiplicity weights.
        field_square=np.vdot(e,e).real
        kinetic=.5*(1+a[self.K,0].real+np.sqrt(2)*a[self.K,2].real)
        return (e[self.K+1],np.sqrt(L*field_square),L*(kinetic+.5*field_square),
                .5*(np.vdot(a,a).real+field_square))

    def integrate(self,a0,times,atol=2e-14,rtol=2e-12):
        z=np.r_[a0.ravel(),0j,0j]
        result=solve_ivp(self.rhs,(0,times[-1]),z,method="DOP853",t_eval=times,
                         rtol=rtol,atol=atol)
        if not result.success or not np.isfinite(result.y).all():
            raise ArithmeticError(result.message)
        return (result.y[:-2].T.reshape(-1,len(self.k),self.n),
                result.y[-2:].T.real,result.nfev)


def signed(pos):
    return np.concatenate((pos[:0:-1].conj(),pos))


def require(check,reason):
    if not check:
        raise ArithmeticError(reason)


def short_run(pair):
    from closures import System, step  # Production objects under test.
    kind,n=pair
    K=4
    sys=SignedSystem(kind,n,K)
    prod=System(kind,n,K)
    rng=np.random.default_rng(213148)
    a=.0004*(rng.normal(size=(K+1,n))+1j*rng.normal(size=(K+1,n)))
    a /= (1+np.arange(K+1)[:,None])*(1+.02*np.arange(n))
    a[0]=a[0].real
    a[0,0]=0
    a[1,0]+=.05
    full=signed(a)
    da,w,d=sys.evaluate(full)
    diff,pw,pd=prod.rhs(a)
    rhs_error=max(np.max(abs(da[K:]-diff)),abs(w-pw),abs(d-pd))
    obs_error=np.max(abs(np.array(sys.observe(full))-prod.observables(a)))
    e=sys.field(full)
    de=sys.field(da)
    free_defect=abs(np.vdot(full,da).real+np.vdot(e,de).real-w+d)
    energy_defect=abs(.5*(da[K,0]+np.sqrt(2)*da[K,2]).real + np.vdot(e,de).real)
    invariants=max(free_defect,energy_defect,abs(da[K,0]),abs(da[K,1]))
    require(max(rhs_error,obs_error,invariants)<3e-12,f"RHS/energy {pair}")
    # Pure density preparation: exact physical second field derivative at zero.
    # E_tt = -alpha*(k+1/k)sin(kx) - alpha^2/(2k)sin(2kx).
    base=np.zeros_like(a)
    base[1,0]=.05
    first=prod.rhs(base)[0]
    second_e=-first[1:3,1]
    np.testing.assert_allclose(second_e,[1j*.1*(K0+1/K0)/2,1j*.1**2/(4*K0)],atol=1e-14)
    exact,wd,_=sys.integrate(full,np.array([0.,1.]),atol=2e-16,rtol=5e-13)
    errors=[]
    budget_errors=[]
    for dt in (.01,.005,.0025):
        res=a.copy()
        sums=np.zeros(2)
        for _ in range(round(1/dt)):
            res,work,diss=step(prod,res,dt)
            sums += [work,diss]
        errors.append(np.max(abs(signed(res)-exact[-1])))
        budget_errors.append(np.max(abs(sums-wd[-1])))
    # HP can reach machine precision first. For the other grids the ratios
    # should approach 16 unless the coarser error is already below 1e-12.
    for coarse,fine in zip(errors,errors[1:]):
        require(coarse < 1e-12 or coarse/fine > 12.,f"RK4 order {pair}: {errors}")
    require(errors[-1]<2e-9 and budget_errors[-1]<2e-11,f"Short DOP853 {pair}")
    return (f"{kind}{n}",rhs_error,invariants,*errors,budget_errors[-1])


def long_run(job):
    kind,n,amp=job
    K=14
    independent=SignedSystem(kind,n,K)
    a=np.zeros((2*K+1,n),complex)
    a[K-1,0]=a[K+1,0]=amp/2
    states,wd,evaluations=independent.integrate(a,T)
    calculated=np.array([independent.observe(state) for state in states])
    with np.load(HERE/"closure_results.npz",allow_pickle=False) as data:
        saved=data[f"{kind}{n}_K{K}_dt0.005_a{amp}"]
    errors=np.max(abs(np.column_stack((calculated,wd))-saved),axis=0)
    budget=np.max(abs(calculated[:,3]-calculated[0,3]-wd[:,0]+wd[:,1]))/calculated[0,3].real
    symmetry=np.max(abs(states[:,K+1:]-states[:,K-1::-1].conj()))
    require(errors[0]/amp<1e-6 and np.max(errors[1:])<1e-7 and budget<1e-6
            and symmetry<1e-12, f"Long replay {job}: {errors}, {budget}, {symmetry}")
    return (f"{kind}{n}",amp,evaluations,*errors,budget)


def env(e):
    # An explicit analytic-signal Fourier multiplier, without scipy.signal.hilbert.
    u=-e.imag
    extended=np.concatenate((u,u[-2:0:-1]))
    N=len(extended)
    mult=np.zeros(N)
    mult[0]=mult[N//2]=1
    mult[1:N//2]=2
    return abs(np.fft.ifft(np.fft.fft(extended)*mult)[:len(e)])


def peak(u):
    return np.max(np.abs(u))


def check_metrics():
    protocol=json.loads((HERE.parent/"linear_protocol.json").read_text(encoding="utf-8"))
    require(protocol["protected"] == [0,1,2]
            and protocol["frozen"]["LB"]["nu"] == .001
            and protocol["frozen"]["IssanFilter"] == {"eta":7.56,"p":36},
            "Frozen nonlinear baseline parameters disagree with linear protocol")
    with (HERE/"comparison.csv").open(encoding="utf-8",newline="") as stream:
        table={(r["model"],int(r["states"]),float(r["alpha"])): r for r in csv.DictReader(stream)}
    require(len(table)==2*len(MODELS),"Missing cases")
    csv_err=0.
    with np.load(HERE/"reference_results.npz",allow_pickle=False) as ref, \
         np.load(HERE/"closure_results.npz",allow_pickle=False) as data:
        require(np.array_equal(ref["t"],T) and np.array_equal(ref["alpha"],[.01,.1]),
                "Mismatch in kinetic times or amplitudes")
        # Recheck both tolerances from the underlying trajectories, without
        # trusting the saved flag or the producer's aggregate summaries.
        pairs=(("time_mid","reference"),("velocity_mid","reference"),
               ("space_mid","reference"),("reference","box_large"),("independent_rk4","reference"))
        for coarse,fine in pairs:
            for obs in ("Ehat1","Ehat1_abs","envelope","field_L2","total_energy"):
                a,b=(ref[f"{item}__{obs}"] for item in (coarse,fine))
                scale=np.max(abs(b),axis=1)
                diff=np.max(abs(a-b),axis=1)
                require(max(diff.max(),(diff/scale).max())<1e-5,f"Kinetic {coarse}, {obs}")
        for (model,n,amp),expected in table.items():
            j=int(amp==.1)
            target=ref["Ehat1"][j]
            np.testing.assert_allclose(env(target),ref["envelope"][j],rtol=1e-12,atol=1e-15)
            def trace(K,dt):
                return data[f"{model}{n}_K{K}_dt{dt}_a{amp}"]
            e,l2,phys,free,work,diss=trace(14,.005).T
            actual={}
            for window,select in (("early",T<=12),("late",T>=20),("all",T>=0)):
                for obs,u,v in (("field",e,target),("envelope",env(e),env(target))):
                    actual[f"{window}_{obs}_rel"]=peak(u[select]-v[select])/peak(v[select])
            actual.update(field_L2_trace_rel=peak(l2-ref["field_L2"][j])/peak(ref["field_L2"][j]),
                temporal_refinement_rel=peak(trace(10,.01)[:,0]-trace(10,.005)[:,0])/peak(e),
                spatial_refinement_rel=peak(trace(10,.005)[:,0]-e)/peak(e),
                energy_drift=peak(phys-phys[0]),budget_residual_rel=peak(free-free[0]-work+diss)/free[0].real,
                dissipation_final=diss[-1].real,nonlinear_work_final=work[-1].real)
            np.testing.assert_allclose(phys[0],L*(.5+amp**2/(4*K0**2)),atol=3e-15,rtol=1e-15)
            require(peak(diss.imag)<1e-15 and np.min(np.diff(diss.real))>=-1e-14,
                    f"Dissipation {model}{n}")
            require(actual["energy_drift"]<1e-8,f"Energy drift {model}{n}")
            for metric,value in actual.items():
                delta=abs(float(expected[metric])-value)
                csv_err=max(csv_err,delta)
                require(delta < 2e-12*(1+abs(value)), f"Mismatch {metric}: {model}{n}")
        # Cancels any amplitude-linear response at every time. It is a
        # two-amplitude finite difference, with no infinitesimal limit taken.
        target=ref["Ehat1"][1]-10*ref["Ehat1"][0]
        late=T>=20
        print("Two-amplitude kinetic contrast, final Im and late peak:",
              target[-1].imag,peak(target[late]),flush=True)
        for kind in ("filter","memory"):
            for n in (69,133):
                weak,strong=(data[f"{kind}{n}_K14_dt0.005_a{a}"][:,0] for a in (.01,.1))
                contrast=strong-10*weak
                print(f"{kind}{n} final Im, late amplitude ratio, late peak-relative error:",
                      contrast[-1].imag,peak(contrast[late])/peak(target[late]),
                      peak((contrast-target)[late])/peak(target[late]),flush=True)
    print("All 18 comparison rows recomputed, largest absolute discrepancy",csv_err,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs",type=int,default=2)
    parser.add_argument("--short-only",action="store_true")
    parser.add_argument("--metrics-only",action="store_true")
    args=parser.parse_args()
    if args.metrics_only:
        check_metrics()
        return
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        print("SHORT: model RHS invariant dt=.01 dt=.005 dt=.0025 work/diss",flush=True)
        for result in pool.map(short_run,MODELS):
            print(result[0],*(f"{x:.5g}" for x in result[1:]),flush=True)
        if not args.short_only:
            check_metrics()
            print("LONG: model amp nfev dE1 dL2 dH dW dWork dDiss budget_rel",flush=True)
            jobs=[(name,n,a) for name,n in MODELS for a in (.01,.1)]
            for result in pool.map(long_run,jobs,chunksize=1):
                print(*result[:3],*(f"{x:.5g}" for x in result[3:]),flush=True)
    print("PASS: independent signed-convolution closure audit",flush=True)


if __name__=="__main__":
    main()
