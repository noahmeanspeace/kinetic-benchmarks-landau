"""Run the complete four-wave-number comparison, from no precomputed data."""
import os
for env_name in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[env_name]="1"

import csv
import json
import platform
from pathlib import Path
from time import perf_counter
import tracemalloc
import matplotlib
import numpy as np
import scipy
from scipy.integrate import cumulative_simpson
from scipy.linalg import expm
from scipy.optimize import least_squares

from kinetic import MODES,density_resolvent,grid_reference,inverse_sample,landau_pole,reference
from models import model,transfer_data

HERE=Path(__file__).resolve().parent
OUT=HERE/"results"
KS=(.3,.5,.8,1.)
RANKS=(9,17,33,65)
DT=.05
END=64
TAU=np.linspace(0,END,round(END/DT)+1)
SAMPLES=np.array([a+1j*b for a in (.1,.5,1.) for b in np.linspace(0,8,33)])
CONFIGS=[("Hermite",3),("HP",3)]+[(name,size) for r in RANKS
            for name,size in (("Hermite",3+2*r),("memory",r))]


def csv_file(name,rows):
    with (OUT/name).open("w",encoding="utf-8",newline="") as file:
        writer=csv.DictWriter(file,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def propagate(a,init,metric,damp):
    # Dense one-step exponential; identical propagation routine for every closure.
    prop=expm(DT*a)
    state=init.copy()
    density=np.empty((len(TAU),len(MODES)),complex)
    energy=np.empty(density.shape,float)
    diss=np.empty_like(energy)
    aux=np.empty_like(energy)
    for j in range(len(TAU)):
        density[j]=state[0]
        square=abs(state)**2
        energy[j]=.5*(metric@square)
        diss[j]=damp@square
        aux[j]=.5*np.sum(square[3:],axis=0)
        if j+1<len(TAU):
            state=prop@state
    spent=cumulative_simpson(diss,x=TAU,axis=0,initial=0)
    return density,energy,spent,aux


def measured(fn,*args):
    # Wall time excludes allocation tracing. Report three repeats, including
    # allocation of returned diagnostics; the traced run is separate.
    times=[]
    for _ in range(3):
        start=perf_counter()
        value=fn(*args)
        times.append(perf_counter()-start)
    tracemalloc.start()
    traced=fn(*args)
    _,peak=tracemalloc.get_traced_memory()
    tracemalloc.stop()
    del traced
    return value,float(np.median(times)),int(peak)


def fit(k,density):
    # Fixed physical interval. Variable projection removes linear amplitude
    # and phase. Unconstrained damping can reveal a poor single-mode fit.
    t=TAU/k
    mask=(t>=4)&(t<=14)
    t=t[mask]-4
    y=density[mask,0].real
    def residual(p):
        columns=np.exp(p[0]*t)[:,None]*np.column_stack((np.cos(p[1]*t),np.sin(p[1]*t)))
        coeff=np.linalg.lstsq(columns,y,rcond=None)[0]
        return columns@coeff-y
    seeds=(1.,np.sqrt(1+3*k*k),2.5)
    solutions=[least_squares(residual,[-.1,w],bounds=([-4,.2],[1,5])) for w in seeds]
    best=min(solutions,key=lambda sol:sol.cost)
    return float(best.x[0]),float(best.x[1]),float(np.linalg.norm(best.fun)/np.linalg.norm(y))


def main():
    OUT.mkdir(exist_ok=True)
    fields={}
    kinetics=[]
    errors=[]
    poles=[]
    costs=[]
    transfer=[]
    for k in KS:
        print("running k",k,flush=True)
        key=f"k{k:g}"
        (ref,richdiff),runtime,peak=measured(reference,k,END,DT)
        w=landau_pole(k)
        ref_tf=density_resolvent(SAMPLES,k)
        fields[key+"_ref"]=ref
        fd,fe=grid_reference(k,END,DT,8,768)
        hd,he=grid_reference(k,END,DT,4,512)
        grid_error=np.max(abs((4*fd-hd)/3-ref),axis=0)
        times=(.75,6.,18.,54.)
        bromwich=np.array([[inverse_sample(k,t,m) for m in MODES] for t in times])
        inverse_error=np.max(abs(bromwich-ref[np.rint(np.array(times)/DT).astype(int)]),axis=0)
        if max(np.max(richdiff),np.max(grid_error),np.max(inverse_error))>1e-5:
            raise ArithmeticError(f"unconverged kinetic trace {k}: {richdiff}, {grid_error}")
        fk,fw,fiterr=fit(k,ref)
        costs.append(dict(k=k,model="Volterra",dof="",setup_seconds=0,
                          solve_seconds=runtime,peak_traced_bytes=peak,operator_bytes=0,
                          state_bytes="",diagnostics="3 ICs, 3 nested time grids"))
        for j,m in enumerate(MODES):
            kinetics.append(dict(k=k,initial_H=m,omega_real=w.real,omega_imag=w.imag,
                field_refinement_max=richdiff[j]/k,field_split_difference_max=grid_error[j]/k,
                field_bromwich_difference_max=inverse_error[j]/k,
                split_fine_energy_drift=np.max(abs(fe[:,j]-fe[0,j]))/fe[0,j],
                split_coarse_energy_drift=np.max(abs(he[:,j]-he[0,j]))/he[0,j],
                input_free_energy=fe[0,j],density_ic_fit_damping=fk,
                density_ic_fit_frequency=fw,density_ic_fit_residual=fiterr))
        for kind,size in CONFIGS:
            label=f"{kind}{size}"
            (a,initial,metric,damp),setup,_=measured(model,k,kind,size)
            (wave,energy,loss,aux),runtime,peak=measured(propagate,a,initial,metric,damp)
            fields[key+"_"+label]=wave
            # The full diagnostic traces also permit independent budget checks.
            for name,value in (("W",energy),("loss",loss),("tail_energy",aux)):
                fields[key+"_"+label+"_"+name]=value
            pole,residue,abscissa,sampled=transfer_data(a,k,w,SAMPLES)
            if kind=="memory":
                # W-skew transport plus a Hermitian diagonal loss confines all poles.
                rates=np.linalg.eigvals(a).real
                if min(rates)<-max(damp)-5e-10 or max(rates)>5e-10:
                    raise ArithmeticError("Memory generator outside the dissipative strip")
            fit_damp,fit_freq,fit_err=fit(k,wave)
            poles.append(dict(k=k,model=label,dof=len(a),kin_frequency=w.real,
                kin_damping=w.imag,pole_frequency=pole.real,pole_damping=pole.imag,
                pole_frequency_error=pole.real-w.real,pole_damping_error=pole.imag-w.imag,
                pole_distance=abs(pole-w),residue_abs=abs(residue),
                spectral_abscissa_physical=k*abscissa,fit_damping=fit_damp,
                fit_frequency=fit_freq,fit_relative_residual=fit_err))
            for z,truth,test in zip(SAMPLES,ref_tf,sampled):
                transfer.append(dict(k=k,model=label,Re_s=z.real,Im_s=z.imag,
                    reference_real=truth.real,reference_imag=truth.imag,
                    model_real=test.real,model_imag=test.imag,absolute_error=abs(test-truth)))
            costs.append(dict(k=k,model=label,dof=len(a),setup_seconds=setup,
                              solve_seconds=runtime,peak_traced_bytes=peak,
                              operator_bytes=a.nbytes,state_bytes=16*len(a),
                              diagnostics="3 ICs, density + budget; dense exponential"))
            for j,m in enumerate(MODES):
                init_ref=fe[0,j]
                budget=np.max(abs(energy[:,j]+loss[:,j]-energy[0,j]))/init_ref
                for end in (12,END):
                    mask=TAU<=end
                    err=wave[mask,j]-ref[mask,j]
                    errors.append(dict(k=k,model=label,dof=len(a),initial_H=m,tau_end=end,
                        E_max_abs=np.max(abs(err))/k,
                        E_relative_Linf=np.max(abs(err))/np.max(abs(ref[mask,j])),
                        E_relative_L2=np.linalg.norm(err)/np.linalg.norm(ref[mask,j]),
                        initial_energy_fraction=energy[0,j]/init_ref,
                        final_stored_fraction=energy[mask,j][-1]/init_ref,
                        final_dissipated_fraction=loss[mask,j][-1]/init_ref,
                        full_window_budget_defect=budget))
    csv_file("field_errors.csv",errors)
    csv_file("poles_and_fits.csv",poles)
    csv_file("kinetic_checks.csv",kinetics)
    csv_file("walltime_memory.csv",costs)
    csv_file("response_samples.csv",transfer)
    np.savez_compressed(OUT/"traces.npz",tau=TAU,**fields)
    env=dict(python=platform.python_version(),platform=platform.platform(),numpy=np.__version__,
             scipy=scipy.__version__,matplotlib=matplotlib.__version__,threads=1,
             k=KS,r=RANKS,tau_end=END,dt_output=DT,initial_H=MODES,
             time="median of 3 sequential warm-environment runs per tuple, seconds",
             peak="tracemalloc peak of separate solve, excluding existing operator and interpreter")
    (OUT/"environment.json").write_text(json.dumps(env,indent=2)+"\n",encoding="utf-8")
    from figures import make_figures
    make_figures(OUT)
    print("PASS: reference refinement, independent grid checks, dissipative generators and spectra.")

if __name__=="__main__":
    main()

