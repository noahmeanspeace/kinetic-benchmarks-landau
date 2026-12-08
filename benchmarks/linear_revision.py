"""Rebuild the protected Hermite benchmark without modifying the historical data."""
import os
for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

import argparse
import csv
import hashlib
import itertools
import json
import platform
import sys
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # support the isolated (-I) invocation
import numpy as np
import scipy
from scipy.linalg import eig, expm, solve
from benchmark import DT, END, SAMPLES, TAU, fit, measured, propagate
from kinetic import MODES, density_resolvent, landau_pole, reference
from models import model, transfer_data

CONFIG = HERE / "linear_protocol.json"
P = json.loads(CONFIG.read_text())
DIMS = P["N"]
KS = P["ks"]
WINDOWS = P["windows"]
HISTORY = HERE / "results"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def csvout(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def role(k, h):
    if k in P["holdout_k"]:
        return "wave_holdout"
    return "train" if h in P["train_H"] else "IC_holdout"


def physical_profile(n, cfg):
    j = np.arange(n, dtype=float)
    J = n - 1
    rates = cfg.get("nu", 0.) * j
    if "eta" in cfg:
        if "p" in cfg:
            rates += cfg["eta"] * (j / J) ** cfg["p"]
        else:
            rates += cfg["eta"] * j*(j-1)*(j-2)/(J*(J-1)*(J-2))
    rates[:3] = 0.
    if np.any(rates < 0) or not np.all(np.isfinite(rates)):
        raise ValueError(cfg)
    return rates


def generator(k, n, label, cfg):
    if label == "HP":
        return model(k, "HP", 3)
    if label == "memory":
        return model(k, "memory", (n-3)//2)
    a, init, metric, _ = model(k, "Hermite", n)
    damp = physical_profile(n, cfg)/k
    a[np.diag_indices(n)] -= damp
    return a, init, metric, damp


def field_only(a, initial):
    step = expm(DT*a)
    state = initial.copy()
    wave = np.empty((len(TAU), state.shape[1]), complex)
    for i in range(len(wave)):
        wave[i] = state[0]
        if i + 1 < len(wave):
            state = step @ state
    return wave


def field_metrics(wave, ref, k, h, end):
    ix = MODES.index(h)
    count = round(end/DT)+1
    y = ref[:count, ix]
    delta = wave[:count, ix]-y
    peak = np.max(abs(y))
    return dict(E_max_abs=np.max(abs(delta))/k, E_reference_max=peak/k,
                E_relative_Linf=np.max(abs(delta))/peak,
                E_relative_L2=np.linalg.norm(delta)/np.linalg.norm(y))


def candidates():
    for family, axes in P["grids"].items():
        for i, values in enumerate(itertools.product(*axes.values()), 1):
            yield family, f"{family}{i:02d}", dict(zip(axes.keys(), values))


def grid(out, refs):
    rows, summaries, winners = [], [], {}
    candidates_list = list(candidates())
    for training in (True, False):
        for family, idx, cfg in candidates_list:
            for k, n in itertools.product(KS, DIMS):
                modes = [h for h in MODES if (role(k,h)=="train") == training]
                if not modes:
                    continue
                try:
                    a, init, _, _ = generator(k,n,idx,cfg)
                    wave = field_only(a, init)
                    if not np.all(np.isfinite(wave)):
                        raise ArithmeticError("Non-finite density")
                    failure = ""
                except (ArithmeticError, ValueError, np.linalg.LinAlgError) as exc:
                    failure = str(exc)
                for h, end in itertools.product(modes, WINDOWS):
                    error = float("inf") if failure else field_metrics(wave, refs[k], k,h,end)["E_relative_Linf"]
                    rows.append(dict(family=family, candidate=idx, params=json.dumps(cfg), k=k,
                                     N=n, H=h, end=end, role=role(k,h), score=error, failure=failure))
        if training:
            for family in P["grids"]:
                choices = [(max(r["score"] for r in rows if r["candidate"]==idx),idx,cfg)
                           for fam,idx,cfg in candidates_list if fam==family]
                score, idx, cfg = min(choices, key=lambda entry: entry[0])
                if not np.isfinite(score):
                    raise ArithmeticError(f"No finite training candidate in {family}")
                winners[family] = dict(candidate=idx, params=cfg, training_max=score)
            (out/"selection.json").write_text(json.dumps(winners,indent=2)+"\n")
            print("FROZEN before holdout", winners, flush=True)
    for family, idx, cfg in candidates_list:
        subset = [r for r in rows if r["candidate"] == idx]
        summaries.append(dict(family=family,candidate=idx,params=json.dumps(cfg),
            selected=(winners[family]["candidate"]==idx),failures=sum(bool(r["failure"]) for r in subset),
            **{group:max(r["score"] for r in subset if r["role"]==group)
               for group in ("train","wave_holdout","IC_holdout")}))
    csvout(out/"grid_cells.csv",rows)
    csvout(out/"grid_scores.csv",summaries)
    return winners


def kicks(k,a,initial,metric,cfg):
    # Kick count and fractional phase use rational times, including coincident samples.
    dt = cfg["dt_physical"]*k
    cadence = Fraction(str(DT))/(Fraction(str(k))*Fraction(str(cfg["dt_physical"])))
    j = np.arange(len(a))
    attenuation = np.exp(-cfg["chi"]*(j/j[-1])**cfg["p"])
    attenuation[:3] = 1.
    loss_weights = .5*metric*(-np.expm1(-2*cfg["chi"]*(j/j[-1])**cfg["p"]))
    loss_weights[:3] = 0.
    U = expm(a*dt)
    sub = {i:expm(a*(dt*i/cadence.denominator)) for i in range(1,cadence.denominator)}
    wave=np.empty((len(TAU),len(MODES)),complex)
    energy=np.empty(wave.shape); loss=np.empty_like(energy); tail=np.empty_like(energy)
    state=initial.copy()
    total=np.zeros(len(MODES))
    count=0
    for i in range(len(TAU)):
        target,phase=divmod(i*cadence.numerator,cadence.denominator)
        while count < target:
            before=U@state
            total+=loss_weights @ (abs(before)**2)
            state=attenuation[:,None]*before
            count+=1
        observed = sub[phase]@state if phase else state
        wave[i]=observed[0]
        square=abs(observed)**2
        energy[i]=.5*(metric@square)
        loss[i]=total
        tail[i]=.5*square[3:].sum(axis=0)
    return wave,energy,loss,tail


def floquet(k, a, cfg, omega):
    dt = k*cfg["dt_physical"]
    j = np.arange(len(a))
    f = np.exp(-cfg["chi"]*(j/j[-1])**cfg["p"])
    f[:3] = 1
    U = expm(dt*a)
    step = f[:,None]*U
    ident = np.eye(len(a))
    vals, left, right = eig(step,left=True,right=True)
    overlap = (left.conj()*right).sum(axis=0)
    # Principal Floquet zone contains all target frequencies. Use the residue
    # for density observed at kick times, following the same visibility cutoff.
    eligible = (abs(vals)>1e-13)&(vals.imag < -1e-12)
    indices=np.flatnonzero(eligible)
    res = right[0,indices]*left[0,indices].conj()/overlap[indices]
    freq = 1j*k*np.log(vals[indices])/dt
    visible = np.flatnonzero(abs(res)>1e-7)
    best=visible[np.argmin(abs(freq[visible]-omega))]
    abscissa=np.log(np.max(abs(vals)))/dt
    sampled=[]
    # Laplace transform at all times, for initial phase just after the first kick.
    for s in SAMPLES:
        mult=np.exp(-s*dt)
        state=solve(ident-mult*step,ident[:,0])
        sampled.append(solve(s*ident-a,state-mult*(U@state))[0])
    return freq[best], res[best], abscissa, np.asarray(sampled)


def run(out):
    if not out.resolve().is_relative_to(HERE) or out.resolve() in (HERE,HISTORY):
        raise ValueError("Select a dedicated benchmark output subdirectory")
    if out.resolve().is_relative_to(HISTORY) or out.resolve().is_relative_to(HERE/"nonlinear"):
        raise ValueError("Protected output directory")
    out.mkdir(parents=True,exist_ok=True)
    archived = {p.name:digest(p) for p in HISTORY.iterdir() if p.is_file()}
    checks, refs, costs, spec, fields, transfer, traces = [], {}, [], [], [], [], {}
    def costrow(k,lab,n,setup,sec,peak,operator,state):
        return dict(k=k,model=lab,N=n,setup_s=setup,solve_s=sec,peak_traced_bytes=peak,
                    generator_bytes=operator,one_state_bytes=state)
    with np.load(HISTORY/"traces.npz") as old:
        for k in KS:
            (ref,rich),runtime,peak=measured(reference,k,END,DT)
            difference=np.max(abs(ref-old[f"k{k:g}_ref"]))
            if difference>3e-12 or max(rich)>1e-5:
                raise ArithmeticError("Historical reference mismatch")
            checks.append(dict(k=k,model="Volterra",trace_max_difference=difference))
            costs.append(costrow(k,"Volterra",0,0,runtime,peak,0,0))
            refs[k]=ref
        winners = grid(out,refs)
        labels = {"HP":{},"Hermite":{},"memory":{},
                  **{"fixed_"+lab:cfg for lab,cfg in P["frozen"].items()},
                  **{"grid_"+lab:item["params"] for lab,item in winners.items()}}
        for k in KS:
            print("Finalists k =",k,flush=True)
            w=landau_pole(k)
            truth=density_resolvent(SAMPLES,k)
            for lab,cfg in labels.items():
                for n in ([3] if lab=="HP" else DIMS):
                    is_kick=lab=="fixed_kick36"
                    (a,init,metric,damp),setup,_=measured(generator,k,n,lab,cfg)
                    call=(kicks,k,a,init,metric,cfg) if is_kick else (propagate,a,init,metric,damp)
                    (wave,energy,loss,tail),seconds,peak=measured(*call)
                    key=f"k{k:g}_{lab}{n}"
                    for name,value in [("density",wave),("W",energy),("loss",loss),("tail",tail)]:
                        traces[key+"_"+name]=value
                    if lab in ("HP","Hermite","memory"):
                        oldlabel=lab+str((n-3)//2 if lab=="memory" else n)
                        oldkey=f"k{k:g}_{oldlabel}"
                        err=max(np.max(abs(value-old[oldkey+suffix])) for suffix,value in
                                [("",wave),("_W",energy),("_loss",loss),("_tail_energy",tail)])
                        if err>3e-11: raise ArithmeticError(oldkey)
                        checks.append(dict(k=k,model=oldlabel,trace_max_difference=err))
                    pole,res,absc,samples=floquet(k,a,cfg,w) if is_kick else transfer_data(a,k,w,SAMPLES)
                    if absc>2e-8 or not np.all(np.isfinite(samples)):
                        raise ArithmeticError(f"Invalid spectrum for {key}")
                    gamma,freq,resid=fit(k,wave)
                    spec.append(dict(k=k,model=lab,N=n,kin_omega=w.real,kin_gamma=w.imag,
                        pole_omega=pole.real,pole_gamma=pole.imag,pole_distance=abs(pole-w),
                        residue_abs=abs(res),spectral_abscissa=k*absc,fit_omega=freq,
                        fit_gamma=gamma,fit_residual=resid,max_transfer_error=np.max(abs(samples-truth))))
                    costs.append(costrow(k,lab,n,setup,seconds,peak,a.nbytes,16*n))
                    for s,val,ref in zip(SAMPLES,samples,truth):
                        transfer.append(dict(k=k,model=lab,N=n,s_real=s.real,s_imag=s.imag,
                            real=val.real,imag=val.imag,ref_real=ref.real,ref_imag=ref.imag,err=abs(val-ref)))
                    for ix,h in enumerate(MODES):
                        initial=.5*(1+(k**-2 if h==0 else 0))
                        defect=np.max(abs((energy+loss-energy[0])[:,ix]))/initial
                        if defect>2e-4 or np.any(np.diff(energy[:,ix])>1e-10*initial):
                            raise ArithmeticError(f"Energy check {key} H{h}: {defect}")
                        for end in WINDOWS:
                            idx=round(end/DT)
                            fields.append(dict(k=k,model=lab,N=n,H=h,end=end,role=role(k,h),
                                **field_metrics(wave,refs[k],k,h,end),captured=energy[0,ix]/initial,
                                stored=energy[idx,ix]/initial,spent=loss[idx,ix]/initial,
                                tail=tail[idx,ix]/initial,budget_defect=defect))
    for file, rows in [("fields",fields),("spectra",spec),("cost",costs),
                       ("transfers",transfer),("historical_checks",checks)]:
        csvout(out/(file+".csv"),rows)
    np.savez_compressed(out/"traces.npz",tau=TAU,**traces)
    if archived!={p.name:digest(p) for p in HISTORY.iterdir() if p.is_file()}:
        raise RuntimeError("Historical artifacts changed")
    manifest=dict(protocol_sha256=digest(CONFIG),historical_sha256=archived,
                  python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,
                  platform=platform.platform(),blas_threads=1)
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    from linear_validation import audit
    audit(out)
    from linear_report import report
    report(out)
    print("PASS",out,flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=HERE/"linear_results")
    run(parser.parse_args().out.resolve())

