"""Nonlinear 1D1V Vlasov--Poisson reference. Python 3.11+, NumPy, SciPy.

python reference.py --jobs 3
Each record uses the actual distribution f. No Hermite basis or closure code.
"""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
import argparse
import json
import os

# One FFT/BLAS thread per independent run.
for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
from scipy import fft, ndimage, signal
from scipy.special import erfc

K0 = 0.5
LENGTH = 2 * np.pi / K0
TIMES = np.arange(201) / 5
AMPLITUDES = np.array([.01, .1])
OBS = ("Ehat1", "Ehat1_abs", "envelope", "field_L2", "field_rms",
       "total_energy", "energy_mean", "mass_mean", "momentum_mean",
       "edge_abs_mass_mean", "edge_abs_energy_mean", "min_f")
GATE = 1e-5


@dataclass(frozen=True)
class Grid:
    nx: int = 48
    nv: int = 800
    vmax: float = 10.
    dt: float = .025
    method: str = "split4"


GRIDS = {
    "reference": Grid(),
    "time_coarse": Grid(dt=.1),
    "time_mid": Grid(dt=.05),
    "velocity_coarse": Grid(nv=320),
    "velocity_mid": Grid(nv=480),
    "space_coarse": Grid(nx=16),
    "space_mid": Grid(nx=32),
    "box_small": Grid(nv=640, vmax=8.),
    "box_large": Grid(nv=960, vmax=12.),
    "independent_rk4": Grid(dt=.025, method="mol4"),
}


def envelope(ehat):
    # For the reflection-symmetric IVP Ehat1 is purely imaginary. Reflect the
    # sampled standing-wave amplitude at both endpoints before Hilbert FFT.
    standing_wave = -ehat.imag
    reflected = np.concatenate((standing_wave, standing_wave[-2:0:-1]))
    return abs(signal.hilbert(reflected)[:len(ehat)])


def solve(case):
    label, amplitude = case
    grid = GRIDS[label]
    nx, nv, cut, dt = grid.nx, grid.nv, grid.vmax, grid.dt
    dv = 2*cut/nv
    v = -cut + (np.arange(nv)+.5)*dv
    x = np.arange(nx)*LENGTH/nx
    f = ((1 + amplitude*np.cos(K0*x))[:, None]
         * np.exp(-v*v/2)[None, :]/np.sqrt(2*np.pi))
    # F stores unnormalized real-FFT spatial modes. Omit the spatial
    # Nyquist, whose real-valued trigonometric translate is ambiguous.
    retained = nx//2 if grid.method == "split4" else (nx-1)//3+1
    k = np.arange(retained)*K0
    F = fft.rfft(f, axis=0)[:retained].copy()
    inv_ik = np.zeros(retained, complex)
    inv_ik[1:] = 1/(1j*k[1:])
    edge = abs(v) > cut - 1
    nsteps = round(.2/dt)
    if not np.isclose(nsteps * dt, .2):
        raise ValueError("Output step must be an integer multiple of dt")

    def e_modes(state):
        return (dv*state.sum(axis=1))*inv_ik

    record = {name: np.empty(len(TIMES), complex if name == "Ehat1" else float)
              for name in OBS}

    def sample(idx):
        ehat = e_modes(F)/nx
        e2 = 2*np.sum(abs(ehat[1:])**2)
        mean = F[0].real/nx
        field = fft.irfft(F, n=nx, axis=0)
        avg_energy = .5*(dv*np.dot(mean, v*v)+e2)
        obs = (ehat[1], abs(ehat[1]), 0., np.sqrt(LENGTH*e2), np.sqrt(e2),
               LENGTH*avg_energy, avg_energy, dv*mean.sum(), dv*np.dot(mean, v),
               dv*abs(field[:,edge]).sum()/nx,
               dv*(abs(field[:,edge])*v[edge]**2/2).sum()/nx,
               field.min())
        for name, value in zip(OBS, obs):
            record[name][idx] = value

    if grid.method == "split4":
        # Symmetric triple composition of Strang. The density is invariant
        # during each acceleration substep, so its electric field is frozen.
        a = 1/(2-2**(1/3))
        b = 1-2*a
        kv = k[:, None]*v
        stream_end = np.exp(-1j*dt*a/2*kv)
        stream_inner = np.exp(-1j*dt*(a+b)/2*kv)
        qv = 2*np.pi*fft.rfftfreq(nv,dv)
        def kick(state, duration):
            e = fft.irfft(e_modes(state), n=nx)
            dist = fft.irfft(state, n=nx, axis=0)
            vf = fft.rfft(dist, axis=1)
            vf *= np.exp(-1j*duration*e[:,None]*qv)
            return fft.rfft(fft.irfft(vf, n=nv, axis=1), axis=0)[:retained].copy()

        def advance(state):
            state = kick(stream_end*state, a*dt)
            state = kick(stream_inner*state, b*dt)
            state = kick(stream_inner*state, a*dt)
            return stream_end*state
    else:
        # Unsplit RK4 on the PDE, conservative Galerkin product in x
        # (3M<nx), eighth-order centered flux derivative with zero exterior in v.
        stencil = np.array([1/280,-4/105,1/5,-4/5,0,4/5,-1/5,4/105,-1/280])/dv
        free = -1j*k[:,None]*v
        def rhs(state):
            ex = fft.irfft(e_modes(state), n=nx)
            dist = fft.irfft(state, n=nx, axis=0)
            flux = ex[:, None]*dist
            deriv = ndimage.correlate1d(flux, stencil, axis=1, mode="constant", cval=0.)
            return free*state-fft.rfft(deriv, axis=0)[:retained]

        def advance(state):
            k1 = rhs(state)
            k2 = rhs(state+.5*dt*k1)
            k3 = rhs(state+.5*dt*k2)
            k4 = rhs(state+dt*k3)
            return state + dt/6*(k1+2*k2+2*k3+k4)

    sample(0)
    for idx in range(1, len(TIMES)):
        for _ in range(nsteps):
            F = advance(F)
        sample(idx)
    record["envelope"] = envelope(record["Ehat1"])
    if not all(np.all(np.isfinite(arr)) for arr in record.values()):
        raise ArithmeticError(f"Nonfinite {label} at amplitude {amplitude}")
    return label, amplitude, record


COMPARISONS = {
    "time_first": ("time_coarse","time_mid"),
    "time_final": ("time_mid","reference"),
    "velocity_first": ("velocity_coarse","velocity_mid"),
    "velocity_final": ("velocity_mid","reference"),
    "space_first": ("space_coarse","space_mid"),
    "space_final": ("space_mid","reference"),
    "box_first": ("box_small","reference"),
    "box_final": ("reference","box_large"),
    "cross_method": ("independent_rk4","reference"),
}
CHECK_OBS = ("Ehat1", "Ehat1_abs", "envelope", "field_L2", "total_energy")
ACCEPT = ("time_final","velocity_final","space_final","box_final","cross_method")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).with_name("reference_results.npz"))
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    cases = [(key, a) for key in GRIDS for a in AMPLITUDES]
    runs = {}
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for label, amp, record in pool.map(solve, cases, chunksize=1):
            runs[label,amp] = record
            print(f"completed {label}, alpha={amp:g}", flush=True)
    archive = dict(t=TIMES, alpha=AMPLITUDES, k0=K0, L=LENGTH,
                   comparison_names=np.array(list(COMPARISONS)),
                   observable_names=np.array(CHECK_OBS),
                   grid_json=json.dumps({k:vars(v) for k,v in GRIDS.items()}),
                   comparison_json=json.dumps(COMPARISONS))
    for label in GRIDS:
        for key in OBS:
            values = np.stack([runs[label,a][key] for a in AMPLITUDES])
            archive[f"{label}__{key}"] = values
            if label == "reference":
                archive[key] = values
    abs_errors = np.empty((len(COMPARISONS),len(AMPLITUDES),len(CHECK_OBS)))
    rel_errors = np.empty_like(abs_errors)
    problems = []
    for i,(name,(lo,hi)) in enumerate(COMPARISONS.items()):
        for j,a in enumerate(AMPLITUDES):
            for m,obs in enumerate(CHECK_OBS):
                fine = runs[hi,a][obs]
                diff = np.max(abs(runs[lo,a][obs]-fine))
                relative = diff/np.max(abs(fine))
                abs_errors[i,j,m], rel_errors[i,j,m] = diff,relative
                if name in ACCEPT and max(diff,relative)>=GATE:
                    problems.append((name,a,obs,diff,relative))
    archive.update(max_abs_difference=abs_errors, peak_relative_difference=rel_errors,
                   gate=GATE, passed=np.bool_(not problems))
    reference_energy = LENGTH*(.5+AMPLITUDES**2/(4*K0**2))
    np.testing.assert_allclose(archive["Ehat1"][:,0], -1j*AMPLITUDES/(2*K0), atol=2e-15)
    np.testing.assert_allclose(archive["total_energy"][:,0], reference_energy, atol=3e-14,rtol=0)
    np.testing.assert_allclose(archive["field_L2"][:,0], AMPLITUDES/K0*np.sqrt(LENGTH/2),
                               atol=2e-14,rtol=0)
    np.savez_compressed(args.output, **archive)
    print(f"Initial infinite-domain mass beyond reference velocity box = {erfc(10/np.sqrt(2)):.4g}")
    if problems:
        raise ArithmeticError(f"Refinement gate failed: {problems}")
    print("PASS: final independent refinements and cross-method errors below gate", flush=True)


if __name__=="__main__":
    main()
