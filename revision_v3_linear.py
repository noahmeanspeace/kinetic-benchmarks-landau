"""Independent Maxwellian VP and dissipative Hermite audit.

Reads the protocol as experimental inputs. Author trajectories and CSVs are
used only by the comparison code. No project solver modules are imported.
Run from any directory. The optional --save path records the numerical report.
"""
import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import argparse
import csv
import hashlib
import itertools
import json
import math
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

import numpy as np
from numpy.polynomial import Polynomial
from scipy.linalg import eigvals, eigh, solve
from scipy.optimize import least_squares
from scipy.sparse import csc_matrix, diags, eye, kron
from scipy.sparse.linalg import splu
from scipy.special import eval_hermitenorm, roots_jacobi, roots_legendre


BENCH = Path(__file__).resolve().parents[1] / "V3" / "benchmarks"
PREP = np.array([0, 2, 3])


def kinetic(k, tau, points, extent):
    """Original velocity PDE. Diagonalize in its discrete free-energy metric."""
    x, weight = roots_legendre(points)
    v = extent * x
    q = np.sqrt(weight * extent * np.exp(-v**2 / 2) / np.sqrt(2 * np.pi))
    mass = q @ q
    dilation = np.sqrt(1 + mass / k**2)
    change = (dilation - 1) / mass
    vq = v * q
    speed = np.diag(v) + change * (np.outer(vq, q) + np.outer(q, vq))
    speed += change**2 * (q @ vq) * np.outer(q, q)
    lam, basis = eigh(speed)
    data = q[:, None] * np.column_stack(
        [eval_hermitenorm(j, v) / np.sqrt(math.factorial(j)) for j in PREP])
    state = data + change * np.outer(q, q @ data)
    modal = basis.T @ state
    phase = np.exp(-1j * np.outer(tau, lam))
    density = phase @ ((q @ basis / dilation)[:, None] * modal)
    # Recover velocity variables and independently sum kinetic + field energy.
    drift = 0.
    for it in np.linspace(0, len(tau) - 1, 11, dtype=int):
        weighted = basis @ (phase[it, :, None] * modal)
        raw = weighted - (1 - 1 / dilation) / mass * np.outer(q, q @ weighted)
        energy = np.sum(abs(raw)**2, axis=0) + abs(density[it] / k)**2
        drift = max(drift, max(abs(energy / np.sum(state**2, axis=0) - 1)))
    return density, drift


def kinetic_taylor(k, tau, points, extent):
    """Midpoint velocity quadrature and a direct order-20 Taylor PDE update.

    On v>0 represent g as phase*(x-i*y), with even x and odd y.
    Pure H3 uses phase=i. No eigenvectors, velocity splitting or Volterra sum.
    """
    dv = extent / points
    v = (np.arange(points) + .5) * dv
    weight = 2 * dv * np.exp(-v*v/2) / np.sqrt(2*np.pi)
    x = np.column_stack([np.ones(points), (v*v - 1)/np.sqrt(2), np.zeros(points)])
    y = np.column_stack([np.zeros((points, 2)), (v*v - 3)*v/np.sqrt(6)])
    phase = np.array([1., 1., 1j])
    result = np.empty((len(tau), 3), complex)
    result[0] = phase * (weight @ x)
    factors = [(tau[1] / j) * v[:, None] for j in range(1, 21)]
    for it in range(1, len(tau)):
        tx, ty = x, y
        dx, dy = np.zeros_like(x), np.zeros_like(y)
        for f in factors:
            tx, ty = -f*ty, f*(tx + (weight @ tx)/k**2)
            dx += tx
            dy += ty
        x += dx
        y += dy
        result[it] = phase * (weight @ x)
    return result


def radau_tableau(stages=5):
    # Right Radau nodes on [0,1]. Integrate their cardinal polynomials.
    c = np.r_[(roots_jacobi(stages - 1, 1, 0)[0] + 1) / 2, 1.]
    a = np.empty((stages, stages))
    for j in range(stages):
        poly = Polynomial.fromroots(np.delete(c, j))
        integral = (poly / poly(c[j])).integ()
        a[:, j] = integral(c)
    assert max(abs(a.sum(axis=1) - c)) < 3e-14
    return a


RADAU = radau_tableau()


def rates(family, params, n):
    j = np.arange(n, dtype=float)
    top = n - 1
    rate = params.get("nu", 0) * j
    if family in ("cubic", "IssanCubic"):
        rate += params["eta"] * j * (j - 1) * (j - 2) / (top * (top - 1) * (top - 2))
    elif "p" in params:
        rate += params.get("eta", params.get("chi")) * (j / top)**params["p"]
    rate[:3] = 0
    return rate


def transport(k, scaled_rate):
    n = len(scaled_rate)
    edge = np.sqrt(np.arange(1, n, dtype=float))
    edge[0] *= np.sqrt(1 + k**-2)
    return diags([edge, -scaled_rate, -edge], [-1, 0, 1], format="csc")


def radau(k, scaled_rate, step):
    """One implicit collocation solve for all canonical initial conditions."""
    n = len(scaled_rate)
    g = transport(k, scaled_rate)
    m = len(RADAU)
    mat = eye(n * m, format="csc") - step * kron(csc_matrix(RADAU), g, format="csc")
    stages = splu(mat).solve(np.tile(np.eye(n), (m, 1))).reshape(m, n, n)
    return stages


def batch_states(advance, initial, count):
    """Binary powers acting on blocks of complete states at consecutive times."""
    n, batch = initial.shape
    result = np.empty((n, count * batch))
    result[:, :batch] = initial
    done = 1
    while done < count:
        extra = min(done, count - done)
        result[:, done * batch:(done + extra) * batch] = advance @ result[:, :extra * batch]
        done += extra
        if done < count:
            advance = advance @ advance
    return result.reshape(n, count, batch)


def initial_state(k, n):
    initial = np.eye(n)[:, PREP]
    initial[0, 0] = np.sqrt(1 + k**-2)
    return initial


def observables(y, k):
    density = y[0] * (1j ** PREP) / np.sqrt(1 + k**-2)
    energy = np.einsum("nth,nth->th", y, y) / 2
    return density, energy


def continuous(k, physical_rate, tau, budget):
    step = tau[1]
    scaled = physical_rate / k
    stage = radau(k, scaled, step)
    y = batch_states(stage[-1], initial_state(k, len(scaled)), len(tau))
    density, energy = observables(y, k)
    if not budget:
        return density, None, None, None
    # Integrate y^T D y from the five stage solutions. Dissipation is never
    # inferred by subtracting final energy from initial energy.
    gram = sum(w * s.T @ (scaled[:, None] * s) for w, s in zip(RADAU[-1], stage))
    old = y[:, :-1, :].reshape(len(scaled), -1)
    losses = step * np.sum(old * (gram @ old), axis=0).reshape(-1, len(PREP))
    spent = np.vstack([np.zeros(len(PREP)), np.cumsum(losses, axis=0)])
    tail = np.einsum("nth,nth->th", y[3:], y[3:])/2
    return density, energy, spent, tail


def kicked(k, params, n, tau):
    # At equal times the observable is the post-kick state.
    spacing = Fraction(str(k)) * Fraction(str(params["dt_physical"]))
    sample = Fraction(str(tau[1]))
    nums = np.arange(len(tau)) * (sample / spacing).numerator
    den = (sample / spacing).denominator
    index, remainder = np.divmod(nums, den)
    empty = np.zeros(n)
    step = radau(k, empty, float(spacing))[-1]
    attenuation = rates("kick36", params, n)
    jump = np.exp(-attenuation)
    after = batch_states(jump[:, None] * step, initial_state(k, n), index[-1] + 1)
    y = np.empty((n, len(tau), len(PREP)))
    for r in np.unique(remainder):
        keep = remainder == r
        previous = after[:, index[keep], :]
        if r:
            partial = radau(k, empty, float(spacing * int(r) / den))[-1]
            previous = (partial @ previous.reshape(n, -1)).reshape(previous.shape)
        y[:, keep, :] = previous
    before = (step @ after[:, :-1, :].reshape(n, -1)).reshape(n, -1, len(PREP))
    loss = np.einsum("n,nth,nth->th", -np.expm1(-2 * attenuation) / 2, before, before)
    spent = np.vstack([np.zeros(len(PREP)), np.cumsum(loss, axis=0)])[index]
    tail = np.einsum("nth,nth->th", y[3:], y[3:])/2
    return *observables(y, k), spent, tail


def grid(protocol):
    for family, parameters in protocol["grids"].items():
        for i, values in enumerate(itertools.product(*parameters.values()), start=1):
            yield family, f"{family}{i:02d}", dict(zip(parameters, values))


def scores(density, reference, tau, ends):
    for end in ends:
        keep = tau <= end + 1e-12
        error = abs(density[keep] - reference[keep])
        yield end, error.max(axis=0) / np.max(abs(reference[keep]), axis=0)


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def finite_diagnostics(k, n, family, params, density, tau, spectral, transfers):
    """Transfer via scalar elimination or one-period integration. Pole residue
    by a small contour integral. Fit all four transient parameters jointly."""
    s = np.array([complex(float(r["s_real"]),float(r["s_imag"])) for r in transfers])
    reference = np.array([complex(float(r["real"]),float(r["imag"])) for r in transfers])
    profile = rates(family, params, n)
    if family == "kick36":
        step = k * params["dt_physical"]
        stages = radau(k, np.zeros(n), step)
        advance = np.exp(-profile)[:,None] * stages[-1]
        eigen = eigvals(advance)
        with np.errstate(divide="ignore", invalid="ignore"):
            physical = 1j * np.log(eigen) / params["dt_physical"]
        identity = np.eye(n)
        source = identity[0]
        def transfer(z):
            return np.array([solve(value * identity - advance, source)[0] for value in z])
        nodes = RADAU.sum(axis=1)
        prediction = []
        for z in s:
            summed = solve(identity - np.exp(-z * step)*advance, source)
            within = np.exp(-z * step * nodes) * (stages[:,0,:] @ summed)
            prediction.append(step * (RADAU[-1] @ within))
    else:
        gamma = profile / k
        eigen = eigvals(transport(k,gamma).toarray())
        physical = 1j * k * eigen
        def transfer(z):
            # Bottom-up continued fraction of the tridiagonal resolvent.
            pivot = z + gamma[-1]
            for j in range(n-2, -1, -1):
                edge2 = 1+k**-2 if j == 0 else j+1
                pivot = z + gamma[j] + edge2 / pivot
            return 1/pivot
        prediction = transfer(s)
    target = complex(float(spectral["kin_omega"]),float(spectral["kin_gamma"]))
    acceptable = np.flatnonzero(np.isfinite(physical) & (physical.real > 1e-7))
    order = acceptable[np.argsort(abs(physical[acceptable]-target))]
    for idx in order:
        pole = eigen[idx]
        radius = .075 * np.min(abs(pole-np.delete(eigen,idx)))
        shift = radius * np.exp(2j * np.pi * (np.arange(12)+.25)/12)
        residue = np.mean(shift * transfer(pole + shift))
        if abs(residue) > 1e-7:
            break
    else:
        raise AssertionError("no visible positive-frequency pole")
    t = tau/k
    subset = (t>=4) & (t<=14)
    t = t[subset]-4
    signal = density[subset,0].real
    def residual(par):
        amp, sine, frequency, decay = par
        return (amp*np.cos(frequency*t)+sine*np.sin(frequency*t))*np.exp(decay*t)-signal
    fit = least_squares(residual,[signal[0],0,target.real,target.imag],
                        xtol=1e-14,gtol=1e-14,ftol=1e-14)
    manuscript_pole = complex(float(spectral["pole_omega"]),float(spectral["pole_gamma"]))
    return dict(transfer_abs=np.max(abs(np.array(prediction)-reference)),
                visible_pole_abs=abs(physical[idx]-manuscript_pole),
                residue_abs=abs(abs(residue)-float(spectral["residue_abs"])),
                abscissa_abs=abs(np.max(physical.imag)-float(spectral["spectral_abscissa"])),
                fit_frequency_abs=abs(fit.x[2]-float(spectral["fit_omega"])),
                fit_decay_abs=abs(fit.x[3]-float(spectral["fit_gamma"])))


def audit(trace_path=None):
    protocol_path = BENCH / "linear_protocol.json"
    p = json.loads(protocol_path.read_bytes())
    assert p["initial_H"] == PREP.tolist() and p["protected"] == [0, 1, 2]
    dt = p["dtau"]
    tau = dt * np.arange(round(max(p["windows"]) / dt) + 1)
    out = BENCH / "linear_results"
    report = {"protocol_sha256": hashlib.sha256(protocol_path.read_bytes()).hexdigest()}
    maxima = defaultdict(float)
    trace_output = {"tau":tau, "initial_H":PREP} if trace_path else None
    def record(key, value):
        maxima[key] = max(maxima[key], float(np.max(abs(value))))

    ref = {}
    history = {}
    with np.load(BENCH / "results" / "traces.npz") as old:
        for k in p["ks"]:
            legendre, drift = kinetic(k, tau, 864, 13.)
            smaller, _ = kinetic(k, tau, 624, 11.)
            ref[k] = kinetic_taylor(k, tau, 320, 13.)
            half = dt / 2 * np.arange(2 * len(tau) - 1)
            checked = kinetic_taylor(k, half, 244, 12.)[::2]
            history[k] = old[f"k{k:g}_ref"]
            record("kinetic_velocity_grid_E", (legendre - smaller) / k)
            record("kinetic_independent_algorithms_E", (ref[k] - legendre) / k)
            record("kinetic_taylor_refinement_E", (ref[k] - checked) / k)
            record("kinetic_energy_relative", drift)
            record("kinetic_historical_E", (ref[k] - history[k]) / k)
            if trace_output is not None:
                trace_output[f"k{k:g}_kinetic_E"] = ref[k]/(1j*k)

    rows = read_csv(out / "grid_cells.csv")
    cells = {(r["candidate"],float(r["k"]),int(r["N"]),int(r["H"]),int(r["end"])):r for r in rows}
    assert len(cells) == len(rows)
    aggregates = {}
    filter_by_dimension = defaultdict(float)
    saved = read_csv(out / "grid_scores.csv")
    roles = ("train", "wave_holdout", "IC_holdout")
    visits = set()
    for family, candidate, params in grid(p):
        by_role = {role: 0. for role in roles}
        for k, n in itertools.product(p["ks"], p["N"]):
            density, *_ = continuous(k, rates(family, params, n), tau, False)
            for (end, actual), (_, archived_ref) in zip(scores(density, ref[k], tau, p["windows"]),
                                                        scores(density, history[k], tau, p["windows"])):
                for ji, j in enumerate(PREP):
                    role = ("wave_holdout" if k in p["holdout_k"] else
                            "train" if j in p["train_H"] else "IC_holdout")
                    key = candidate, k, n, j, end
                    row = cells[key]
                    assert row["role"] == role and not row["failure"] and json.loads(row["params"]) == params
                    visits.add(key)
                    by_role[role] = max(by_role[role], actual[ji])
                    if family == "filter" and role == "wave_holdout":
                        filter_by_dimension[candidate,n] = max(filter_by_dimension[candidate,n], actual[ji])
                    record("grid_score_new_reference", actual[ji] - float(row["score"]))
                    record("grid_score_archived_reference", archived_ref[ji] - float(row["score"]))
        aggregates[candidate] = by_role
    assert visits == set(cells)
    for r in saved:
        for role in roles:
            record("grid_aggregate_new_reference", aggregates[r["candidate"]][role] - float(r[role]))
    report["grid_cells"] = len(visits)
    report["winners"] = {}
    winners = json.loads((out / "selection.json").read_bytes())
    for family in p["grids"]:
        candidates = [(tag, params) for fam, tag, params in grid(p) if family == fam]
        ranked = sorted(candidates, key=lambda item: aggregates[item[0]]["train"])
        tag, params = ranked[0]
        if family == "filter":
            report["selected_filter_wave_holdout_by_N"] = {n:filter_by_dimension[tag,n] for n in p["N"]}
        old = winners[family]["candidate"]
        report["winners"][family] = dict(candidate=tag, params=params, historical_candidate=old,
                                         runner_up=ranked[1][0], runner_up_score=aggregates[ranked[1][0]]["train"],
                                         historical_candidate_on_new_ref=aggregates[old]["train"], **aggregates[tag])

    selected = {f"grid_{f}": (f, v["params"]) for f, v in winners.items()}
    selected.update({f"fixed_{name}": (name, settings) for name, settings in p["frozen"].items()})
    rows = read_csv(out / "fields.csv")
    fields = {(r["model"], float(r["k"]), int(r["N"]), int(r["H"]), int(r["end"])):r
              for r in rows if r["model"] in selected}
    report["finalist_field_rows"] = len(fields)
    diagnostics = {(r["model"],float(r["k"]),int(r["N"])):r for r in read_csv(out/"spectra.csv")}
    transfers = defaultdict(list)
    for row in read_csv(out/"transfers.csv"):
        transfers[row["model"],float(row["k"]),int(row["N"])].append(row)
    # Maxwellian density resolvent from a velocity quadrature of the original
    # driven equation. The fine spacing also resolves Re(s)=0.1.
    vv = np.arange(-1625,1626)*.008
    ww = .008*np.exp(-vv**2/2)/np.sqrt(2*np.pi)
    for k in p["ks"]:
        data = transfers["fixed_LB",k,p["N"][0]]
        freq = np.array([complex(float(r["s_real"]),float(r["s_imag"])) for r in data])
        div = 1/(freq[:,None]+1j*vv)
        raw = div@ww
        electric = div@(1j*vv*ww)
        original = raw/(1+electric/k**2)
        archived = [complex(float(r["ref_real"]),float(r["ref_imag"])) for r in data]
        record("kinetic_transfer_abs",original-archived)
    transfer_count = 0
    visited = set()
    with np.load(out / "traces.npz") as traces:
        assert np.allclose(tau,traces["tau"],rtol=0,atol=1e-14)
        for name, (family, params) in selected.items():
            for k, n in itertools.product(p["ks"],p["N"]):
                def run(times):
                    if family == "kick36":
                        return kicked(k, params, n, times)
                    return continuous(k, rates(family,params,n), times, True)
                density, energy, loss, tail = run(tau)
                label = name,k,n
                diagnostics_delta = finite_diagnostics(k,n,family,params,density,tau,
                                                       diagnostics[label],transfers[label])
                for metric, delta_value in diagnostics_delta.items():
                    record(metric,delta_value)
                transfer_count += len(transfers[label])
                prefix = f"k{k:g}_{name}{n}"
                if trace_output is not None:
                    trace_output.update({prefix+"_E":density/(1j*k), prefix+"_stored":energy,
                                         prefix+"_spent":loss, prefix+"_tail":tail})
                record("finite_trace_E", (density - traces[prefix+"_density"])/k)
                record("finite_trace_H3_E", (density[:,-1] - traces[prefix+"_density"][:,-1])/k)
                record("stored_trace_relative", (energy - traces[prefix+"_W"]) / energy[0])
                record("spent_trace_relative", (loss - traces[prefix+"_loss"]) / energy[0])
                record("tail_trace_relative", (tail - traces[prefix+"_tail"]) / energy[0])
                record("independent_budget_relative", (energy + loss) / energy[0] - 1)
                if k == .5 and n == 69:
                    fine = dt / 2 * np.arange(2 * len(tau) - 1)
                    fd, fe, fl, _ = run(fine)
                    record("finite_time_refinement_E", (density - fd[::2])/k)
                    record("finite_time_refinement_budget", (loss - fl[::2])/energy[0])
                for end, score in scores(density,ref[k],tau,p["windows"]):
                    end_idx = round(end/dt)
                    for ji, j in enumerate(PREP):
                        key = name, k, n, j, end
                        visited.add(key)
                        row = fields[key]
                        hslice = history[k][:end_idx+1,ji]
                        dslice = density[:end_idx+1,ji] - hslice
                        record("archived_L2_score", np.linalg.norm(dslice)/np.linalg.norm(hslice)
                               - float(row["E_relative_L2"]))
                        record("archived_peak_abs", np.max(abs(dslice))/k-float(row["E_max_abs"]))
                        record("finalist_peak_score_new_reference", score[ji] - float(row["E_relative_Linf"]))
                        record("finalist_budget_archived", float(row["budget_defect"]))
                        record("endpoint_stored_fraction", energy[end_idx,ji]/energy[0,ji] - float(row["stored"]))
                        record("endpoint_spent_fraction", loss[end_idx,ji]/energy[0,ji] - float(row["spent"]))
    assert visited == set(fields)
    report["finite_transform_samples"] = transfer_count
    report["maxima"] = dict(maxima)
    # Numerical agreement limits are in absolute field units or fractional
    # energy. A different winning candidate on the fresh VP reference is
    # reported as a scientific result.
    for key, limit in dict(kinetic_velocity_grid_E=5e-10, kinetic_taylor_refinement_E=1e-12,
                           kinetic_independent_algorithms_E=5e-10, kinetic_energy_relative=5e-11,
                           finite_trace_E=5e-9, stored_trace_relative=2e-8,
                           independent_budget_relative=2e-8, spent_trace_relative=1.7e-5,
                           tail_trace_relative=2e-8, grid_score_archived_reference=5e-9,
                           transfer_abs=1e-9, kinetic_transfer_abs=1e-10,
                           visible_pole_abs=2e-6, abscissa_abs=2e-6, residue_abs=2e-6,
                           fit_frequency_abs=3e-6, fit_decay_abs=3e-6, archived_L2_score=1e-9,
                           archived_peak_abs=1e-9,
                           finite_time_refinement_E=2e-9, finite_time_refinement_budget=2e-8).items():
        assert maxima[key] < limit, (key,maxima[key],limit)
    if trace_output is not None:
        np.savez_compressed(trace_path, **trace_output)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", type=Path, help="optional audit JSON destination")
    parser.add_argument("--traces", type=Path, help="optional independent field and energy NPZ")
    args = parser.parse_args()
    result = json.dumps(audit(args.traces), indent=2, allow_nan=False)
    print(result)
    if args.save:
        args.save.write_text(result + "\n", encoding="utf-8")
