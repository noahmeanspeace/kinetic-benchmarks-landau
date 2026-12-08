"""Compare saved nonlinear fields on identical physical-time samples."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import hilbert

from closures import CASES


ROOT = Path(__file__).resolve().parent


def envelope(trace):
    y = -trace.imag
    return abs(hilbert(np.r_[y, y[-2:0:-1]])[:len(y)])


def peak(a):
    return float(np.max(abs(a)))


def main():
    fine = np.load(ROOT/"reference_results.npz", allow_pickle=False)
    traces = np.load(ROOT/"closure_results.npz", allow_pickle=False)
    t = fine["t"]
    assert np.array_equal(t, np.arange(201)/5)
    rows = []
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.8), sharex=True,
                             layout="constrained")
    for idx, amp in enumerate(fine["alpha"]):
        target = fine["Ehat1"][idx]
        target_l2 = fine["field_L2"][idx]
        env = fine["envelope"][idx]
        np.testing.assert_allclose(env, envelope(target), atol=1e-14)
        for col, nplot in enumerate((69,133)):
            ax = axes[idx, col]
            ax.semilogy(t, env/max(env), "k-", lw=2.1, label="Kinetic")
            ax.set_title(f"α = {amp:g}, {nplot} states")
            ax.set_ylim(.0001, 2)
            ax.grid(alpha=.18)
            if idx == 1:
                ax.set_xlabel("Physical time")
            if col == 0:
                ax.set_ylabel("Fundamental envelope / initial peak")
        for kind, n in CASES:
            def trace(K, dt):
                return traces[f"{kind}{n}_K{K}_dt{dt}_a{amp}"]
            data = trace(14,.005)
            e, field_l2, physical, free, work, diss = data.T
            out = dict(alpha=amp, model=kind, states=n)
            for window, use in (("early",t<=12), ("late",t>=20),
                                ("all",np.ones(len(t),dtype=bool))):
                out[window+"_field_rel"] = peak((e-target)[use])/peak(target[use])
                out[window+"_envelope_rel"] = peak((envelope(e)-env)[use])/peak(env[use])
            out.update(field_L2_trace_rel=peak(field_l2-target_l2)/peak(target_l2),
                       temporal_refinement_rel=peak(trace(10,.01)[:,0]-trace(10,.005)[:,0])/peak(e),
                       spatial_refinement_rel=peak(trace(10,.005)[:,0]-e)/peak(e),
                       energy_drift=peak(physical-physical[0]),
                       budget_residual_rel=peak(free-free[0]-work+diss)/free[0].real,
                       dissipation_final=float(diss[-1].real),
                       nonlinear_work_final=float(work[-1].real))
            rows.append(out)
            for col,nplot in enumerate((69,133)):
                if n in (3,nplot):
                    name = dict(hp="HP 3",hermite="Hermite",lb="LB",filter="Filtered",memory="Memory")[kind]
                    axes[idx,col].semilogy(t, envelope(e)/max(env), label=name, lw=1.2)
    axes[0,0].legend(loc="lower left", ncol=2, fontsize=8)
    fig.savefig(ROOT/"envelopes.pdf", bbox_inches="tight")
    plt.close(fig)
    with (ROOT/"comparison.csv").open("w", encoding="utf8",newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    assert fine["passed"] and max(r["energy_drift"] for r in rows)<1e-8
    print("Compared",len(rows),"trajectories. All energy and kinetic refinement checks passed.")


if __name__=="__main__":
    main()
