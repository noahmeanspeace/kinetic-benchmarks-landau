"""Nonlinear Fourier--Hermite and resolved-memory systems, in physical time."""
from pathlib import Path
from time import perf_counter
import argparse
import json

import numpy as np
from scipy.fft import irfft, next_fast_len, rfft
from scipy.special import erfcx


ROOT = Path(__file__).resolve().parent
K0 = 0.5
PERIOD = 2 * np.pi / K0
AMPLITUDES = (0.01, 0.1)
CASES = [("hp", 3)] + [(model, n) for n in (69, 133)
                         for model in ("hermite", "lb", "filter", "memory")]


class System:
    def __init__(self, kind, n, K):
        self.kind, self.n, self.K = kind, n, K
        self.k = K0 * np.arange(K + 1)
        self.ik = 1j * self.k[:, None]
        self.mult = np.full(K + 1, 2.)
        self.mult[0] = 1.
        self.grid = next_fast_len(3 * K + 1)
        self.fluid = 3 if kind in ("hp", "memory") else n
        self.root = np.sqrt(np.arange(1, self.fluid))
        self.rate = np.zeros(n)
        if kind == "hp":
            assert n == 3
            self.rate[2] = np.sqrt(8 / np.pi)
        elif kind == "memory":
            r = (n - 3) // 2
            assert n == 3 + 2*r and r >= 3 and r % 2
            m = (r - 1) // 2
            h = np.sqrt(8 * np.log(r + 1)) / m
            self.x = h * np.arange(-m, m + 1)
            self.nu = 2*h*np.log(r + 1)/np.pi
            s = -1j * self.x
            g0 = np.sqrt(np.pi / 2)*erfcx(s / np.sqrt(2))
            product = ((1 + s*s)*g0 - s)/2
            weights = np.exp(-self.x**2 / 2) / abs(product)**2
            self.coupling = np.sqrt(3 * weights / weights.sum())
            self.u = slice(3, 3+r)
            self.v = slice(3+r, n)
            self.rate[self.v] = 2*self.nu
        elif kind in ("lb", "filter"):
            self.rate = damping_profile(kind, n)
        elif kind != "hermite":
            raise ValueError(kind)
        self.friction = self.k[:, None] * self.rate
        if kind in ("lb", "filter"):
            self.friction = np.broadcast_to(self.rate, (K+1, n))
        self.weighted_friction = self.mult[:, None] * self.friction

    def field(self, a):
        field = np.zeros(self.K + 1, complex)
        field[1:] = a[1:, 0] / self.ik[1:, 0]
        return field

    def rhs(self, a):
        field = self.field(a)
        fluid = a[:, :self.fluid]
        spatial = irfft(fluid[:, :-1], self.grid, axis=0, norm="forward")
        electric = irfft(field, self.grid, norm="forward")
        force = self.root * rfft(electric[:, None]*spatial, axis=0,
                                  norm="forward")[:self.K+1]
        da = -self.friction * a
        da[:, 1:self.fluid] += -self.ik * self.root * fluid[:, :-1] + force
        da[:, :self.fluid-1] -= self.ik * self.root * fluid[:, 1:]
        da[:, 1] += field
        if self.kind == "memory":
            u, v = a[:, self.u], a[:, self.v]
            da[:, 2] -= self.ik[:, 0] * (u @ self.coupling)
            da[:, self.u] += (-self.ik * (self.x*u + a[:, 2:3]*self.coupling)
                              + self.nu*self.k[:, None]*v)
            da[:, self.v] += -self.ik * self.x*v - self.nu*self.k[:, None]*u
        power = float(np.sum(self.mult * np.real(np.sum(fluid[:, 1:].conj()*force, axis=1))))
        diss = float(np.sum(self.weighted_friction * (a.real*a.real + a.imag*a.imag)))
        return da, power, diss

    def observables(self, a):
        e = self.field(a)
        e2 = np.dot(self.mult, abs(e)**2)
        speed_energy = (1 + a[0, 0].real + np.sqrt(2)*a[0, 2].real)/2
        free = (np.dot(self.mult, np.sum(abs(a)**2, axis=1)) + e2)/2
        return e[1], np.sqrt(PERIOD*e2), PERIOD*(speed_energy + e2/2), free


def damping_profile(kind, n):
    j = np.arange(n, dtype=float)
    if kind == "lb":
        rate = 0.001*j
    else:
        rate = 7.56 * (j/(n-1))**36
    rate[:3] = 0.
    return rate


def step(sys, a, dt):
    s1, w1, d1 = sys.rhs(a)
    s2, w2, d2 = sys.rhs(a + (dt/2)*s1)
    s3, w3, d3 = sys.rhs(a + (dt/2)*s2)
    s4, w4, d4 = sys.rhs(a + dt*s3)
    return (a + (dt/6)*(s1 + 2*s2 + 2*s3 + s4),
            (dt/6)*(w1 + 2*w2 + 2*w3 + w4),
            (dt/6)*(d1 + 2*d2 + 2*d3 + d4))


def trajectory(job):
    kind, n, K, dt, alpha = job
    start = perf_counter()
    sys = System(kind, n, K)
    a = np.zeros((K+1, n), complex)
    a[1, 0] = alpha/2
    stride = round(.2/dt)
    assert abs(stride*dt - .2) < 1e-14
    observables = []
    work = diss = 0.
    for idx in range(201):
        observables.append((*sys.observables(a), work, diss))
        if idx == 200:
            break
        for _ in range(stride):
            a, w, d = step(sys, a, dt)
            work += w
            diss += d
    data = np.array(observables)
    if not np.isfinite(data).all():
        raise ArithmeticError(f"Integration failed for {job}")
    return f"{kind}{n}_K{K}_dt{dt}_a{alpha}", data, perf_counter()-start


def main():
    from concurrent.futures import ProcessPoolExecutor
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    # One refinement changes time alone and the other space alone.
    grids = [(10, .01), (10, .005), (14, .005)]
    jobs = [(kind,n,K,dt,alpha) for kind,n in CASES for alpha in AMPLITUDES
            for K,dt in grids]
    values, timings = {}, {}
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for label, arr, timing in pool.map(trajectory,jobs,chunksize=1):
            values[label] = arr
            timings[label] = timing
            print(label, f"{timing:.2f}s", flush=True)
    np.savez_compressed(ROOT/"closure_results.npz", **values)
    (ROOT/"closure_times.json").write_text(json.dumps(timings, indent=2)+"\n",
                                           encoding="utf8")


if __name__ == "__main__":
    main()
