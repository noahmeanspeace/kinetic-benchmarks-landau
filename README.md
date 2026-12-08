# Passive Memory Closures for Electrostatic Phase Mixing: Uniform-in-Time Field Bounds, Landau-Pole Separation, and Kinetic Benchmarks

Code, computational certificates, and reproducibility artifacts accompanying the manuscript:

> **Passive Memory Closures for Electrostatic Phase Mixing: Uniform-in-Time Field Bounds, Landau-Pole Separation, and Kinetic Benchmarks**  
> Xuhao Yang (College of Physics, Sichuan University, Chengdu, China)  
> ORCID: [0009-0004-8783-9788](https://orcid.org/0009-0004-8783-9788)  
> Target journal: *Journal of Statistical Physics*

## Abstract

Eliminating all Hermite modes beyond the density, current, and second velocity moment in the linearized Maxwellian Vlasov–Poisson system yields a scalar causal memory kernel and an inhomogeneous forcing determined by the unresolved initial velocity distribution. We discretize the continuous spectral measure of the eliminated Jacobi tail using pairs of critically damped auxiliary oscillators whose time-domain taper is the Matérn-$3/2$ correlation function. Each finite realization possesses a positive quadratic free-energy storage function, an explicit non-positive dissipation rate, and a spectrum confined strictly to the open left half-plane. For $r$ sampled velocities, the causal transfer error exhibits a sharp second-order asymptotic profile uniform over the closed physical Laplace half-plane, scaling as $r^{-2}\log^3 r$; the same scaling is the exact leading order of the all-time supremum of the absolute electric-field error for a unit density perturbation. A contractive discrete-orthogonal-polynomial initialization extends this all-time convergence rate to every fixed finite-Hermite initial state and yields uniform-in-time convergence for every fixed finite-energy state, whereas any finite-rank linear initializer coupled to a uniformly bounded semigroup incurs a worst-case all-time field error of at least $(1+k^2)^{-1/2}$ over the unit tail ball. The all-time $O(r^{-2}\log^3 r)$ bound also holds for initial states supported in the first four polynomial modes around a centered equal-weight two-temperature Gaussian mixture at temperatures $1$ and $2$. Using interval ball arithmetic, we enclose the causal boundary response over three continuous frequency bands at $r=65$ and isolate four conjugate pairs of rightmost Maxwellian Landau poles; an energy-identity bound proves that individual poles of the paired finite system cannot converge to any fixed strictly damped Landau pole as $r\to\infty$. Matched-dimension linear benchmarks against damped and filtered Hermite truncations quantify the trade-off between calibrated finite-window accuracy and analytic half-plane passivity, and a periodic nonlinear benchmark measures the late-time discrepancy caused by omitting nonlinear electric forcing in the unresolved tail.

## Repository Contents

- `benchmarks/`
- `landau_certificate.py`
- `landau_certificate.txt`
- `mixture_results.json`
- `mixture_test.py`
- `preparation.py`
- `requirements.txt`
- `response_certificate.py`
- `response_certificate.txt`
- `revision_v1_sympy.py`
- `revision_v2.py`
- `revision_v3_linear.json`
- `revision_v3_linear.py`
- `run.py`
- `v1_raw_series.py`
- `v3_extension_check.py`
- `v3_extension_verified.txt`

## License

Released under the MIT License (see `LICENSE`).
