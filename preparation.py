"""Contractive initialization for Maxwellian tail coefficients a3, a4, ...

The input nodes and positive normalized weights are those used by the finite
model. Return its u velocities. The companion v array is initially zero.
Run the module directly for the floating-point higher-mode holdout.
"""
from pathlib import Path
from math import factorial
import sys

import numpy as np


def prepare_tail(nodes, weights, coefficients):
    nodes = np.asarray(nodes, dtype=float)
    weights = np.asarray(weights, dtype=float)
    coefficients = np.asarray(coefficients, dtype=complex)
    if nodes.ndim != 1 or nodes.size == 0 or weights.shape != nodes.shape:
        raise ValueError("Expected equally long nonempty vectors of nodes and weights")
    if (np.any(~np.isfinite(nodes)) or np.unique(nodes).size != nodes.size
            or np.any(~np.isfinite(weights)) or np.any(weights <= 0)
            or not np.isclose(weights.sum(), 1, rtol=1e-13, atol=1e-15)):
        raise ValueError("Expected distinct finite nodes and normalized positive weights")
    if coefficients.ndim != 1 or np.any(~np.isfinite(coefficients)):
        raise ValueError("Expected a vector of finite Hermite coefficients")
    count = min(coefficients.size, nodes.size)
    if count == 0:
        return np.zeros_like(nodes, dtype=complex)
    # The weighted evaluations form orthonormal columns. Multiplication by
    # velocity raises degree by one. Reorthogonalization avoids monomial Gram
    # matrices for wide grids and high degrees. The leading sign stays positive.
    basis = np.empty((nodes.size, count))
    basis[:, 0] = np.sqrt(weights)
    for degree in range(1, count):
        previous = basis[:, :degree]
        candidate = nodes * previous[:, -1]
        for _ in range(2):
            candidate -= previous @ (previous.T @ candidate)
        length = np.linalg.norm(candidate)
        if length == 0 or not np.isfinite(length):
            raise ArithmeticError(f"Discrete orthogonalization broke down at {degree}")
        basis[:, degree] = candidate / length
    return basis @ coefficients[:count]


def check():
    from scipy.integrate import quad
    from scipy.linalg import solve
    from scipy.special import erfcx
    sys.path.insert(0, str(Path(__file__).resolve().parent / "benchmarks"))
    from models import model

    k = .7
    s = .4 + .8j
    g0 = np.sqrt(np.pi/2)*erfcx(s/np.sqrt(2))
    denominator = 1 + (1 - s*g0)/k**2
    reference = []
    for order in (3, 4, 5, 6):
        moment = quad(lambda t: t**order*np.exp(-t*t/2-s*t), 0, np.inf,
                      complex_func=True)[0]
        reference.append((-1j)**order * moment / np.sqrt(factorial(order))/denominator)
    errors = []
    rng = np.random.default_rng(3151)
    for r in (17, 33, 65, 129):
        generator, initial, _, _ = model(k, "memory", r)
        slots = slice(3, 3+r)
        nodes = -generator.diagonal()[slots].imag
        weights = abs(initial[slots, 2])**2
        coefficients = rng.normal(size=r+3) + 1j*rng.normal(size=r+3)
        mapped = prepare_tail(nodes, weights, coefficients)
        np.testing.assert_allclose(np.linalg.norm(mapped), np.linalg.norm(coefficients[:r]),
                                   rtol=3e-13)
        rhs = np.zeros((len(generator), 4), complex)
        rhs[slots] = np.column_stack([prepare_tail(nodes, weights, d) for d in np.eye(4)])
        np.testing.assert_allclose(rhs[slots, 0], initial[slots, 2], atol=1e-15)
        approx = solve(s*np.eye(len(generator))-generator, rhs)[0]
        errors.append(abs(approx-reference))
        print(f"r={r:3d}  |density-transfer error| H3,H4,H5,H6:", errors[-1])
    if not np.all(errors[-1] < .25*errors[0]):
        raise ArithmeticError("Higher-mode holdout failed the resolution comparison")
    print("PASS: floating-point tail isometry and four higher-mode transfers")


if __name__ == "__main__":
    check()
