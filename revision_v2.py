"""Independent exact checks of the terminal raw-moment VP linearization.

Run with Python and SymPy. No project modules or solver output are inputs.
"""
import sympy as sp
import mpmath as mp


z, w, eps, u, delta = sp.symbols("z w eps u delta")


def order_at(expr, variable, center):
    terms = sp.Poly(expr.subs(variable, variable + center), variable).terms()
    return min(power[0] for power, coefficient in terms if coefficient != 0)


def raw_linearization(n):
    moments = sp.symbols(f"m0:{n}")
    state = sp.Matrix(moments)
    flux = sp.Matrix([*moments[1:], moments[-1] ** 2 / moments[-2]])
    eq = {moments[-1]: u * moments[-2], moments[0]: 1}
    jac = flux.jacobian(state).subs(eq)
    force = sp.Matrix([0] + [j * moments[j - 1] for j in range(1, n)]).subs(eq)
    # f = ik E. The last row is exactly the linearized Poisson constraint.
    phase = z * sp.eye(n) - jac
    e0 = sp.eye(n)[0, :]
    bordered = phase.row_join(eps * force).col_join(e0.row_join(sp.ones(1)))
    pencil = sp.expand(bordered.det(method="domain-ge"))
    h = z ** (n - 2) * (z - u) ** 2
    b = -pencil.coeff(eps)
    assert sp.expand(pencil - h + eps * b) == 0
    assert sp.Poly(b, z).LC() == 1 and sp.degree(b, z) == n - 2
    # The resolvent entry (0,n-1) is 1/pencil, crucial for sharpness.
    eliminated = phase - eps * force * e0
    assert eliminated.cofactor(n - 1, 0) == 1
    # Invert the map B -> m by moments of its Laurent expansion at infinity.
    # h(z)/z^n=(1-u/z)^2, whose inverse has coefficients (j+1)u^j.
    def recover(poly, j, speed):
        coeffs = sp.Poly(poly, z)
        return sp.expand(sum((j - i + 1) * speed ** (j - i)
                             * coeffs.nth(n - 2 - i) for i in range(j + 1))
                         / (j + 1))
    for j in range(n - 1):
        assert sp.expand(recover(b, j, u) - eq.get(moments[j], moments[j])) == 0
    assert sp.expand(b.subs(z, u) + u * sp.diff(b, z).subs(z, u)
                     - (n - 1) * moments[n - 2]) == 0
    return moments, pencil, h, b, recover


def check_cluster(h, b, center, size):
    """Exact lowest balance, including pinned roots and the polynomial contour."""
    q = order_at(b, z, center)
    d = size - min(size, q)
    if d:
        scaled = (h - delta ** d * b).subs(z, center + delta * w).expand()
        leading = sp.Poly(scaled, delta).nth(size)
        hc = sp.diff(h, z, size).subs(z, center) / sp.factorial(size)
        bc = sp.diff(b, z, q).subs(z, center) / sp.factorial(q)
        assert sp.expand(leading - w ** q * (hc * w ** d - bc)) == 0
        assert order_at(scaled, delta, 0) == size
        assert sp.gcd(w ** d - bc / hc, d * w ** (d - 1)) == 1
    assert order_at(h - eps * b, z, center) == min(q, size)
    if d <= 2:
        physical = (h - delta ** 2 * b).subs(z, center + delta * w).expand()
        assert order_at(physical, delta, 0) == size
    return d


def audit(n):
    moments, pencil, h, b, recover = raw_linearization(n)
    high = n - 2
    count = 0
    for q in range(high + 1):
        for r in range(min(1, high - q) + 1):
            target = z ** q * (z - 1) ** r * (z + 2) ** (high - q - r)
            raw = {moments[j]: recover(target, j, 1) for j in range(1, n - 1)}
            assert raw[moments[n - 2]] > 0
            rebuilt = b.subs(u, 1).subs(raw)
            assert sp.expand(rebuilt - target) == 0
            assert check_cluster(h.subs(u, 1), rebuilt, 0, high) == high - q
            assert check_cluster(h.subs(u, 1), rebuilt, 1, 2) == 2 - r
            # Verify strict Hamburger witnesses near the uniform moment Gram.
            if q < high:
                seed = z ** (high - 1) * (z - 1)
                perturb = sp.Rational(1, 10**7) * z ** q * (z - 1) ** r
                physical = seed if (q, r) == (high - 1, 1) else seed + perturb
                assert sp.Poly(physical, z).LC() == 1
                assert order_at(physical, z, 0) == q and order_at(physical, z, 1) == r
                moment = [recover(physical, j, 1) for j in range(n - 1)]
                gram = sp.Matrix(n//2, n//2, lambda i, j: moment[i+j])
                assert all(gram[:j, :j].det() > 0 for j in range(1, n//2 + 1))
            else:
                assert all(recover(z**high, j, 1) == 1 for j in range(n-1))
            count += 1
    centered = b.subs(u, 0)
    assert centered.subs(z, 0) == (n - 1) * moments[n - 2]
    gaussian = {moments[j]: (sp.factorial2(j - 1) if j % 2 == 0 else 0)
                for j in range(1, n - 1)}
    assert check_cluster(z ** n, centered.subs(gaussian), 0, n) == n
    for q in range(1, high + 1):
        target = z ** q * (z + 2) ** (high - q)
        assert recover(target, n - 2, 0) == 0
        assert check_cluster(z ** n, target, 0, n) == n - q
    # n=4 example with two clusters whose leading semigroup entries both vanish
    # at t=pi/sqrt(2). The same equilibrium is strictly interior in retained data.
    if n == 4:
        special = b.subs({u: 1, moments[1]: sp.Rational(1, 2), moments[2]: 1})
        assert sp.expand(special - (z ** 2 - z + 2)) == 0
        for center in (0, 1):
            test = (h.subs(u, 1) - delta ** 2 * special).subs(z, center + delta * w)
            assert sp.expand(test).coeff(delta, 2) == w ** 2 - 2
    print(f"n={n} | {count} two-speed order pairs | centered b={(n-1)}*m{n-2}"
          f" | centered Gaussian pencil={pencil.subs(u, 0).subs(gaussian)}")
    print("  B(z) =", b.collect(z))


def sample_propagator():
    """Actual 4x4 exponentials at the exceptional and generic observation time."""
    with mp.workdps(48):
        for k in (64, 256, 1024):
            a = mp.matrix([[0, 1, 0, 0], [0, 0, 1, 0],
                           [0, 0, 0, 1], [0, 0, -1, 2]])
            for j, c in enumerate((0, 1, 1, 3)):
                a[j, 0] += mp.mpf(c) / k**2
            norms = [mp.mnorm(mp.expm(-1j * k * t * a), 'inf')
                     for t in (mp.mpf("0.35"), mp.pi / mp.sqrt(2))]
            assert norms[0] > k / 10 and norms[1] < 16
            print(f"k={k:4}, infinity norm at t=.35 and pi/sqrt(2):",
                  *[mp.nstr(v, 10) for v in norms])


if __name__ == "__main__":
    for dimension in (4, 6, 8):
        audit(dimension)
    sample_propagator()
    print("All exact assertions passed.")
