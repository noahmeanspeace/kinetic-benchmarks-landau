"""Independent local Gaussian calculation at the two wells (SymPy only).

Run from the package root with work/venv/Scripts/python.exe -B
research/audit/revision_v1_sympy.py. The calculation reads no manuscript,
previous script, tables, or stored coefficients.
"""
from functools import cache

import sympy as sp


h, x, s, L, A, B, c = sp.symbols("h x s L A B c")
order = 4
half = sp.Rational(1, 2)
cjet = 6 + A*h**2 + B*h**4


def valley_jet():
    u2, u4 = sp.symbols("u2 u4")
    u = half + u2*h**2 + u4*h**4
    eq = (-u*(1-u)*(1-2*u) + (L + A*h**2/6)*h**2).expand()
    return u.subs(sp.solve([eq.coeff(h, 2), eq.coeff(h, 4)], (u2, u4),
                           dict=True)[0]).expand()


valley = valley_jet()


def cut(expr):
    series = sp.series(expr, h, 0, order + 1).removeO().expand()
    return sum(sp.cancel(series.coeff(h, i))*h**i for i in range(order + 1)).expand()


@cache
def gaussian(n):
    return sp.factorial2(n - 1) if n % 2 == 0 else sp.Integer(0)


@cache
def weighted_power(side, degree, n):
    """Coefficient of h**n of the unnormalized tilted Gaussian moment."""
    if n < 0:
        return sp.Integer(0)
    # n E_n = sum_j j p_j E_(n-j) for exp(sum_j h**j p_j(x)).
    if n == 0:
        return gaussian(degree)
    out = weighted_power(side, degree + 3, n - 1)
    out += side*L*weighted_power(side, degree + 1, n - 1)
    out -= weighted_power(side, degree + 4, n - 2)
    out += side*A*half*weighted_power(side, degree + 1, n - 3)
    return (out/n).expand()


def integral(expr, side):
    """Apply the Gaussian moment functional only after localizing at a well."""
    result = [sp.Integer(0)] * (order + 1)
    for (i, j), coeff in sp.Poly(expr, h, x).terms():
        if i <= order:
            for n in range(i, order + 1):
                result[n] += coeff * weighted_power(side, j, n-i)
    return sum(t.expand()*h**i for i, t in enumerate(result))


def standardized():
    raw = []
    for j in range(5):
        strong = integral(x**j, 1)
        weak = integral(cjet*h**(4-j)*(1-h*x)**j, -1)
        raw.append(strong + weak)
    m = [cut(v/raw[0]) for v in raw]
    var = cut(m[2]-m[1]**2)
    mu3 = cut(m[3]-3*m[1]*m[2]+2*m[1]**3)
    mu4 = cut(m[4]-4*m[1]*m[3]+6*m[1]**2*m[2]-3*m[1]**4)
    return cut(mu3/var**sp.Rational(3, 2)), cut(mu4/var**2)


def switch_pencil():
    # Polynomial basis through degree four. Coefficients in the weak chart
    # absorb the square root h**2 of its small mass (except sqrt(c)).
    b0 = (1-s)**2
    b1 = b0*s/h
    b2 = b0*((s/h)**2-1)
    b3 = s**3/h**2
    b4 = s**3*(s-1)/h**3 + 3*b1
    basis = (b0, b1, b2, b3, b4)
    strong = [b.subs(s, h*x).expand() for b in basis]
    weak = [(h**2*b.subs(s, 1-h*x)).expand() for b in basis]
    mats = [sp.zeros(5) for _ in range(order + 1)]
    for i in range(5):
        for j in range(i + 1):
            p = integral((h*x-valley)*strong[i]*strong[j], 1)
            p += integral(cjet*(1-h*x-valley)*weak[i]*weak[j], -1)
            for n in range(order + 1):
                mats[n][i, j] = mats[n][j, i] = p.expand().coeff(h, n)
    # Solve the first four rows coefficient by coefficient, fixing v[4]=1.
    inv = mats[0][:4, :4].inv()
    v = [sp.eye(5)[:, 4]]
    schur = []
    for n in range(order + 1):
        residual = sum((mats[j]*v[n-j] for j in range(1, n+1)), sp.zeros(5, 1))
        if n:
            v.append((-inv*residual[:4, :]).col_join(sp.zeros(1, 1)))
        schur.append((residual + mats[0]*v[n])[4].expand())
    def limiting_gram(chart):
        local = [v.subs(h, 0) for v in chart]
        return sp.Matrix(5, 5, lambda i, j: sum(
            coeff*gaussian(jj) for (jj,), coeff in sp.Poly(local[i]*local[j], x).terms()))

    transport = c*limiting_gram(weak)  # scaled speeds 0 in core, 1 in weak well
    gram = limiting_gram(strong) + transport
    return sum(t*h**i for i, t in enumerate(schur)), gram, transport, b4


def unique_zero(expr, unknown):
    values = sp.solve(expr, unknown)
    assert len(values) == 1
    return values[0].expand()


def order_checks():
    """Check the algebra of the uniform kinetic log and polynomial margins."""
    t = sp.Symbol("t", positive=True)
    tilt, shift = sp.symbols("tilt shift")
    r = t + shift*h**2
    kernel = h**2/r**2 + 2*(tilt+3)*h**4/r**3 + 3*h**4/r**4
    crossing = unique_zero(cut(kernel).coeff(h, 4), shift)
    assert crossing == tilt + 3 + 3/(2*t)
    cost = t**2*(1-t)**2/2
    log_term = -sp.diff(cost, t)*crossing + tilt*t
    power = sp.factor(4 - 4*sp.expand(log_term).coeff(tilt))
    assert power == 4*(t-1)**2*(2*t+1)
    # For N proportional to exp(4 I_K d^2/3) d^(11/3), the spare
    # power in the lower bound on y T_l, even dropping d^power.
    upper_margin = sp.Rational(3, 4)*sp.Rational(11, 3)-half
    # The layer J0 has a mass bound d^94 exp(-I_K d^2). Its inverse
    # square average costs d^2/(log d)^2 after multiplying by N.
    lower_power = 94-112+2
    assert upper_margin == sp.Rational(9, 4) and lower_power == -16
    print("kinetic crossing shift, power of d in raw Im z =", crossing, power)
    print("powers in y*T and S2 bounds =", upper_margin, lower_power)


def main():
    q, r = standardized()
    residual, gram_family, transport, b4 = switch_pencil()
    gram = gram_family.subs(c, 6)
    print("h=1/d; L=log(6/d^4); c=6+A h^2+B h^4")
    print("valley/d =", valley)
    print("Schur h^2 =", residual.coeff(h, 2))
    print("Q* =", q)
    print("R* =", r)
    assert residual.coeff(h, 1) == residual.coeff(h, 3) == residual.coeff(h, 0) == 0
    a_switch = unique_zero(residual.coeff(h, 2), A)
    e4 = residual.coeff(h, 4).subs(A, a_switch).expand()
    b_switch = unique_zero(e4, B)
    print("Schur h^4 after h^2 cancellation =", e4)
    print("switch A, B =", a_switch, b_switch)
    # In the implicit form containing the actual ell, the quadratic term
    # A(ell) h^2 itself contributes A'(L) A(L)/6 at fourth order.
    intrinsic_b = (b_switch - sp.diff(a_switch, L)*a_switch/6).expand()
    print("switch fourth coefficient with actual ell =", intrinsic_b)
    assert intrinsic_b == 12*L**3 + 1476*L**2 + 25308*L + 123120
    q_switch = q.subs(A, a_switch).expand()
    r_switch = r.subs({A:a_switch, B:b_switch}).expand()
    print("switch Q*, R* =", q_switch, r_switch)
    assert sp.expand(r_switch-(9+432*h**2+(3168*L+41472)*h**4)) == 0
    # p=Q/12. If p=h+u h^3, replace h^2 by p^2-2u p^4.
    # L(h)=log(6 p^4)+O((1+|L|)p^2) in the fourth-order term.
    assert q_switch.coeff(h, 1) == 12
    q4 = ((r_switch.coeff(h, 4) -
           2*r_switch.coeff(h, 2)*q_switch.coeff(h, 3)/12)/12**4).expand()
    print("R switch in Q*: quadratic, quartic =", sp.Rational(432, 12**2), q4)
    assert q4 == -(L+12).expand()/18
    log_d = sp.Symbol("log_d")
    path_delta = -r_switch.coeff(h, 4).subs(L, sp.log(6)-4*log_d)
    assert path_delta.expand().coeff(log_d) == 12672
    print("Delta/h^4 on R=9+432 h^2, through constant =", path_delta)
    assert gram == sp.diag(1, 1, 2, 6, 12)
    a_nine = unique_zero(r.coeff(h, 2), A)
    dx = residual.coeff(h, 2).subs(A, a_nine).expand()/gram[4, 4]
    dxi_dc = residual.coeff(h, 2).coeff(A)/gram[4, 4]
    assert r.coeff(h, 2).coeff(A) == 1
    christoffel = gram[4, 4]/((h**3*b4).expand().subs({s:half,h:0})**2)
    potential = s**2*(1-s)**2/2
    score_prime = -sp.diff(potential, s, 2).subs(s, half)
    node_poly = sp.factor((s*gram_family-transport).det()/gram_family.det())
    assert sp.factor(node_poly-s**3*(s-1)*(s-c/(6+c))) == 0
    # Integration by parts of the polynomial divided difference. The
    # scaled measure tends to the unit atom at 0 in the required moments.
    divided = sp.cancel((node_poly-node_poly.subs(s, x))/(s-x))
    response = sp.cancel(sp.diff(divided, x).subs(x, 0)/node_poly)
    slope = -sp.diff(response, s).subs(s, half)
    print("limiting node polynomial, regular response =", node_poly, response)
    assert sp.diff(c/(6+c), c).subs(c, 6) == dxi_dc
    assert response == s**-2
    loss = christoffel*score_prime
    residue = -loss*dxi_dc
    width = 4*sp.sqrt(-residue*slope)
    growth = sp.sqrt(1/half**2)*sp.sqrt(-residue/slope)
    y = loss/slope
    tan = y/dxi_dc
    Y = sp.Symbol("Y", positive=True)
    edge_gap = (sp.sqrt(slope*Y)-sp.sqrt(loss))**2
    assert edge_gap.subs(Y, y) == 0
    print("fixed-nine A, (x4-V)/h =", a_nine, dx)
    print("dD/dR, w4/h^6, -r4/(D h^4), r4/(Delta h^4) =",
          dxi_dc, christoffel, loss, residue)
    print("width/(h^2 sqrt(Delta)), temporal growth/(h^2 sqrt(Delta)) =", width, growth)
    print("contact D/h^4, Delta/h^4 =", y, tan)
    print("limit d^4 (kinetic upper edge - fluid upper edge) =", edge_gap)
    assert (dx, dxi_dc, christoffel, loss, residue, width, growth, y, tan) == (
        -18, sp.Rational(1, 24), 3072, 1536, -64, 128, 4, 96, 2304)
    order_checks()
    print("All exact identities passed.")


if __name__ == "__main__":
    main()
