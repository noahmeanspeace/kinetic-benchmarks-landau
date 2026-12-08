# /// script
# requires-python = ">=3.11"
# dependencies = ["python-flint==0.9.0"]
# ///
"""Independent checks for the V3 Landau and mixture sections. No project imports."""
from functools import lru_cache
from math import prod

from flint import acb, arb, ctx, fmpq, fmpq_mat


def check(result, description):
    if not result:
        raise ArithmeticError(description)


def mixture():
    def moment(n):
        if n % 2:
            return fmpq(0)
        return prod(range(1, n, 2)) * fmpq(2 + 2**(n//2), 4)

    # Delta_j is the j-by-j raw moment determinant, Delta_0=1.
    det = [fmpq(1)] + [
        fmpq_mat([[moment(i+j) for i in range(n)] for j in range(n)]).det()
        for n in range(1, 6)
    ]
    b2 = [det[n+1]*det[n-1]/det[n]**2 for n in range(1, 5)]
    check(b2[:3] == [fmpq(4, 3), fmpq(19, 6), fmpq(207, 38)], "mixture")
    print("raw Hankel determinants", det)
    print("mixture b_n^2, n=1,...,4", b2)


def volterra(p, k, degree):
    # D-1 uses degree 1, and -D' uses degree 2. Scale u=k*t.
    check(p.real > -k and degree in (1, 2), "Laplace tail hypothesis")
    def kernel(u, _analytic):
        return u**degree * (-u*u/2 - p*u/k).exp()

    tol = arb(2)**-150
    integral = sum(acb.integral(kernel, u, u+2, abs_tol=tol, rel_tol=tol)
                   for u in range(0, 32, 2))
    # u^2 exp(u) <= exp(u^2/4) for u>=32, and u^2/4 >= 256+16(u-32).
    tail = arb(0, arb(-256).exp()/16)
    return (integral + acb(tail, tail))/k**(degree+1)


def strip(k, a, start):
    b = a/k
    # Scaled absolute moments of exp(-u^2/2+b*u); integration by parts.
    j0 = (arb.pi()/2).sqrt() * (b*b/2).exp() * (-b/arb(2).sqrt()).erfc()
    j1 = 1+b*j0
    j2 = j0+b*j1
    curvature = (2*j1+b*j2)/k**4
    # Outside [-a,3/2]+i[-12,12], either |D-1|<=4/9,
    # or total variation divided by |y| gives this smaller-than-one bound.
    maximum_at = (b + (b*b+4).sqrt())/2
    exterior = 2*maximum_at*(-maximum_at**2/2 + b*maximum_at).exp()/(12*k)
    check(exterior < 1, "exterior")

    z = acb(arb(start[0]), arb(start[1]))
    for _ in range(3):
        val = 1 + volterra(z, k, 1)
        derivative = -volterra(z, k, 2)
        z = (z-val/derivative).mid()
    radius = arb("1e-22")
    val = 1 + volterra(z, k, 1)
    derivative = -volterra(z, k, 2)
    check(z.real-radius > -a and z.real+radius < 0 and z.imag > radius,
          "isolating disk inside strip")
    check(abs(val) + curvature*radius**2/2 < abs(derivative)*radius,
          "direct Volterra Rouche")

    @lru_cache(maxsize=None)
    def at(y):
        s = acb(-a, arb(y))
        u = s / (k*arb(2).sqrt())
        g = (arb.pi()/2).sqrt() * (u*u).exp() * u.erfc() / k
        gp = (s*g-1)/k**2
        return 1-gp, -(g+s*gp)/k**2

    # Full winding by signed crossings of the negative real ray.
    # On the left edge (oriented down), each upward crossing with increasing
    # positive y contributes +1, and its conjugate contributes another +1.
    arcs, crossing = 0, []
    pending = [(fmpq(0), fmpq(12), 0)]
    while pending:
        lo, hi, depth = pending.pop()
        mid = (lo+hi)/2
        h = arb(hi-lo)/2
        v, d = at(mid)
        error = abs(d)*h+curvature*h*h/2
        if v.real > error or abs(v.imag) > error:
            arcs += 1
            continue
        if v.real < -error and abs(d.real) > curvature*h:
            left, right = at(lo)[0].imag, at(hi)[0].imag
            if abs(left) > 0 and abs(right) > 0:
                direction = int(right > 0)-int(left > 0)
                if direction:
                    crossing.append((str(lo), str(hi), direction))
                arcs += 1
                continue
        check(depth < 45, "ray subdivision did not close")
        pending.extend([(mid, hi, depth+1), (lo, mid, depth+1)])

    winding = 2*sum(entry[2] for entry in crossing)
    check(winding == 2, "closed half-plane count")
    enclosure = z + acb(arb(0, radius), arb(0, radius))
    print(f"k={k.str(4)} a={a.str(4)} exterior<{exterior.upper().str(7)} "
          f"leaves={arcs} crossings={crossing} zeros={winding}")
    print("  direct integral root", enclosure.str(24))


if __name__ == "__main__":
    ctx.prec = 208
    mixture()
    for wave, width, real, imag in [
        (".3", ".10", "-.013", "1.160"), (".5", ".35", "-.153", "1.416"),
        (".8", ".70", "-.535", "1.800"), ("1", "1", "-.851", "2.046")
    ]:
        strip(arb(wave), arb(width), (real, imag))
    print("PASS: direct Laplace disks, independent ray counts, exact mixture coefficients")
