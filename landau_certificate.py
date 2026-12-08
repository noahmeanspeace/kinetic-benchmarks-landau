# /// script
# requires-python = ">=3.11"
# dependencies = ["python-flint==0.9.0"]
# ///
"""Enclose Maxwellian Landau roots and exhaust the rightmost continued strip.

p is the Laplace variable in physical time. Each case gives k, a (strip Re p >= -a)
and a nonrigorous seed. Only the ball tests and analytic inequalities are used.
"""
from flint import acb, arb, ctx


CASES = [
    ("0.3", "0.1", "-0.012620368421116586", "1.1598464805919189"),
    ("0.5", "0.35", "-0.15335946690960417", "1.4156618886045378"),
    ("0.8", "0.7", "-0.5345523615975943", "1.7998993182562915"),
    ("1", "1", "-0.8513304586920561", "2.0459048656906247"),
]


def require(cond, message):
    if not cond:
        raise ArithmeticError(message)


def evaluate(s, k):
    root = arb(2).sqrt()
    u = s / (root * k)
    g = (arb.pi() / 2).sqrt() / k * (u*u).exp() * u.erfc()
    dg = (s*g - 1) / k**2
    return 1 - dg, -(g+s*dg) / k**2


def verify(case):
    k, a, re, im = map(arb, case)
    boundary = arb(16)
    stretch = (a*a/(k*k)).exp()
    # IBP in the Fourier factor: total variation of the unimodal amplitude.
    exterior = 2*(arb(2)/arb(1).exp()).sqrt()*stretch/(k*boundary)
    require(exterior < 1, "unbounded horizontal exterior")
    slope = 2*arb.pi().sqrt()*stretch / k**3
    curvature = 8*stretch / k**4
    z = acb(re, im)
    for _ in range(3):
        val, der = evaluate(z, k)
        z = (z-val/der).mid()
    radius = arb("1e-19")
    val, der = evaluate(z, k)
    require(z.real-radius > -a and z.real+radius < 0 and z.imag > radius,
            "disk is outside the physical half-plane and inside the counted strip")
    require(abs(val)+curvature*radius**2/2 < radius*abs(der), "Rouche at kinetic zero")
    # Positive contour traverses the left edge downwards. The other three
    # sides lie in the right half of the image plane by the exterior bounds.
    budget = 0
    def trace(y0, y1, v0, v1, depth=0):
        nonlocal budget
        require(depth < 45, "boundary subdivision did not close")
        middle = (y0+y1)/2
        vm = evaluate(acb(-a, middle), k)[0]
        if abs(vm) > slope*(y0-y1)/2:
            budget += 1
            return (v1/v0).arg()
        return trace(y0,middle,v0,vm,depth+1) + trace(middle,y1,vm,v1,depth+1)
    top = evaluate(acb(-a, boundary), k)[0]
    bottom = evaluate(acb(-a,-boundary), k)[0]
    winding = (trace(boundary,-boundary,top,bottom) + (top/bottom).arg())/(2*arb.pi())
    require(winding.contains(2) and winding.rad() < arb("0.01"), "winding not two")
    output = z + acb(arb(0,radius),arb(0,radius))
    print("k =", case[0], "a =", case[1], "root with positive Im(p) =", output.str(21),
          "enclosed count =", winding.str(5), "accepted arcs =", budget)


if __name__ == "__main__":
    ctx.prec = 240
    for case in CASES:
        verify(case)
    print("PASS: conjugate pair exhausts Re(p) >= -a in all listed cases.")
