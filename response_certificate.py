"""Uniform boundary-response enclosures using python-flint 0.9.0 (Arb).

Run python response_certificate.py. All interval endpoints and upper bounds
are rational. Subdivision is adaptive and covers both closed endpoints.
"""
from flint import acb, arb, ctx, fmpq


def cells(count):
    radius = (8 * arb(count + 1).log()).sqrt()
    half = count // 2
    step = radius / half
    nu = 2 * step * arb(count + 1).log() / arb.pi()
    locations = [j * step for j in range(-half, half + 1)]
    weights = []
    for x in locations:
        phi_factor = (-x * x / 2).exp()
        g0 = (arb.pi() / 2).sqrt() * phi_factor * acb(1, (x / arb(2).sqrt()).erfi())
        s = acb(0, -x)
        p2 = ((1 + s**2) * g0 - s) / 2
        weights.append(phi_factor / abs(p2)**2)
    total = sum(weights)
    return locations, [w / total for w in weights], nu


def band(k, lo, hi, absolute, relative, grid):
    locations, weights, nu = grid
    stiffness = 1 + 1 / arb(k)**2
    leaves = 0
    finest = 0
    pending = [(lo, hi, 0)]
    while pending:
        a, b, level = pending.pop()
        middle = (a + b) / 2
        x = arb(arb(middle), arb((b - a) / 2))
        s = acb(0, -x)
        root_two = arb(2).sqrt()
        g0 = (arb.pi()/2).sqrt() * (-x*x/2).exp() * acb(1, (x/root_two).erfi())
        exact = g0 / (1 + (1 - s*g0) / arb(k)**2)
        gr = acb(0)
        for v, weight in zip(locations, weights):
            shifted = acb(nu, v - x)
            gr += weight * (shifted + nu) / shifted**2
        core_tail = s + 3 * gr
        model = (s*core_tail + 2) / ((s**2 + stiffness)*core_tail + 2*s)
        error = abs(model - exact)
        if error < absolute and error < relative * abs(exact):
            leaves += 1
            finest = max(finest, level)
        elif level == 24:
            raise ArithmeticError(f"Unable to certify [{a},{b}]")
        else:
            pending.extend([(a, middle, level + 1), (middle, b, level + 1)])
    print(f"k={k} x=[{lo},{hi}]  abs<{absolute}  rel<{relative}  "
          f"cells={leaves} max_depth={finest}", flush=True)


if __name__ == "__main__":
    ctx.prec = 160
    grid = cells(65)
    for case in [("1", "1/2", "3/2", "1/40", "3/100"),
                 ("1/2", "12/5", "16/5", "9/100", "3/50"),
                 ("3/10", "18/5", "21/5", "8/5", "9/50")]:
        band(*(fmpq(s) for s in case), grid)
