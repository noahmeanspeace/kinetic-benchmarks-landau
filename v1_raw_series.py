"""Exact independent check of the switching curve using raw scaled monomials."""
from math import comb, factorial
from flint import fmpq as Q, fmpq_poly as P


DEG = 20


def require(test, message):
    if not test:
        raise ArithmeticError(message)


def determinant(matrix):
    size = len(matrix)
    minors = {0:P([1])}
    for i, row in enumerate(matrix):
        expanded = {}
        for mask, p in minors.items():
            for j in range(size):
                if mask & (1 << j):
                    continue
                sign = (-1)**((mask >> (j+1)).bit_count())
                key = mask | (1 << j)
                expanded[key] = expanded.get(key,P([]))+(sign*p*row[j]).truncate(DEG+1)
        minors = expanded
    return minors[(1<<size)-1]


def test(ell):
    e = P([0,1])
    w = P([0,1])
    c = 6+(108*ell+912)*e**2+(12*ell**3+1476*ell**2+25308*ell+123120)*e**4
    valley = Q(1,2)-2*ell*e**2
    gauss = [Q(1)]
    for n in range(1,DEG*3+14):
        gauss.append(Q(0) if n%2 else (n-1)*gauss[n-2])
    def local(sign):
        a = ell*w+sign*w**3
        b = -w**4/2
        # n g_n = a g_(n-1) + 2b g_(n-2) for the Taylor series of exp(ea+e²b).
        g = [P([1]),a]
        for n in range(2,DEG+1):
            g.append((a*g[-1]+2*b*g[-2])/n)
        return [P([sum((value[j]*gauss[h+j] for j in range(len(value))),Q(0))
                   for value in g]) for h in range(10)]
    left, right = local(1), local(-1)
    moments = []
    for h in range(10):
        far = sum((comb(h,j)*right[j].left_shift(j) for j in range(h+1)),P([]))
        moments.append((left[h].left_shift(h)+c*far.left_shift(4)).truncate(DEG+1))
    matrix = [[moments[j+i+1]-valley*moments[j+i] for j in range(5)] for i in range(5)]
    require(determinant(matrix)==0, f"uncanceled raw determinant at ell={ell}")
    m0,m1,m2,m3,m4 = moments[:5]
    var = m0*m2-m1**2
    third = m0**2*m3-3*m0*m1*m2+2*m1**3
    fourth = m0**3*m4-4*m0**2*m1*m3+6*m0*m1**2*m2-3*m1**4
    kurt = 9+432*e**2+(3168*ell+41472)*e**4
    skew = 12*e+(60*ell+768)*e**3
    require((fourth-kurt*var**2).truncate(9)==0,"fourth central moment")
    require(third[4]>0 and (third**2-skew**2*var**3).truncate(11)==0,"third central moment")


if __name__=="__main__":
    for ell in range(-10,11):
        test(ell)
    print("PASS: raw 5x5 determinant through e^20; centered R and Q through their fourth/third orders.")
    print("21 distinct rational tilts span all coefficient polynomials (degree <=20).")
