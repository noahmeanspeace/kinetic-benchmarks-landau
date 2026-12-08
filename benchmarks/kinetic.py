"""Independent Maxwellian IVP and continued dispersion in tau=|k|t."""
from math import factorial
import numpy as np
from scipy.optimize import root
from scipy.integrate import quad
from scipy.signal import lfilter
from scipy.special import erfcx, eval_hermitenorm

MODES = (0, 2, 3)


def free_density(t):
    return np.column_stack([(-1j*t)**m * np.exp(-t*t/2)/np.sqrt(factorial(m))
                            for m in MODES])


def volterra(k, end, dt):
    t = np.linspace(0, end, round(end/dt)+1)
    # The history kernel vanishes at the current endpoint.
    kernel = t*np.exp(-t*t/2)/k**2
    first = free_density(t)
    rhs = first + 0.5*dt*kernel[:, None]*first[0]
    # Coefficients beyond 14 contribute < 1e-41 / k^2 to the kernel integral.
    coeff = dt*kernel[:round(14/dt)+1].copy()
    coeff[0] = 1
    return lfilter([1.0], coeff, rhs, axis=0)


def reference(k, end, dt):
    values = [volterra(k, end, dt/factor)[::factor] for factor in (4, 8, 16)]
    coarse, middle, fine = values
    rich_coarse = (4*middle-coarse)/3
    rich_fine = (4*fine-middle)/3
    return rich_fine, np.max(abs(rich_fine-rich_coarse), axis=0)


def grid_reference(k, end, output_dt, substeps, count):
    # Independent self-consistent velocity solver. The field kick is exact
    # because the symmetric grid has zero weighted first velocity moment.
    dt = output_dt/substeps
    dv = 24/count
    v = -12+(np.arange(count)+0.5)*dv
    w = np.exp(-v*v/2)*dv/np.sqrt(2*np.pi)
    w /= w.sum()
    g = np.column_stack([eval_hermitenorm(m, v)/np.sqrt(factorial(m)) for m in MODES])
    g = g.astype(complex)
    free = np.exp(-0.5j*v*dt)[:,None]
    kick = (-1j*v*dt/k**2)[:,None]
    nout = round(end/output_dt)+1
    density = np.empty((nout,len(MODES)),complex)
    energy = np.empty(density.shape,float)
    for j in range(nout):
        density[j] = w@g
        energy[j] = 0.5*(w@(abs(g)**2)+abs(density[j]/k)**2)
        if j+1 < nout:
            for _ in range(substeps):
                g *= free
                g += kick*(w@g)
                g *= free
    return density, energy


def g0(s):
    return np.sqrt(np.pi/2)*erfcx(s/np.sqrt(2))


def dielectric(s, k):
    return 1 + (1-s*g0(s))/k**2


def density_resolvent(s, k):
    return g0(s)/dielectric(s,k)


def inverse_sample(k, tau, m):
    """Vertical-line Fourier inversion for one real-amplitude IVP sample."""
    a = min(0.4, 2/tau)
    def real_transform(y):
        s = a+1j*y
        if abs(s)>18:
            # High-frequency expansion of the Gaussian Laplace integral.
            moment = sum((-0.5)**j*factorial(2*j+m)/
                         (factorial(j)*s**(2*j+m+1)) for j in range(8))
        else:
            old,current = 0,g0(s)
            for j in range(m):
                old,current=current,(1 if j==0 else j*old)-s*current
            moment=current
        return (moment/(np.sqrt(factorial(m))*dielectric(s,k))).real
    low = quad(lambda y: real_transform(y)*np.cos(tau*y),0,16,
               epsabs=1e-11,limit=400)[0]
    high = quad(real_transform,16,np.inf,weight="cos",wvar=tau,
                epsabs=1e-12,limlst=200)[0]
    return (-1j)**m*2*np.exp(a*tau)*(low+high)/np.pi


def landau_pole(k):
    # Follow the positive-frequency Langmuir branch from small k, in omega.
    # Continuation refers to the entire Maxwellian dielectric, not L2 eigenvalues.
    w = 1.05-0.002j
    for step in np.linspace(.18,k,max(6,int((k-.18)/.02)+1)):
        def f(ab):
            value = dielectric(-1j*complex(*ab)/step,step)
            return [value.real,value.imag]
        sol = root(f,[w.real,w.imag],tol=2e-12)
        if np.linalg.norm(f(sol.x))>2e-11:
            raise ArithmeticError("Landau continuation residual")
        w = complex(*sol.x)
    if w.imag >= 0 or w.real<=0:
        raise ArithmeticError("Wrong continued branch")
    return w

