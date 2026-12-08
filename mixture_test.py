# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "scipy"]
# ///
"""Two-temperature holdout. Absolute field in plasma units; times in k*t."""
from pathlib import Path
import json

import numpy as np
from scipy.signal import lfilter
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import expm_multiply
from scipy.special import dawsn


MASS = .75
B = np.sqrt([4/3, 19/6, 207/38])
M3_NORM = np.sqrt(69/4)


def density_response(k, tau, step):
    count = round(tau/step)
    t = np.arange(count+1)*step
    characteristic = np.exp(-t[:,None]**2*np.array([1,2])/2)
    retained = characteristic @ np.array([.5,.25])/np.sqrt(MASS)
    third = 0j*t
    for col, (temperature, mass) in enumerate([(1,.5),(2,.25)]):
        third += 1j*mass*((4.5*temperature-3*temperature**2)*t
                          + temperature**3*t**3)*characteristic[:,col]/M3_NORM
    free = np.column_stack((retained,third))
    kernel = t*characteristic.mean(axis=1)/k**2
    weights = step*kernel[:min(count+1, round(15/step)+1)].copy()
    weights[0] = 1
    density = lfilter([1], weights, free+step*kernel[:,None]*free[0]/2, axis=0)
    return density/(1j*k)


def field(k, r, end, steps):
    half = (r-1)//2
    width = np.sqrt(32*np.log1p(r))
    h = width/half
    u = np.arange(-half,half+1)*h
    nu = 2*h*np.log1p(r)/np.pi
    g = np.zeros(r, complex)
    for temperature, fraction in [(1,2/3),(2,1/3)]:
        y = u/np.sqrt(2*temperature)
        g += fraction*(np.sqrt(np.pi/(2*temperature))*np.exp(-y*y)
                       + 1j*np.sqrt(2/temperature)*dawsn(y))
    rho = g.real / abs((B[0]**2-u*u)*g+1j*u)**2
    weights = rho/rho.sum()
    matrix = lil_matrix((3+2*r,3+2*r),dtype=complex)
    c = np.sqrt(1+MASS/k**2)
    matrix[0,1] = matrix[1,0] = -1j*B[0]*c
    matrix[1,2] = matrix[2,1] = -1j*B[1]
    for j, speed in enumerate(u):
        i, l = 3+j,3+r+j
        matrix[2,i] = matrix[i,2] = -1j*B[2]*np.sqrt(weights[j])
        matrix[i,i],matrix[l,l] = -1j*speed, -1j*speed-2*nu
        matrix[i,l],matrix[l,i] = nu,-nu
    initial = np.zeros((3+2*r,2),complex)
    initial[0,0] = c
    initial[3:3+r,1] = np.sqrt(weights)
    solution = expm_multiply(matrix.tocsr(),initial,start=0,stop=end,num=steps)
    return np.sqrt(MASS)*solution[:,0,:]/(c*1j*k)


def main():
    result = []
    end, step = 80., .125
    for k in (.4,.7):
        versions = [density_response(k,end,step/m)[::m] for m in [2,4,8]]
        rough, reference = [(4*f-c)/3 for c,f in zip(versions,versions[1:])]
        delta = np.max(abs(rough-reference),axis=0)
        for r in (15,31,63):
            memory = field(k,r,end,round(end/step)+1)
            error = np.max(abs(memory-reference),axis=0)
            row = dict(k=k,r=r,dimension=3+2*r,max_error=error.tolist(),
                       reference_refinement=delta.tolist())
            result.append(row)
            print(row)
    for start in [0,3]:
        errors = np.array([x["max_error"] for x in result[start:start+3]])
        if not (np.all(np.diff(errors,axis=0)<0)
                and max(result[start]["reference_refinement"]) < 2e-5):
            raise ArithmeticError("Unexpected holdout or reference-refinement result")
    (Path(__file__).parent/"mixture_results.json").write_text(json.dumps(result,indent=2)+"\n", encoding="utf-8")
    print("PASS: floating-point two-temperature comparison")


if __name__ == "__main__":
    main()
