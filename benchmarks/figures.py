"""Publication-width plots from saved numbers only."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np


def rows(path):
    with path.open(encoding="utf-8") as file:
        return list(csv.DictReader(file))


def make_figures(out):
    plt.rcParams.update({"font.size":9,"axes.titlesize":10,"pdf.fonttype":42,
                         "axes.spines.top":False,"axes.spines.right":False})
    traces=np.load(out/"traces.npz")
    tau=traces["tau"]
    fig,axes=plt.subplots(2,2,figsize=(7.15,4.9))
    draw=[("Hermite69","Hermite 69","#795695","--"),("HP3","HP 3","#b45b11","-."),
          ("memory33","Memory 69","#167a6d","-"),("ref","Kinetic","#212121",":")]
    for ax,(k,idx,end) in zip(axes.flat,((.3,0,12),(.8,0,64),(.5,1,12),(1,2,12))):
        mask=tau<=end
        for model,name,color,style in draw:
            e=traces[f"k{k:g}_{model}"][mask,idx]/(1j*k)
            val=e.real if idx==2 else -e.imag
            ax.plot(tau[mask],val,color=color,ls=style,label=name,lw=1.3)
        ax.set(xlabel=r"$\tau=|k|t$",ylabel="Re E" if idx==2 else "−Im E",
               title=rf"$k={k:g}$, initial $H_{(0,2,3)[idx]}$",xlim=(0,end))
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="upper center",ncol=4,frameon=False)
    fig.subplots_adjust(left=.1,right=.98,top=.85,bottom=.1,hspace=.56,wspace=.38)
    save(fig,out/"time_response")

    ep=rows(out/"field_errors.csv")
    pp=rows(out/"poles_and_fits.csv")
    fig,axes=plt.subplots(1,2,figsize=(7.15,3.1))
    ks=(.3,.5,.8,1.)
    colors=("#234780","#167a6d","#ae5818","#7f4d91")
    for k,color in zip(ks,colors):
        selected=[v for v in ep if float(v["k"])==k and v["model"].startswith("memory")
                  and int(v["initial_H"])==0 and int(v["tau_end"])==64]
        axes[0].semilogy([int(v["dof"]) for v in selected],
                         [float(v["E_relative_Linf"]) for v in selected],"o-",
                         color=color,label=rf"$k={k:g}$",ms=4)
        p=[v for v in pp if float(v["k"])==k and v["model"].startswith("memory")]
        axes[1].plot([int(v["dof"]) for v in p],[float(v["pole_damping"])-float(v["kin_damping"]) for v in p],
                     "o-",color=color,ms=4)
        axes[1].plot([int(v["dof"]) for v in p],[float(v["fit_damping"])-float(v["kin_damping"]) for v in p],
                     "--",color=color)
    axes[0].set(xlabel="Total states",ylabel="Relative peak field error",title="Density initial data, τ ≤ 64")
    axes[1].set(xlabel="Total states",ylabel=r"Error in Im $\omega$",title="Visible pole (solid) and fit (dashed)")
    axes[1].axhline(0,color=".5",lw=.6)
    fig.legend(*axes[0].get_legend_handles_labels(),loc="upper center",ncol=4,frameon=False)
    fig.subplots_adjust(left=.11,right=.98,top=.77,bottom=.18,wspace=.4)
    save(fig,out/"spectral_comparison")

    fig,axes=plt.subplots(1,2,figsize=(7.15,3.1))
    prefix="k0.5_memory33"
    energy=traces[prefix+"_W"][:,0]
    tail=traces[prefix+"_tail_energy"][:,0]
    loss=traces[prefix+"_loss"][:,0]
    for values,label,color in ((energy-tail,"Resolved + field","#225194"),
                               (tail,"Auxiliary","#167a6d"),
                               (loss,"Dissipated","#b65a12")):
        axes[0].plot(tau,values/energy[0],label=label,color=color)
    axes[0].set(xlabel=r"$\tau=|k|t$",ylabel="Fraction of initial free energy",
                title="Memory budget, k = 0.5",xlim=(0,18))
    axes[0].legend(loc="center right",fontsize=8,frameon=False)
    cost=rows(out/"walltime_memory.csv")
    for name,label,color in (("memory","Memory","#167a6d"),("Hermite","Hermite","#795695")):
        vals=[v for v in cost if float(v["k"])==.5 and v["model"].startswith(name)
              and int(v["dof"])>3]
        axes[1].plot([int(v["dof"]) for v in vals],[1e3*float(v["solve_seconds"]) for v in vals],
                     "o-",color=color,label=label)
    axes[1].set(xlabel="Total states",ylabel="Wall time (ms)",title="Three initial conditions, τ ≤ 64")
    axes[1].legend(loc="upper left",frameon=False,fontsize=8)
    fig.subplots_adjust(left=.105,right=.98,top=.86,bottom=.2,wspace=.41)
    save(fig,out/"energy_cost")


def save(fig,base):
    for ext in ("pdf","png"):
        fig.savefig(base.with_suffix("."+ext),dpi=170)
    plt.close(fig)


if __name__=="__main__":
    make_figures(Path(__file__).resolve().parent/"results")

