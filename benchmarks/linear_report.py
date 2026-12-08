"""Publication tables and vector figures from deterministic benchmark outputs."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE=Path(__file__).resolve().parent
LABELS={
    "Hermite":"Hermite","memory":"Memory","HP":"HP",
    "fixed_LB":"LB, fixed","fixed_continuous36":"Filter 36, ODE",
    "fixed_kick36":"Filter 36, kicks","fixed_IssanCubic":"Cubic, published",
    "fixed_IssanFilter":"Filter 36, published","grid_LB":"LB, selected",
    "grid_filter":"Filter 8, selected","grid_combined":"LB + filter, selected",
    "grid_cubic":"Cubic, selected"}
COLORS={"Hermite":"#595959","memory":"#0072b2","fixed_kick36":"#bf4d00",
        "grid_filter":"#008465","grid_LB":"#82569e","HP":"#9d7100"}
STYLES={"Hermite":"--","memory":"-","fixed_kick36":"-.","grid_filter":"-",
        "grid_LB":":","HP":"--"}


def read(out, name):
    with (out/(name+".csv")).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def formatnum(x):
    if x==0: return "0"
    if abs(x)<.001:
        m,e=f"{x:.1e}".split("e")
        return "$"+m+r"\,10^{"+str(int(e))+"}$"
    return f"{x:.3g}"


def table(path,header,rows,alignment):
    lines=[r"\begin{tabular}{"+alignment+"}",r"\toprule"," & ".join(header)+r" \\",r"\midrule"]
    for row in rows:
        lines.append(" & ".join(map(str,row))+r" \\")
    lines.extend([r"\bottomrule",r"\end{tabular}"])
    path.write_text("\n".join(lines)+"\n",encoding="utf-8")


def matches(rows,**keys):
    return [row for row in rows if all(
        (float(row[k]) == v if isinstance(v,(int,float)) else row[k] == v)
        for k,v in keys.items())]


def report(out):
    fields=read(out,"fields")
    spectra=read(out,"spectra")
    costs=read(out,"cost")
    labels=list(LABELS)
    rows=[]
    for lab in labels:
        line=[LABELS[lab]]
        for n in (69,133):
            group=matches(fields, model=lab,N=(3 if lab=="HP" else n),role="wave_holdout")
            for end in (12,64):
                line.append(formatnum(max(float(r["E_relative_Linf"]) for r in matches(group,end=end))))
        rows.append(line)
    table(out/"field_table.tex",["Model","69, 12","69, 64","133, 12","133, 64"],rows,"lrrrr")
    rows=[]
    for lab in labels:
        n=3 if lab=="HP" else 69
        sp=matches(spectra,model=lab,N=n,k=.5)[0]
        c=matches(costs,model=lab,N=n,k=.5)[0]
        f=matches(fields,model=lab,N=n,k=.5,H=0,end=64)[0]
        rows.append([LABELS[lab]]+[f"{float(sp[key]):.5f}" for key in ("pole_gamma","fit_gamma")]
                    +[formatnum(float(f["stored"])),f"{1000*float(c['solve_s']):.1f}",
                      f"{int(c['peak_traced_bytes'])/1024:.0f}"])
    table(out/"diagnostic_table.tex",
          ["Model",r"$\gamma_{\rm pole}$",r"$\gamma_{\rm fit}$",r"$W(64)/W_0$","ms","KiB"],rows,"lrrrrr")
    rows=[]
    for k in (.3,.5,.8,1.):
        for h in (0,2,3):
            nums=[]
            for lab in ("Hermite","memory","fixed_LB","fixed_kick36","grid_filter","HP"):
                f=matches(fields,k=k,N=(3 if lab=="HP" else 69),H=h,end=64,model=lab)[0]
                nums.append(formatnum(float(f["E_relative_Linf"])))
            rows.append([f"{k:g}",str(h)]+nums)
    table(out/"case_table.tex",["$k$","$j$","Hermite","Memory","LB","Kicks","Filter 8","HP"],rows,"rrrrrrrr")
    with np.load(out/"traces.npz") as runs, np.load(HERE/"results"/"traces.npz") as hist:
        tau=runs["tau"]
        plt.rcParams.update({"font.size":8.5,"axes.labelsize":9,"legend.fontsize":8,
                             "font.family":"DejaVu Sans","pdf.fonttype":42})
        fig,axes=plt.subplots(2,2,figsize=(6.5,4.35),sharex=True,sharey=True)
        for ax,k in zip(axes.flat,(.3,.5,.8,1.)):
            key=f"k{k:g}_"
            ref=hist[key+"ref"][:,0]
            for lab,col in COLORS.items():
                n=3 if lab=="HP" else 69
                response=runs[key+lab+str(n)+"_density"][:,0]
                # Plot local peak error in blocks of one scaled time unit to avoid crowding.
                error=abs(response-ref)/max(abs(ref))
                ax.semilogy(tau[20::20],error[1:].reshape(-1,20).max(axis=1),
                            color=col,ls=STYLES[lab],lw=1.25,label=LABELS[lab])
            ax.axvline(12,c="#aaa",lw=.65)
            ax.set_title(f"$k={k:g}$",pad=3)
            ax.set_ylim(1e-15,2)
            ax.set_xticks([0,12,32,48,64])
            ax.grid(axis="y",lw=.45,alpha=.28)
        fig.supxlabel(r"Scaled time $|k|t$",fontsize=9,y=.105)
        fig.supylabel(r"Local peak density error / full-window reference peak",fontsize=9,x=.008)
        handles,legends=axes.flat[0].get_legend_handles_labels()
        fig.legend(handles,legends,loc="lower center",ncol=3,frameon=False,
                   columnspacing=1.,handlelength=2.4,bbox_to_anchor=(.50,-.005))
        fig.subplots_adjust(left=.115,right=.988,top=.94,bottom=.225,hspace=.29,wspace=.12)
        fig.savefig(out/"field_comparison.pdf")
        fig.savefig(out/"field_comparison.png",dpi=180)
        plt.close(fig)


if __name__=="__main__":
    report(HERE/"linear_results")

