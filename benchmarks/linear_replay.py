"""Run from a fresh directory in isolated Python; compare every deterministic cell."""
import csv
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import numpy as np

HERE=Path(__file__).resolve().parent
OUT=HERE/"linear_results"


def run():
    sources=("benchmark.py","kinetic.py","models.py","linear_revision.py","linear_report.py",
             "linear_validation.py","linear_protocol.json")
    compared={}
    # Both the sandbox and all ephemeral children are confined to this directory.
    with tempfile.TemporaryDirectory(dir=HERE,prefix=".linear-replay-") as name:
        stage=Path(name).resolve()
        if stage.parent!=HERE or not stage.name.startswith(".linear-replay-"):
            raise RuntimeError(stage)
        for f in sources:
            shutil.copyfile(HERE/f,stage/f)
        (stage/"results").mkdir()
        shutil.copyfile(HERE/"results"/"traces.npz",stage/"results"/"traces.npz")
        subprocess.run([sys.executable,"-I","-B",str(stage/"linear_revision.py")],
                       cwd=stage/"results",check=True)
        clone=stage/"linear_results"
        for file in ("grid_cells","grid_scores","fields","spectra","transfers","historical_checks",
                     "reference_resolution","kick_validation"):
            lhs=(OUT/(file+".csv")).read_bytes()
            rhs=(clone/(file+".csv")).read_bytes()
            if lhs!=rhs: raise ArithmeticError(file)
            compared[file]=dict(rows=len(lhs.splitlines())-1,sha256=hashlib.sha256(lhs).hexdigest())
        if (OUT/"selection.json").read_bytes()!=(clone/"selection.json").read_bytes():
            raise ArithmeticError("Parameter selection changed")
        with np.load(OUT/"traces.npz") as a,np.load(clone/"traces.npz") as b:
            if set(a.files)!=set(b.files) or any(not np.array_equal(a[k],b[k]) for k in a):
                raise ArithmeticError("Disagreement in waveform, budget or sampled times")
            arrays=len(a.files)
        with (OUT/"cost.csv").open() as f1,(clone/"cost.csv").open() as f2:
            primary=list(csv.DictReader(f1)); rerun=list(csv.DictReader(f2))
            stable=("k","model","N","generator_bytes","one_state_bytes")
            if len(primary)!=len(rerun): raise ArithmeticError("Cost row count")
            for r,s in zip(primary,rerun):
                if any(r[key]!=s[key] for key in stable) or float(s["solve_s"])<=0:
                    raise ArithmeticError("Invalid repeated cost")
        summary=dict(isolated_python=True,staged_inputs=list(sources)+["results/traces.npz"],
                     bitwise_equal_arrays=arrays,deterministic_csv=compared,
                     cost_rows=len(primary),timings="Profiled independently, excluded from equality.")
    (OUT/"replay.json").write_text(json.dumps(summary,indent=2)+"\n")
    print("PASS isolated replay:",arrays,"identical arrays")


if __name__=="__main__":
    run()

