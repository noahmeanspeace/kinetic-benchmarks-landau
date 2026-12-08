"""Reproduce the V3 certificates, numerical holdouts, benchmark figures and paper."""
from pathlib import Path
import argparse
import os
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent


def python_run(script, record=None):
    env = os.environ.copy()
    env.update(PYTHONUTF8="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    command = [sys.executable, "-B", "-u", str(ROOT / script)]
    print(f"\nRunning {script}", flush=True)
    if record is None:
        subprocess.run(command, cwd=ROOT, env=env, check=True)
        return
    # Only replace a checked-in certificate transcript after successful replay.
    result = subprocess.run(command, cwd=ROOT, env=env, check=True, stdout=subprocess.PIPE,
                            text=True, encoding="utf-8")
    print(result.stdout, end="", flush=True)
    (ROOT / record).write_text(result.stdout, encoding="utf-8")


def build():
    with tempfile.TemporaryDirectory() as dest:
        subprocess.run(["tectonic", "--keep-intermediates", "--outdir", dest, "manuscript.tex"],
                       cwd=ROOT, check=True)
        for suffix in ("pdf", "bbl"):
            name = "manuscript." + suffix
            shutil.copyfile(Path(dest) / name, ROOT / name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", nargs="?", default="all",
                        choices=("all", "certificates", "holdouts", "benchmark", "nonlinear", "paper"))
    task = parser.parse_args().task
    if task in ("all", "certificates"):
        python_run("landau_certificate.py", "landau_certificate.txt")
        python_run("response_certificate.py", "response_certificate.txt")
    if task in ("all", "holdouts"):
        python_run("preparation.py")
        python_run("mixture_test.py")
    if task in ("all", "benchmark"):
        python_run("benchmarks/benchmark.py")
        python_run("benchmarks/linear_revision.py")
        python_run("benchmarks/linear_replay.py")
    if task in ("all", "nonlinear"):
        python_run("benchmarks/nonlinear/reference.py")
        python_run("benchmarks/nonlinear/closures.py")
        python_run("benchmarks/nonlinear/compare.py")
        python_run("benchmarks/nonlinear/closure_audit.py")
    if task in ("all", "paper"):
        build()
        python_run("benchmarks/linear_typeset.py")
    print(f"PASS: {task}", flush=True)


if __name__ == "__main__":
    main()
