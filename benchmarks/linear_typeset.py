"""Compile both entry points, check logs, and keep all writes under benchmarks."""
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

HERE=Path(__file__).resolve().parent
V3=HERE.parent
OUT=HERE/"linear_results"


def main():
    checked={}
    with tempfile.TemporaryDirectory(dir=HERE,prefix=".linear-tex-") as name:
        stage=Path(name).resolve()
        if stage.parent!=HERE or not stage.name.startswith(".linear-tex-"):
            raise RuntimeError(stage)
        preview=stage/"linear_preview.tex"
        shutil.copyfile(HERE/preview.name,preview)
        shutil.copyfile(V3/"references.bib",stage/"references.bib")
        for source in [preview,V3/"manuscript.tex"]:
            dest=stage/source.stem
            dest.mkdir()
            result=subprocess.run(["tectonic","--only-cached","--keep-logs","--keep-intermediates",
                                   "-Z",f"search-path={V3}","--outdir",str(dest),str(source)],
                                  cwd=stage,capture_output=True,encoding="utf-8",errors="replace")
            if result.returncode:
                raise RuntimeError(result.stdout+result.stderr)
            log=(dest/(source.stem+".log")).read_text(encoding="utf-8",errors="replace")
            problems=[line for line in log.splitlines() if re.search(
                r"Overfull \\[hv]box|(?:Citation|Reference) .* undefined|undefined (?:references|citations)",line,re.I)]
            bib=(dest/(source.stem+".bbl")).read_text(encoding="utf-8")
            if problems or not all(r"\bibitem{"+k+"}" in bib for k in ("parker","issan")):
                raise ArithmeticError((source.name,problems,bib[:150]))
            pdf=dest/(source.stem+".pdf")
            if source==preview: shutil.copyfile(pdf,OUT/pdf.name)
            checked[source.name]=dict(pdf_bytes=pdf.stat().st_size,overfull_boxes=0,undefined_references=0,
                        verified_bibitems=["parker","issan"],source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                        log_sha256=hashlib.sha256(log.encode()).hexdigest())
    (OUT/"typeset_check.json").write_text(json.dumps(checked,indent=2)+"\n")
    print("PASS two TeX entry points, citations and box widths",flush=True)


if __name__=="__main__":
    main()

