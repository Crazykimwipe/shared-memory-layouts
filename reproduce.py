"""CPU verification. No CUDA calls, downloads, compiler or third-party modules.

Run from this directory with python -B reproduce.py. The optional --node
also rechecks the independent JavaScript enumerations.
"""
import argparse
import csv
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import runpy
import subprocess
import sys
from time import perf_counter

ROOT=Path(__file__).resolve().parent


def document(path):
    return json.loads((ROOT/path).read_text(encoding="utf-8-sig"))


def run_python(script,argv):
    old=sys.argv
    try:
        sys.argv=[script,*argv]
        with redirect_stdout(StringIO()) as log:
            runpy.run_path(str(ROOT/script), run_name="__main__")
        return log.getvalue()
    finally:
        sys.argv=old


def compare(script,path):
    assert json.loads(run_python(script,[]))==document(path),(script,path)
    print("PASS",script,path)


def main():
    if not __debug__:
        raise RuntimeError("Please turn off -O and PYTHONOPTIMIZE, which disable verification.")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--node",action="store_true")
    args=p.parse_args()
    started=perf_counter()
    compare("orbit.py","orbit.json")
    compare("modular.py","modular.json")
    compare("phase_checks.py","phase_checks.json")
    compare("verify_layout.py","validation.json")
    compare("audit.py","timing-audit.json")
    import trace_layout
    trace_layout.check()
    spec=document("cyclic-addresses.json")
    assert spec==trace_layout.demo("cyclic")
    header=(ROOT/"cyclic-address.cuh").read_text(encoding="utf-8-sig")
    assert trace_layout.source(trace_layout.analyze(spec)).strip()==header.strip()
    print("PASS address trace and generated header")
    for name in ["recurrence.py","orbit_bench.py"]:
        log=run_python(name,["--cpu"])
        print("PASS",name,"--cpu")
        print(log.strip())
    import summarize
    computed=[{k:"" if v is None else str(v) for k,v in row.items()}
              for dataset in summarize.LOGS for row in summarize.rows(ROOT/(dataset+".json"))]
    with (ROOT/"measurements.csv").open(encoding="utf-8",newline="") as f:
        assert list(csv.DictReader(f))==computed
    print("PASS",len(computed),"timing rows and",sum(int(r["rounds"]) for r in computed),
          "recorded observations")
    if args.node:
        for script,path,argv in [("verify.mjs","kernels.txt",[]),
                                ("row_shifts.mjs","rows.txt",[]),
                                ("row_shifts.mjs","rows-modular.txt",["--modular"]),
                                ("modular_orbits.mjs","modular-orbits.txt",[])]:
            result=subprocess.run(["node",str(ROOT/script),*argv],check=True,capture_output=True,text=True)
            lines=lambda s: " ".join(s.split())
            assert lines(result.stdout)==lines((ROOT/path).read_text(encoding="utf-8-sig"))
            print("PASS",script,path)
    print("CPU checks completed in",round(perf_counter()-started,3),"s")


if __name__=="__main__":
    main()
