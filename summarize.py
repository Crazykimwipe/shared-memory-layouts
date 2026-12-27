"""Regenerate all timing summaries from the untouched raw observations.

Each paired ratio is baseline elapsed time divided by variant elapsed time
in one randomized round. The 'lo' and 'hi' columns are order statistics:
indices floor((n-1)/10) and its reflection. No observations are dropped.
"""
from pathlib import Path
from statistics import median
import argparse
import csv
import json
import math

ROOT=Path(__file__).resolve().parent
LOGS=["rtx4070tis","vector4070tis","audit_a","audit_b","recurrence4070tis","orbit4070tis"]


def trimmed(x):
    t=sorted(x)
    j=(len(t)-1)//10
    return t[j],median(t),t[-1-j]


def rows(path):
    report=json.loads(path.read_text(encoding="utf-8"))
    rounds=report["rounds"]
    assert sum(len(c["variants"]) for c in report["cases"].values())==report["verified_variants"]
    assert report["threads"]==256 and report["blocks"]==528 and report["sm"]==89
    for case,group in report["cases"].items():
        methods=group["variants"]
        base=methods["identity"]["us"]
        for name,v in methods.items():
            t=v["us"]
            assert len(base)==len(t)==rounds and all(a>0 and math.isfinite(a) for a in t)
            paired=[a/b for a,b in zip(base,t)]
            lo,ratio,hi=trimmed(paired)
            wins=sum(z>1 for z in paired)
            assert math.isclose(v["median_ratio"],ratio,abs_tol=1e-10)
            assert math.isclose(v["median_us"],median(t),abs_tol=1e-8)
            assert v["wins"]==wins
            attr=v.get("attributes",group.get("attributes",{}))
            yield dict(dataset=path.stem,case=case,method=name,
                       seed=report["seed"],rounds=rounds,accesses=group["accesses"],
                       loops=group.get("steps",group.get("loops")),
                       median_us=round(median(t),6),paired_ratio=round(ratio,6),
                       lo=round(lo,6),hi=round(hi,6),wins=wins,
                       ties=sum(z==1 for z in paired),
                       registers=attr.get("registers"),
                       local_bytes=attr.get("local_bytes"),
                       shared_bytes=attr.get("static_shared_bytes"),
                       phases=v.get("model",{}).get("phase_sum"),
                       read_excess=v.get("read_excess"),
                       write_excess=v.get("write_excess_mean"))


def format_hardware(manifest):
    for name,m in manifest.items():
        before=m["before"][-1].split(", ")
        after=m["after"][-1].split(", ")
        print(name, m["utc"][:19],m["seed"],m["verified_variants"],
              round(m["events_us"]/1000,3),"ms",before[2],after[2],
              before[5],after[5])


def main(args):
    records=[]
    manifest={}
    for name in LOGS:
        path=args.directory/(name+".json")
        records.extend(rows(path))
        manifest[name]=json.loads(path.read_text(encoding="utf-8"))
    if args.csv:
        with args.csv.open("w",encoding="utf-8",newline="") as out:
            w=csv.DictWriter(out,fieldnames=list(records[0]))
            w.writeheader()
            w.writerows(records)
    print("Validated",len(records),"variant/case measurements,",
          sum(r["rounds"] for r in records),"post-warmup observations.")
    format_hardware(manifest)
    for r in records:
        name=r["method"]
        if name not in ("quadratic","quadratic_lut","nonlinear_owner","identity") and not args.all:
            continue
        if name=="identity" and not args.all:
            continue
        print(f'{r["dataset"]:18} {r["case"]:17} {name:16} {r["median_us"]:8.3f} us '
              f'{r["paired_ratio"]:.3f} [{r["lo"]:.3f},{r["hi"]:.3f}] '
              f'{r["wins"]:2} wins {r["ties"]:2} ties')
    for kind in ("fixed_","moving_"):
        subset=[r for r in records if r["method"].startswith(kind)]
        times=[r["median_us"] for r in subset]
        print(kind,len(times),"median us among layouts",
              [round(u,3) for u in (min(times),median(times),max(times))])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--directory",type=Path,default=ROOT)
    p.add_argument("--csv",type=Path)
    p.add_argument("--all",action="store_true")
    main(p.parse_args())
