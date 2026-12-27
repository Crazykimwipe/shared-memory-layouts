"""Vector (16-byte) companion experiment. See cuda_bench.py for Driver API glue.

Each block consists of four independent 1 KiB tiles of 64 float4-sized
payloads. Each warp issues four eight-lane groups covering consecutive cosets.
The instruction, not a per-word rearrangement, is the unit of comparison.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import random
from statistics import median
import time

from bank_layout import metrics, patterns, phases, swizzle
from cuda_bench import Driver, PACKED, SEED, THREADS, probe

BASE_METHODS = ("identity", "xor", "pad1", "pad4", "quadratic")
AUDIT_METHODS = BASE_METHODS + ("linear_lut", "quadratic_lut")
METHODS = BASE_METHODS
def row_mask(row, use_quadratic):
    if use_quadratic:
        return (PACKED >> (4*row)) & 7
    return ((row & 1) << 1) | ((row & 2) >> 1)



def physical(method, x):
    row = x >> 3
    if method == "identity":
        return x
    if method == "xor":
        return x ^ row
    if method.startswith("pad"):
        return x + int(method[3:]) * row
    if method == "quadratic":
        return swizzle(x,3)
    if method.endswith("_lut"):
        return x ^ row_mask(row,method=="quadratic_lut")
    raise ValueError(method)


def transform(method):
    if method == "identity":
        return []
    cmds=["shr.u32 %row, %u, 3;"]
    if method == "xor":
        cmds += ["xor.b32 %u, %u, %row;"]
    elif method.startswith("pad"):
        cmds += [f"mad.lo.u32 %u, %row, {int(method[3:])}, %u;"]
    elif method.endswith("_lut"):
        # PRMT uses the low selector nibble for one of eight bytes. The
        # three high nibbles select byte zero, which contains h(0)=0.
        lut=sum(row_mask(i,method=="quadratic_lut")<<(8*i) for i in range(8))
        cmds += [f"prmt.b32 %tmp, 0x{lut&0xffffffff:08x}, 0x{lut>>32:08x}, %row;",
                 "xor.b32 %u, %u, %tmp;"]
    elif method == "quadratic":
        cmds += ["shl.b32 %tmp, %row, 2;", "shr.u32 %tmp, %lut, %tmp;",
                 "lop3.b32 %u, %tmp, 7, %u, 0x6a;"]
    else:
        raise ValueError(method)
    return cmds


def entry(accesses,method):
    name=f"vector{accesses}_{method}"
    lines=[
        f".visible .entry {name}(",
        ".param .u64 indices, .param .u64 output, .param .u32 repeats) {",
        ".reg .pred %more;",
        ".reg .b64 %idx, %out, %ptr;",
        ".reg .b32 %lane, %block, %loops, %iter, %u, %base, %addr, %tmp;",
        ".reg .b32 %shift, %row, %lut, %x<4>, %sum<4>;",
        f".reg .b32 %a<{accesses}>;",
        ".shared .align 16 .b32 tile[2048];",
        "ld.param.u64 %idx, [indices];",
        "ld.param.u64 %out, [output];",
        "ld.param.u32 %loops, [repeats];",
        "mov.u32 %lane, %tid.x;",
        "mov.u32 %block, %ctaid.x;",
        "mul.wide.u32 %ptr, %lane, 4;",
        "add.u64 %ptr, %ptr, %idx;",
        "ld.global.u32 %u, [%ptr];",
    ]
    for i in range(accesses):
        lines.append(f"ld.global.u32 %a{i}, [%ptr+{1024*(i+1)}];")
    # Four disjoint shared buffers, with equal space for all layouts.
    lines += ["mov.u32 %base, tile;", "shr.u32 %tmp, %lane, 6;",
              "mad.lo.u32 %base, %tmp, 2048, %base;",
              "add.u32 %addr, %base, %u;"]
    for j in range(4):
        lines += [f"mad.lo.u32 %x{j}, %lane, 4, {j+1};",
                  f"mul.lo.u32 %tmp, %x{j}, %x{j};",
                  f"mul.lo.u32 %x{j}, %tmp, %x{j};"]
    lines += ["st.shared.v4.u32 [%addr], {%x0,%x1,%x2,%x3};",
              "bar.sync 0;", "mov.u32 %iter, 0;", f"mov.u32 %lut, 0x{PACKED:08x};"]
    lines += [f"mov.u32 %sum{j}, 0;" for j in range(4)]
    lines += ["LOOP:"]
    if method!="fixed":
        lines += ["and.b32 %shift, %iter, 7;", "shl.b32 %shift, %shift, 3;"]
    for i in range(accesses):
        if method=="fixed":
            lines += [f"add.u32 %addr, %base, %a{i};"]
        else:
            lines += [f"xor.b32 %u, %a{i}, %shift;"]
            lines += transform(method)
            lines += ["mad.lo.u32 %addr, %u, 16, %base;"]
        lines += ["ld.volatile.shared.v4.u32 {%x0,%x1,%x2,%x3}, [%addr];"]
        for j in range(4):
            lines += [f"add.u32 %sum{j}, %sum{j}, %x{j};"]
    lines += ["add.u32 %iter, %iter, 1;", "setp.lt.u32 %more, %iter, %loops;",
              "@%more bra LOOP;", "mad.lo.u32 %u, %block, 256, %lane;",
              "mul.wide.u32 %ptr, %u, 16;", "add.u64 %ptr, %ptr, %out;",
              "st.global.v4.u32 [%ptr], {%sum0,%sum1,%sum2,%sum3};",
              "ret;", "}"]
    return name,"\n".join(lines)


def program(sizes):
    text=[".version 7.0",".target sm_75",".address_size 64"]
    for n in sorted(set(sizes)):
        for m in ("fixed",*METHODS):
            text.append(entry(n,m)[1])
    return "\n\n".join(text)


def rows_of(P):
    return [[x for group in phases(6,B) for x in group]*4 for B in P]


def table(rows,method,moving):
    values=[16*physical(method,i%64) for i in range(256)]
    for row in rows:
        values += row if moving else [16*physical(method,x) for x in row]
    return values


def reference(rows,moving,loops):
    out=[0]*1024
    for shift in range(8):
        count=(loops+7-shift)//8
        if count<=0:
            continue
        for row in rows:
            for lane,x in enumerate(row):
                cell=(x ^ (8*shift if moving else 0)) + (lane//64)*64
                for j in range(4):
                    out[4*lane+j]+=count*(4*cell+j+1)**3
    return [a & 0xffffffff for a in out]


def run(args):
    global METHODS
    METHODS = AUDIT_METHODS if args.audit else BASE_METHODS
    rng=random.Random(args.seed)
    families={name:patterns(name,3) for name in args.families}
    code=program([len(f) for f in families.values()])
    if args.ptx:
        args.ptx.write_text(code,encoding="utf8")
    report=dict(utc=datetime.now(timezone.utc).isoformat(),before=probe(),seed=args.seed,
                rounds=args.rounds if args.measure else 0,events_us=0,cases={})
    d=Driver()
    try:
        blocks=8*d.prop(16)
        report.update(sm=d.prop(75)*10+d.prop(76),blocks=blocks,threads=THREADS)
        d.build(code)
        out=d.alloc(4096*blocks)
        configs={}
        total=0
        for family,P in families.items():
            rows=rows_of(P)
            loop_count=192 if len(P)<=6 else 80
            for moving in (False,True):
                mode="moving" if moving else "fixed"
                key=family+"/"+mode
                configs[key]={}
                report["cases"][key]=dict(loops=loop_count,accesses=len(P),variants={})
                obj=report["cases"][key]["variants"]
                expected={r:reference(rows,moving,r) for r in [13,loop_count]}
                for method in METHODS:
                    name=entry(len(P),method if moving else "fixed")[0]
                    kernel,props=d.func(name)
                    inp=d.upload(table(rows,method,moving))
                    configs[key][method]=(kernel,inp,out,loop_count,blocks)
                    obj[method]=dict(ptx=name,attributes=props,
                        model=metrics(6,P,[physical(method,i) for i in range(64)]),us=[])
                    for reps,ref in expected.items():
                        total+=d.launch(kernel,inp,out,reps,2)
                        d.verify(out,ref,2)
        report["verified_variants"]=sum(len(v) for v in configs.values())
        if args.measure:
            for i in range(args.rounds+2):
                jobs=list(configs)
                rng.shuffle(jobs)
                for key in jobs:
                    order=list(METHODS);rng.shuffle(order)
                    for method in order:
                        us=d.launch(*configs[key][method]);total+=us
                        if i>=2:
                            report["cases"][key]["variants"][method]["us"].append(us)
                    if total>2_000_000:
                        raise RuntimeError("two-second cumulative CUDA event budget exceeded")
                time.sleep(.015)
            for case in report["cases"].values():
                V=case["variants"]
                base=V["identity"]["us"]
                for method,x in V.items():
                    x["median_us"]=median(x["us"])
                    ratio=[u/v for u,v in zip(base,x["us"])]
                    x["median_ratio"]=median(ratio)
                    x["wins"]=sum(r>1 for r in ratio)
        report["events_us"]=total
    finally:
        d.close()
    report["after"]=probe()
    print("validated",report["verified_variants"],"variants; cumulative event time",
          round(report["events_us"]/1000,2),"ms")
    print(report["before"]);print(report["after"])
    if args.measure:
        for key,case in report["cases"].items():
            print(key,{k:round(v["median_ratio"],3) for k,v in case["variants"].items()})
    if args.json:
        args.json.write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--families",nargs="+",choices=["six","balanced","control"],
                        default=["six","balanced","control"])
    parser.add_argument("--measure",action="store_true")
    parser.add_argument("--audit",action="store_true",help="add matched PRMT instruction layouts")
    parser.add_argument("--seed",type=int,default=SEED)
    parser.add_argument("--rounds",type=int,choices=range(5,42),default=21)
    parser.add_argument("--ptx",type=Path)
    parser.add_argument("--json",type=Path)
    run(parser.parse_args())
