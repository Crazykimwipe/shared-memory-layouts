"""An iterative sparse operator benchmark with actual data dependencies.

Every iteration combines several affine permutations of an evolving array
of 64 four-word payloads. Two shared buffers and a barrier enforce the
recurrence. The input and output global traffic, address-table loads, all
arithmetic, shared accesses and barriers are inside each timed kernel.
This is a synthetic GPU benchmark. It is not a production stencil.
"""
from __future__ import annotations

import argparse
import ctypes as C
from datetime import datetime, timezone
import json
from pathlib import Path
import random
from statistics import median
import time

from bank_layout import patterns, phases
from vector_bench import physical
from cuda_bench import Driver, U32, Ptr, probe


METHODS = ("identity","linear_lut","pad4","quadratic")
LENGTHS = (2,16,128)


def entry(n):
    name=f"operator{n}"
    body=[
        f".visible .entry {name}(",
        ".param .u64 indices, .param .u64 data, .param .u64 output, .param .u32 steps) {",
        ".reg .pred %more;",
        ".reg .b64 %idx, %out, %in, %ptr, %disp;",
        ".reg .b32 %thread, %cta, %count, %q, %rd, %wr, %off, %addr, %tmp;",
        ".reg .b32 %x<4>, %s<4>;",
        f".reg .b32 %a<{n}>;",
        ".shared .align 16 .b32 tile[4096];",
        "ld.param.u64 %idx, [indices];",
        "ld.param.u64 %out, [output];",
        "ld.param.u64 %in, [data];",
        "ld.param.u32 %count, [steps];",
        "mov.u32 %thread, %tid.x;",
        "mov.u32 %cta, %ctaid.x;",
        "mad.lo.u32 %tmp, %cta, 256, %thread;",
        "mul.wide.u32 %disp, %tmp, 16;",
        "add.u64 %in, %in, %disp;",
        "add.u64 %out, %out, %disp;",
        "ld.global.v4.u32 {%x0,%x1,%x2,%x3}, [%in];",
        "mul.wide.u32 %ptr, %thread, 4;",
        "add.u64 %ptr, %ptr, %idx;",
        "ld.global.u32 %off, [%ptr];",
    ]
    for i in range(n):
        body.append(f"ld.global.u32 %a{i}, [%ptr+{1024*(i+1)}];")
    body += ["mov.u32 %rd, tile;", "shr.u32 %tmp, %thread, 6;",
             "mad.lo.u32 %rd, %tmp, 4096, %rd;",
             "add.u32 %wr, %rd, 2048;", "add.u32 %addr, %rd, %off;",
             "st.shared.v4.u32 [%addr], {%x0,%x1,%x2,%x3};",
             "bar.sync 0;", "mov.u32 %q, 0;", "LOOP:"]
    for i in range(n):
        body += [f"add.u32 %addr, %rd, %a{i};",
                 "ld.shared.v4.u32 {%x0,%x1,%x2,%x3}, [%addr];"]
        if i==0:
            for k in range(4):
                body.append(f"shl.b32 %s{k}, %x{k}, 1;" if n%2==0 else f"mov.u32 %s{k}, %x{k};")
        else:
            for k in range(4):
                body.append(f"add.u32 %s{k}, %s{k}, %x{k};")
    body += ["add.u32 %addr, %wr, %off;",
             "st.shared.v4.u32 [%addr], {%s0,%s1,%s2,%s3};",
             "bar.sync 0;", "mov.u32 %tmp, %rd;", "mov.u32 %rd, %wr;", "mov.u32 %wr, %tmp;",
             "add.u32 %q, %q, 1;", "setp.lt.u32 %more, %q, %count;", "@%more bra LOOP;",
             "st.global.v4.u32 [%out], {%s0,%s1,%s2,%s3};", "ret;", "}"]
    return name,"\n".join(body)


def program():
    return "\n\n".join([".version 7.0",".target sm_75",".address_size 64",entry(6)[1],entry(15)[1]])


def permutations(family):
    # The offset avoids singling out the all-zero input as a fixed point.
    result=[[v^((13*i+7)%64) for row in phases(6,B) for v in row]
            for i,B in enumerate(patterns(family,3))]
    assert all(sorted(row)==list(range(64)) for row in result)
    return result


def offsets(P,method):
    return [16*physical(method,x) for v in [list(range(64)),*P] for x in v*4]


def reference(P,raw,steps):
    """Host calculation with the logical matrix only, no physical mapping."""
    n=len(P)
    w=[2 if n%2==0 and i==0 else 1 for i in range(n)]
    all_out={k:[] for k in steps}
    for start in range(0,len(raw),256):
        X=raw[start:start+256]
        for j in range(1,max(steps)+1):
            Y=[0]*256
            for weight,order in zip(w,P):
                for pos,source in enumerate(order):
                    for lane in range(4):
                        Y[4*pos+lane]+=weight*X[4*source+lane]
            X=[v&0xffffffff for v in Y]
            if j in all_out:
                all_out[j]+=X
    return all_out


class RecurrenceDriver(Driver):
    def launch(self,fun,inp,data,out,repeats,blocks):
        reps=U32(repeats)
        params=(Ptr*4)(*[C.addressof(v) for v in (inp,data,out,reps)])
        self.call("cuEventRecord",self.start,None)
        self.call("cuLaunchKernel",fun,blocks,1,1,256,1,1,0,None,params,None)
        self.call("cuEventRecord",self.stop,None)
        self.call("cuEventSynchronize",self.stop)
        delta=C.c_float()
        self.call("cuEventElapsedTime",C.byref(delta),self.start,self.stop)
        return delta.value*1000


def run(args):
    payload_seed=4070901
    data_rng=random.Random(payload_seed)
    scheduler=random.Random(args.seed)
    experiments={fam:permutations(fam) for fam in ("six","balanced","control")}
    first=[data_rng.getrandbits(32) for _ in range(1024)]
    refs={name:reference(P,first,LENGTHS) for name,P in experiments.items()}
    if args.cpu:
        for name,tags in refs.items():
            assert all(len(set(v))>1000 for v in tags.values())
            print(name,{steps:hex(sum(v)&0xffffffff) for steps,v in tags.items()})
        return
    report=dict(utc=datetime.now(timezone.utc).isoformat(),seed=args.seed,
                payload_seed=payload_seed,rounds=args.rounds if args.measure else 0,
                events_us=0,cases={},before=probe())
    d=RecurrenceDriver()
    try:
        blocks=d.prop(16)*8
        report.update(blocks=blocks,threads=256,sm=10*d.prop(75)+d.prop(76))
        d.build(program())
        data=d.upload(first+[data_rng.getrandbits(32) for _ in range(1024*(blocks-1))])
        out=d.alloc(4096*blocks)
        total=0
        cases={}
        for family,P in experiments.items():
            fun,attrs=d.func(entry(len(P))[0])
            tables={m:d.upload(offsets(P,m)) for m in METHODS}
            for loops in LENGTHS:
                key=f"{family}/{loops}"
                report["cases"][key]=dict(accesses=len(P),steps=loops,attributes=attrs,
                                           variants={m:{"us":[]} for m in METHODS})
                cases[key]={}
                for method,inp in tables.items():
                    total+=d.launch(fun,inp,data,out,loops,1)
                    d.verify(out,refs[family][loops],1)
                    cases[key][method]=(fun,inp,data,out,loops,blocks)
        report["verified_variants"]=sum(len(x) for x in cases.values())
        if args.measure:
            for it in range(args.rounds+2):
                keys=list(cases)
                scheduler.shuffle(keys)
                for k in keys:
                    order=list(METHODS)
                    scheduler.shuffle(order)
                    for method in order:
                        elapsed=d.launch(*cases[k][method])
                        total+=elapsed
                        if it>=2:
                            report["cases"][k]["variants"][method]["us"].append(elapsed)
                    if total>2_000_000:
                        raise RuntimeError("two-second cumulative CUDA event budget exceeded")
                time.sleep(.015)
            for case in report["cases"].values():
                V=case["variants"]
                for m,stats in V.items():
                    stats["median_us"]=median(stats["us"])
                    ratios=[a/b for a,b in zip(V["identity"]["us"],stats["us"])]
                    stats["median_ratio"]=median(ratios)
                    stats["wins"]=sum(x>1 for x in ratios)
        report["events_us"]=total
    finally:
        d.close()
    report["after"]=probe()
    if args.json:
        args.json.write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")
    print("validated",report["verified_variants"],"variants; cumulative event time",
          round(report["events_us"]/1000,2),"ms")
    print(report["before"]);print(report["after"])
    if args.measure:
        for k,v in report["cases"].items():
            print(k,{m:round(row["median_ratio"],3) for m,row in v["variants"].items()})


if __name__=="__main__":
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument("--measure",action="store_true")
    args.add_argument("--rounds",type=int,choices=range(5,42),default=21)
    args.add_argument("--cpu",action="store_true",help="run the logical reference alone")
    args.add_argument("--seed",type=int,default=433119)
    args.add_argument("--json",type=Path)
    run(args.parse_args())
