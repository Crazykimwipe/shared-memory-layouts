"""One compiled data-bearing kernel, a collection of input index tables.

For each assignment R of logical output sites to lanes the global data are
stored in the corresponding contiguous order. This gives every assignment
a favorable interface, even when R is nonlinear. The setup is offline.
Run --cpu to check the designs without a device. Timings require --measure.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import random
from statistics import median
import time

from bank_layout import span, complete, invert_basis
from cuda_bench import probe
from vector_bench import physical
from recurrence import RecurrenceDriver, entry, program, reference
from orbit import H, certificate, subspaces, powers, orbits, profile, cost


def conjugate(K):
    B=complete(6,K)
    return invert_basis(B[3:]+B[:3])


def cases():
    L=powers()
    cycles=list(orbits(L))
    B=list(subspaces())
    Kps=[(k,profile(k,cycles)) for k in B]
    ID=list(range(64))
    low=(1,2,4)
    lowp=profile(low,cycles)
    lanes=[(u%8)*8+(u//8^H[u%8]) for u in range(64)]
    for name in ["identity","quadratic","linear_lut","xor",*(f"pad{i}" for i in range(1,8))]:
        yield name, ID, [physical(name,u) for u in ID], {}
    yield "nonlinear_owner", lanes, [(u%8)*8+u//8 for u in ID], {}
    for k,kp in Kps:
        if cost(lowp,kp,cycles)==3:
            yield "fixed_"+"_".join(map(str,k)), ID, conjugate(k), dict(kernel=k)
    # One assignment per distinct orbit-intersection profile, paired with
    # an optimal read kernel, minimizing write conflicts among ties.
    seen=set()
    for u in B:
        up=profile(u,cycles)
        if up in seen:
            continue
        seen.add(up)
        s=set(span(u)[1:])
        best,extra,k=min((cost(up,kp,cycles),len(s.intersection(span(k))),k) for k,kp in Kps)
        yield "moving_"+"_".join(map(str,u)), span(complete(6,u)), conjugate(k), dict(
            kernel=k,assignment=u,profile=up,best=best,write_excess=extra)
    assert len(seen)==52


def prepared():
    maps=[[v^((13*i+7)%64) for v in p] for i,p in enumerate(powers())]
    I=list(range(64))
    variants={}
    conf=[]
    for name,R,f,metadata in cases():
        assert sorted(R)==I and len(set(f))==64 and min(f)>=0 and max(f)<128
        rows=[[f[p[x]] for x in R] for p in [I,*maps]]
        def loads(row):
            return [max(Counter(x%8 for x in row[h:h+8]).values()) for h in range(0,64,8)]
        costs=[sum(loads(row))-8 for row in rows]
        meta=dict(read_excess=sum(costs[1:])/8,write_excess_mean=costs[0]/8,**metadata)
        if name.startswith("fixed_"):
            assert meta["read_excess"]==3
        elif name.startswith("moving_"):
            assert meta["read_excess"]==metadata["best"]
            assert meta["write_excess_mean"]==metadata["write_excess"]
        elif name in ("quadratic","nonlinear_owner"):
            assert meta["read_excess"]==meta["write_excess_mean"]==0
        elif name=="identity":
            assert meta["read_excess"]==3
        variants[name]=dict(**meta,us=[])
        table=[16*x for row in rows for x in row*4]
        conf.append((name,table,R))
    assert len(variants)==len(conf)==134
    return maps,variants,conf


def reorder(data,R):
    return [data[k+4*x+j] for k in range(0,len(data),256) for x in R for j in range(4)]


def shared_input_program():
    # One 4 KiB global payload, arranged contiguously for each assignment.
    # Every CTA reads these same four tiles, writes to its own output region.
    original = "add.u64 %in, %in, %disp;"
    replacement = "mul.wide.u32 %ptr, %thread, 16;\nadd.u64 %in, %in, %ptr;"
    text = program()
    assert text.count(original)==2
    return text.replace(original,replacement)


def run(args):
    proof=certificate()
    maps,variants,conf=prepared()
    payload_seed=44121
    data_rng=random.Random(payload_seed)
    scheduler=random.Random(args.seed)
    first=[data_rng.getrandbits(32) for _ in range(1024)]
    steps=128
    ref=reference(maps,first,[steps])[steps]
    assert len(set(ref))>1000
    if args.cpu:
        print("logical checksum",hex(sum(ref)&0xffffffff),"variants",len(variants))
        print("costs",dict(Counter((v["read_excess"],v["write_excess_mean"])
                       for v in variants.values())))
        return
    report=dict(utc=datetime.now(timezone.utc).isoformat(),seed=args.seed,
                payload_seed=payload_seed,rounds=args.rounds if args.measure else 0,
                events_us=0,cases={},before=probe(),certificate=proof)
    d=RecurrenceDriver()
    try:
        blocks=d.prop(16)*8
        report.update(blocks=blocks,threads=256,sm=10*d.prop(75)+d.prop(76))
        d.build(shared_input_program())
        fun,attrs=d.func(entry(len(maps))[0])
        out=d.alloc(4096*blocks)
        pending={}
        total=0
        for name,table,R in conf:
            inp=d.upload(table)
            data=d.upload(reorder(first,R))
            total+=d.launch(fun,inp,data,out,steps,2)
            d.verify(out,reorder(ref,R),2)
            pending[name]=(fun,inp,data,out,steps,blocks)
        report["verified_variants"]=len(pending)
        report["cases"]["cyclic/128"]=dict(steps=steps,accesses=len(maps),attributes=attrs,variants=variants)
        if args.measure:
            for it in range(args.rounds+2):
                order=list(pending)
                scheduler.shuffle(order)
                for name in order:
                    elapsed=d.launch(*pending[name])
                    total+=elapsed
                    if it>=2:
                        variants[name]["us"].append(elapsed)
                    if total>1_500_000:
                        raise RuntimeError("1.5 second cumulative event limit reached")
                time.sleep(.015)
            for stats in variants.values():
                stats["median_us"]=median(stats["us"])
                ratios=[a/b for a,b in zip(variants["identity"]["us"],stats["us"])]
                stats["median_ratio"]=median(ratios)
                stats["wins"]=sum(x>1 for x in ratios)
        report["events_us"]=total
    finally:
        d.close()
    report["after"]=probe()
    if args.json:
        args.json.write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")
    print("validated",report["verified_variants"],"variants, cumulative event time",
          round(report["events_us"]/1000,2),"ms")
    print(report["before"])
    print(report["after"])
    if args.measure:
        for name in ["identity","quadratic","nonlinear_owner","linear_lut","pad4","fixed_","moving_"]:
            sub=[s["median_us"] for k,s in variants.items() if k.startswith(name)]
            print(name,len(sub),*(round(a,3) for a in (min(sub),median(sub),max(sub))))


if __name__=="__main__":
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument("--measure",action="store_true")
    args.add_argument("--rounds",type=int,choices=range(5,22),default=11)
    args.add_argument("--cpu",action="store_true")
    args.add_argument("--seed",type=int,default=831941)
    args.add_argument("--json",type=Path)
    run(args.parse_args())
