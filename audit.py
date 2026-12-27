"""Offline audit of the address tables, read and store counts, and timing comparisons.

No CUDA call is made. Tables are regenerated from source. The logs contain
metadata, not snapshots of device memory. This script cannot verify a given
GPU launch after the fact.
"""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import random
from statistics import median

import bank_layout
import cuda_bench
import orbit_bench
import recurrence
import summarize
import vector_bench

ROOT = Path(__file__).resolve().parent


def read(name):
    return json.loads((ROOT/(name+".json")).read_text(encoding="utf-8"))


def direct_maps():
    # Form each T^i x + c_i by multiplying bit coordinates directly.
    columns = [2,13,41,24,8,34]
    x = list(range(64))
    out = []
    for i in range(15):
        out.append([v ^ ((13*i+7) % 64) for v in x])
        y = []
        for v in x:
            w = 0
            for j, col in enumerate(columns):
                if v & (1 << j):
                    w ^= col
            y.append(w)
        x = y
    assert x == list(range(64))
    return out


def table_check(raw):
    maps, metadata, configs = orbit_bench.prepared()
    assert direct_maps() == maps
    assert list(metadata) == list(raw)
    duplicates = defaultdict(list)
    for name, table, owners in configs:
        # Compare all model fields stored in the timing log.
        for k,v in metadata[name].items():
            if k != "us":
                assert json.loads(json.dumps(v)) == raw[name][k], (name,k)
        assert len(table) == 16*256
        assert all(0 <= x < 2048 and x % 16 == 0 for x in table)
        assert sorted(owners) == list(range(64))
        duplicates[tuple(table), tuple(owners)].append(name)
        # Recover the physical address of each logical index from the stores.
        physical = dict(zip(owners,table[:64]))
        assert len(set(physical.values())) == 64
        peaks = []
        for i,order in enumerate([list(range(64)),*maps]):
            accesses = table[256*i:256*(i+1)]
            assert accesses == 4*[physical[order[x]] for x in owners]
            groups = [accesses[a:a+8] for a in range(0,64,8)]
            # One 16-byte access covers four consecutive 32-bit banks.
            loads = [Counter((x//4+j) % 32 for x in group for j in range(4))
                     for group in groups]
            peaks.append(sum(max(c.values()) for c in loads))
        assert sum(peaks[1:]) == 120 + 8*raw[name]["read_excess"]
        assert peaks[0] == 8 + 8*raw[name]["write_excess_mean"]
    return dict(entries=len(configs),distinct_owner_and_table=len(duplicates),
                duplicate_groups=[v for v in duplicates.values() if len(v)>1],
                offsets_checked=sum(len(table) for _,table,_ in configs))


def verify_companions(reports):
    """Check all companion cases, including the scalar and negative controls."""
    traces=Counter()
    for name in ["rtx4070tis","vector4070tis","audit_a","audit_b"]:
        data = reports[name]
        scalar = name == "rtx4070tis"
        bench = cuda_bench if scalar else vector_bench
        b = 5 if scalar else 3
        size = 128 >> b
        tile = 1024 // size
        for key,group in data["cases"].items():
            family,mode = key.split("/")
            moving = mode=="moving"
            directions = bank_layout.patterns(family,b)
            logical = [[x for p in bank_layout.phases(b+3,B) for x in p] for B in directions]
            assert group["accesses"] == len(logical)
            assert group["loops"] == ((768 if len(logical)==6 else 320) if scalar
                                      else (192 if len(logical)==6 else 80))
            rows = bench.logical_rows(directions) if scalar else bench.rows_of(directions)
            assert rows == [row * (256//tile) for row in logical]
            for kind,v in group["variants"].items():
                assert v["ptx"] == bench.entry(len(rows),kind if moving else "fixed")[0]
                assert v["attributes"]["static_shared_bytes"] == (2048 if scalar else 8192)
                perm = [bench.physical(kind,x) for x in range(tile)]
                assert len(set(perm)) == tile and min(perm) >= 0 and max(perm) < 2*tile
                assert v["model"] == bank_layout.metrics(b+3,directions,perm)
                table = bench.tables(rows,kind,moving) if scalar else bench.table(rows,kind,moving)
                assert table[:256] == [size * perm[x%tile] for x in range(256)]
                assert table[256:] == [x if moving else size*perm[x] for row in rows for x in row]
                traces[name]+=1
    data=reports["recurrence4070tis"]
    for key,group in data["cases"].items():
        family,steps = key.split("/")
        maps=recurrence.permutations(family)
        assert int(steps)==group["steps"] and len(maps)==group["accesses"]
        assert group["attributes"]=={"static_shared_bytes":16384,"local_bytes":0,
                                      "registers":56 if len(maps)==6 else 71}
        for kind in group["variants"]:
            table=recurrence.offsets(maps,kind)
            stores=table[:64]
            assert len(set(stores))==64 and all(0<=x<2048 and x%16==0 for x in stores)
            assert table==[stores[x] for row in [list(range(64)),*maps] for x in row*4]
            traces["recurrence4070tis"]+=1
    assert sum(traces.values())==180
    return dict(traces)


def fingerprints(reports):
    """Give position-sensitive digests of CPU reference words in logical order."""
    output={}
    for name, families in [("recurrence4070tis",["six","balanced","control"]),
                           ("orbit4070tis",["cyclic"])]:
        rng=random.Random(reports[name]["payload_seed"])
        data=[rng.getrandbits(32) for _ in range(1024)]
        for family in families:
            if family=="cyclic":
                P=direct_maps()
                steps=[128]
            else:
                P=recurrence.permutations(family)
                steps=recurrence.LENGTHS
            for n,words in recurrence.reference(P,data,steps).items():
                buf=b"".join(w.to_bytes(4,"little") for w in words)
                output[f"{family}/{n}"]=sha256(buf).hexdigest()
    assert len(set(output.values()))==len(output)==10
    return output


def quantitative():
    reports = {name:read(name) for name in summarize.LOGS}
    rows = [r for name in reports for r in summarize.rows(ROOT/(name+".json"))]
    assert (len(rows),sum(r["rounds"] for r in rows)) == (314,5254)
    for info in reports.values():
        assert all(x[-1].startswith("NVIDIA GeForce RTX 4070 Ti SUPER, 610.88,")
                   for x in [info["before"],info["after"]])
        assert info["events_us"] >= sum(sum(v["us"]) for group in info["cases"].values()
                                       for v in group["variants"].values())
    group=reports["orbit4070tis"]["cases"]["cyclic/128"]
    assert (group["steps"],group["accesses"]) == (128,15)
    assert group["attributes"] == {"registers":71,"local_bytes":0,"static_shared_bytes":16384}
    V = group["variants"]
    audit = table_check(V)
    cols = ["identity","fixed_","moving_","pad","xor","linear_lut","quadratic","nonlinear_owner"]
    sections = {p:[n for n in V if n.startswith(p)] for p in cols}
    assert [len(v) for v in sections.values()] == [1,70,52,7,1,1,1,1]
    assert sorted(sum(sections.values(),[])) == sorted(V)
    groups = {}
    for name,subset in sections.items():
        times = [median(V[n]["us"]) for n in subset]
        groups[name] = dict(count=len(times), best_us=round(min(times),3),
                            median_us=round(median(times),3))
    # Exploratory check. The fastest alternative may change at every round.
    Q = V["quadratic"]["us"]
    out = {}
    for tag,labels in (("identity",["identity"]),("other_owner",["nonlinear_owner"]),
                       ("affine_collections",["fixed_","moving_"]),("all_other",cols[:6])):
        subset = [name for p in labels for name in sections[p]]
        best = [min(z) for z in zip(*(V[n]["us"] for n in subset))]
        ratios = [a/b for a,b in zip(best,Q)]
        out[tag] = dict(count=len(subset), rounds=len(Q), quadratic_wins=sum(z>1 for z in ratios),
                        ties=sum(z==1 for z in ratios), minimum_ratio=round(min(ratios),6),
                        median_ratio=round(median(ratios),6),maximum_ratio=round(max(ratios),6),
                        ratios=[round(z,6) for z in ratios])
    return dict(table_checks=audit,companion_checks=verify_companions(reports),
                logical_cpu_sha256=fingerprints(reports),cyclic_medians=groups,paired_ratios=out)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Audit requires assertions. Disable -O and PYTHONOPTIMIZE.")
    print(json.dumps(quantitative(),indent=2))
