"""Offline checker for a 1 KiB tile. Input offsets are bytes from an aligned base.

An operation lists addresses in consecutive lane order. Every group of
128/item_bytes lanes is a phase. Groups must have distinct aligned offsets.
Use --example cyclic --dump to see the input interchange format. A result
with status 'unresolved' concerns the searched layouts only.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from bank_layout import (axes, complete, cuda_function, invert_basis, linear_optimum,
                         patterns, phases, spaces, span, synthesize)
from orbit import powers


def demo(name):
    if name=="cyclic":
        ops=[[16*(v^((13*i+7)%64)) for v in L] for i,L in enumerate(powers())]
        return dict(item_bytes=16,operations=ops)
    if name=="partial":
        # Two passes over 32 vector items in the lower half of the tile.
        # The second half uses identical phases translated by 32 items.
        op0=list(range(64))
        op1=[32*h+16*r+8*t+4*(off^(r&t))+z
             for h in range(2) for r in range(2) for off in range(2)
             for t in range(2) for z in range(4)]
        return dict(item_bytes=16,operations=[[16*z for z in row] for row in [op0,op1]])
    if name in ("scalar","six","control"):
        b=5 if name=="scalar" else 3
        k=128>>b
        P=patterns("control" if name=="control" else "six",b)
        return dict(item_bytes=k,operations=[[k*x for row in phases(b+3,B) for x in row] for B in P])
    raise ValueError("unknown example")


def parse(spec):
    k=spec["item_bytes"]
    if type(k) is not int or k not in (4,16):
        raise ValueError("item_bytes must be 4 or 16")
    size=128//k
    ops=spec["operations"]
    if not isinstance(ops,list) or not ops:
        raise ValueError("need a nonempty list of operations")
    groups=[]
    for op in ops:
        if not isinstance(op,list) or not op or len(op)%size:
            raise ValueError("each operation must contain one or more full phases")
        if any(type(x) is not int or x<0 or x>=1024 or x%k for x in op):
            raise ValueError("offset outside the aligned 1 KiB tile")
        rows=[[x//k for x in op[i:i+size]] for i in range(0,len(op),size)]
        if any(len(set(G))!=size for G in rows):
            raise ValueError("broadcast or duplicate address in a phase")
        groups.append(rows)
    return size.bit_length()-1,groups


def row_xor(groups):
    """All row XOR masks on the vector tile. Row zero is fixed by symmetry."""
    bad=[[set() for _ in range(8)] for _ in range(8)]
    for group in groups:
        for a in group:
            for b in group:
                if (a>>3)!=(b>>3):
                    bad[a>>3][b>>3].add((a^b)&7)
    choices={0:0}
    def search():
        if len(choices)==8:
            return [choices[i] for i in range(8)]
        candidates=[]
        for i in range(1,8):
            if i in choices:
                continue
            vals=[v for v in range(8)
                  if all((v^w) not in bad[i][j] for j,w in choices.items())]
            candidates.append((len(vals),i,vals))
        _,i,vals=min(candidates)
        for v in vals:
            choices[i]=v
            out=search()
            if out is not None:
                return out
            del choices[i]
        return None
    return search()


def analyze(spec):
    b,ops=parse(spec)
    n=b+3
    all_groups=[g for op in ops for g in op]
    by_basis=defaultdict(set)
    affine=[]
    forbidden=set()
    for g in all_groups:
        forbidden.update(x^y for x in g for y in g if x!=y)
        D=sorted(x^g[0] for x in g)
        B=complete(n,(),D)
        if len(B)==b:
            affine.append(B)
            by_basis[B].add(tuple(sorted(g)))
    affine_only=len(affine)==len(all_groups)
    full=affine_only and all(len(v)==8 for v in by_basis.values())
    def summary(layout):
        return [sum(max(Counter(layout[x]% (1<<b) for x in g).values()) for g in op)
                for op in ops]
    ID=list(range(1<<n))
    status=dict(tile_bytes=1024,item_bytes=spec["item_bytes"],phases=len(all_groups),
                affine_phases=len(affine),complete_patterns=full,
                identity_by_operation=summary(ID))
    chosen=None
    if affine_only:
        opt=linear_optimum(n,affine)
        status["minimum_linear_peak_sum"]=opt["cost"]+len(all_groups)
        if not opt["cost"]:
            chosen=dict(kind="linear",basis=opt["basis"],permutation=opt["permutation"])
        elif full:
            chosen=synthesize(n,list(by_basis))
    else:
        # Avoid the differences literally present in the provided groups.
        for K,U in spaces(n,3):
            if not forbidden.intersection(U):
                B=complete(n,K)[3:]+K
                chosen=dict(kind="linear",basis=B,permutation=invert_basis(B))
                break
    if chosen is None:
        status["affine_conflict_free"]=False
        if b==3:
            masks=row_xor(all_groups)
            status["row_xor_conflict_free"]=masks is not None
            if masks is not None:
                chosen=dict(kind="row_xor",masks=masks,permutation=[x^masks[x>>3] for x in ID])
    if chosen is None:
        status["status"]="unresolved"
        return status
    status.update(chosen)
    status["status"]=("proved_infeasible" if chosen["kind"]=="impossible" else "solved")
    if "permutation" in chosen:
        P=chosen["permutation"]
        assert sorted(P)==ID
        status["result_by_operation"]=summary(P)
        assert sum(status["result_by_operation"])==len(all_groups)
        status["affine_conflict_free"]=chosen["kind"]=="linear"
    return status


def source(result):
    n=6 if result["item_bytes"]==16 else 8
    if result["status"]!="solved":
        raise ValueError("no solved layout")
    if result["kind"]!="row_xor":
        return cuda_function(n,result)
    word=sum(m<<(4*i) for i,m in enumerate(result["masks"]))
    return ("#ifdef __CUDACC__\n__host__ __device__\n#endif\n"
            "static inline unsigned bank_address(unsigned x) {\n"
            f"    return x ^ ((0x{word:08x}u >> (4u*(x >> 3))) & 7u);\n"
            "}")


def check():
    expected={"cyclic":("quadratic",144),"six":("quadratic",56),
              "scalar":("quadratic",56),"partial":("row_xor",20),
              "control":("linear",48)}
    for name,(kind,score) in expected.items():
        r=analyze(demo(name))
        assert r["kind"]==kind and r["minimum_linear_peak_sum"]==score,(name,r)
        assert "bank_address" in source(r)
    spec=dict(item_bytes=16,operations=[[16*x for x in [0,1,2,3,4,5,6,15]]])
    assert not analyze(spec)["complete_patterns"]
    for invalid in [[0]*8, list(range(8)), [1024+16*i for i in range(8)], [0]]:
        try:
            analyze(dict(item_bytes=16,operations=[invalid]))
            raise AssertionError("invalid case accepted")
        except ValueError:
            pass
    print("PASS five layout examples, one non-affine group and four invalid inputs")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--example",choices=["cyclic","six","scalar","partial","control"],default="cyclic")
    p.add_argument("--input",type=Path)
    p.add_argument("--dump",action="store_true")
    p.add_argument("--table",action="store_true")
    p.add_argument("--cuda",action="store_true")
    p.add_argument("--check",action="store_true")
    a=p.parse_args()
    if a.check:
        check()
    else:
        spec=demo(a.example) if not a.input else json.loads(a.input.read_text(encoding="utf-8-sig"))
        if a.dump:
            print(json.dumps(spec))
        else:
            r=analyze(spec)
            if a.cuda:
                print(source(r))
            else:
                if not a.table:
                    r.pop("permutation",None)
                print(json.dumps(r,indent=2))
