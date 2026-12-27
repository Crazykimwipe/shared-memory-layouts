"""Second finite proof of the modular-affine row lower bound.

The JavaScript program updates individual counters and undoes them. This
version uses immutable bit sets representing occupancy at each depth. It
enumerates lane group directions with a reduced basis, and forms all cosets
by linear basis completion. No GPU, third-party packages or prior logs.
"""
from collections import Counter
import json

from bank_layout import spaces, phases
from orbit import powers

ONE=sum(1<<(8*i) for i in range(120))
MAPS=[[(a*p+c)%8 for p in range(8)] for a in range(1,8,2) for c in range(8)]


def directions():
    maps=powers()
    result={}
    for B,U in spaces(6,3):
        signature=tuple(sorted(tuple(sorted(m[x] for x in U)) for m in maps))
        if signature not in result:
            result[signature]=[B,0]
        result[signature][1]+=1
    assert len(result)==97 and sum(n for _,n in result.values())==1395
    return list(result.values())


def lower(levels):
    excess=0
    for z in levels[1:]:
        z|=z>>4
        z|=z>>2
        z|=z>>1
        excess+=(z&ONE).bit_count()
    return excess


def search(B):
    requests=[[p[i] for i in row] for p in powers() for row in phases(6,B)]
    assert len(requests)==120
    # One row contributes at most one item to each phase-bank pair.
    # Store these pairs as the set bits of a 960-bit nonnegative integer.
    rows=[[] for _ in range(8)]
    for t,X in enumerate(requests):
        for x in X:
            rows[x//8].append((8*t,x%8))
    masks=[[sum(1<<(i+map_[p]) for i,p in row) for map_ in MAPS] for row in rows]
    assert all(m.bit_count()==120 for R in masks for m in R)
    order=[0]
    while len(order)<8:
        r=max((i for i in range(8) if i not in order),
              key=lambda i:sum(x//8 in order for phase,_ in rows[i] for x in requests[phase//8]))
        order.append(r)
    nodes=0
    cuts=[0]*8
    def descend(depth,levels):
        nonlocal nodes
        nodes+=1
        for m in masks[order[depth]][:(32 if depth else 1)]:
            updated=[levels[0]|m]
            updated.extend(b|(a&m) for a,b in zip(levels,levels[1:]))
            intersection=levels[-1]&m
            if intersection:
                updated.append(intersection)
            if lower(updated)>=24:
                cuts[depth]+=1
            elif depth<7:
                descend(depth+1,updated)
            else:
                raise AssertionError(("modular improvement found",B,order))
    descend(0,[0])
    assert sum(v*32**(7-i) for i,v in enumerate(cuts))==32**7
    return nodes,cuts


def verify():
    orbits=directions()
    totals=[0]*8
    count=0
    for B,_ in orbits:
        nodes,cuts=search(B)
        count+=nodes
        totals=[a+b for a,b in zip(totals,cuts)]
    return dict(orbits=len(orbits),orbit_sizes=dict(sorted(Counter(k for B,k in orbits).items())),
                vertices=count,cuts=totals,covered=len(orbits)*32**7,
                directions=sum(k for B,k in orbits),minimum_total=144)


if __name__=="__main__":
    print(json.dumps(verify(),indent=2))
