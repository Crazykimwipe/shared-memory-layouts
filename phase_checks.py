"""Selected phases, full-instruction partitions and alternate assignments."""
from collections import Counter
import json

from bank_layout import axes, complete, patterns, spaces, span
from recurrence import permutations


def isolated(b):
    n=b+2
    x,y,r=1<<(b-1),1<<b,1<<(b+1)
    U=axes(b-1)
    A=span(U+(x,))
    B=span(U+(y,))
    C=[v^r for v in span(U+(x^y,))]
    # First instruction reads rows. Second instruction varies its
    # direction between the lower and upper halves of the tile.
    rows=[[p^z for p in A] for z in (0,y,r,y^r)]
    second=[B,[p^x for p in B],C,[p^x for p in C]]
    bank=lambda z:(z^(x if z&y and not z&r else 0)) % (1<<b)
    # Explicitly test the alternative algebraic formula as well.
    assert all(bank(z)==(z ^ x*bool(z&y) ^ x*bool(z&y)*bool(z&r)) % (1<<b)
               for z in range(1<<n))
    for instruction in [rows,second]:
        assert sorted(p for phase in instruction for p in phase)==list(range(1<<n))
        assert all(len(set(map(bank,phase)))==1<<b for phase in instruction)
    best3,best8=99,99
    for _,K in spaces(n,2):
        w=[len(set(K).intersection(phase)) for phase in [A,B,[p^r for p in C]]]
        best3=min(best3,sum(w))
        best8=min(best8,4*w[0]+2*w[1]+2*w[2])
    assert best3==4 and best8==10
    return dict(b=b,three_cost_linear=best3,two_instruction_linear=best8,
                three_cost_quadratic=3,two_instruction_quadratic=8)


def reassign(family):
    P=permutations(family)
    # Every output may have a different owner under an invertible
    # affine map. A read P_i(R(u)) has direction L_i U for each U.
    direct=[[v^p[0] for v in p] for p in P]
    assert all(p[0]==0 and span([p[z] for z in axes(6)])==p for p in direct)
    pool=[(B,set(U[1:])) for B,U in spaces(6,3)]
    counts=Counter()
    example=None
    for basis,U in pool:
        mass=[0]*64
        for v in U:
            mass[v]+=1  # include the output store
            for p in direct:
                mass[p[v]]+=1
        best=900
        for K,S in pool:
            cost=sum(mass[x] for x in S)
            if cost<best:
                best=cost
                if not best:
                    if example is None:
                        example=dict(assignment=basis,kernel=K)
                    break
        counts[best]+=1
    assert counts[0]=={"six":1292,"balanced":556}[family]
    return dict(histogram=dict(sorted(counts.items())),example=example)


if __name__=="__main__":
    print(json.dumps(dict(isolated=[isolated(b) for b in range(1,6)],
                          reassign={name:reassign(name) for name in ("six","balanced")}),indent=2))
