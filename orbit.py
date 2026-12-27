"""Check an order-15 family against all affine lane assignments and layouts.

This is a standalone finite certificate. Only the Python standard library
is needed. Vectors are written as integers 0,...,63 with low bits first.
"""
from collections import Counter
from itertools import combinations
import json

T = (2,13,41,24,8,34)  # six columns in binary coordinates
H = (0,0,0,4,0,2,1,7)


def span(B):
    out=[0]
    for c in B:
        out += [x ^ c for x in out]
    return out


def subspaces():
    # Greedily choose the smallest unused vector of a space as its next
    # basis direction. This is independent of the pivot implementation.
    for a,b,c in combinations(range(1,64),3):
        if a^b < b or min(a^c,b^c,a^b^c) < c:
            continue
        yield a,b,c


def powers():
    rows = [list(range(64))]
    t = span(T)
    assert sorted(t) == rows[0]
    for j in range(15):
        rows.append([t[x] for x in rows[-1]])
    assert rows.pop() == rows[0] and len(set(map(tuple,rows)))==15
    return rows


def orbits(rows):
    remaining=set(range(1,64))
    while remaining:
        x=min(remaining)
        orb=sorted({row[x] for row in rows})
        yield orb
        remaining.difference_update(orb)


def profile(B, cycles):
    S=set(span(B)[1:])
    return tuple(len(S.intersection(c)) for c in cycles)


def cost(u,k,cycles):
    return sum(a*b*(15//len(c)) for a,b,c in zip(u,k,cycles))


def bank(x):
    return x % 8 ^ H[x//8]


def certificate():
    L=powers()
    cycles=list(orbits(L))
    B=list(subspaces())
    assert len(B)==len({frozenset(span(b)) for b in B})==1395
    counts=Counter(profile(b,cycles) for b in B)
    assert len(counts)==52
    hist,best_hist=Counter(),Counter()
    for u,nu in counts.items():
        best=105
        for k,nk in counts.items():
            c=cost(u,k,cycles)
            hist[c]+=nu*nk
            best=min(best,c)
        best_hist[best]+=nu
    assert min(hist)==3 and sum(hist.values())==1395**2
    assert best_hist == {3:1290,5:90,9:15}
    # A single coset can be tested by literal labels. Verify all 120.
    all_rows=[[row[x]^((13*i+7)%64) for x in range(64)]
              for i,row in enumerate(L)]
    for row in all_rows:
        for t in range(0,64,8):
            assert len(set(map(bank,row[t:t+8])))==8
    for h in range(0,64,8):
        assert sum(max(Counter(x%8 for x in row[h:h+8]).values())-1
                   for row in all_rows)==3
    # No repeated direction space among these 15 maps. Verify they
    # are exactly the ruling through the low-coordinate three-space.
    D=[frozenset(row[:8]) for row in L]
    A={s*8+H[s] for s in range(8)}
    forbidden=set(range(64))-{a^b for a in A for b in A}
    assert len(forbidden)==35
    ruling=[frozenset(span(B0)) for B0 in B
            if set(span(B0)[1:])<=forbidden
            and len(set(span(B0)).intersection(range(8))) in (2,8)]
    assert set(D)==set(ruling) and len(set(D))==15
    # The alternative, nonlinear change of lane ownership paired with
    # the linear row/column swap also serves every phase without conflicts.
    R=[(u%8)*8+(u//8^H[u%8]) for u in range(64)]
    assert sorted(R)==list(range(64))
    for row in [list(range(64)),*all_rows]:
        assert all(len({row[R[j]]//8 for j in range(h,h+8)})==8
                   for h in range(0,64,8))
    return dict(columns=T,cycles=cycles,subspaces=len(B),profiles=len(counts),
                pairs=sum(hist.values()),excess=dict(sorted(hist.items())),
                best_by_owner=dict(sorted(best_hist.items())),
                nonlinear_excess=0,nonlinear_owner_excess=0,
                unique_linear_read_maps=len(set(map(tuple,L))),
                order=len(L))


if __name__ == '__main__':
    print(json.dumps(certificate(),indent=2))
