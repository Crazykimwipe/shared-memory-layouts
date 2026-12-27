"""Deterministic small exact checks and independent bank-load enumeration.

Run 'python -B verify_layout.py'. No GPU or external packages are required.
"""
import itertools
import json
import random
from collections import Counter

import bank_layout as bl
from mixed_widths import apply, construct, dot, impossible_family, threshold

rng=random.Random(290611)
SEED=290611


def tuples(n,d):
    expected=1
    den=1
    for j in range(d):
        expected*=2**n-2**j
        den*=2**d-2**j
    actual=list(bl.spaces(n,d))
    assert len(actual)==expected//den
    assert len({tuple(sorted(U)) for _,U in actual})==len(actual)
    return actual


def test_small_flags():
    """Universal comparison on all 8! permutations, without a linear premise."""
    entries=[(b,B) for b in (1,2) for B,U in tuples(3,b)]
    comparisons=[]
    for b,B in entries:
        comparisons.append([(x,y,(1<<b)-1) for S in bl.phases(3,B)
                            for x,y in itertools.combinations(S,2)])
    possible=[False]*(1<<len(entries))
    for perm in itertools.permutations(range(8)):
        mask=sum(1<<i for i,pairs in enumerate(comparisons)
                 if all((perm[x]^perm[y])&m for x,y,m in pairs))
        possible[mask]=True
    maximal=sum(possible)
    for j in range(len(possible)-1,-1,-1):
        if possible[j]:
            for i in range(len(entries)):
                possible[j & ~(1<<i)]=True
    status={}
    for count in range(1,6):
        for ids in itertools.combinations_with_replacement(range(len(entries)),count):
            widths=tuple(entries[i][0] for i in ids)
            if widths not in status:
                status[widths]=True
            mask=sum(1<<i for i in set(ids))
            status[widths]&=possible[mask]
    assert all(v==(threshold(3,w) is None) for w,v in status.items())
    return dict(permutations=40320,distinct_masks=maximal,profiles=len(status))


def test_mixed():
    passing=failed=0
    for n in range(2,9):
        for count in range(1,6):
            for widths in itertools.combinations_with_replacement(range(1,n+1),count):
                r=threshold(n,widths)
                if r is None:
                    F=[]
                    for b in widths:
                        order=list(range(1,1<<n));rng.shuffle(order)
                        B=bl.complete(n,(),order)[:b-rng.randrange(0,2)]
                        F.append((b,B))
                    rows=construct(n,F)
                    assert len(set(bl.span(rows)))==1<<n
                    for b,B in F:
                        assert len({apply(rows,x)%(1<<b) for x in bl.span(B)})==1<<len(B)
                    passing+=1
                else:
                    F=impossible_family(n,widths)
                    assert [b for b,B in F]==list(widths)
                    assert all(len(set(bl.span(B)))==1<<b for b,B in F)
                    for v in range(0,1<<n,1<<(r-1)):
                        assert any(b>=r and all(not dot(x,v) for x in B) for b,B in F)
                    failed+=1
    example=impossible_family(5,[3,3,4,4])
    rows=[1,2,4,16,8]
    cost=[]
    for b,B in example:
        counts=Counter(apply(rows,x)%(1<<b) for x in bl.span(B))
        cost.append(sum(k*(k-1) for k in counts.values())//(1<<b))
    assert cost==[0,1,0,0]
    return dict(constructed=passing,obstructions=failed,example_costs=cost)


def independent_classes():
    S=bl.safe_differences()
    E=set(range(1,64))-S
    through_zero=[]

    def go(A,T):
        if len(A)==8:
            through_zero.append(A)
            return
        for x in T:
            T2=[v for v in T if v>x and (v^x) in E]
            if len(A)+1+len(T2)>=8:
                go(A+[x],T2)

    go([0],sorted(E))
    assert len(through_zero)==8
    cells={sum(1<<(v^t) for v in A) for A in through_zero for t in range(64)}
    assert len(cells)==64
    lists=[[c for c in cells if c>>x&1] for x in range(64)]

    def partitions(left):
        if not left:
            return 1
        x=(left&-left).bit_length()-1
        return sum(partitions(left^c) for c in lists[x] if c&left==c)

    total=partitions((1<<64)-1)
    assert total==240
    return dict(through_zero=len(through_zero),classes=len(cells),partitions=total)


def model_check():
    S=bl.safe_differences()
    assert len(S)==35
    output={}
    for name in ("six","balanced","all","control"):
        P=bl.patterns(name,3)
        hist=Counter({v:0 for v in S})
        for B in P:
            hist.update(bl.span(B)[1:])
        opt=bl.linear_optimum(6,P)
        assert opt["cost"]==min(hist.values())
        assert opt["count"]==1395
        assert sum(hist.values())==7*len(P)
        assert opt["cost"]=={"six":1,"balanced":3,"all":6,"control":0}[name]
        if name!="control":
            assert all(hist.values())
        if name in ("balanced","all"):
            assert len(set(hist.values()))==1
        P8=bl.patterns(name,5)
        opt8=bl.linear_optimum(8,P8)
        assert opt8["count"]==97155 and opt8["cost"]==opt["cost"]
        assert opt8["permutation"]==list(range(256))
        base=bl.metrics(8,P8,list(range(256)))
        quad=bl.metrics(8,P8,[bl.swizzle(x) for x in range(256)])
        assert quad["worst"]==1 and base["phase_sum"]-quad["phase_sum"]==8*opt["cost"]
        # Word-by-word independent simulation of four adjacent words per lane.
        for B in P:
            for lane8 in bl.phases(6,B):
                assert len({(4*bl.swizzle(chunk,3)+off)%32 for chunk in lane8 for off in range(4)})==32
        output[name]=dict(cost=opt["cost"],linear_min_count=opt["histogram"][opt["cost"]],
                          linear_min_count_scalar=opt8["histogram"][opt["cost"]],
                          incidence_histogram=dict(sorted(Counter(hist.values()).items())),
                          padding=[bl.metrics(6,P,[x+d*(x>>3) for x in range(64)])["phase_sum"]
                                   for d in range(8)])
    return output


def clique_solution(n,P):
    """Independent exponential oracle via a clique of seven allowed differences."""
    E={v for v,c in enumerate(bl.mass_vector(n,P)) if v and c==0}

    def go(S,k):
        if not k:
            return True
        if len(S)<k:
            return False
        return any(go([v for v in S if v>x and x^v in E],k-1) for x in S)
    return go(sorted(E),7)


def test_synthesis():
    counts=Counter()
    for n,number in [(4,55),(5,55),(6,65)]:
        spaces=[B for B,U in tuples(n,n-3)]
        for _ in range(number):
            F=rng.sample(spaces,rng.randint(1,min(14,len(spaces))))
            result=bl.synthesize(n,F)
            counts[result["kind"]]+=1
            assert (result["kind"]!="impossible")==clique_solution(n,F)
    # GL-conjugates in the minimal model and the scalar lift.
    for n,reps in [(6,36),(7,6),(8,4)]:
        for _ in range(reps):
            choices=list(range(1,1<<n));rng.shuffle(choices)
            T=bl.span(bl.complete(n,(),choices))
            F=[[T[x] for x in B] for B in bl.patterns("six",n-3)]
            rng.shuffle(F)
            result=bl.synthesize(n,F)
            assert result["kind"]=="quadratic"
            counts[result["kind"]]+=1
    # No common low-bit factor. Include independent extensions of a
    # single base plane so that every direction outside W is forbidden.
    F=[tuple(B)+(64,128) for B in bl.SIX]
    F.extend([(1,2,4,64^s,128) for s in range(8,64,8)])
    F.extend([(1,2,4,64,128^s) for s in range(8,64,8)])
    assert set.intersection(*(set(bl.span(B)) for B in F))=={0}
    result=bl.synthesize(8,F)
    assert result["kind"]=="quadratic"
    counts[result["kind"]]+=1
    # An affinely independent eight-point transversal of a lifted family.
    coord=bl.invert_basis(tuple((s<<3)^bl.h(s) for s in range(1,7)))
    F=[tuple(coord[v] for v in B)+(127,) for B in bl.SIX]
    A=(0,)+bl.axes(7)
    assert all({u^v for u,v in itertools.combinations(A,2)}.isdisjoint(bl.span(B)) for B in F)
    assert bl.synthesize(7,F)["kind"]=="quadratic"
    counts["quadratic"]+=1
    return dict(counts)


if __name__=="__main__":
    result=dict(seed=SEED,small=test_small_flags(),mixed=test_mixed(),
                classes=independent_classes(),model=model_check(),solver=test_synthesis())
    print(json.dumps(result,indent=2))
