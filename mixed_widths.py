"""Mixed bank widths: universal feasibility and deterministic certificates.

A pattern is (b, D), for the low b layout bits and an independent binary
basis D of dimension at most b. A failed width test asserts that some family
is impossible. It makes no negative assertion about any specific family.
"""
from __future__ import annotations

from bank_layout import axes, span


def threshold(n,widths):
    if n < 1 or any(type(b) is not int or not 1 <= b <= n for b in widths):
        raise ValueError("widths must be between one and n")
    active = [b for b in widths if b<n]
    for r in sorted(set(active)):
        # Clear denominators by multiplying all weights by 2**(n-r).
        rem = [b for b in active if b>=r]
        rem.remove(r)
        if sum(1<<(n-1-b) for b in rem) >= 1<<(n-r):
            return r
    return None


def impossible_family(n,widths):
    """Construct a saturated obstruction with the given failed widths."""
    r=threshold(n,widths)
    if r is None:
        raise ValueError("widths pass for every family")
    B=[axes(b) for b in widths]
    ids=sorted((j for j,b in enumerate(widths) if r<=b<n),key=widths.__getitem__)
    first=ids.pop(0)
    assert widths[first]==r  # the zero first-coordinate hyperplane
    pos=0
    for j in ids:
        length=widths[j]-r+1
        if pos==1<<(n-r):
            break
        # Prefix bits are consumed in order from the most significant.
        step=1<<(n-r-length)
        assert pos%step==0
        prefix=pos//step
        B[j]=axes(r-1)+tuple((1<<(r+k)) | (((prefix>>(length-1-k))&1)<<(r-1))
                            for k in range(length))
        pos+=step
    assert pos==1<<(n-r)
    return list(zip(widths,B))


def dot(x,y):
    return (x&y).bit_count()&1


def affine_count(n, equations):
    """Number of x satisfying dot(x,mask)==bit for every equation."""
    rows={}
    for mask,bit in equations:
        while mask:
            pivot=mask&-mask
            if pivot not in rows:
                rows[pivot]=mask,bit
                break
            v,c=rows[pivot]
            mask^=v
            bit^=c
        if not mask and bit:
            return 0
    return 1<<(n-len(rows))


def stay_outside(n,spaces):
    """Greedy conditional expectation, binary coordinate by coordinate."""
    events=[[(v,0) for v in B] for B in sorted(spaces,key=len)]
    A=events[0]

    def acceptable(fix):
        count=affine_count(n,fix)-affine_count(n,fix+A)
        if not count:
            return False
        total=0
        for B in events[1:]:
            total+=affine_count(n,fix+B)-affine_count(n,fix+A+B)
            if total>=count:
                return False
        return True

    fixed=[]
    if not acceptable(fixed):
        raise ValueError("conditional-expectation guarantee is unavailable")
    for mask in axes(n):
        fixed.append((mask,0))
        if not acceptable(fixed):
            fixed[-1]=(mask,1)
    x=sum(mask*c for mask,c in fixed)
    assert all(any(dot(x,v) for v in B) for B in spaces)
    return x


def restrict(B,row):
    pivot=next((v for v in B if dot(row,v)),None)
    if pivot is None:
        return B
    return tuple(v ^ (pivot if dot(row,v) else 0) for v in B if v!=pivot)


def construct(n,patterns):
    """In the guaranteed regime return independent masks, low bit first."""
    if threshold(n,[b for b,B in patterns]) is not None:
        raise ValueError("cannot conclude universal feasibility from these widths")
    for b,B in patterns:
        if len(B)>b or any(v<=0 or v>=1<<n for v in B):
            raise ValueError("dimension or mask out of bounds")
        if affine_count(n,[(v,0) for v in B])!=1<<(n-len(B)):
            raise ValueError("dependent input directions")
    pending=[(b,tuple(B)) for b,B in patterns if b<n]
    H=axes(n)
    rows=[]
    for j in range(1,n+1):
        tight=[B for b,B in pending if len(B)==b-j+1]
        row=stay_outside(n,tight) if tight else H[0]&-H[0]
        rows.append(row)
        H=restrict(H,row)
        assert len(H)==n-j
        pending=[(b,restrict(B,row)) for b,B in pending]
        assert all(len(B)<=b-j for b,B in pending)
        pending=[(b,B) for b,B in pending if b>j]
    return rows


def apply(rows,x):
    return sum(dot(row,x)<<i for i,row in enumerate(rows))


if __name__=="__main__":
    n=5
    for widths in [[3,4,4],[3,3,4,4]]:
        r=threshold(n,widths)
        print("widths",widths,"first failed width",r)
        if r is not None:
            print("impossible case",impossible_family(n,widths))
    family=[(3,(1,2,8)),(4,(1,2,12,16)),(4,(1,2,12,20))]
    rows=construct(n,family)
    assert all(len({apply(rows,x)% (1<<b) for x in span(B)})==1<<len(B)
               for b,B in family)
    print("solved family",family,"low-to-high output rows",rows)
