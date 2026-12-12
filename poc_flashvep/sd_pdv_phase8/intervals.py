"""Half-open intervals in host-clock nanoseconds."""


def union(rows):
    merged=[]
    for a,b in sorted((int(a),int(b)) for a,b in rows if b>a):
        if merged and a<=merged[-1][1]:
            merged[-1]=(merged[-1][0],max(merged[-1][1],b))
        else:
            merged.append((a,b))
    return merged


def duration(rows):
    return sum(b-a for a,b in rows)


def intersect(left,right):
    i=j=0
    out=[]
    while i<len(left) and j<len(right):
        a,b=left[i]
        c,d=right[j]
        if max(a,c)<min(b,d):
            out.append((max(a,c),min(b,d)))
        if b<=d:
            i+=1
        else:
            j+=1
    return out


def subtract(left,right):
    # Both operands are sorted, disjoint interval unions.
    j=0
    out=[]
    for a,b in left:
        while j<len(right) and right[j][1]<=a:
            j+=1
        k=j
        while k<len(right) and right[k][0]<b:
            c,d=right[k]
            if c>a:
                out.append((a,c))
            a=max(a,d)
            if a>=b:
                break
            k+=1
        if a<b:
            out.append((a,b))
    return out


def partition(blocks, classes):
    remaining=blocks
    result={}
    for name,rows in classes:
        result[name]=duration(intersect(remaining,rows))
        remaining=subtract(remaining,rows)
    result["unresolved"]=duration(remaining)
    if sum(result.values())!=duration(blocks):
        raise ValueError("Partition does not conserve elapsed time.")
    return result
