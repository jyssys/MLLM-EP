"""Fixed replay with matched candidate count and total verifier input tokens."""

from random import Random
from statistics import pstdev


def design(candidates,*,n=8,pairs=20,tolerance=.01,seed=789117):
    """Select length distributions from observed, unmodified token sequences."""
    rng=Random(seed)
    pool=sorted(candidates,key=lambda x:len(x[0]))
    if n<2 or n%2 or len(pool)<80:
        return None
    pivot=len(pool[int(.68*len(pool))][0])
    even=[v for v in pool if .94*pivot<=len(v[0])<=1.06*pivot]
    low=[v for v in pool if len(v[0])<.68*pivot]
    high=[v for v in pool if len(v[0])>1.32*pivot]
    if len(even)<n or min(len(low),len(high))<n//2:
        return None
    result=[]
    for _ in range(pairs):
        homogeneous=rng.sample(even,n)
        equal=sum(len(x[0]) for x in homogeneous)
        for i in range(3000):
            mixed=rng.sample(low,n//2)+rng.sample(high,n//2)
            total=sum(len(x[0]) for x in mixed)
            if abs(total/equal-1)<=tolerance:
                rng.shuffle(mixed)
                result.append(dict(uniform=homogeneous,heterogeneous=mixed,uniform_tokens=equal,mixed_tokens=total,
                    uniform_std=pstdev(len(x[0]) for x in homogeneous),
                    mixed_std=pstdev(len(x[0]) for x in mixed)))
                break
        else:
            return None
    return dict(seed=seed,pivot=pivot,groups=result,scope="FIXED_REPLAY_DESIGN",
                bounds=dict(abs_relative_sum_tolerance=tolerance,matches=len(result),candidates_per_group=n))
