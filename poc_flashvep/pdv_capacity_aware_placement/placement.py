"""Enumerate hybrid native placements without treating a TP rank as a worker."""

from collections import Counter
from dataclasses import dataclass


ROLES = ("p","d","v")
TEMPLATES = (
    ("T0",("pdv",)), ("T1",("pd","v")), ("T2",("p","dv")),
    ("T3",("pv","d")), ("T4",("p","d","v")),
)
LAYOUT_ROLES = {r for _,seq in TEMPLATES for r in seq}
GIB = 2**30


@dataclass(frozen=True)
class Placement:
    slots: tuple[str,...]
    gen_tp: int = 1
    v_tp: int = 1

    @property
    def template(self):
        return next((t for t,rs in TEMPLATES if set(rs)==set(self.slots)),"CONTROL")

    @property
    def key(self):
        given = set(self.slots)
        rank = next((rs for _,rs in TEMPLATES if set(rs)==given),tuple(sorted(given)))
        order = [r for r in rank for _ in range(self.slots.count(r))]
        return "/".join(order)+f":g{self.gen_tp}v{self.v_tp}"

    @property
    def budget(self):
        return len(self.slots)

    def rank_ids(self, role):
        return tuple(i for i,r in enumerate(self.slots) if role in r)

    def native_groups(self, devices=None):
        """Match the grouping in the pinned Native TP launcher."""
        devices = tuple(range(self.budget)) if devices is None else tuple(devices)
        if len(devices)!=self.budget or len(set(devices))!=self.budget:
            raise ValueError("One distinct physical device is required per slot.")
        if self.gen_tp<1 or self.v_tp<1:
            raise ValueError("TP degree must be positive.")
        roles = {
            "agg":tuple(i for i,r in enumerate(self.slots) if "pd" in r),
            "p":tuple(i for i,r in enumerate(self.slots) if "p" in r and "d" not in r),
            "d":tuple(i for i,r in enumerate(self.slots) if "d" in r and "p" not in r),
            "v":self.rank_ids("v"),
        }
        groups={}
        for role, idx in roles.items():
            tp=self.v_tp if role=="v" else self.gen_tp
            if len(idx)%tp:
                raise ValueError(f"{role} pool cannot be grouped into TP{tp}.")
            groups[role]=[list(devices[j] for j in idx[i:i+tp]) for i in range(0,len(idx),tp)]
        return groups

    def worker_counts(self):
        groups=self.native_groups()
        return {"p":len(groups["p"])+len(groups["agg"]),
                "d":len(groups["d"])+len(groups["agg"]),"v":len(groups["v"])}


def partitions(n,k):
    if k==1:
        if n>0:
            yield (n,)
        return
    for head in range(1,n-k+2):
        for tail in partitions(n-head,k-1):
            yield (head,*tail)


def enumerate_placements(budget, tp_pairs=((1,1),)):
    if budget not in (2,3,4,6,8):
        raise ValueError("Choose 2, 3, 4, 6, or 8 physical GPUs.")
    for _,roles in TEMPLATES:
        for nums in partitions(budget,len(roles)):
            slots=tuple(role for role,num in zip(roles,nums,strict=True) for _ in range(num))
            for gp,vp in tp_pairs:
                yield Placement(slots,gp,vp)


def explain_memory(placement, *, gpu_bytes, gen_weight_bytes, verifier_weight_bytes,
                   gen_kv_bytes, verifier_kv_bytes, gen_reserve_gib=3., verifier_reserve_gib=2.):
    """Prune only structural overcommit or invalid grouping before bring-up."""
    try:
        groups=placement.native_groups()
    except ValueError as error:
        return dict(status="TP_GROUP_INFEASIBLE",reason=str(error),devices=[])
    rows=[]
    for i,r in enumerate(placement.slots):
        has_g=bool(set(r)&{"p","d"})
        has_v="v" in r
        # Explicit KV budget is per worker GPU. Do not divide it by TP degree.
        resident=(gen_weight_bytes/placement.gen_tp+gen_kv_bytes if has_g else 0)+(
            verifier_weight_bytes/placement.v_tp+verifier_kv_bytes if has_v else 0)
        margin=GIB*((gen_reserve_gib if has_g else 0.)+(verifier_reserve_gib if has_v else 0.))
        rows.append(dict(slot=i,roles=r,structural_gib=resident/GIB,capacity_gib=gpu_bytes/GIB,
                         estimated_with_reserve_gib=(resident+margin)/GIB))
    impossible=any(x["structural_gib"]>x["capacity_gib"] for x in rows)
    marginal=any(x["estimated_with_reserve_gib"]>x["capacity_gib"] for x in rows)
    verdict="MEMORY_INFEASIBLE" if impossible else "MEMORY_UNCERTAIN" if marginal else "STRUCTURALLY_FEASIBLE"
    return dict(status=verdict,devices=rows,groups=groups,
                reason="Weight shard bytes plus explicit KV are a lower-bound screen. "
                       "The reserve does not establish native startup or activation fit.")


def from_measurement(row):
    return Placement(tuple(row["layout"]),row.get("gen_tp",1),row.get("verifier_tp",1))


def physical_assignment(placement, gpu_ids):
    groups=placement.native_groups(gpu_ids)
    return dict(gpus=list(gpu_ids),slot_roles=list(placement.slots),native_worker_groups=groups,
                workers={k:len(v) for k,v in groups.items()})


def ratios(placement):
    return dict(Counter(placement.slots))
