"""Native verification-policy and no-learned-verifier controls."""

from collections import Counter

from ..pd_tts_salience_workload_reduction.quality import canonical_math
from ..pdv_capacity_aware_placement import online
from ..pdv_dense_motivation import run as dense
from ..pdv_feedback_aware_placement import run as native, verifiers
from . import think_contract


class StudySearch(dense.DenseSearch):
    def choose(self,lanes,ordinal,affinity=None):
        if self.a.verifier_routing=="pool" and lanes and all(l["role"]=="v" for l in lanes):
            affinity=None
        return super().choose(lanes,ordinal,affinity)

    async def search(self,row,out,ordinal):
        if not self.a.self_consistency:
            return await super().search(row,out,ordinal)
        root=dict(id="root",ids=[],text="",group="arrival",finished=False)
        out["search_algorithm"]="self_consistency"
        found=await self.generation(row,root,n=self.a.width,seed=row["seed"],out=out,
            name="g0",round_id=0,step=False,parents=["arrival"],ordinal=ordinal)
        raw=[native.final_answer(c["text"],self.a.thinking) for c in found]
        labels=[canonical_math(x) if x is not None else None for x in raw]
        votes=Counter(x for x in labels if x is not None)
        winner=max(range(len(found)),key=lambda j:votes[labels[j]])
        out["self_consistency_votes"]=dict(votes)
        return found[winner],found,"g0"


def parser():
    p=online.parser()
    # The semantic Beam loop already accepts longer groups; the inherited
    # CLI limited the historical experiment to intervals 1, 2 and 4.
    for action in p._actions:
        if action.dest=="verify_every":
            action.choices=(1,2,4,8)
    p.add_argument("--self-consistency",action="store_true")
    p.add_argument("--think-mode",choices=think_contract.MODES)
    p.add_argument("--verifier-routing",choices=("affinity","pool"),default="affinity")
    return p


def main():
    p=parser()
    a=p.parse_args()
    if a.self_consistency and (a.algorithm!="bon" or a.terminal_every or a.bon_fraction):
        p.error("Keep candidate sampling and budget fixed for terminal self-consistency.")
    if a.think_mode and (a.verifier!="think" or a.think_mode.endswith("forced")!=a.think_forced_decision):
        p.error("The declared verifier mode must match the Native completion contract.")
    if a.warm_open_loop and a.warm<24:
        p.error("Use at least 24 representative warm-up requests for this load intervention.")
    dense.DenseSearch=StudySearch
    verifiers.verify_other=think_contract.verify
    native.parser,native.serve=parser,online.serve
    native.main()


if __name__=="__main__":
    main()
