"""Run the terminal Native API control without changing frozen quality jobs."""

from collections import Counter

from ..pdv_feedback_aware_placement import run as native,verifiers
from ..pdv_dense_motivation import run as dense
from ..pd_tts_salience_workload_reduction.quality import canonical_math
from . import api_contract,run


class ApiSearch(run.StudySearch):
    async def search(self,row,out,ordinal):
        if not self.a.weighted_vote:
            return await super().search(row,out,ordinal)
        root=dict(id="root",ids=[],text="",group="arrival",finished=False)
        out["search_algorithm"]="verifier_weighted_bon"
        g=await self.generation(row,root,n=self.a.width,seed=row["seed"],out=out,name="g0",
            round_id=0,step=False,parents=["arrival"],ordinal=ordinal)
        values=await self.verification(row,g,out,"v0",0,ordinal,False)
        raw=[native.final_answer(c["text"],self.a.thinking) for c in g]
        labels=[canonical_math(x) if x is not None else None for x in raw]
        votes=Counter()
        for label,v in zip(labels,values,strict=True):
            if label is not None and v>=0:
                votes[label]+=v
        if votes:
            picked=max(votes,key=votes.get)
            winner=max((j for j,k in enumerate(labels) if k==picked),key=values.__getitem__)
        else:
            winner=max(range(len(g)),key=values.__getitem__)
        out["weighted_vote"]=dict(votes)
        return g[winner],g,"v0"


def parser():
    p=run.parser()
    p.add_argument("--api-terminal-stop",action="store_true")
    p.add_argument("--weighted-vote",action="store_true")
    return p


def main():
    p=parser()
    a=p.parse_args()
    if a.algorithm!="bon" or a.self_consistency or a.terminal_every or a.bon_fraction or a.verifier!="think":
        p.error("The published API boundary control uses terminal verifier-scored BoN only.")
    if a.api_terminal_stop and not a.think_forced_decision:
        p.error("Record the choice-token decision as a separate verification stage.")
    dense.DenseSearch=ApiSearch
    verifiers.verify_other=api_contract.verify
    native.parser,native.serve=parser,run.online.serve
    native.main()


if __name__=="__main__":
    main()
