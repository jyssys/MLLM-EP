"""Time sandboxed post-inference judging separately on the coding workload."""

from time import monotonic

from . import run


class CodingSearch(run.DenseSearch):
    async def request(self, *args):
        row=await super().request(*args)
        if row["status"]=="OK":
            # The parent marks done before calling the offline judge.
            row["post_inference_judge_wall_ms"]=1000*(monotonic()-row["done"])
        return row


if __name__=="__main__":
    run.DenseSearch=CodingSearch
    run.main()
