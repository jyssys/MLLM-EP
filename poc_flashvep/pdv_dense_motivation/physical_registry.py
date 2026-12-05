"""Export only qualified physical captures without combining unmatched GPU windows."""

import argparse
import json
from pathlib import Path

from ..pd_tts_salience_workload_reduction.serve import sha


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    inventory=[]
    physical=[]
    for path in sorted(a.root.glob("profile_*/profile_summary.json")):
        x=json.loads(path.read_text())
        record=dict(source=str(path.relative_to(a.root)),source_sha256=sha(path),
                    evidence=x["evidence"],qualified=x["qualified"],cohort=x["n"],
                    roles=list(x["role_stats"]),observer=x["observer"],clock_window_s=x["interval_s"],
                    basis=x.get("kernel_data_scope"))
        inventory.append(record)
        if not x["qualified"] or x.get("fixed_replay") or x.get("native_eager_control"):
            # Exact-work and eager controls stay in the inventory. Their
            # kernel times do not replace ordinary Native live execution.
            continue
        ordinary={"p","d","v"}==set(x["role_stats"]) and not x.get("selected_role")
        for role,v in x["role_stats"].items():
            group=path.parent.name.removeprefix("profile_").replace("_"," ")
            physical.append(dict(record,label=f"{group} / {'PD' if role=='agg' else role.upper()}",
                                 value=v["gpu_s_per_offered"],kernel_active_s=v["active_s"],
                                 phase_share=v["service_demand_share"] if ordinary else None,
                                 cross_role_reference=ordinary))
    a.out.mkdir(parents=True,exist_ok=True)
    for suffix,data in (("profile_inventory",inventory),("physical_figure_values",physical)):
        with (a.out/(suffix+".json")).open("x") as f:
            json.dump(data,f,indent=2,allow_nan=False)


if __name__=="__main__":
    main()
