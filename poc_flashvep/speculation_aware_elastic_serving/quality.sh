#!/usr/bin/env bash
set -euo pipefail

server=${PDSD_SERVER_ROOT:-$(realpath ..)}
root=${PDSD_RUN_ROOT:-"$server/h200_spec_elastic_runs"}
resources="$server/h200_composability_runs"
longbench="$server/h200_eada_runs/longbench"
view=$(mktemp -d /tmp/sd-elastic-quality.XXXXXX)
trap 'rm -rf -- "$view"' EXIT

ln -s "$resources/workloads" "$view/workloads"
ln -s "$resources/datasets" "$view/datasets"
for mode in dp pd; do
    for config in ar:0 eagle3:3 dflash:15; do
        IFS=: read -r method width <<< "$config"
        source="$root/heldout-dense-$mode-$method-k$width"
        if [[ -f "$source/state/complete.json" ]]; then
            ln -s "$source" "$view/dense-$mode-$method-natural"
        fi
    done
done

"$server/mllm_epd_runtime_env/bin/python" -m poc_flashvep.pd_sd_composability_discovery.quality \
    --root "$view" --model "$server/h200_resource_pd_runs/models/qwen3-8b" \
    --source "$longbench/qwen_128.json" --metrics "$longbench/scorer/official/metrics.py" \
    --metrics-deps "$longbench/scorer/deps" --out "$root/task-quality.json"
