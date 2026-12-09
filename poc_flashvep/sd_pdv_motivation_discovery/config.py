"""Pinned sources and comparable serving settings."""

from pathlib import Path


HUB = Path("/home/esjung/.cache/huggingface/hub")
TARGET_REPO = ("Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218")
DRAFTS = {
    "draft_model": ("Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca"),
    "eagle3": ("AngelSlim/Qwen3-8B_eagle3", "9629dfce7a4a10564dd48d3e5485c3976095653c"),
    "dflash": ("z-lab/Qwen3-8B-DFlash-b16", "9b41424b7109f9c5413454f481b09a82b85333f4"),
}
DEFAULT_K = {"ar": 0, "draft_model": 5, "eagle3": 5, "dflash": 15}
ALLOWED_K = {
    "ar": {0}, "draft_model": {1, 3, 5, 8, 12},
    "eagle3": {1, 3, 5, 7, 8}, "dflash": {7, 15},
}
WORKLOADS = {
    "w1": (16384, 128, 2.0), "w2": (8192, 256, 3.0),
    "w3": (4096, 256, 4.0), "w4": (1024, 512, 4.0),
    "w5": (1024, 1024, 3.0), "w6": (None, None, 4.0),
}
MODEL_ALIAS = "qwen3-8b-sd-pdv"
SLO = {"ttft_ms": 5000, "tpot_ms": 33, "burst_gap_ms": 150,
       "e2e_fixed_s_slack": 5}


def snapshot(source, kind="models"):
    repo, revision = source
    return HUB / (kind + "--" + repo.replace("/", "--")) / "snapshots" / revision
