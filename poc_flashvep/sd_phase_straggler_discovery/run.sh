#!/usr/bin/env bash
set -euo pipefail

here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
export FIXED_K_DRIVER_ROOT=$(cd -- "$here/../.." && pwd -P)
export FIXED_K_BOUNDARY_SERVER=${PHASE_SERVER:-$(dirname -- "$FIXED_K_DRIVER_ROOT")}
export PDSD_RUN_ROOT=${PHASE_RUN_ROOT:-"$FIXED_K_BOUNDARY_SERVER/h200_sd_phase_straggler_runs"}
exec bash "$here/../fixed_k_sd_crossover_boundary/campaign.sh" run "$@"
