#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
: "${NAVSAFE_ROOT:?NavSafe checkout}"
: "${NAVSAFE_DATA_ROOT:?NavSafe snapshot root}"
: "${WE_MODEL:?Alpamayo 2 Edge checkpoint}"
if [[ -z "${RCSD_RENDERER:-}" ]]; then
  : "${NRE_BIN:?NuRec executable or set RCSD_RENDERER to a custom launcher}"
fi
export PYTHONPATH="$NAVSAFE_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export RCSD_CONFIG=${RCSD_CONFIG:-$here/configs/default.json}
world=$(python -c 'import json,sys;print(json.load(open(sys.argv[1]))["world"])' "$RCSD_CONFIG")
exec python -m torch.distributed.run --standalone --nproc_per_node="$world" "$here/rcsd_online.py" "${1:-runs/rcsd}"
