#!/usr/bin/env bash
# One explicitly requested phase. Regenerate the plan in scratch space and check resume identity.
set -euo pipefail
if (( $# < 4 )); then
  echo 'Usage: bash train_rc102.sh {fast360|warm|full|long} DATASET PARENT.pt OUTPUT [plan options]' >&2
  exit 2
fi
phase=$1
data=$(realpath "$2")
head=$(realpath "$3")
out=$(realpath -m "$4")
shift 4
case "$phase" in
  fast360) world=1 ;;
  warm|full|long) world=8 ;;
  *) echo 'Unknown RC102 phase' >&2; exit 2 ;;
esac
world=${RC102_WORLD:-$world}

export OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
here=$(cd "$(dirname "$0")" && pwd)
case "$*" in
  *--phase*|*--head*) echo 'Pass phase and parent as positional arguments' >&2; exit 2 ;;
esac
mkdir -p "$out"
scratch=$(mktemp -d "$out/.check.XXXXXXXX")
trap 'rm -f -- "$scratch/study.json"; rmdir -- "$scratch"' EXIT
# Resolve the optional --roster, --expanded and --config arguments in the caller's directory.
export PYTHONPATH="$here:$PYTHONPATH"
python -m rc102.plan "$data" "$scratch/study.json" --phase "$phase" --head "$head" "$@"
if [[ -e "$out/plan.json" ]]; then
  cmp "$out/plan.json" "$scratch/study.json"
else
  ln "$scratch/study.json" "$out/plan.json"
fi
if [[ ${RC102_PLAN_ONLY:-0} == 1 ]]; then
  echo "Plan verified, no training launched"
  exit 0
fi
: "${WE_MODEL:?Alpamayo 2 Edge base checkpoint}"
: "${NAVSAFE_ROOT:?NavSafe checkout}"
export PYTHONPATH="$NAVSAFE_ROOT${PYTHONPATH:+:$PYTHONPATH}"
cd "$here"
python -m torch.distributed.run --standalone --nproc_per_node="$world" \
  -m rc102.train "$data" "$out/plan.json" "$out" --head "$head"
