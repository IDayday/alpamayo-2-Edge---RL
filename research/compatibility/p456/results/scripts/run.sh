set -eu
umask 077
export CODE="$(cd "$(dirname "$0")" && pwd)"
export R="$(cd "$CODE"/../../../../.. && pwd)"
export FEATURES=$Y/features
if [[ "${USE_RC_CACHE:-0}" == 1 ]]; then export EMBED_CACHE=${RC_CACHE:?}; fi
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES="$1"
mode=$2
shift 2
case "$mode" in
  train) exec bash "$P/env.sh" -m torch.distributed.run --standalone --nproc_per_node=2 "$CODE/train.py" "$@" ;;
  *) exec bash "$P/env.sh" "$CODE/$mode.py" "$@" ;;
esac
