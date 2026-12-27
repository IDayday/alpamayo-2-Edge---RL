set -eu
umask 077
export CUDA_VISIBLE_DEVICES=$1
shift
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 POLARS_MAX_THREADS=1 ARROW_DEFAULT_MEMORY_POOL=system RAYON_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export FEATURES="$Y/features"
mode=$1
shift
case $mode in
  factors)
    source "$NAV_ENV"
    export CUDA_VISIBLE_DEVICES="" MAP_PYTHON="$EDGE_RUNTIME/eval_venv/bin/python"
    exec bash "$P/env.sh" "$CODE/factor_inputs.py" "$@";;
  train) exec bash "$P/env.sh" -m torch.distributed.run --standalone --nproc_per_node=2 "$CODE/train.py" "$@";;
  *) exec bash "$P/env.sh" "$CODE/$mode.py" "$@";;
esac
