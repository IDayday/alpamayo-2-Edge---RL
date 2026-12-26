set -eu
umask 077
export CUDA_VISIBLE_DEVICES=$1
if [ "$1" = "-" ];then export CUDA_VISIBLE_DEVICES="";fi
shift
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 POLARS_MAX_THREADS=1 ARROW_DEFAULT_MEMORY_POOL=system RAYON_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export FEATURES=$Y/features
case "$(hostname)" in *-worker-6-*|*-worker-7-*) export EMBED_CACHE="$WORKER_EMBED_CACHE";; esac
case $1 in
  trunk)
     cd "$P"
     source tree100_env.sh
     export CUDA_VISIBLE_DEVICES="" PYTHONPATH="$CODE:$R/rc102/teacher/plugin:$PYTHONPATH"
     shift
     exec python -u "$CODE/trunk.py" "$@";;
  train) shift; exec bash "$P/env.sh" -m torch.distributed.run --standalone --nproc_per_node=2 "$CODE/train.py" "$@";;
  *) mode=$1; shift; exec bash "$P/env.sh" "$CODE/$mode.py" "$@";;
esac
