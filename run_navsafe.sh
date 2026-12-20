#!/usr/bin/env bash
set -euo pipefail
gpu=$1
port=$2
root=$3
: "${WE_MODEL:?Local Alpamayo 2 Edge checkpoint}"
: "${NAVSAFE_ROOT:?NavSafe checkout}"
: "${NAVSAFE_DATA_ROOT:?NavSafe snapshot root}"
: "${EDGE_SOCKET:?The resident policy must be running}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export NUREC_GRPC_ASSET_CACHE="$root/asset_cache" NAVSAFE_RENDERER=existing NUREC_GRPC_HOST=127.0.0.1 NUREC_GRPC_PORT="$port" NAVSAFE_GPU="$gpu"
export NAVSAFE_OUT_ROOT="$root/results" NAVSAFE_TOKENS="$root/tokens.txt" NAVSAFE_EDITS=auto NAVSAFE_EVAL_SEED=0
export NAVSAFE_SHARD=0/1 NAVSAFE_RETRIES=1 NAVSAFE_FORCE=0 NAVSAFE_ENABLE_VIS=0 NAVSAFE_ASSET_MOUNT="$NAVSAFE_DATA_ROOT" NAVSAFE_REPLAN_RATE=5
unset NAVSAFE_VLA_GPU NAVSAFE_DRY_RUN NAVSAFE_BUNDLES
exec bash "$NAVSAFE_ROOT/navsafe/benchmark/eval/run_full_benchmark.sh" "$RCSD_POLICY" "$WE_MODEL"
