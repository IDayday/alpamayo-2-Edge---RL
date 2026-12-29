set -eu
source "$NAV_ENV"
export DRIVERL_HOME="$P/rcsd/driverl_1221/DriveRL"
export PYTHONPATH="$DRIVERL_HOME/src:${H_NUPLAN_DEVKIT:-$P/../../../../nuplan-devkit}:${PYTHONPATH:-}"
cd "$P/.."
export PATH=$EDGE_RUNTIME/eval_venv/bin:$PATH
export EDGE_PYTHON="$EDGE"
export PYTHONPATH="$CODE:$G_TEACHER:$A_PLUGIN:${PYTHONPATH:-}"
export NUREC_GRPC_TIMEOUT_S=1800 NUREC_GRPC_ASSET_CACHE="$A_DEST/asset_cache"
export NAVSAFE_RENDERER=existing NUREC_GRPC_HOST=127.0.0.1 NUREC_GRPC_PORT="$1" NAVSAFE_GPU="$CUDA_VISIBLE_DEVICES"
export NAVSAFE_OUT="$A_DEST/results" NAVSAFE_EVAL_LOG="$A_DEST/eval.log" NAVSAFE_ENABLE_VIS=0 NAVSAFE_ASSET_MOUNT="$NAVSAFE_DATA_ROOT"
export NAVSAFE_CONTROLLER=lqr NAVSAFE_ROUTE_TIME_LIMIT_S=120 NAVSAFE_EVAL_FRAMES="${G_FRAMES:-1200}" NAVSAFE_TRAFFIC=semi_reactive NAVSAFE_REPLAN_RATE=5
unset NAVSAFE_DRY_RUN NAVSAFE_VLA_GPU
exec bash "$NAVSAFE_ROOT/navsafe/benchmark/eval/run_bundle_eval.sh" "$2" policy alpamayo2_edge_native "$WE_MODEL" --eval-seed 0 --recipe-dir "$NAVSAFE_ROOT/navsafe/benchmark/recipes/benchmark"
