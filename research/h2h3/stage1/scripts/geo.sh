set -eu
source "$OFF/../navsafe_runtime/navsafe_env.sh"
export PYTHONPATH="$CODE:$OFF" PY123D_RECENTER=1 NUPLAN_MAP_VERSION=nuplan-maps-v1.0 NAVSAFE_EDITS=auto CUDA_VISIBLE_DEVICES='' PYTHONNOUSERSITE=1
if test -n "${EVAL_VENV:-}"; then export PATH="$EVAL_VENV/bin:$PATH"; fi
exec python -u "$CODE/geo_capture.py" "$@"
