#!/usr/bin/env bash
# One private NuRec service per environment. Replace with RCSD_RENDERER for a container launcher.
set -euo pipefail
[[ $1 == serve ]]
gpu=$2
port=$3
: "${NRE_BIN:?Path to the NuRec executable supporting serve-grpc}"
: "${NAVSAFE_DATA_ROOT:?NavSafe snapshot root}"
cache=${NAVSAFE_HARMONIZER_CACHE:-$HOME/.cache/navsafe/harmonizer}
mkdir -p "$cache"
export CUDA_VISIBLE_DEVICES="$gpu"
exec "$NRE_BIN" serve-grpc --host 127.0.0.1 --port "$port" \
  --enable-editing-actors --renderer default --cache-size 1 --enable-harmonizer \
  --harmonizer-cache "$cache" --artifact-glob "$NAVSAFE_DATA_ROOT/full_test/*/*.usdz"
