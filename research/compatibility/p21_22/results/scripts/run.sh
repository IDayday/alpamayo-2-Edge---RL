#!/usr/bin/env bash
set -eu
source "$O/env"
cd "$CODE"
case "${1:-all}" in
 capture) python capture_start.py;exec python -u gate_watch.py;;
 prepare) exec python prepare_sync.py;;
 train) python prepare_sync.py;exec python dispatch_train.py all;;
 evaluate|observe) exec python -u control.py all;;
 export) exec python export.py;;
 all)
  python capture_start.py
  python prepare_sync.py
  python dispatch_train.py all
  python -u gate_watch.py & gate=$!
  python -u control.py all
  wait "$gate"
  python export.py;;
 resume) shift;exec bash "$CODE/worker.sh" "$@";;
 *) exit 2;;
esac
