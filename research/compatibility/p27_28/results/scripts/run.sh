#!/usr/bin/env bash
set -eu
source "$O/env"
cd "$CODE"
case "${1:-all}" in
 prepare) exec python prepare_sync.py;;
 train) python prepare_sync.py;exec python dispatch_train.py all;;
 evaluate|observe) exec python -u control.py "${2:-all}";;
 export) exec python export.py;;
 export-stage) exec python export_stage.py "$2";;
 all)
  python prepare_sync.py
  python dispatch_train.py all
  python -u control.py all
  python export.py;;
 resume) shift;exec bash "$CODE/worker.sh" "$@";;
 *) exit 2;;
esac
