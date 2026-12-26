#!/usr/bin/env bash
set -eu
source "$O/env"
cd "$CODE"
case "${1:-all}" in
 prepare) exec python prepare_sync.py;;
 sources) exec bash worker.sh - sources;;
 train) python prepare_sync.py;exec python dispatch_train.py all;;
 evaluate|observe|capture) exec python -u control.py all;;
 export) exec python export.py;;
 all)
  if [ ! -f "$O/logs/sources.pid" ];then bash send.sh 35e0 sources - sources;fi
  python prepare_sync.py
  python dispatch_train.py all
  python -u control.py all
  python export.py;;
 resume) shift;exec bash "$CODE/worker.sh" "$@";;
 *) exit 2;;
esac
