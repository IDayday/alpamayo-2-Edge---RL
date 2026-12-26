#!/usr/bin/env bash
set -eu
source "$O/env"
# Keep the shell entry immutable while the public implementation is updated.
if [ "${P2728_ENTRY_COPY:-}" != "$O" ];then
  mkdir -p "$O/entries"
  entry="$O/entries/run_${BASHPID}.sh"
  cp -- "$CODE/run.sh" "$entry"
  export P2728_ENTRY_COPY="$O"
  exec bash "$entry" "$@"
fi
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
