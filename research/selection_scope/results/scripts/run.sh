#!/usr/bin/env bash
set -eu
source "$O/env"
if [ "${SELECTION_SCOPE_ENTRY_COPY:-}" != "$O" ];then
  mkdir -p "$O/entries"
  entry="$O/entries/run_${BASHPID}.sh"
  cp -- "$CODE/run.sh" "$entry"
  export SELECTION_SCOPE_ENTRY_COPY="$O"
  exec bash "$entry" "$@"
fi
cd "$CODE"
case "${1:-all}" in
 prepare) exec python prepare_sync.py;;
 export) shift;exec python export.py "${1:-all}";;
 resume) shift;exec bash "$CODE/worker.sh" "$@";;
 all)
  if [ ! -f "$O/prepared.json" ];then python prepare_sync.py;fi
  python -u control.py
  python export.py all;;
 *) exit 2;;
esac
