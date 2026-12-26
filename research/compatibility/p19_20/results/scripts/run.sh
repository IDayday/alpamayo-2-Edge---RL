#!/usr/bin/env bash
set -eu
source "$O/env"
cd "$CODE"
case "${1:-all}" in
 p19a) stage=P19a;;p19b) stage=P19b;;p20a) stage=P20a;;p20b) stage=P20b;;p20c) stage=P20c;;all) stage=all;;
 export) exec python export.py;;*) exit 2;;
esac
if [ ! -f "$O/prepared.json" ];then
 if [ ! -f "$O/logs/prepare.pid" ];then bash send.sh 35e0 prepare - prepare;fi
 python "$R/research/compatibility/p17_18/results/scripts/wait_tasks.py" prepare
fi
python dispatch_train.py "$stage"
python -u control.py "$stage"
python export.py
