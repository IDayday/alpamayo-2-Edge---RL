#!/usr/bin/env bash
set -eu
source "$O/env"
cd "$CODE"
if [ ! -f "$O/root_probes.json" ];then python root_cache.py;fi
case "${1:-all}" in
 p17a) stage=P17a;;p17b) stage=P17b;;p18a) stage=P18a;;p18b) stage=P18b;;all) stage=all;;
 export) exec python export.py;;*) exit 2;;
esac
if [ "$stage" = all ];then python dispatch_train.py;else python dispatch_train.py "$stage";fi
python -u control.py "$stage"
python export.py
