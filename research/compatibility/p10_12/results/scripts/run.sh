#!/usr/bin/env bash
set -eu
source "$O/env"
cd "$CODE"
wait_tags() {
 for tag in "$@";do
   while [ ! -f "$O/logs/$tag.rc" ];do sleep 5;done
   [ "$(cat "$O/logs/$tag.rc")" = 0 ] || return 1
 done
}
case "${1:-all}" in
 p10) bash dispatch.sh patch;bash roll.sh;bash blocks.sh;wait_tags patch p10_25100 p10_25400;;
 p11a|p11b|p11c) bash dispatch.sh train "$1";wait_tags "${1}_1222240" "${1}_1222241";;
 p12a) if [ ! -f "$O/logs/p12.pid" ];then bash send.sh 35e0 p12 - p12;fi;wait_tags p12;;
 export) python export.py;;
 all)
    bash dispatch.sh patch
    bash dispatch.sh train
    bash roll.sh
    bash blocks.sh
    bash dispatch.sh dense
    (bash dispatch.sh fm) & fm=$!
    if [ ! -f "$O/logs/p12.pid" ];then bash send.sh 35e0 p12 - p12;fi
    rc=0
    wait_tags patch p10_25100 p10_25400 p11_25200 p11_25300 p12 || rc=1
    for stage in p11a p11b p11c;do wait_tags "${stage}_1222240" "${stage}_1222241" || rc=1;done
    for g in {0..7};do wait_tags dense$g || rc=1;done
    wait "$fm" || rc=1
    if [ "$rc" = 0 ];then python export.py;fi
    exit "$rc";;
esac
