#!/usr/bin/env bash
set -eu
source "$O/env"
cd "$CODE"
wait_tags() {
 for tag in "$@";do
   while [ ! -f "$O/logs/$tag.rc" ];do sleep 5;done
   if [ "$(cat "$O/logs/$tag.rc")" != 0 ];then
     if [[ "$tag" = native_26* ]] && python -c 'from jobs import *; import sys; sys.exit(not any(js(p)["base"]==int(sys.argv[1].split("_")[1]) for p in (O/"services").glob("*/drain.json")))' "$tag";then continue;fi
     return 1
   fi
 done
}
prepare() {
 if [ ! -f "$O/logs/interpolation.pid" ];then bash send.sh 35e0 interpolation - interpolate;fi
 wait_tags interpolation
}
case "${1:-all}" in
 p13a|p13c) prepare;bash roll.sh;wait_tags native_26100 native_26200 native_26300;;
 p13b|p14a|p14b) prepare;bash fit_all.sh;bash roll.sh;bash dense.sh;bash fm.sh;;
 export) python export.py;;
 all)
   prepare
   (bash fit_all.sh) & fit=$!
   bash roll.sh
   bash dense.sh
   (bash fm.sh) & fm=$!
   rc=0
   wait "$fit" || rc=1
   for group in p13b D1 D2 D3;do
     for seed in 1222240 1222241;do wait_tags fit_${group}_$seed || rc=1;done
   done
   wait "$fm" || rc=1
   wait_tags native_26100 native_26200 native_26300 || rc=1
   until python -c 'from jobs import *;import sys;sys.exit(not all((O/"native"/j["job"]/"result.json").exists() for j in rows("episodes")))';do sleep 5;done
   for f in "$O"/logs/native_26*.pid;do
     wait_tags "$(basename "$f" .pid)" || rc=1
   done
   for g in {0..7};do wait_tags dense$g fm$g || rc=1;done
   if [ "$rc" = 0 ];then python export.py;fi
   exit "$rc";;
esac
