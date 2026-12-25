#!/usr/bin/env bash
# Reallocate only the interrupted fit and observation partitions.
set -eu
source "$O/env"
cd "$CODE"
mkdir -p "$O/interrupted"
for tag in fit84 fmp8_5;do
    if [[ ! -f "$O/logs/$tag.rc" || $(cat "$O/logs/$tag.rc") == 0 || -f "$O/interrupted/$tag.rc" ]];then continue;fi
    if [ "$tag" = fit84 ];then
        cp -r "$O/train/p8_1222241_B_mix_n038_1_S" "$O/interrupted/"
    fi
    for suffix in '' .rc .pid;do mv "$O/logs/$tag$suffix" "$O/interrupted/$tag$suffix";done
    if [ "$tag" = fit84 ];then
        bash send.sh 35e0 fit84 6,7 train p8 1222241 0 2
        bash send.sh 35e0 mfit84b 6,7 meter fit84b "$(cat "$O/logs/fit84.pid")"
    else
        bash send.sh 35e0 fmp8_5 0 fm4 p8 5 8
    fi
done
