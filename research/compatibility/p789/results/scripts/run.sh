#!/usr/bin/env bash
set -eu
: "${O:?provide the private run directory}"
source "$O/env"
cd "$CODE"
mkdir -p "$O"/{P7,P8,P9,logs,plan}
if [ ! -f "$O/plan/p7_jobs.csv" ];then (cd "$R"; python3 -m research.compatibility.p789.plan "$O/plan");fi
submit() {
    if [ ! -f "$O/logs/$2.pid" ];then bash send.sh "$@";fi
}
join_jobs() {
    local tag
    for tag in "$@";do
        if [ "$tag" = p9_23400 ] && [ -f "$O/logs/p9_24100.pid" ];then continue;fi
        while [ ! -s "$O/logs/$tag.rc" ];do sleep 10;done
        if [ "$(cat "$O/logs/$tag.rc")" != 0 ];then echo "$tag failed" >&2;return 1;fi
    done
}
p7() {
    for i in 032 034 036 038 014 015 018 024 053 055 057 059;do submit 35e0 p7b_$i - trunk P7 n$i;done
    for i in 032 034 036 038 014 015 018 024 053 055 057 059;do join_jobs p7b_$i;done
}
p8_candidates() {
    submit worker-6 gen8 0,1,2,3 native propose 23100 4 1 2 3 4
    submit worker-6 mg8 0,1,2,3 meter gen8 "$(cat "$O/logs/gen8.pid")"
    join_jobs gen8
    for i in 032 034 036 038;do submit 35e0 c8_$i - trunk P8 n$i;done
    bash candidate.sh
    bash encode.sh
    if [ -f "$O/logs/cam8.pid" ];then join_jobs cam8;fi
    for f in "$O"/logs/enc*.pid;do if [ -f "$f" ];then join_jobs "$(basename "$f" .pid)";fi;done
}
p9_rules() {
    if [ ! -f "$O/plan/p9_dense.csv" ];then python layout.py p9;fi
    submit 35e0 root9 7 dense p9 0
    join_jobs root9
    submit 35e0 rules9 - rules
    join_jobs rules9
}
fit_eval() {
    local stage=$1
    bash fit_eval.sh "$stage"
    for f in "$O"/logs/{fit${stage#p}?,d${stage}_*,fm${stage}_*,${stage}_2*}.pid;do
        if [ -f "$f" ];then join_jobs "$(basename "$f" .pid)";fi
    done
}
case "${1:-all}" in
    p7) p7;;
    p8_candidates) p8_candidates;;
    p8_select) bash select.sh;;
    p9_rules) p9_rules;;
    p8_fit_eval) fit_eval p8;;
    p9_fit_eval) fit_eval p9;;
    export) python export.py;;
    all)
        (p7) & seven=$!
        (p9_rules; fit_eval p9) & nine=$!
        (p8_candidates; bash select.sh; fit_eval p8) & eight=$!
        rc=0
        for job in "$seven" "$nine" "$eight";do wait "$job" || rc=1;done
        if [ "$rc" = 0 ];then python export.py;fi
        exit "$rc";;
    *) exit 2;;
esac
