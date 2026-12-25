#!/usr/bin/env bash
set -eu
source "$O/env"
cd "$CODE"
join() {
 python "$CODE/wait_tasks.py" "$@"
}

virtual_phase() {
 if [ ! -f "$O/logs/virtual_fit.pid" ];then bash send.sh 35e0 virtual_fit - virtual_fit;fi
 join virtual_fit
 bash roll.sh P16a
 join native_27100
 python freeze.py
}
p16b() {
 if [ ! -f "$O/P16a/frozen.json" ];then virtual_phase;fi
 bash fit_all.sh P16b
 bash roll.sh P16b
 bash dense.sh P16b
 bash fm.sh P16b
}
case "${1:-all}" in
 p15a|p15b|p15c) bash fit_all.sh P15;bash roll.sh P15;bash dense.sh P15;bash fm.sh P15;;
 p16a) virtual_phase;;
 p16b) p16b;;
 export) python export.py;;
 all)
   (bash fit_all.sh P15) & fit=$!
   bash roll.sh P15
   bash dense.sh P15
   (bash fm.sh P15) & fm=$!
   virtual_phase
   p16b
   wait "$fit"
   wait "$fm"
   join native_27200 native_27300 native_27400 native_27500 native_27600 native_27700 native_27800
   for phase in P15 P16b;do
    for g in {0..7};do join dense_${phase}_$g fm_${phase}_$g;done
   done
   python export.py;;
esac
