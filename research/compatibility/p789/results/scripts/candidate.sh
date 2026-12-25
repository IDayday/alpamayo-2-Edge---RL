set -eu
cd "$CODE"
until [ "$(find "$O/P8" -name result.json | wc -l)" -eq 16 ];do
  for i in 032 034 036 038;do if [ -s "$O/logs/c8_$i.rc" ] && [ "$(cat "$O/logs/c8_$i.rc")" -ne 0 ];then exit 1;fi;done
  sleep 3
done
if [ ! -f "$O/camera.json" ];then python admit.py;fi
n=$(python -c "from jobs import *; print(len(js(O/'camera.json')))")
if (( n )) && [ ! -f "$O/logs/cam8.pid" ];then
    cards=$(seq -s, 0 $((n-1)))
    bash send.sh worker-6 cam8 "$cards" native camera 23600 "$n" $(seq 1 "$n")
    bash send.sh worker-6 mcam8 "$cards" meter cam8 "$(cat "$O/logs/cam8.pid")"
fi
