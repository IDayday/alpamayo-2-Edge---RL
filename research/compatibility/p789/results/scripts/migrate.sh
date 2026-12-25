set -eu
source "$O/env"
cd "$CODE"
if [ ! -f "$O/logs/relocate.pid" ];then bash send.sh 10001 relocate - relocate release;fi
until [ -f "$O/logs/p9_23400.rc" ]; do sleep 3;done
indices=$(python relocate.py queue)
if [ -n "$indices" ];then
    bash send.sh 35e0 p9_24100 1,3,4,6 native p9 24100 4 $indices
    bash send.sh 35e0 mp9_24100 1,3,4,6 meter p9_24100 "$(cat "$O/logs/p9_24100.pid")"
fi
