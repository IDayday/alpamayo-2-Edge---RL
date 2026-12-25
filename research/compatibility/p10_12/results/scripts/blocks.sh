set -eu
cd "$CODE"
if [ ! -f "$O/logs/p10_25400.pid" ];then
 indices=$(python -c 'from jobs import *;print(" ".join(str(i) for i,r in enumerate(rows("p10_episodes"),1) if int(r["rep"])>1))')
 bash send.sh 35e0 p10_25400 0,1,2,3,4,5,6,7 native p10 25400 8 $indices
 bash send.sh 35e0 mp10blocks 0,1,2,3,4,5,6,7 meter p10blocks "$(cat "$O/logs/p10_25400.pid")"
fi
