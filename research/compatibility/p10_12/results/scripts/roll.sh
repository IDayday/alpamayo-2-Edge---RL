set -eu
submit() { if [ ! -f "$O/logs/$2.pid" ];then bash "$CODE/send.sh" "$@";fi; }
submit worker-7 p10_25100 0,1,2,3 native p10 25100 4 $(python -c 'from jobs import *;print(" ".join(str(i) for i,r in enumerate(rows("p10_episodes"),1) if r["rep"]=="1"))')
submit worker-7 mp10 0,1,2,3 meter p10 "$(cat "$O/logs/p10_25100.pid")"
submit worker-6 p11_25200 0,1,2,3,4,5,6,7 native p11 25200 24 $(seq 1 2 86)
submit worker-6 mp11w6 0,1,2,3,4,5,6,7 meter p11w6 "$(cat "$O/logs/p11_25200.pid")"
submit 35e0 p11_25300 0,1,2,3,4,5,6,7 native p11 25300 24 $(seq 2 2 86)
submit 35e0 mp11w35 0,1,2,3,4,5,6,7 meter p11w35 "$(cat "$O/logs/p11_25300.pid")"
