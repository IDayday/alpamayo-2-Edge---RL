set -eu
cd "$CODE"
for port in 26600 26700 26800;do
 if [ -f "$O/logs/native_$port.pid" ];then continue;fi
 for ((round=0;round<90;round++));do
    record="$O/transfer_$port"
    python extend.py "$port" >"$record"
    if [ "$(head -1 "$record")" != no_ready_block ] && [ "$(head -1 "$record")" != already_dispatched ];then
      read -r count indices <"$record"
      bash send.sh worker-1 "native_$port" 1,4,5 native batch "$port" "$count" $indices
      bash send.sh worker-1 "mnative_$port" 1,4,5 meter "native_$port" "$(cat "$O/logs/native_$port.pid")"
      break
    fi
    # No runnable whole blocks remain outside the fixed within-block order.
    left=$(python - <<'PY'
from jobs import *
ep=rows('episodes')
print(sum(all(not (O/'native'/j['job']/'status.json').exists() for j in ep if j['block']==b) for b in {j['block'] for j in ep}))
PY
)
    if [ "$left" = 0 ];then exit 0;fi
    sleep 10
 done
done
