set -eu
cd "$CODE"
phase=$1
if [ "$phase" = P16b ] && [ ! -f "$O/P16a/frozen.json" ];then exit 1;fi
python - "$phase" <<'PY' >"$O/fit_$phase"
from jobs import *
phase=sys.argv[1]
keys=sorted({(j['stage'],j['group'],j['seed']) for j in rows('train') if (j['stage']=='P16b')==(phase=='P16b')})
for i,(stage,group,seed) in enumerate(keys):print(i%4,stage,group,seed)
PY
for pair in {0..3};do
 (
 while read -r bucket stage group seed;do
  [ "$bucket" = "$pair" ] || continue
  tag=fit_${stage}_${group}_$seed
  if [ ! -f "$O/logs/$tag.pid" ];then
   bash send.sh 35e0 "$tag" "$((pair*2)),$((pair*2+1))" train "$stage" "$group" "$seed" 0 1
   bash send.sh 35e0 m"$tag" "$((pair*2)),$((pair*2+1))" meter "$tag" "$(cat "$O/logs/$tag.pid")"
  fi
  python "$CODE/wait_tasks.py" "$tag"
 done <"$O/fit_$phase"
 ) &
done
wait
