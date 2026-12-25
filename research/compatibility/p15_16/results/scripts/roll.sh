set -eu
cd "$CODE"
phase=$1
if [ "$phase" = P16b ] && [ ! -f "$O/P16a/frozen.json" ];then exit 1;fi
indices=$(python - "$phase" <<'PY'
from jobs import *
phase=sys.argv[1]
print(' '.join(str(i) for i,j in enumerate(rows('episodes'),1) if j['stage'].startswith('P15') if phase=='P15') if phase=='P15' else ' '.join(str(i) for i,j in enumerate(rows('episodes'),1) if j['stage']==phase))
PY
)
if [ "$phase" = P16a ];then
 configs=("worker-1 27100 16 0,1,2,3,4,5,6,7")
elif [ "$phase" = P15 ];then
 configs=("35e0 27200 8 0,1,2,3,4,5,6,7" "worker-6 27300 16 0,1,2,3,4,5,6,7" "worker-7 27400 4 0,1,2,3")
else
 configs=("35e0 27500 16 0,1,2,3,4,5,6,7" "worker-6 27600 8 0,1,2,3,4,5,6,7" "worker-1 27700 24 0,1,2,3,4,5,6,7" "worker-7 27800 4 4,5,6,7")
fi
for config in "${configs[@]}";do
 read -r host port count cards <<<"$config"
 tag=native_$port
 if [ ! -f "$O/logs/$tag.pid" ];then
   bash send.sh "$host" "$tag" "$cards" native "$phase" "$port" "$count" $indices
   bash send.sh "$host" m"$tag" "$cards" meter "$tag" "$(cat "$O/logs/$tag.pid")"
 fi
done
