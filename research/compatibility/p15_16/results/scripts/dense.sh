set -eu
phase=$1
cd "$CODE"
for g in {0..7};do
 ids=$(python - "$phase" "$g" <<'PY'
from jobs import *
phase=sys.argv[1];g=int(sys.argv[2])
ix=[i for i,j in enumerate(rows('dense')) if (j['stage']=='P16b')==(phase=='P16b')]
print(' '.join(map(str,ix[g::8])))
PY
)
 tag=dense_${phase}_$g
 if [ -n "$ids" ] && [ ! -f "$O/logs/$tag.pid" ];then bash send.sh 35e0 "$tag" "$g" dense rows $ids;fi
done
