set -eu
cd "$CODE"
mkdir -p "$O/interrupted"
for g in {0..7};do
 tag=fm$g
 until [ -f "$O/logs/$tag.rc" ];do sleep 2;done
 if [ "$(cat "$O/logs/$tag.rc")" = 0 ];then continue;fi
 for suffix in '' .rc .pid;do mv "$O/logs/$tag$suffix" "$O/interrupted/$tag$suffix";done
 bash send.sh 35e0 "$tag" "$g" fm4 all "$g" 8
done
