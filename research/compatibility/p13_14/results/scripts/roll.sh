set -eu
cd "$CODE"
while read -r host port count indices;do
 tag=native_$port
 if [ ! -f "$O/logs/$tag.pid" ];then
  bash send.sh "$host" "$tag" 0,1,2,3,4,5,6,7 native batch "$port" "$count" $indices
  bash send.sh "$host" m"$tag" 0,1,2,3,4,5,6,7 meter "$tag" "$(cat "$O/logs/$tag.pid")"
 fi
done < <(python distribute.py)
