set -eu
stage=$1
while read -r host cards port count indices;do
  tag=${stage}_$port
  if [[ -f $O/logs/$tag.pid ]]; then continue; fi
  bash "$CODE/send.sh" "$host" "$tag" "$cards" native "$stage" "$port" "$count" $indices
  bash "$CODE/send.sh" "$host" m"$tag" "$cards" meter "$tag" "$(cat "$O/logs/$tag.pid")"
done < <(python "$CODE/distribute.py" "$stage")
