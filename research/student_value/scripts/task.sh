set -u
tag=$1
shift
echo $$ > "$O/logs/$tag.pid"
bash "$CODE/worker.sh" "$@"
rc=$?
echo "$rc" > "$O/logs/$tag.rc.part"
mv "$O/logs/$tag.rc.part" "$O/logs/$tag.rc"
exit "$rc"
