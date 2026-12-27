set -u
tag=$1
shift
echo $$ > "$O/logs/$tag.pid"
bash "$CODE/worker.sh" "$@"
rc=$?
if [ "$rc" != 0 ] && { [ -e "$O/PAUSE" ] || [ -e "$O/STOP" ]; }; then
    rc=75
fi
echo "$rc" > "$O/logs/$tag.rc.part"
mv "$O/logs/$tag.rc.part" "$O/logs/$tag.rc"
exit "$rc"
