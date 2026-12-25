set -u
name=$1; shift
bash "$CODE/worker.sh" "$@"
rc=$?
echo "$rc" > "$O/logs/$name.rc.tmp"
mv "$O/logs/$name.rc.tmp" "$O/logs/$name.rc"
exit "$rc"
