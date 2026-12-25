set -u
name=$1; shift
bash "$CODE/worker.sh" "$@"
rc=$?
echo "$rc" > "$O/logs/$name.rc"
exit "$rc"
