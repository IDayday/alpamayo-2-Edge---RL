#!/bin/bash
# Environment-specific stable launcher, isolated bash, no login startup scripts.
set -eu
umask 077
: "${O:?}" "${CODE:?}" "${LAUNCHER:?}" "${AUTHORIZED_HOST:?}" "${AUTHORIZED_UID:?}"
cd "$O"
test "$(hostname)" = "$AUTHORIZED_HOST"
grep -q "$AUTHORIZED_UID" /proc/self/cgroup
for stop in STOP PAUSE FAILED; do test ! -e "$stop"; done
tag=$1; ids=$2; seconds=$3; shift 3
mkdir "logs/$tag"
sed 's/"bash", "-lc"/"bash", "--noprofile", "--norc", "-c"/' "$LAUNCHER" >"logs/$tag/launcher.py"
printf '%s\t%s\t%s\n' "$tag" "$ids" "python3 code/budget.py $seconds $*" >"logs/$tag/jobs.tsv"
setsid python3 "logs/$tag/launcher.py" --jobs-tsv "logs/$tag/jobs.tsv" --out-root "logs/$tag" --stagger-seconds 8 >"logs/$tag/start" 2>&1 </dev/null &
pid=$!
echo "$pid" >"logs/$tag/pid"
wait "$pid"
python3 - "$tag" <<'PY'
import json,sys
assert json.load(open("ledger/"+sys.argv[1]+".json"))["status"]==0
PY
