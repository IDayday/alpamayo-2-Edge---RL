set -eu
cd "$CODE"
n=$(python -c "from jobs import *; print(len(js(O/'camera.json')))")
for ((i=0;i<n;i++));do
    if [ ! -f "$O/logs/enc$i.pid" ];then bash send.sh worker-6 enc$i "$i" encode "$i"; fi
done
