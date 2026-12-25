set -eu
cd "$CODE"
n=$(python -c "from jobs import *; print(len(js(O/'camera.json')))")
for ((i=0;i<n;i++));do
    until [ -s "$O/logs/enc$i.rc" ];do sleep 4; done
    [ "$(cat "$O/logs/enc$i.rc")" = 0 ] || exit 1
done
if [ ! -f "$O/P8/choices.csv" ];then
    python bind.py collect
    if [ ! -f "$O/logs/selector.pid" ];then bash send.sh 35e0 selector - selector;fi
    until [ -s "$O/logs/selector.rc" ];do sleep 2;done
    [ "$(cat "$O/logs/selector.rc")" = 0 ] || exit 1
fi
if [ ! -f "$O/plan/p8_dense.csv" ];then
    (cd "$R"; python3 -m research.compatibility.p789.plan "$O/plan" --choices "$O/P8/choices.csv")
    python bind.py fix
    python layout.py p8
fi
