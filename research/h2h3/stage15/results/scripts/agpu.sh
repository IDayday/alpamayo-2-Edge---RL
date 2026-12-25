set -eu
cd "$O"
flag=logs/actor.$1.live
touch "$flag"
python3 code/meter.py logs/actor.$1.csv "$flag" &
trap 'rm -f "$flag"' EXIT
python3 -u code/replays.py "$1" "$2"
