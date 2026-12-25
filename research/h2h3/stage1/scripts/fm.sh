set -eu
cd "$O"
phase=$1; shift
gpus=$1; shift
workers=$1; shift
IFS=, read -ra cards <<<"$gpus"
n=${#cards[@]}
total=$((n*workers))
export CUDA_VISIBLE_DEVICES=$gpus
id=$(date +%s)
flag=logs/fm.$id.live
touch "$flag"
python3 code/meter_h.py logs/fm.$phase.$id.csv "$flag" &
trap 'rm -f "$flag"' EXIT
pids=()
for ((j=0;j<total;j++));do
 CUDA_VISIBLE_DEVICES=${cards[j%n]} bash "$P/env.sh" "$CODE/fm_h.py" "$phase" "$j" "$total" "$@" >logs/fm.$phase.$id.$j.log 2>&1 &
 pids+=($!)
done
rc=0
for i in "${pids[@]}"; do wait "$i" || rc=1;done
exit $rc
