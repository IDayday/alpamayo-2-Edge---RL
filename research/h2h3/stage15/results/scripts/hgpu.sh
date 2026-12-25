set -eu
cd "$O"
id=$1
shift
flag=logs/fm.$id.live
touch "$flag";python3 code/meter.py logs/fm.$id.csv "$flag" &
trap 'rm -f "$flag"' EXIT
IFS=, read -ra cards <<<"$CUDA_VISIBLE_DEVICES"
pids=()
for ((k=0;k<$1;k++));do
 for g in "${cards[@]}";do
  CUDA_VISIBLE_DEVICES=$g bash "$P/env.sh" "$CODE/anchor.py" run >"logs/fm.$id.$g.$k.log" 2>&1 &
  pids+=($!)
 done
 sleep 2
done
rc=0;for p in "${pids[@]}";do wait "$p"||rc=1;done;exit $rc
