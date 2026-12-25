set -eu
cd "$O"
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 RC_LOCAL=1
test -e lock.json; test ! -e STOP
test "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits |awk '$1>78000{n++}END{print n}')" = 8
flag=logs/prefix.live
touch "$flag";python3 code/meter.py logs/prefix.csv "$flag" &
trap 'rm -f "$flag"' EXIT
pids=()
for kv in G00:0,1 G01:2,3 G10:4,5 G11:6,7; do
 a=${kv%:*}
 test ! -e prefix/$a/progress.json
 CUDA_VISIBLE_DEVICES=${kv#*:} bash "$P/env.sh" -m torch.distributed.run --standalone --nproc_per_node=2 "$CODE/prefix.py" "$a" >logs/prefix_$a.log 2>&1 &
 pids+=($!)
done
status=0;for p in "${pids[@]}";do wait "$p"||status=1;done;exit $status
