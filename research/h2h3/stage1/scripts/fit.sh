set -eu
cd "$O"
test -s FREEZE_LOCK
test ! -e STOP
export AUTHORIZED_HOST=$(hostname)
export AUTHORIZED_UID=$1
export CUDA_VISIBLE_DEVICES=0,1,2,3
test "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits|head -4|awk '$1>78500{n++}END{print n}')" = 4
id=$(date +%s)
flag=logs/training.$id.live
touch "$flag"
python3 code/meter_h.py logs/fit.$id.csv "$flag" &
trap 'rm -f "$flag"' EXIT
runfit(){
 a=$1
 export CUDA_VISIBLE_DEVICES=$2
 test ! -e training/$a/progress.json
 bash "$P/env.sh" -m torch.distributed.run --standalone --nproc_per_node=2 "$CODE/fit_h.py" "$a" >logs/fit_$a.$id.log 2>&1
}
runfit G01 0,1 & one=$!
runfit G10 2,3 & two=$!
rc=0
wait "$one" || rc=1
wait "$two" || rc=1
exit $rc
