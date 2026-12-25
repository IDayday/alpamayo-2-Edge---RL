set -eu
cd "$O"
while [[ ! -f training/G01/timing0.json || ! -f training/G10/timing0.json || ! -f training/G01/timing1.json || ! -f training/G10/timing1.json ]];do
 test ! -f STOP
 test "$(find logs -name 'training.*.live'|wc -l)" = 1
 sleep 3
done
until [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits|awk '(NR<=4||NR==8)&&$1>65000{n++}END{print n}')" = 5 ];do test ! -e STOP;sleep 3;done
for phase in pilot audit diag;do
 test ! -e STOP
 bash code/fm.sh "$phase" 0,1,2,3,7 2 root G00 G01 G10 G11
 python3 code/compile_fm.py "$phase"
done
