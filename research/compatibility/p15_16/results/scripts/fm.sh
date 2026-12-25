set -eu
phase=$1
cd "$CODE"
until [ -f "$O/fit_$phase" ];do sleep 600;done
while read -r bucket stage group seed;do
 python "$CODE/wait_tasks.py" "fit_${stage}_${group}_$seed"
done <"$O/fit_$phase"
for g in {0..7};do
 python "$CODE/wait_tasks.py" "dense_${phase}_$g"
done
for g in {0..7};do
 tag=fm_${phase}_$g
 if [ ! -f "$O/logs/$tag.pid" ];then bash send.sh 35e0 "$tag" "$g" fm4 "$phase" "$g" 8;fi
done
