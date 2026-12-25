set -eu
cd "$CODE"
groups=(p13b D1 D2 D3)
for g in {0..3};do
 (
 for seed in 1222240 1222241;do
   tag=fit_${groups[$g]}_$seed
   if [ ! -f "$O/logs/$tag.pid" ];then
    bash send.sh 35e0 "$tag" "$((g*2)),$((g*2+1))" train "${groups[$g]}" "$seed" 0 1
    bash send.sh 35e0 m"$tag" "$((g*2)),$((g*2+1))" meter "$tag" "$(cat "$O/logs/$tag.pid")"
   fi
   until [ -f "$O/logs/$tag.rc" ];do sleep 3;done
 done
 ) &
done
wait
