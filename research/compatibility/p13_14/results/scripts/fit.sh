set -eu
cd "$CODE"
submit() { if [ ! -f "$O/logs/$2.pid" ];then bash send.sh "$@";fi; }
if [ "${1:-all}" = all ];then
 groups=(p13b D1 D2 D3)
 for g in {0..3};do
   for seed in 1222240 1222241;do
     tag=fit_${groups[$g]}_$seed
     submit 35e0 "$tag" "$((2*g)),$((2*g+1))" train "${groups[$g]}" "$seed" 0 1
     submit 35e0 m"$tag" "$((2*g)),$((2*g+1))" meter "$tag" "$(cat "$O/logs/$tag.pid")"
     # One resident per pair. Its head group keeps the shared padding.
     until [ -f "$O/logs/$tag.rc" ];do sleep 3;done
   done
 done
else exit 2;fi
