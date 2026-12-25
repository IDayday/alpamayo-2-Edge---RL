set -eu
cd "$CODE"
for group in p13b D1 D2 D3;do
 for seed in 1222240 1222241;do
   until [ -f "$O/logs/fit_${group}_$seed.rc" ];do sleep 3;done
   [ "$(cat "$O/logs/fit_${group}_$seed.rc")" = 0 ] || exit 1
 done
done
for g in {0..7};do
 until [ -f "$O/logs/dense$g.rc" ];do sleep 3;done
 [ "$(cat "$O/logs/dense$g.rc")" = 0 ] || exit 1
done
for g in {0..7};do
 if [ ! -f "$O/logs/fm$g.pid" ];then bash send.sh 35e0 "fm$g" "$g" fm4 all "$g" 8;fi
done
