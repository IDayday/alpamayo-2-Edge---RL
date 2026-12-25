set -eu
mode=$1
submit() { if [ ! -f "$O/logs/$2.pid" ];then bash "$CODE/send.sh" "$@";fi; }
if [ "$mode" = train ];then
 for stage in ${2:-p11a p11b p11c};do
  for seed in 1222240 1222241;do
    if [ "$stage" = p11a ];then g=$((2*(seed-1222240))); elif [ "$stage" = p11b ];then g=$((4+2*(seed-1222240)));else g=$((2*(seed-1222240)));fi
    submit 35e0 "${stage}_$seed" "$g,$((g+1))" train "$stage" "$seed" 0 1
  done
  if [ "$stage" = p11a ];then
    for seed in 1222240 1222241;do until [ -f "$O/logs/${stage}_$seed.rc" ];do sleep 3;done;done
  fi
 done
elif [ "$mode" = patch ];then submit 35e0 patch - trunk P10 n025
elif [ "$mode" = fm ];then
 for stage in p10 p11a p11b p11c;do
 for g in {0..7};do submit 35e0 "fm${stage}_$g" "$g" fm4 "$stage" "$g" 8;done
 # Keep only one full model per card across stage jobs.
 for g in {0..7};do until [ -f "$O/logs/fm${stage}_$g.rc" ];do sleep 3;done;done
 done
elif [ "$mode" = dense ];then
 for g in {0..7};do ids=();for ((i=g;i<25;i+=8));do ids+=("$i");done;submit 35e0 "dense$g" "$g" dense p11 "${ids[@]}";done
fi
