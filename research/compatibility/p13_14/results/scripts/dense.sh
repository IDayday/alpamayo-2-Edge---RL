set -eu
cd "$CODE"
for g in {0..7};do
 ids=()
 for ((i=g;i<55;i+=8));do ids+=("$i");done
 if [ ! -f "$O/logs/dense$g.pid" ];then bash send.sh 35e0 "dense$g" "$g" dense rows "${ids[@]}";fi
done
