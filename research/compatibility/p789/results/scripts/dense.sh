set -eu
stage=$1
n=$(($(wc -l < "$O/plan/${stage}_dense.csv") - 1))
first=0
if [ "$stage" = p9 ];then first=1; fi
for ((g=0;g<8;g++));do
  ids=()
  for ((i=g+first;i<n;i+=8));do ids+=("$i");done
  tag=d${stage}_$g
  if [ "${#ids[@]}" -gt 0 ] && [ ! -f "$O/logs/$tag.pid" ];then
    bash "$CODE/send.sh" 35e0 "$tag" "$g" dense "$stage" "${ids[@]}"
  fi
done
