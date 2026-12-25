set -eu
for g in {0..7};do
    tag=fm${1}_$g
    if [ ! -f "$O/logs/$tag.pid" ];then bash "$CODE/send.sh" 35e0 "$tag" "$g" fm4 "$1" "$g" 8;fi
done
