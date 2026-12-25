set -eu
cd "$CODE"
stage=$1
for order in 1222240 1222241;do
    n=$(awk -F, -v k=$order '$3==k && $NF~/^new/{n++}END{print n+0}' "$O/plan/${stage}_heads.csv")
    for ((i=0;i<2&&i<n;i++));do
        g=$(((order-1222240)*4+i*2))
        tag=fit${stage#p}$g
        if [ ! -f "$O/logs/$tag.pid" ];then
            bash send.sh 35e0 "$tag" "$g,$((g+1))" train "$stage" "$order" "$i" 2
            bash send.sh 35e0 "m$tag" "$g,$((g+1))" meter "$tag" "$(cat "$O/logs/$tag.pid")"
        fi
    done
done
