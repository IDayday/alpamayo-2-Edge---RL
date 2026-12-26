set -eu
host=$1; tag=$2; shift 2
echo "$host $tag $*" >> "$O/commands"
ssh -n -o BatchMode=yes "$host" "source $O/env; umask 077; setsid bash $CODE/task.sh $tag $* >$O/logs/$tag 2>&1 </dev/null & echo \$! > $O/logs/$tag.pid"
