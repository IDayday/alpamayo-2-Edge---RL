set -eu
stage=$1
cd "$CODE"
bash fit.sh "$stage"
bash rollout.sh "$stage"
bash dense.sh "$stage"
bash fm.sh "$stage"
