#!/bin/bash
# Fresh run only. See FILES.md for environment requirements and continuation.
set -eu
umask 077
unset PYTHONOPTIMIZE
: "${O:?new run}" "${R:?repository}" "${Y:?library}" "${P:?runtime}" "${H:?stage1}" "${H15:?stage1.5}" "${OFF:?simulator}" "${EMBED_CACHE:?}" "${LOCAL:?}"
: "${ONE:?free GPU}" "${PAIR:?two free GPUs}" "${NATIVE:?free GPUs}" "${PORT:?first port}" "${RENDER:?renderer script}" "${WE_MODEL:?}"
export S="$R/research/h2h3/stage1" V="$R/research/h2h3/stage15/results"
export CODE="$O/code" W="$O/export" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$CODE:$R:$Y:$P:$OFF:${PYTHONPATH:-}"
cd "$R"
python3 -m unittest discover -s research/compatibility -v
python3 -m research.compatibility.plan prepare "$O/plan"
mkdir "$CODE" "$O"/{P1,P2,P3,audit,logs}
mkdir -p "$LOCAL"
cp research/compatibility/results/scripts/*.{py,sh} "$CODE/"
cd "$O"
bash "$P/env.sh" "$CODE/assets.py"
python3 - <<'PY'
import json,hashlib
from pathlib import Path
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
names=['budget','observe','pilot','assets']
with open('audit/p1_lock.json','x') as f:
 json.dump(dict(assets=sha(Path('audit/assets.json')),files={k+'.py':sha(Path('code')/(k+'.py')) for k in names},q=[.125,.375,.625,.875],phase=[1,4,7,10],ns=4,cache_paths=1,cap=0,subsets=[[0,1,2,3],[4,5,6],[7,8,9]],seed=241225,probe_phase=2,probe_max=4,keep_probe=4,repeat='first+keep',p3_steps=[0,10,50,100],p2_steps=[0,1,10,100]),f,indent=2)
PY
bash code/launch.sh core "$ONE" 480 'bash "$P/env.sh" "$CODE/observe.py" core'
bash "$P/env.sh" "$CODE/gram.py" core
python3 -m research.compatibility.plan freeze "$O/plan" "$O/P1/root.csv" "$O/locked"
sha256sum plan/lock.json locked/lock.json P1/root.csv code/gram.py >audit/freeze.sha
chmod a-w locked/* plan/* P1/root.csv
bash code/launch.sh extra "$ONE" 600 'bash "$P/env.sh" "$CODE/observe.py" extra'
bash "$P/env.sh" "$CODE/gram.py" extra
python3 code/check1.py .
bash "$P/env.sh" "$CODE/schedule.py"
bash "$P/env.sh" "$CODE/partitions.py" lock
bash "$P/env.sh" "$CODE/inputs.py"
for phase in p2 p3; do
  if test "$phase" = p2; then sec=1200; else sec=2200; fi
  bash code/launch.sh "$phase" "$PAIR" "$sec" 'bash "$P/env.sh" -m torch.distributed.run --standalone --nproc_per_node=2 "$CODE/fit.py"' "$phase"
  python3 code/train_export.py "${phase#p}"
done
python3 code/episodes.py init
export NATIVE_LOCK=$(sha256sum A/native.lock |cut -d' ' -f1)
bash code/launch.sh native "$NATIVE" 4800 python3 -u code/dispatch_guard.py "$PORT" "${LANES:-24}"
python3 code/native_export.py
python3 code/publish.py collect code ledger seal
python3 "$W/scripts/verify.py" "$W"
