"""Current GPU usage attributable to the admitted process trees; no model operations."""
import json,os,subprocess,sys
roots={int(x) for x in json.loads(sys.argv[1])};owned=set(roots)
parents={int(r.split()[0]):int(r.split()[1]) for r in subprocess.check_output(['ps','-eo','pid=,ppid='],text=True).splitlines() if len(r.split())==2}
while True:
    more={pid for pid,parent in parents.items() if parent in owned}-owned
    if not more:break
    owned.update(more)
# Driver PIDs can be expressed in the host namespace.
for pid in list(owned):
    try:
        for line in open(f'/proc/{pid}/status'):
            if line.startswith('NSpid:'):owned.update(map(int,line.split()[1:]))
    except OSError:pass
cards=[];by={}
raw=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.used,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True)
for line in raw.splitlines():
    g,uid,used,free,load=[x.strip() for x in line.split(',')]
    row=dict(gpu=int(g),used=int(used),actual_free=int(free),load=int(load),owned_MiB=0,owned_processes=0);cards.append(row);by[uid]=row
raw=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,gpu_uuid,used_memory','--format=csv,noheader,nounits'],text=True)
for line in raw.splitlines():
    values=[x.strip() for x in line.split(',')]
    if len(values)!=3:continue
    pid,uid,mib=values
    if pid.isdigit() and mib.isdigit() and int(pid) in owned and uid in by:
        by[uid]['owned_MiB']+=int(mib);by[uid]['owned_processes']+=1
print(json.dumps(cards))
