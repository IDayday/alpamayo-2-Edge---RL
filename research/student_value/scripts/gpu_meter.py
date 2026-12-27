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
cards=[];by={};unmatched={}
raw=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.used,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True)
for line in raw.splitlines():
    g,uid,used,free,load=[x.strip() for x in line.split(',')]
    row=dict(gpu=int(g),used=int(used),actual_free=int(free),load=int(load),owned_MiB=0,owned_processes=0,ownership_mode='driver_pid');cards.append(row);by[uid]=row;unmatched[uid]=[]
raw=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,gpu_uuid,used_memory','--format=csv,noheader,nounits'],text=True)
for line in raw.splitlines():
    values=[x.strip() for x in line.split(',')]
    if len(values)!=3:continue
    pid,uid,mib=values
    if not (pid.isdigit() and mib.isdigit() and uid in by):continue
    if int(pid) in owned:
        by[uid]['owned_MiB']+=int(mib);by[uid]['owned_processes']+=1
    else:unmatched[uid].append(int(mib))
# Some container proc mounts hide all ancestor namespace PIDs. In that case,
# owned CUDA residents are still identifiable through their inherited single
# device and open UVM context. Their driver usages form a subset of that GPU's
# process list: the sum of the n smallest entries is a conservative lower bound.
# Unattributed usage remains charged as external; no process is modified.
contexts={}
for pid in set(parents)&owned:
    try:
        names=os.listdir(f'/proc/{pid}/fd')
        targets=[]
        for fd in names:
            try:targets.append(os.readlink(f'/proc/{pid}/fd/{fd}'))
            except OSError:pass
        if '/dev/nvidia-uvm' not in targets:continue
        env=dict(x.split(b'=',1) for x in open(f'/proc/{pid}/environ','rb').read().split(b'\0') if b'=' in x)
        device=env.get(b'CUDA_VISIBLE_DEVICES',b'').decode()
        if device.isdigit():contexts[int(device)]=contexts.get(int(device),0)+1
    except OSError:pass
for uid,row in by.items():
    count=contexts.get(row['gpu'],0)
    if row['owned_processes']==0 and 0<count<=len(unmatched[uid]):
        row['owned_MiB']=sum(sorted(unmatched[uid])[:count]);row['owned_processes']=count
        row['ownership_mode']='resident_context_lower_bound'
print(json.dumps(dict(cards=cards,pids=[p for p in roots if p in parents],host=os.uname().nodename,
        cgroup=open('/proc/self/cgroup').read(),mem=int(next(s.split()[1] for s in open('/proc/meminfo') if s.startswith('MemAvailable:')))//1024)))
