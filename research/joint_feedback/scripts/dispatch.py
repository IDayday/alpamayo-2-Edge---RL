"""Memory-based lane admission, shared reservations, and 600-second resource sampling."""
from common import *
import subprocess,shlex,socket,re
def deadline_for(host):
 for p in (WORK/'authorization').glob('*.json'):
  a=js(p)
  if isinstance(a,dict)and a.get('host')==host and a.get('until'):return a['until']
 return 0

def renderer_for(host):
 return next((a.get('renderer','renderer.sh')for a in js(WORK/'authorization/resources.json')if a['alias']==host),'renderer.sh')

def hosts():
 policy_path=Path(os.environ.get('H_AGENTS_FILE',str(Path(os.environ['H_POLICY_FILE']).with_name('AGENTS.md'))))
 policy_path.read_text()  # Re-read the user's current scheduling instructions before placement.
 out=[]
 for record in js(WORK/'authorization/resources.json'):
  alias=record['alias']
  if record.get('preparing')and(WORK/record['preparing']).exists():continue
  until=deadline_for(alias)
  if until and time.time()>=until-1800:continue
  out.append(alias)
 return out
HOSTS=hosts()
admission=js(WORK/'authorization/admission.json')if(WORK/'authorization/admission.json').exists()else{}
RESERVE=int(admission.get('resident_peak_mib',32000));MARGIN=int(admission.get('margin_mib',2000))
def owned_mib(meter,gpu,team):
 floor=int(admission.get('ready_model_floor_mib',0))
 ready=sum((WORK/'lanes'/str(a['port'])/'ready.json').exists()for a in team)
 return max(meter.get('own_mib',{}).get(str(gpu),0),floor*ready)
LEASES=Path(os.environ['H_LEASE_ROOT']);LEASES.mkdir(exist_ok=True)
SSH=['ssh','-n','-o','BatchMode=yes','-o','ConnectTimeout=12','-o','ServerAliveInterval=30']
def sample(host):
 ports=[str(js(p)['port'])for p in(WORK/'lanes').glob('*/launch.json')if js(p)['host']==host and not(p.parent/'exit.json').exists()]
 code="""import subprocess,json,os
from pathlib import Path
rows=[l.split(',')for l in subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.total,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip().splitlines()]
by_uuid={r[1].strip():r[0].strip()for r in rows};own={r[0].strip():0 for r in rows}
try:
 apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,gpu_uuid,used_gpu_memory','--format=csv,noheader,nounits'],text=True,stderr=subprocess.DEVNULL)
 for line in apps.splitlines():
  try:
   pid,uuid,memory=[v.strip()for v in line.split(',')];args=Path('/proc',pid,'cmdline').read_bytes().decode().split('\\0')
   matched=any(v in scripts for v in args)or('serve-grpc'in args and '--port'in args and args[args.index('--port')+1]in ports)
   if matched and uuid in by_uuid:own[by_uuid[uuid]]+=int(memory)
  except (OSError,ValueError,IndexError):pass
except subprocess.SubprocessError:pass
print(json.dumps(dict(cpu_load=list(os.getloadavg()),cpu_count=len(os.sched_getaffinity(0)),io_pressure=Path('/proc/pressure/io').read_text() if Path('/proc/pressure/io').exists() else None,host=os.uname().nodename,cgroup=Path('/proc/self/cgroup').read_text(),gpu='\\n'.join(','.join([r[0],r[3],r[4]])for r in rows),own_mib=own)))
"""
 prefix='ports='+repr(ports)+';scripts='+repr([str(PLAN/'scripts'/s)for s in ['resident.py','train.py','feature_worker.py']])+'\n'
 command='python3 -c '+shlex.quote(prefix+code)
 meter=json.loads(subprocess.check_output(SSH+[host,command],text=True,timeout=25));meter['physical_gpu']=meter['gpu']
 if next((r.get('gpu_limit',0) for r in js(WORK/'authorization/resources.json') if r['alias']==host),0)==2:
  chosen=quota_cards(host,meter);meter['gpu']='\n'.join(l for l in meter['gpu'].splitlines() if int(l.split(',')[0]) in chosen)
 meter=external_reservations(host,reserve_training(host,meter))
 policy=js(os.environ['H_POLICY_FILE'])
 if not any(v['pod']==meter['host']for v in policy['container_bindings'].values()):raise PermissionError('resource hostname outside authorized alias')
 found=re.findall(r'/pod([0-9a-f-]{36})/',meter['cgroup'])
 if not found:raise PermissionError('resource container identity unavailable')
 observed=dict(host=meter['host'],pod_uid=found[0]);path=WORK/'bindings'/(host+'.json')
 if path.exists()and js(path)!=observed:raise PermissionError('container rebuilt during this run')
 if not path.exists():put(path,observed)
 append(WORK/'resource_snapshots.jsonl',dict(time=time.time(),alias=host,**meter))
 return meter
def start():
 tasks_now=tasks();needed=sum(t['state']in('pending','retry','running')for t in tasks_now.values())
 active=[]
 for p in (WORK/'lanes').glob('*/launch.json'):
  a=js(p)
  if (p.parent/'exit.json').exists():continue
  active.append(a)
 marker=WORK/'resource_clock.json'
 if active and (not marker.exists()or time.time()-js(marker)['time']>=600):
  for host in sorted({a['host']for a in active}):
   try:
    row=sample(host);append(WORK/'resources.jsonl',dict(time=time.time(),host=host,event='routine_600s_sample',gpu=row['gpu']))
   except Exception as e:append(WORK/'resources.jsonl',dict(time=time.time(),host=host,event='routine_unavailable',error=type(e).__name__))
  put(marker,dict(time=time.time()))
 if needed<=len(active):return
 policy=js(os.environ['H_POLICY_FILE'])
 assert policy['core_dynamic_dispatch_policy']['monitor_and_reschedule_interval_seconds']==600
 with lock(LEASES/'dispatch.lock',True):
  candidates=[]
  for host in hosts():
   try:
    meter=sample(host)
    cards=[tuple(map(int,line.split(',')))for line in meter['gpu'].strip().splitlines()]
    candidates.append((min((load for _,free,load in cards if free>=RESERVE+MARGIN),default=101),-max((free for _,free,_ in cards),default=0),host,meter))
   except Exception as e:append(WORK/'resources.jsonl',dict(time=time.time(),host=host,event='unavailable',error=type(e).__name__))
  for _,_,host,meter in sorted(candidates):
   if needed<=len(active):break
   binds=[v for v in policy['container_bindings'].values()if v['pod']==meter['host']]
   if not binds:raise PermissionError('resource hostname outside authorized alias')
   import re
   found=re.findall(r'/pod([0-9a-f-]{36})/',meter['cgroup'])
   if not found:raise PermissionError('resource container identity unavailable')
   observed=dict(host=meter['host'],pod_uid=found[0])
   path=WORK/'bindings'/(host+'.json')
   if path.exists() and js(path)!=observed:raise PermissionError('container rebuilt during this run')
   if not path.exists():put(path,observed)
   append(WORK/'resources.jsonl',dict(time=time.time(),host=host,event='sample',gpu=meter['gpu']))
   for line in sorted(meter['gpu'].strip().splitlines(),key=lambda s:(int(s.split(',')[2]),-int(s.split(',')[1]))):
    gpu,free,load=map(int,line.split(','));team=[a for a in active if a['host']==host and a['gpu']==gpu]
    # Reserve latent peak growth; attributed allocations already appear in free memory.
    left=available_mib(free,len(team),owned_mib(meter,gpu,team),RESERVE)
    while left>=RESERVE+MARGIN and len(active)<needed:
     port=next(p for p in range(32100,32900)if not(WORK/'lanes'/str(p)).exists());lane=WORK/'lanes'/str(port);lane.mkdir(parents=True)
     rec=dict(host=host,gpu=gpu,port=port,reserve=RESERVE,time=time.time());put(lane/'launch.json',rec);claim_resource('lane_'+str(port),host,[gpu],RESERVE,lane/'exit.json')
     renderer=renderer_for(host)
     deadline=deadline_for(host)
     finish="import json,time,sys;json.dump(dict(rc=int(sys.argv[1]),time=time.time()),open("+repr(str(lane/'exit.json'))+",'w'))"
     script='export H_DEADLINE='+str(deadline)+'; source '+shlex.quote(str(WORK/'env'))+'; export RENDERER='+shlex.quote(renderer)+' CUDA_VISIBLE_DEVICES='+str(gpu)+'; cd "$P/.."; bash "$P/env.sh" "$CODE/worker.py" '+str(port)+'; rc=$?; python3 -c '+shlex.quote(finish)+' "$rc"'
     # Preserve exact child exit without depending on SSH transport lifetime.
     boot="import subprocess;f=open("+repr(str(lane/'launcher.log'))+",'ab');p=subprocess.Popen(['bash','--noprofile','--norc','-c',"+repr(script)+"],stdout=f,stderr=subprocess.STDOUT,start_new_session=True);print(p.pid)"
     try:
      pid=subprocess.check_output(SSH+[host,'python3 -c '+shlex.quote(boot)],text=True,timeout=25);rec['pid']=int(pid);put(lane/'launch.json',rec)
     except Exception as e:put(lane/'exit.json',dict(rc=255,error=repr(e)))
     else:active.append(rec)
     left-=RESERVE

# Expired full-card grant: the private two-card quota is shared across all sessions.
def quota_cards(host,meter):
 code="""import pathlib,json,os
cards=set()
for p in pathlib.Path('/proc').iterdir():
 if not p.name.isdigit():continue
 try:
  cmd=(p/'cmdline').read_bytes().decode().replace('\\0',' ')
  if not any(x in cmd for x in ['python','torch','serve-grpc']):continue
  env=dict(v.split('=',1) for v in (p/'environ').read_bytes().decode().split('\\0') if '=' in v)
  value=env.get('CUDA_VISIBLE_DEVICES','')
  for x in value.split(','):
   if x.strip().isdigit():cards.add(int(x.strip()))
 except (OSError,UnicodeError):pass
print(json.dumps(sorted(cards)))
"""
 existing=json.loads(subprocess.check_output(SSH+[host,'python3 -c '+shlex.quote(code)],text=True,timeout=25))
 quota=Path(os.environ['H_TWO_CARD_QUOTA'])
 prior=js(quota).get('gpus',[]) if quota.exists() else []
 if len(existing)>2:return []
 chosen=set(existing)
 for g in prior:
  if len(chosen)<2:chosen.add(g)
 for line in sorted(meter['gpu'].splitlines(),key=lambda x:(int(x.split(',')[2]),-int(x.split(',')[1]))):
  if len(chosen)>=2:break
  chosen.add(int(line.split(',')[0]))
 put(quota,dict(gpus=sorted(chosen),scope='all studies and sessions',time=time.time(),temporary_all_card_grant_expired=True))
 return chosen

def reserve_training(host,meter):
 reservation={}
 for p in (WORK/'training_jobs').glob('*/*/launch.json'):
  a=js(p)
  if a['host']==host and not(p.parent/'exit.json').exists():
   for gpu in a['gpus']:reservation[gpu]=reservation.get(gpu,0)+a.get('rank_peak_mib',24000)
 lines=[]
 for l in meter['gpu'].splitlines():
  gpu,free,load=map(int,l.split(','));free-=reservation.get(gpu,0);lines.append(f'{gpu},{max(0,free)},{load}')
 meter['gpu']='\n'.join(lines);return meter

def claim_resource(name,host,gpus,peak,exit_marker):
 """Visible, weighted reservations for other sessions sharing this resource pool."""
 p=LEASES/'allocations'/('H_joint_feedback_'+name.replace('/','_')+'.json')
 put(p,dict(schema=1,study='H_joint_feedback',job=name,host=host,gpus=gpus,peak_mib_per_gpu=peak,exit_marker=str(exit_marker),created=time.time()))

def external_reservations(host,meter):
 by={}
 for p in (LEASES/'allocations').glob('*.json'):
  a=js(p)
  if a.get('study')=='H_joint_feedback' or a.get('host')!=host:continue
  if a.get('exit_marker') and Path(a['exit_marker']).exists():continue
  for gpu in a['gpus']:by[gpu]=by.get(gpu,0)+a['peak_mib_per_gpu']
 meter['gpu']='\n'.join(f'{g},{max(0,f-by.get(g,0))},{l}' for g,f,l in (map(int,line.split(',')) for line in meter['gpu'].splitlines()))
 return meter


def resource_penalty(meter):
 load=meter.get('cpu_load',[0,0,0])[1]/max(1,meter.get('cpu_count',1))
 raw=meter.get('io_pressure') or ''
 io=next((float(v.split('=')[1]) for v in raw.splitlines()[0].split() if v.startswith('avg60=')),0) if raw else 0
 return 10*load+.2*io
