"""Use an authorized local container directly; retain existing SSH routing for peers."""
import json,os,sys
from pathlib import Path
host,command=sys.argv[1:3]
resources=json.loads((Path(os.environ['H_WORK'])/'authorization/resources.json').read_text())
local=any(r['alias']==host and r.get('pod')==os.uname().nodename for r in resources)
if local:os.execv('/bin/bash',['bash','--noprofile','--norc','-c',command])
os.execvp('ssh',['ssh','-n','-o','BatchMode=yes','-o','ConnectTimeout=12','-o','ServerAliveInterval=30',host,command])
