"""Relay local completion notifications from a Lustre writer, without polling."""
from jobs import *
import ctypes,select,struct

authorize()
host=socket.gethostname()
alias='35e0' if '35e0' in host else next(a for a in ('worker-1','worker-6','worker-7') if a+'-' in host)
tags=[line.split()[1] for line in (O/'commands').read_text().splitlines()
      if line.split()[0]==alias and line.split()[3]!='meter']
libc=ctypes.CDLL(None,use_errno=True)
fd=libc.inotify_init1(os.O_NONBLOCK)
watched={}
def add(path):
    wd=libc.inotify_add_watch(fd,str(path).encode(),0x100|0x80|0x8)
    if wd>=0:watched[wd]=path
add(O/'logs')
add(O/'native')
for d in (O/'native').iterdir():
    if d.is_dir():add(d)
print('subscribed',alias,flush=True)
def finished(tag):
    path=O/'logs'/(tag+'.rc')
    return path.exists() and bool(path.read_text().strip())
while not all(finished(t) for t in tags):
    ready,_,_=select.select([fd],[],[],600)
    if not ready:
        print('inspection_boundary',alias,flush=True)
        continue
    data=os.read(fd,65536)
    offset=0
    while offset<len(data):
        wd,mask,cookie,length=struct.unpack_from('iIII',data,offset)
        offset+=16
        name=data[offset:offset+length].split(b'\0')[0].decode()
        offset+=length
        parent=watched.get(wd)
        if parent is None:continue
        path=parent/name
        if parent==O/'native' and path.is_dir():add(path)
        if name=='result.json' and path.exists():
            print('episode_finished',parent.name,js(path)['status'],flush=True)
        elif parent==O/'logs' and name.endswith('.rc') and path.stem in tags and mask&(0x8|0x80):
            print('worker_finished',alias,path.stem,path.read_text().strip(),flush=True)
print('worker_idle',alias,flush=True)
os.close(fd)
