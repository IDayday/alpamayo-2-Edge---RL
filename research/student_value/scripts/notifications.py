"""Local event feed, no remote notifications or periodic task sweeps."""
from jobs import *
import select,ctypes,struct
lease=authorize()
libc=ctypes.CDLL(None,use_errno=True)
fd=libc.inotify_init1(os.O_NONBLOCK)
libc.inotify_add_watch(fd,str(O/'logs').encode(),0x80)
# SSH does not allocate a TTY. Once its reader exits, a silent inotify
# process would otherwise block on the last job forever. Watch the output
# pipe for hangup/error without polling GPU status or waiting for a new job.
poller=select.poll()
poller.register(fd,select.POLLIN)
output=sys.stdout.fileno()
poller.register(output,select.POLLHUP | select.POLLERR)
print('listening',flush=True)
while True:
    wait=max(0,int(1000*(lease['until']-time.time()-60))) if lease else None
    events=dict(poller.poll(wait))
    if not events or output in events:break
    if not (events.get(fd,0) & select.POLLIN):break
    data=os.read(fd,65536);idx=0
    while idx<len(data):
        _,_,_,length=struct.unpack_from('iIII',data,idx);idx+=16
        name=data[idx:idx+length].split(b'\0')[0].decode();idx+=length
        if name.endswith('.rc'):print(name,flush=True)
