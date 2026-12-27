"""Local event feed, no remote notifications or periodic task sweeps."""
from jobs import *
import select,ctypes,struct
lease=authorize()
libc=ctypes.CDLL(None,use_errno=True)
fd=libc.inotify_init1(os.O_NONBLOCK)
libc.inotify_add_watch(fd,str(O/'logs').encode(),0x80)
print('listening',flush=True)
while True:
    wait=max(0,lease['until']-time.time()-60) if lease else None
    if not select.select([fd],[],[],wait)[0]:break
    data=os.read(fd,65536);idx=0
    while idx<len(data):
        _,_,_,length=struct.unpack_from('iIII',data,idx);idx+=16
        name=data[idx:idx+length].split(b'\0')[0].decode();idx+=length
        if name.endswith('.rc'):print(name,flush=True)
