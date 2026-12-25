"""Receive log-completion events instead of polling task status."""

from jobs import *
import ctypes, select

tags = sys.argv[1:]
libc = ctypes.CDLL(None, use_errno=True)
fd = libc.inotify_init1(os.O_NONBLOCK)
libc.inotify_add_watch(fd, str(O / "logs").encode(), 0x8 | 0x80 | 0x100)
def finished(tag):
    path = O / "logs" / (tag + ".rc")
    return path.exists() and bool(path.read_text().strip())

while not all(finished(tag) for tag in tags):
    ready, _, _ = select.select([fd], [], [], 600)
    if ready:
        os.read(fd, 65536)
os.close(fd)
if any((O / "logs" / (tag + ".rc")).read_text().strip() != "0" for tag in tags):
    raise SystemExit(1)
