"""End only this run's sampler groups after their recorded source job exits."""

from jobs import *
import signal

authorize()
host = socket.gethostname()
for line in (O / "commands").read_text().splitlines():
    worker, tag, devices, mode, *args = line.split()
    if mode != "meter" or (len(sys.argv) < 2 and not (O / "logs" / (args[0] + ".rc")).exists()):
        continue
    path = O / "logs" / (tag + ".pid")
    if not path.exists():
        continue
    pgid = int(path.read_text())
    for proc in Path("/proc").glob("[0-9]*"):
        try:
            pid = int(proc.name)
            if os.getpgid(pid) != pgid:
                continue
            if str(CODE / "meter.py").encode() not in (proc / "cmdline").read_bytes():
                continue
            if ("O=" + str(O)).encode() not in (proc / "environ").read_bytes().split(b"\0"):
                continue
            os.killpg(pgid, signal.SIGTERM)
            break
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
