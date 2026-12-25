"""Wait for task completion filesystem events without polling GPUs or progress files."""

from jobs import *
import ctypes, select, struct
from collections import Counter

libc = ctypes.CDLL(None, use_errno=True)
fd = libc.inotify_init1(os.O_NONBLOCK)
watched = {}


def add(path):
    wd = libc.inotify_add_watch(fd, str(path).encode(), 0x100 | 0x80)
    if wd >= 0:
        watched[wd] = path


root = O / "native"
add(root)
for p in root.iterdir():
    if p.is_dir():
        add(p)
seen = {p.parent.name for p in root.glob("*/result.json")}
counts = Counter(js(root / job / "result.json")["stage"] for job in seen)
total = Counter(j["stage"] for j in rows("episodes"))
while len(seen) < len(rows("episodes")):
    ready, _, _ = select.select([fd], [], [], 600)
    data = os.read(fd, 65536) if ready else b""
    offset = 0
    while offset < len(data):
        wd, mask, cookie, length = struct.unpack_from("iIII", data, offset)
        offset += 16
        name = data[offset : offset + length].split(b"\0")[0].decode()
        offset += length
        path = watched.get(wd)
        if path is None:
            continue
        child = path / name
        if path == root and child.is_dir():
            add(child)
        if name == "result.json" and path.name not in seen and child.exists():
            record = js(child)
            seen.add(path.name)
            counts[record["stage"]] += 1
            if record["status"] == "error":
                print("task_error", path.name, flush=True)
            if counts[record["stage"]] == total[record["stage"]]:
                print("stage_finished", record["stage"], counts[record["stage"]], flush=True)
            elif len(seen) % 20 == 0:
                print("episodes_finished", len(seen), flush=True)
    # Lustre may not forward remote inotify events. Reconcile only on the
    # 600-second inspection boundary, or after a local completion event.
    for child in root.glob("*/result.json"):
        if child.parent.name in seen:
            continue
        record = js(child)
        seen.add(child.parent.name)
        counts[record["stage"]] += 1
        if record["status"] == "error":
            print("task_error", child.parent.name, flush=True)
        if counts[record["stage"]] == total[record["stage"]]:
            print("stage_finished", record["stage"], counts[record["stage"]], flush=True)
        elif len(seen) % 20 == 0:
            print("episodes_finished", len(seen), flush=True)
os.close(fd)
