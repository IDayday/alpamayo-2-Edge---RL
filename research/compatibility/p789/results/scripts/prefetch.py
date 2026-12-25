"""Read ahead mapped NRE code pages during slow shared-disk renderer startup."""

import os, sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from jobs import authorize, guard

authorize()
ranges = {}
for pid in sys.argv[1:]:
    for row in Path("/proc", pid, "maps").read_text().splitlines():
        fields = row.split()
        if len(fields) != 6 or ".so" not in fields[-1] or "x" not in fields[1]:
            continue
        path = fields[-1]
        if not path.startswith("/") or "/dev/" in path:
            continue
        a, b = (int(v, 16) for v in fields[0].split("-"))
        length = b - a
        if length >= 32 * 1024**2:
            ranges[path] = (Path("/proc", pid, "root", path[1:]), int(fields[2], 16), length)


def ahead(item):
    p, offset, n = item
    guard()
    try:
        with p.open("rb") as f:
            block = 8 * 1024**2
            for i in range(0, n, block):
                os.posix_fadvise(f.fileno(), offset + i, min(block, n - i), os.POSIX_FADV_WILLNEED)
    except OSError as err:
        print(err.errno)


with ThreadPoolExecutor(3) as workers:
    list(workers.map(ahead, ranges.values()))
