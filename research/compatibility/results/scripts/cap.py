"""Concurrent reservation supervisor. The primary lease is shortened by all peer usage."""

from pathlib import Path
import os, json, time

o = Path(os.environ["O"])
d = o / "ledger"


def get(name):
    return json.loads((d / (name + ".json")).read_text())


prior = sum(get(n)["seconds_charged"] for n in ("p2", "p3", "core", "extra"))
assert prior < 1500
while get("native")["status"] == "reserved":
    z = get("native")
    pool = sum(get(n)["seconds_charged"] for n in ("pool1", "pool2", "pool3"))
    remaining = (28800 - prior - pool) / z["devices"] - (time.time() - z["start"])
    if remaining < 775 and not (o / "A/HOLD").exists():
        (o / "A/HOLD").touch()
        print("Stop new claims", time.time(), flush=True)
    if remaining < 45:
        (o / "A/STOP").touch()
        print("Final exit", time.time(), flush=True)
        break
    time.sleep(5)
print("budget watch complete")
