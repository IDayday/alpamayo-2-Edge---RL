"""Extra shared lanes consume distinct still-unissued primary tickets. No new trials."""

import episodes as e
from episodes import *

tag = os.environ["GPU_JOB_NAME"]
slot = int(os.environ["FIRST"])
last = int(os.environ["LAST"])
queue = tasks[slot - 1 : last]


def take_pool():
    with mutex:
        guard(A)
        if (A / "HOLD").exists():
            return None
        if not queue:
            return None
        r = queue.pop(0)
        ticket = A / "tickets" / r["job"]
        t = js(ticket)
        assert t["head"] == r["head"] and not (A / "runs" / r["job"]).exists()
        return r, t["run_id"]


assert (A / "roots_checked.json").exists()
e.take = take_pool
if __name__ == "__main__":
    e.main()
