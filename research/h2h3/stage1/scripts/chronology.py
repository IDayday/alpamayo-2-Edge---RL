"""Publish timing and provenance without private host and scenario identifiers."""

from common_h import *
from datetime import datetime, timezone


def utc(t):
    return datetime.fromtimestamp(t, timezone.utc).isoformat()


def capture():
    f = js(O / "frozen_predictions/provenance.json")
    lock = js(O / "DRIFT_LOCK")
    out = dict(
        frozen_utc=f["utc"],
        freeze_manifest_sha256=sha(O / "frozen_predictions/SHA256SUMS"),
        training={},
        drift_lock_utc=utc(lock["time"]),
        drift_lock_sha256=sha(O / "DRIFT_LOCK"),
        rollouts={},
    )
    for a in ["G01", "G10"]:
        t = O / "training" / a
        meta = js(t / "result.json")
        timing = [js(t / f"timing{i}.json") for i in (0, 1)]
        first, last = min(r["start"] for r in timing), max(r["end"] for r in timing)
        assert f["utc"] < utc(first) < utc(last) < utc(lock["time"])
        assert sha(t / "design.json") == f["design_sha256"][a] == meta["study"]
        out["training"][a] = dict(
            start_utc=utc(first),
            end_utc=utc(last),
            steps=meta["updates"],
            parent_sha256=meta["source"],
            parameters=meta["params"],
            trainer_body_sha256=sha(t / "executed.py"),
            design_sha256=meta["study"],
            journal_sha256=sha(t / "training.jsonl"),
            head_sha256=meta["sha256"],
        )
    for folder in sorted((O / "eval").glob("*/*")):
        r = [js(p) for p in (folder / "done").iterdir()]
        start = min(x["started"] for x in r)
        end = max(x["started"] + x["elapsed"] for x in r)
        if folder.name in ("G01", "G10"):
            assert start > lock["time"]
        assert all(x["ok"] and x["rc"] == 0 for x in r)
        assert len(set(x["sha256"] for x in r)) == 1
        out["rollouts"][folder.parent.name + "_" + folder.name] = dict(
            first_start_utc=utc(start),
            last_finish_utc=utc(end),
            count=len(r),
            head_sha256=r[0]["sha256"],
        )
    dump(O / "analysis/chronology.json", out)


if __name__ == "__main__":
    capture()
