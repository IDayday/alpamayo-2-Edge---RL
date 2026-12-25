"""Freeze virtual observations and their existing anchors before admitting P16 training."""

from jobs import *


def main():
    dest = O / "P16a"
    with claim(dest):
        if (dest / "frozen.json").exists():
            return
        tasks = [j for j in rows("episodes") if j["stage"] == "P16a"]
        if not all((O / "native" / j["job"] / "result.json").exists() for j in tasks):
            raise RuntimeError("virtual episodes still running")
        episodes = [js(O / "native" / j["job"] / "result.json") for j in tasks]
        for r in episodes:
            r["prediction_status"] = (
                "available"
                if r["status"] == "done" and not r.get("fallback") and not r.get("rc")
                else "unavailable"
            )
        savecsv(dest / "episodes.csv", episodes)
        anchors = []
        old = read(R / "research/compatibility/p13_14/results/plan/episodes.csv")
        for r in rows("anchor_inputs"):
            row = next(
                j
                for j in old
                if j["head"] == r["head"] and j["case"] == r["case"] and j["rep"] == "1"
            )
            result = js(OLD1314 / "native" / row["job"] / "result.json")
            anchors.append(dict(r, actual_job=row["job"], result=result))
        write(dest / "anchors.json", anchors)
        write(
            dest / "frozen.json",
            dict(
                stage="P16a",
                state="frozen",
                completed_at=time.time(),
                jobs=[j["job"] for j in tasks],
                training_P16b_started=False,
                technical_missing=[
                    r["job"] for r in episodes if r["prediction_status"] != "available"
                ],
            ),
        )


if __name__ == "__main__":
    main()
