"""Resolve P8 branch aliases before looking up real NavSafe cases."""

from jobs import *


def collect():
    write(
        O / "overlay.json",
        {
            j["branch"]: js(O / "features" / j["branch"] / "branch.json")
            for j in js(O / "camera.json")
        },
    )


def fix():
    todo = rows("p8_episodes")
    for j in todo:
        if j["case"].startswith("mix_"):
            j["case"] = "c065"
            j["job"] = j["job"].rsplit("_mix_", 1)[0] + "_c065_r" + j["rep"]
    savecsv(O / "plan/p8_episodes.csv", todo)
    savecsv(
        O / "plan/p8_proposals.csv",
        [r for r in rows("p8_proposals") if r["source"] in ("n032", "n034", "n036", "n038")],
    )
    savecsv(
        O / "plan/clock.csv",
        [
            dict(
                source="n018",
                stage="P7",
                case="c065",
                reason="precomputed p7_jobs and P4 source n018",
            ),
            dict(
                source="n018",
                stage="P8",
                case="c065",
                reason="not among the four P5 proposers in SERVER_TASK and README",
            ),
        ],
    )


if __name__ == "__main__":
    (collect if sys.argv[1] == "collect" else fix)()
