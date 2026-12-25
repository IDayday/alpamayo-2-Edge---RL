"""Describe paired repeat variability without changing scored outcomes."""

from execution_h import *
from collections import Counter


def report():
    out = []
    for r in csvs(O / "analysis/replay_delta.csv"):
        a, c = r["plan"], r["case"]
        v, m, h = data(a, c, False)
        w, n, g = data(a, c, True)
        assert h == g

        def xy(x, y):
            return np.linalg.norm(
                np.array(x["selected_ego"]) - np.array(y["selected_ego"]), axis=-1
            )

        ps = list(zip(v["predictions"], w["predictions"]))
        assert all(j["frame"] == k["frame"] for j, k in ps)
        delta0 = xy(*ps[0])
        delta8 = xy(*next(pair for pair in ps if pair[0]["frame"] == 8))
        switch = ""
        if a in ["G01", "G10"]:
            t = ts[c]
            x, y = [js(O / f"eval/{panel}/{a}/done/{t}")["host"] for panel in ("full", "repeat")]
            switch = int(x != y)
        out.append(
            dict(
                plan=a,
                case=c,
                changed_host=switch,
                strict_flip=r["strict_flip"],
                warmup0_mean_plan_diff_m=delta0.mean(),
                warmup0_max_plan_diff_m=delta0.max(),
                first_control_mean_plan_diff_m=delta8.mean(),
                first_control_max_plan_diff_m=delta8.max(),
            )
        )
    writecsv(O / "analysis/repeat_plan.csv", out)


if __name__ == "__main__":
    report()
