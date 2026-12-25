"""Small runtime helpers. The server supplies the A-bank records and native predictor."""

from .slots import branch_data


def panel(job, keep_rows, book, ts, tune):
    """Yield (anonymous metadata, private training row) once per decision, before phases.

    job is a dense.csv record. tune is indexed by (owner, name) as in pilot.py.
    The caller selects the indicated head and runs every phase in job['phases'].
    """
    def item(branch, r):
        label = tune[r["owner"], r["name"]]
        meta = dict(stage=job["stage"], head=job["head"], step=int(job["step"]),
                    branch=branch, row=f"{branch}@{r['f']}", frame=int(r["f"]),
                    role=r["role"], prob=label["prob"])
        return meta, dict(r, alpha=label["alpha"], base=label["base"])

    for branch in job["branches"].split():
        for r in branch_data(branch, book, ts)["decisions"]:
            yield item(branch, r)
    if int(job["keep_panel"]):
        for record in keep_rows:
            branch, tick = record["row"].split("@")
            r = next(z for z in book["keep"][ts[branch]] if int(z["f"]) == int(tick))
            yield item(branch, r)


def load_before_query(episode, frame):
    """Head to load before this native query, or None to keep the current head.

    Call before prediction on an isolated resident. At frame 148 do not reset
    the simulator, tracker, vision history, or the per-frame noise generator.
    """
    if frame == 0:
        return episode["initial_head"]
    cut = episode["swap_before_query"]
    if cut != "" and frame == int(cut):
        return episode["head"]
    return None
