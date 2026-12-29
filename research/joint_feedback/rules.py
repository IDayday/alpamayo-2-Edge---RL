"""Preregistered H rules. Pure CPU arithmetic and public aggregate preview only."""
import csv
import json
import math
from collections import Counter
from pathlib import Path

RESEARCH = Path(__file__).resolve().parents[1]
ORDERS = ("1222251", "1222252")
VALIDATION_OFFSET = 20261229
FIRST_DELAYS = (10, 20)
WINDOW = 15


def rows(path):
    with (RESEARCH / path).open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def history(name):
    return json.loads((RESEARCH / "closed_loop_correction/results" / name).read_text())


def anchors():
    """Public structural fields only. Final eligibility uses private histories."""
    n = {r["case"]: int(r["candidate"])
         for r in rows("student_value/results/S2/frozen/assignments.csv")
         if r["arm"] == "N" and r["parent"] == "A"}
    menu = {}
    for r in rows("student_value/results/S1/bank/branches.csv"):
        c = r["case"]
        if n.get(c) == int(r["candidate"]):
            menu[c] = dict(f=int(r["start"]), duration=int(r["frames"]), drive=r["drive"],
                           decisions=int(r["decisions"]), ticks=set())
    for r in rows("compatibility/results/P1/substitutions.csv"):
        c = r["case"]
        if n.get(c) == int(r["idx"]):
            menu[c]["ticks"].add(int(r["tick"]))
    if set(menu) != set(n):
        raise ValueError("incomplete anchor mapping")
    return menu


def short_ticks(f, size, available):
    if size not in (1, 3):
        raise ValueError("use the original C length")
    q = tuple(f + 5 * j for j in range(size))
    if not set(q).issubset(available):
        raise ValueError("recover the missing historical decision, do not substitute")
    return q


def clocks(f, nominal_end, trained_ticks):
    """No outcome or response columns. Actor and real history resolved on server."""
    return [(g, tuple(t for t in range(g, g + WINDOW, 5) if t in trained_ticks))
            for g in (f + x for x in FIRST_DELAYS)
            if g in trained_ticks and g + WINDOW + 5 <= nominal_end]


def joint_slots(original_ids, pool_size):
    """Per case and order, repair slots only. None keeps the exact N occurrence."""
    if pool_size < 1:
        raise ValueError("no matched pair of labels")
    freq = Counter()
    j = 0
    out = []
    for old in original_ids:
        freq[old] += 1
        if freq[old] % 4:
            out.append(None)
        else:
            out.append(j % pool_size)
            j += 1
    if j < pool_size:
        raise ValueError("incomplete teaching opportunity")
    return out


def novelty(position_m, yaw_rad, speed_mps, steering, acceleration, target_speed):
    """Inputs: displacement norm, wrapped yaw and speed errors, five control differences."""
    diffs = (steering, acceleration, target_speed)
    if any(len(v) != 5 for v in diffs) or position_m < 0:
        raise ValueError("need one aligned valid planning cycle")
    if not all(math.isfinite(x) for x in [position_m, yaw_rad, speed_mps,
                                           *steering, *acceleration, *target_speed]):
        raise ValueError("non-finite difference")
    state = max(position_m, abs(yaw_rad) / .20, abs(speed_mps) / 2.)
    action = max(sum(abs(x) for x in v) / (5 * scale)
                 for v, scale in zip(diffs, (.085, .15, .8)))
    return state, action, state >= .10 and action >= .10


def coverage(panel):
    return len(panel) >= 6 and len(set(panel.values())) >= 4


def confirmed(panel, successes):
    wins = set(successes)
    if not wins.issubset(panel):
        raise ValueError("validation outside frozen panel")
    return (coverage(panel) and 3 * len(wins) >= 2 * len(panel)
            and len({panel[c] for c in wins}) >= 3)


def route(panel, successes, differing_single, single_gate=True):
    """Call only after completed observations. Technical faults never route to an easier arm."""
    if confirmed(panel, successes):
        return "feedback"
    if single_gate and coverage(differing_single):
        return "single_diagnostic"
    return "compression_only"


def budget(name):
    if name not in ("feedback", "single_diagnostic", "compression_only"):
        raise ValueError(name)
    arms = ("N", "C", "NS") + {"feedback": ("P", "J"),
                               "single_diagnostic": ("PS", "JS"),
                               "compression_only": ()}[name]
    heads = 2 * (len(arms) - 2)
    return dict(arms=arms, heads=heads, updates=3000 * heads, episodes=560 * len(arms))


def stable(z):
    return (all(z["orders"][o]["ds"] > 0 for o in ORDERS)
            and z["interval"][0] > 0 and z["delete_one"][0] > 0)


def local(z):
    return (stable(z) and z["mean"]["success"] > 0
            and z["mean"]["strict"] >= 0 and z["mean"]["fault"] <= 0)


def decision(groups):
    """Paired estimates X-Y on full/U/K/target. Check group membership before calling."""
    full, u, k, t = (groups[g] for g in ("full", "U", "K", "target"))
    repairs = all(u["orders"][o]["success"] >= 0 for o in ORDERS)
    use = (stable(full) and full["mean"]["ds"] >= 1.0 and repairs
           and full["mean"]["strict"] >= 0 and full["mean"]["fault"] <= 0)
    veto = (not repairs or k["mean"]["success"] < 0 or
            any(z["mean"]["strict"] < 0 or z["mean"]["fault"] > 0
                for z in (full, u, k, t)))
    k_risk = any(k["orders"][o]["success"] < 0 for o in ORDERS)
    return dict(local=bool(local(t)), use=bool(use), veto=bool(veto), k_risk=bool(k_risk))


def preview():
    menu = anchors()
    disc, g, counts, contract = (history(k + ".json") for k in
        ("discovery", "GATES", "group_counts", "training_contract"))
    windows = Counter()
    for a in menu.values():
        short_ticks(a["f"], 3, a["ticks"])
        for t, stamps in clocks(a["f"], a["f"] + a["duration"], a["ticks"]):
            windows[t - a["f"]] += 1
    by_order = {}
    exposure = {o: Counter() for o in ORDERS}
    for r in rows("student_value/results/S2/training/exposure.csv"):
        for o in ORDERS:
            if r["run"] == "S2_" + o + "_N":
                exposure[o][r["role"]] += int(r["slots"])
    for o in ORDERS:
        c = contract[o]
        if exposure[o] != Counter(c["positions"]):
            raise ValueError("original role totals differ")
        n = c["target_repair_positions"]
        delta = {group: {m: round(counts["C_"+o][group][m] - counts["N_"+o][group][m], 6)
                         for m in ("mean_ds", "success", "strict", "fault")}
                 for group in ("T", "U", "K", "full")}
        by_order[o] = dict(slots=n, fraction_of_repair=n/c["positions"]["repair"],
                           mean_repeats=n/c["unique_replacement_observations"],
                           historical_C_minus_N=delta)
    sizes = sorted(a["decisions"] for a in menu.values())
    ns = g["S"]["discovered"]
    return dict(status="preview_only", M=len(menu), S=ns, R=g["R"]["discovered"],
                first_three=len(menu), nominal_opportunities=dict(windows),
                original_decision_bounds=[sum(sizes[:ns]), sum(sizes[-ns:])],
                raw_first_failures_expected=disc["opportunities"]["duration_pairs"],
                orders=by_order, maximum_joint=budget("feedback"))


if __name__ == "__main__":
    print(json.dumps(preview(), ensure_ascii=False, indent=2))
