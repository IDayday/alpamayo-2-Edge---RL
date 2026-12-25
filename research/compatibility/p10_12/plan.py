"""Emit input schedules. No model, simulator or outcome fields are needed."""
import argparse
import csv
from itertools import product
from pathlib import Path

HERE = Path(__file__).resolve().parent
PREV = HERE.parent / "p789"
STUDY = HERE.parents[1] / "h2h3"
SEEDS = (1222240, 1222241)
A, C = "c140-0", "c242-7"
S, R = "mix_n038_1_S", "mix_n036_2_R"
B = ("c065-14", "c065-12", S, R)
PANEL = [
    ("c116", "d04", 0, 1, 98), ("c215", "d05", 3, 4, 8),
    ("c256", "d07", 0, 5, 178), ("c238", "d10", 0, 1, 308),
    ("c267", "d11", 0, 1, 8), ("c152", "d18", 12, 14, 63),
    ("c031", "d21", 6, 7, 138), ("c051", "d27", 0, 2, 128),
    ("c133", "d28", 0, 2, 18), ("c004", "d32", 4, 6, 23),
    ("c012", "d36", 2, 3, 8), ("c080", "d43", 4, 8, 8),
]


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def base(seed, a, b):
    if b in B[:2]:
        tag = "p5" if a == A else "wide1"
        return f"{tag}_{seed}_AB" + ("p" if b == B[1] else ""), ("P5" if a == A else "P3")
    if b == S and a == A:
        return f"p8_{seed}_AB_{a}_{b}", "P8"
    stage = "P11a" if b == S else "P11b"
    return f"{stage.lower()}_{seed}_AB_{a}_{b}", stage


def single_b(seed, b):
    if b in B[:2]:
        return f"wide1_{seed}_B" + ("p" if b == B[1] else "")
    return ("p8" if b == S else "p11b") + f"_{seed}_B_{b}"


def headrow(stage, head, seed, role, a, b, source, control=""):
    return dict(stage=stage, head=head, seed=seed, role=role, a=a, b=b,
                active_a=int(role == "AB"), active_b=1, template=f"wide1_{seed}_{role}",
                init="root", steps=100, source=source, mask_frame=193 if stage == "P11c" else "",
                control_head=control)


def episode(h, case, purpose, rep, position):
    stage, head = h["stage"], h["head"]
    return dict(job=f'{stage.lower()}_{head}_{case}_r{rep}', stage=stage, head=head,
                case=case, purpose=purpose, rep=rep, eval_seed=0, mode="full", reuse_job="",
                train_seed=h["seed"], block=f'{h["seed"]}_{case}_r{rep}', position=position,
                initial_head=head, swap_before_query="", first_control=8)


def dense(stage, head, step, branches):
    return dict(stage=stage, head=head, step=step, branches=" ".join(branches),
                keep_panel=int(head != "root"), phases="0 1 2 3 4 5 6 7 8 9", K=1)


def dev(keep):
    panel, assignments = [], []
    for i, (case, drive, x, y, f) in enumerate(PANEL):
        panel.append(dict(block=f"D{i//4+1}", position=1+i%4, case=case, drive=drive,
                          entry=f, left=f"{case}-{x}", right=f"{case}-{y}", split="development"))
    for start in range(0, len(panel), 4):
        group = panel[start:start+4]
        for bits in product(("left", "right"), repeat=4):
            label = "".join("1" if b == "right" else "0" for b in bits)
            block = group[0]["block"]
            assignments.append(dict(block=block, assignment=f"{block}_{label}",
                                    **{f"b{i+1}": p[b] for i, (p, b) in enumerate(zip(group, bits))}))
    held = {r["row"].split("@")[0] for r in keep}
    data = read(STUDY / "stage15/results/D/catalog.csv")
    excluded = ({p["drive"] for p in panel} | {r["drive"] for r in data if r["case"] in held}
                | set("d06 d17 d31 d16 d33 d35 d42 d08 d30".split()))
    retained = [dict(case=r["case"], drive=r["drive"]) for r in data
                if r["keep_train"] == "1" and r["drive46"] == "0" and r["drive"] not in excluded]
    return dict(p12_panel=panel, p12_assignments=assignments, p12_retain=retained)


def build():
    keep = read(PREV / "design/keep.csv")
    heads, new, matrix, episodes, full, fm4 = [], [], [], [], [], []
    probes = [dense("P11b", "root", 0, [R])]
    for seed in SEEDS:
        for a, b in product((A, C), B):
            name, src = base(seed, a, b)
            solo = "p5" if a == A else "wide1"
            matrix.append(dict(seed=seed, a=a, b=b, case_b="c065", solo_a=f"{solo}_{seed}_A",
                               solo_b=single_b(seed, b), joint=name, source=src,
                               fresh_full="P10" if a == A and b != R else src if src.startswith("P11") else ""))
            if a == A and b != R:
                heads.append(headrow("P10", name, seed, "AB", a, b, src))
            if src.startswith("P11"):
                new.append(headrow(src, name, seed, "AB", a, b, "new"))
        new.append(headrow("P11b", single_b(seed, R), seed, "B", C, R, "new"))
        for b in (B[0], S):
            new.append(headrow("P11c", f"p11c_{seed}_AB_{A}_{b}_mask193", seed,
                               "AB", A, b, "new", base(seed, A, b)[0]))
        refs = [h for h in heads if h["seed"] == seed]
        for rep in (1, 2, 3):
            for case, purpose in (("c140", "A"), ("c065", "B")):
                for i in range(3):
                    episodes.append(episode(refs[(rep-1+i) % 3], case, purpose, rep, i+1))
    new.sort(key=lambda h: (h["stage"], h["seed"], h["role"] != "B", h["head"]))
    for h in new:
        ab = h["role"] == "AB"
        branches = ([h["a"]] if ab else []) + [h["b"]]
        for k in (50, 100):
            probes.append(dense(h["stage"], h["head"], k, branches))
        for rep in (1, 2, 3):
            if ab:
                full.append(episode(h, h["a"].split("-")[0], "A", rep, ""))
            full.append(episode(h, "c065", "B", rep, ""))
            if ab and rep <= 2:
                full.append(episode(h, "c108", "keep", rep, ""))
    for h in heads + new:
        if h["role"] == "AB" and (h["source"] == "new" or h["b"] == B[1]):
            fm4.append(dict(stage=h["stage"], head=h["head"], source=h["source"], step=100,
                            panel="keep", noise="62001 62002 62003 62004", inference_step=10))
    patch = [dict(job=f"p10_n025_{f}_S", source="n025", stage="P10", case="c242",
                  head="wide1_1222241_AB", seed=1222241, prefix="student", cut=f,
                  actor="S", switch_to_P=188, eval_seed=0) for f in (148, 153, 158)]
    history = []
    for r in read(PREV / "results/plan/p8_episodes.csv"):
        history.append(dict(head=r["head"], case=r["case"], rep=r["rep"], alias=r["job"],
                            origin="P456" if r["reuse_job"] else "P789", actual_job=r["reuse_job"] or r["job"]))
    for r in read(HERE.parent / "p456/results/plan/episodes.csv"):
        if r["head"] in {base(s, A, B[1])[0] for s in SEEDS} and r["mode"] == "full":
            history.append(dict(head=r["head"], case=r["case"], rep=r["rep"], alias="",
                                origin="P456", actual_job=r["job"]))
    return dict(p10_heads=heads, p10_episodes=episodes, p10_patch=patch,
                p11_heads=new, p11_episodes=full, p11_dense=probes, fm4=fm4, keep=keep,
                joint_matrix=matrix, history=history, **dev(keep))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dest", type=Path)
    dest = ap.parse_args().dest
    dest.mkdir(parents=True, exist_ok=True)
    for name, rows in build().items():
        with (dest / (name + ".csv")).open("w", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=rows[0].keys(), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
