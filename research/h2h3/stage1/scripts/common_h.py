from base import *
import csv, hashlib

O = Path(os.environ["O"])
R0 = O / "source"
D0 = O / "protocol/design"
L0 = Y / "study/main"


def csvs(p):
    return list(csv.DictReader(p.open()))


def dump(p, v):
    p.write_text(json.dumps(v, indent=2, ensure_ascii=False) + "\n")


def writecsv(p, rows):
    with p.open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


root = js(Y / "reports/root/rows.json")
ts = {f"c{i:03d}": t for i, t in enumerate(sorted(root), 1)}
cs = {v: k for k, v in ts.items()}
book = js(L0 / "library.json")
plans = {a: js(D0 / (a + ".json")) for a in ["G00", "G01", "G10", "G11"]}
arms = {
    a: {ts[c]: book["groups"][ts[c]][j] for c, j in z["case_candidate"].items()}
    for a, z in plans.items()
}


def reverse(z):
    return {cs[t]: book["groups"][t].index(k) for t, k in z.items()}


def signature(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


cases = {r["case"]: r for r in csvs(D0 / "cases.csv")}
