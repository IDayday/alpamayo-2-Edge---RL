from episodes import *

groups = {"pool1": (65, 72, 8), "pool2": (63, 64, 2), "pool3": (59, 62, 2)}
guard(A)
assert (A / "roots_checked.json").exists()
planfile = O / "audit/parallel.json"
assert not planfile.exists()
lst = [r for r in tasks[58:72]]
assert not any((A / "tickets" / r["job"]).exists() for r in lst)
reservations = []
for r in lst[::-1]:
    rid = uuid.uuid4().hex
    t = dict(r, run_id=rid, ticket=time.time())
    with (A / "tickets" / r["job"]).open("x") as f:
        json.dump(t, f)
    reservations.append(t)
atomic(
    planfile,
    dict(
        tasks=reservations,
        groups=groups,
        seconds=780,
        lock=sha(A / "native.lock"),
        code={n: sha(O / "code" / n) for n in ["lease.py", "parallel.py", "reserve.py"]},
        renderer={n: sha(P.parent / n) for n in ["renderer.sh", "renderer9.sh"]},
    ),
)
print("reserved", len(lst))
