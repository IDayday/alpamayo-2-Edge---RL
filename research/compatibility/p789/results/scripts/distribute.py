from jobs import *


def partitions(stage):
    todo = [j for j in rows(stage + "_episodes") if not j["reuse_job"]]

    def group(*cases):
        return [i for i, j in enumerate(todo, 1) if j["case"] in cases]

    if stage == "p9":
        keep = group("c108")
        return [
            ("35e0", "0,1,2,3,4,5,6,7", 23200, 24, group("c065")),
            ("worker-6", "0,1,2,3,4,5,6,7", 23300, 18, group("c205", "c187")),
            ("10001", "1,3", 23400, 4, keep[:4]),
            ("worker-7", "0,1,2,3,4,5,6,7", 23500, 8, keep[4:12]),
            ("worker-6", "4,5,6,7", 23700, 4, keep[12:]),
        ]
    if stage == "p8":
        jobs = group("c108", "c242") + group("c140") + group("c065")
        # Long runs first, with one isolated lane per card on worker-7.
        w7 = jobs[:8]
        left = jobs[8:]
        w6 = left[::2] + left[1::2][8:]
        b = left[1::2][:8]
        if len(w6) > 24:
            b += w6[24:]
            w6 = w6[:24]
        return [
            (h, ",".join(str(i) for i in range(min(8, len(ix)))), port, min(n, len(ix)), ix)
            for h, port, n, ix in [
                ("worker-7", 23800, 8, w7),
                ("worker-6", 23900, 24, w6),
                ("35e0", 24000, 16, b),
            ]
            if ix
        ]


if __name__ == "__main__":
    for host, cards, port, count, jobs in partitions(sys.argv[1]):
        print(host, cards, port, count, *jobs)
