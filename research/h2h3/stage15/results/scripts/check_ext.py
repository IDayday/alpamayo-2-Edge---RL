from common15 import *


def main():
    for p in (H / "readonly_copy", H / "frozen_predictions"):
        assert sha(p / "SHA256SUMS") == (H / "FREEZE_LOCK").read_text().strip()
        sp.run(["sha256sum", "--status", "-c", "SHA256SUMS"], cwd=p, check=True)
    for v in js(O / "B/heads.json").values():
        assert v["sha"] == sha(Path(v["path"]))
    assert sha(O / "lock.json") == (O / "LOCK").read_text().strip()
    assert sha(S / "SHA256SUMS") == js(O / "plan/limits.json")["stage1_sha256sums"]
    sp.run(["sha256sum", "--status", "-c", "SHA256SUMS"], cwd=S, check=True)
    assert sha(L0 / "library.json") == js(S / "frozen_predictions/freeze.json")["library_sha256"]
    assert sha(L0 / "proxy.pt") == js(S / "frozen_predictions/matrix_check.json")["proxy_sha"]
    assert sha(H / "inputs/rows.jsonl") == js(O / "lock.json")["anchors"]
    print("all seals verified", datetime.datetime.now(datetime.timezone.utc))


if __name__ == "__main__":
    main()
