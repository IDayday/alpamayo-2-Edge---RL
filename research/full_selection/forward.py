"""The three fixed pre-training objectives. No simulator outcomes or head comparisons."""
import numpy as np


def assignment(arm, menu_rows, token_by_case, book, nearest=None):
    """Return the archive's token -> owner mapping. nearest is already in this form."""
    if arm == 'N':
        return {token_by_case[r['case']]: nearest[token_by_case[r['case']]] for r in menu_rows}
    return {token_by_case[r['case']]: book['groups'][token_by_case[r['case']]][int(r[arm])]
            for r in menu_rows}


def forward(owners, gram, prior):
    """gram[owner] = (H_i, q_i, d_i). Prior includes the A retention term exactly once."""
    B = np.asarray(prior, dtype=np.float64)
    H = B.copy()
    q = np.zeros(len(B), dtype=np.float64)
    D = local = 0.0
    for owner in owners:
        h, v, d = gram[owner]
        h = np.asarray(h, dtype=np.float64)
        v = np.asarray(v, dtype=np.float64).reshape(-1)
        d = float(d)
        D += d
        H += h
        q += v
        local += d - float(v @ np.linalg.solve(h + B / len(owners), v))
    return dict(distance=D, independent=local, shared=D-float(q @ np.linalg.solve(H, q)))


def cached_terms(keys, lengths, alpha, y, H, q, wanted):
    """Adapt the cached A arrays. Supply CPU NumPy arrays in the original owner order."""
    out = {}
    i = 0
    for k,(owner,n) in enumerate(zip(keys,lengths)):
        j = i + int(n)
        if owner in wanted:
            a = np.asarray(alpha[i:j], dtype=np.float64)
            t = np.asarray(y[i:j], dtype=np.float64)
            out[owner] = (H[k], q[k], float(np.sum(a * t**2)))
        i = j
    return out
