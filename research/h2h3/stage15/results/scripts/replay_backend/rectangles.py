import numpy as np, shapely as sh


def boxes(z):
    x, y, h, l, w = z.T
    dx = l[:, None] * np.array([-0.5, 0.5, 0.5, -0.5])
    dy = w[:, None] * np.array([-0.5, -0.5, 0.5, 0.5])
    co = np.cos(h[:, None])
    si = np.sin(h[:, None])
    return sh.polygons(
        np.stack([x[:, None] + dx * co - dy * si, y[:, None] + dx * si + dy * co], axis=-1)
    )


def penetration(p, q):
    # Separating-axis translation for two intersecting rectangles
    a, b = [np.array(v.exterior.coords)[:4] for v in (p, q)]
    axes = np.concatenate([np.diff(r[:3], axis=0) for r in (a, b)])
    axes /= np.linalg.norm(axes, axis=1, keepdims=True)
    u = a @ axes.T
    v = b @ axes.T
    return -max(0.0, min((u.max(0) - v.min(0)).min(), (v.max(0) - u.min(0)).min()))
