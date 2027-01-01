"""글·식 위아래에 얹힌 것 정리(1063): 식 위에 남은 사진 조각, 글자 사이로 쪼개진 형광펜, 줄에서 혼자 흐린 식."""
import cv2
import numpy as np

import edit


def _over(a, b):
    """a 가운데 b에 덮인 몫"""
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    return w * h / max(1e-6, (a[2] - a[0]) * (a[3] - a[1])) if w > 0 and h > 0 else 0.0


def scraps(images, maths, W, H):
    """식으로 다시 그린 자리에 사진으로 또 남은 조각을 지운다(같은 글자가 두 겹으로 보였다). → 지운 수"""
    M = [edit.bbox(m, W, H) for m in maths]
    M = [(b[0], b[1] - 0.15 * (b[3] - b[1]), b[2], b[3] + 0.15 * (b[3] - b[1])) for b in M]
    n = len(images)
    images[:] = [e for e in images if not any(_over(b, m) > 0.85 for b in [edit.bbox(e, W, H)] for m in M)]
    return n - len(images)


def _tint(e):
    """옅은 색 조각(형광펜)인가 → 색 또는 None"""
    if e["type"] == "group":
        T = [_tint(q) for q in e["items"]]
        return None if not T or any(t is None for t in T) else T[0]
    if e["type"] not in ("path", "ellipse", "rect", "line") or e.get("bgr") is None:
        return None
    c = np.asarray(e["bgr"], float)
    return c if c.shape == (3,) and c.min() > 150 and c.max() - c.min() > 14 else None


def marker(pools, texts, maths, flat, u, W, H):
    """한 줄의 글자 사이로 쪼개진 형광을 띠 하나로. → 만든 띠의 수"""
    C = [(p, e, edit.bbox(e, W, H), c) for p in pools for e in p for c in [_tint(e)] if c is not None]
    if len(C) < 3:
        return 0
    n = 0
    for m in [edit.bbox(e, W, H) for e in list(maths) + list(texts) if not e.get("rot")]:
        h = m[3] - m[1]
        if m[2] - m[0] < 2 * h:
            continue
        near = (m[0] - 0.6 * h, m[1] - 0.45 * h, m[2] + 0.6 * h, m[3] + 0.45 * h)
        G = [q for q in C if _over(q[2], near) > 0.95]
        if len(G) < 3:
            continue
        col = np.median([q[3] for q in G], 0)
        G = [q for q in G if np.abs(q[3] - col).max() < 16]
        if len(G) < 3:
            continue
        x0, y0 = max(0, int(near[0])), max(0, int(near[1]))
        z = flat[y0:int(near[3]) + 1, x0:int(near[2]) + 1].astype(float)
        way = (col - 255) / max(1.0, np.linalg.norm(col - 255))             # 흰 종이에서 그 색 쪽으로 얼마나 갔나(검은 글자는 빼고)
        d = z - 255
        along = d @ way
        on = (along > 0.4 * np.linalg.norm(col - 255)) & (np.linalg.norm(d - along[..., None] * way, axis=2) < 12)
        ink = z.min(2) < 150
        on = cv2.morphologyEx((on | cv2.dilate(ink.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) * 1
        tint = cv2.morphologyEx(((along > 0.4 * np.linalg.norm(col - 255)) & ~ink).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        r, k = np.nonzero(tint.mean(1) > 0.25)[0], np.nonzero(tint.mean(0) > 0.25)[0]
        if len(r) < 0.5 * h or len(k) < 0.5 * (m[2] - m[0]) or on[r[0]:r[-1] + 1, k[0]:k[-1] + 1].mean() < 0.8:
            continue
        b = (x0 + k[0], y0 + r[0], x0 + k[-1] + 1, y0 + r[-1] + 1)
        G = [q for q in G if _over(q[2], (b[0] - 6 * u, b[1] - 6 * u, b[2] + 6 * u, b[3] + 6 * u)) > 0.9]
        dead = {id(q[1]) for q in G}
        for p in pools:
            p[:] = [e for e in p if id(e) not in dead]
        C = [q for q in C if id(q[1]) not in dead]
        px = flat[b[1]:b[3], b[0]:b[2]][tint[r[0]:r[-1] + 1, k[0]:k[-1] + 1] > 0]
        pools[0].insert(0, dict(type="rect", x=float(b[0]), y=float(b[1]), w=float(b[2] - b[0]), h=float(b[3] - b[1]), rx=round(0.12 * (b[3] - b[1]), 2),
                                bgr=np.median(px, 0).round().astype(np.uint8)))
        n += 1
    return n


def tone(maths, texts, W, H):
    """같은 줄의 글은 검은데 혼자 회색인 식은 흐리게 찍힌 것이다 → 줄의 색으로. → 고친 수"""
    T = [(edit.bbox(e, W, H), np.asarray(e["bgr"], float)) for e in texts if e.get("bgr") is not None and not e.get("rot")]
    n = 0
    for m in maths:
        if m.get("bgr") is None:
            continue
        c = np.asarray(m["bgr"], float)
        if c.min() < 60 or c.max() - c.min() > 24:
            continue
        b = edit.bbox(m, W, H)
        h = b[3] - b[1]
        L = [q for r, q in T if min(r[3], b[3]) - max(r[1], b[1]) > 0.5 * min(h, r[3] - r[1]) and max(r[0] - b[2], b[0] - r[2]) < 1.5 * h]
        if L and all(q.max() < 60 for q in L):
            m["bgr"] = np.asarray(L[0]).round().astype(np.uint8)
            n += 1
    return n
