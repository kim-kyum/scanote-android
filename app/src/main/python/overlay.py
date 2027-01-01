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


def whole(images, texts, maths, pools, flat, u, W, H):
    """사진으로 남긴 그림(그래프)에서 이름표(P, Q, −1, y)만 떼어 다시 그린 것은 그림째 원본으로 돌린다: 떼어 낸 자리에 자국이 남고
    화살촉을 글자로 읽는다. 사진으로 둘 그림은 안의 것을 하나도 바꾸지 않는다(사용자, 1061). → 돌린 그림 수"""
    n = 0
    for e in images:
        b = edit.bbox(e, W, H)
        if min(b[2] - b[0], b[3] - b[1]) < 110 * u or (b[2] - b[0]) * (b[3] - b[1]) > 0.4 * W * H or e.get("xf"):
            continue
        box, got, go = list(b), [], True
        L = [(p, q, edit.bbox(q, W, H)) for p in (texts, maths) for q in p if not q.get("rot")]
        short = lambda q: len(name(q)) <= 3 and not any("가" <= c <= "힣" for c in name(q))
        while go:
            go = False
            for p, q, t in L:
                h = t[3] - t[1]
                if any(q is g[1] for g in got) or not short(q) or h > 0.3 * (b[3] - b[1]):
                    continue
                if t[0] < box[2] + 0.6 * h and t[2] > box[0] - 0.6 * h and t[1] < box[3] + 0.6 * h and t[3] > box[1] - 0.6 * h:
                    got.append((p, q, t))
                    box = [min(box[0], t[0]), min(box[1], t[1]), max(box[2], t[2]), max(box[3], t[3])]
                    go = True
        if len(got) < 3 or box[2] - box[0] > 1.5 * (b[2] - b[0]) or box[3] - box[1] > 1.5 * (b[3] - b[1]):
            continue
        m = 5 * u
        x0, y0, x1, y1 = (int(max(0, box[0] - m)), int(max(0, box[1] - m)), int(min(W, box[2] + m)), int(min(H, box[3] + m)))
        if any(_over(t, (x0, y0, x1, y1)) > 0.02 for p, q, t in L if not any(q is g[1] for g in got)):
            continue                                                          # 긴 글이 걸친다: 그림만 떼어 둔 대로
        dead = {id(g[1]) for g in got}
        for p in (texts, maths):
            p[:] = [q for q in p if id(q) not in dead]
        for p in pools:
            p[:] = [q for q in p if _over(edit.bbox(q, W, H), (x0, y0, x1, y1)) < 0.9]
        e.update(x=x0, y=y0, bgr=flat[y0:y1, x0:x1].copy(), alpha=np.full((y1 - y0, x1 - x0), 255, np.uint8))
        n += 1
    return n


def name(e):
    """글·식의 글자만"""
    import re
    return re.sub(r"\\(?:mathrm|operatorname|text|mathbf|mathit|scriptstyle|!|,)|[\s{}\\]", "", e.get("text") or e.get("latex") or e.get("tex") or "")
