"""점을 선으로 이은 그림(별자리·분자 모형·연결도)을 스캔에서 바로 다시 세운다(1061).
윤곽을 색마다 나누어 따라 그리면 가는 선은 토막 나고(반은 검정, 반은 회색) 선에 붙은 점은 사라졌다. 여기서는 스캔에서 속이 찬 점과 고리를 찾고,
두 점 사이가 끝까지 진하면 이어진 것으로 본다. 그 자리의 조각들을 걷어 내고 점·선·고리를 한 벌로 새로 놓는다."""
import math
import re

import cv2
import numpy as np

import edit


def _discs(gray, boxes, u):
    """글자 밖의 속이 찬 동그란 점들 [(cx, cy, r)]"""
    H, W = gray.shape
    dark = (cv2.GaussianBlur(gray, (0, 0), 0.8 * u) < 160).astype(np.uint8)      # 얼룩진 인쇄: 점 속이 군데군데 옅다
    k = max(4, int(round(4.6 * u)))
    op = cv2.morphologyEx(dark, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    n, cc, st, ct = cv2.connectedComponentsWithStats(op, connectivity=8)
    out = []
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if not 5 * u <= max(w, h) <= 36 * u:
            continue
        cx, cy, r = float(ct[i][0]), float(ct[i][1]), math.sqrt(a / math.pi)
        if max(w, h) > 1.32 * min(w, h) + 1 or a < 0.66 * w * h:
            # 좁은 각으로 만나는 두 선이 점에 붙어 길쭉해졌다: 가장 속이 깊은 자리의 원만
            t = cv2.distanceTransform(np.pad((cc[y:y + h, x:x + w] == i).astype(np.uint8), 1), cv2.DIST_L2, 5)
            _, r, _, (px, py) = cv2.minMaxLoc(t)
            if r < 4.5 * u or math.pi * r * r < 0.55 * a:
                continue
            cx, cy = x + px - 1.0, y + py - 1.0
        if any(b[0] - 1 < cx < b[2] + 1 and b[1] - 1 < cy < b[3] + 1 for b in boxes):
            continue
        # 둘레가 대체로 하얗다(굵은 획·까만 띠의 끝이 아니다)
        t = np.linspace(0, 2 * math.pi, 40, endpoint=False)
        X, Y = (cx + (r + 4.5 * u) * np.cos(t)).round().astype(int), (cy + (r + 4.5 * u) * np.sin(t)).round().astype(int)
        if X.min() < 0 or Y.min() < 0 or X.max() >= W or Y.max() >= H or (gray[Y, X] > 185).mean() < (0.72 if r > 3.15 * u else 0.92):
            continue
        out.append((cx, cy, r + 0.35))
    return out


def _ring(gray, cx, cy, u, reach=3):
    """그 자리에 빈 고리가 있으면 (cx, cy, r, 굵기, 진하기)"""
    H, W = gray.shape
    R = int(20 * u)
    x0, y0 = int(cx) - R, int(cy) - R
    if x0 < 0 or y0 < 0 or x0 + 2 * R >= W or y0 + 2 * R >= H:
        return None
    t = np.linspace(0, 2 * math.pi, 48, endpoint=False)
    rs = np.arange(5 * u, 18 * u, 0.5)
    best = None
    for dx in np.arange(-reach, reach + 0.1, 1.0):
        for dy in np.arange(-3, 3.1, 1.0):
            X = np.clip((cx + dx + rs[:, None] * np.cos(t)).round().astype(int), 0, W - 1)
            Y = np.clip((cy + dy + rs[:, None] * np.sin(t)).round().astype(int), 0, H - 1)
            v = 255.0 - gray[Y, X]
            m = v.mean(1)
            j = int(m.argmax())
            s = m[j] - 0.5 * v[j].std()
            if best is None or s > best[0]:
                best = (s, j, m, dx, dy, v[j])
    s, j, m, dx, dy, v = best
    r = float(rs[j])
    if r < 7 * u or m[j] < 60 or (v > 0.5 * np.median(v)).mean() < 0.85 or m[rs <= max(rs[0], 0.55 * r)].mean() > 0.35 * m[j]:
        return None
    wide = float((m > 0.5 * m[j]).sum() * 0.5)
    if wide > 6 * u:
        return None
    return cx + dx, cy + dy, r, max(1.5 * u, 0.85 * wide), 255.0 - float(np.percentile(v, 60))


def _solid(gray, a, b, rings, u):
    """점 a와 b 사이가 끝까지 진한 선인가: (진한 몫, 진하기, 지나간 고리)"""
    L = math.hypot(b[0] - a[0], b[1] - a[1])
    dx, dy = (b[0] - a[0]) / L, (b[1] - a[1]) / L
    s = np.arange(a[2] + 3 * u, L - b[2] - 3 * u, 1.0)
    if len(s) < 8 * u:
        return None
    o = np.arange(-4, 5) * max(1.0, 0.8 * u)
    X = a[0] + dx * s[:, None] - dy * o
    Y = a[1] + dy * s[:, None] + dx * o
    v = gray[np.clip(Y.round().astype(int), 0, gray.shape[0] - 1), np.clip(X.round().astype(int), 0, gray.shape[1] - 1)].astype(np.float32)
    low = v.min(1)
    free = np.ones(len(s), bool)
    hit = []
    for q in rings:
        t = (q[0] - a[0]) * dx + (q[1] - a[1]) * dy
        d = abs((q[0] - a[0]) * dy - (q[1] - a[1]) * dx)
        if d < 0.7 * q[2] and 0 < t < L:
            free &= np.abs(s - t) > q[2] + 3 * u
            hit.append((t, q))
    if free.sum() < 0.35 * len(s):
        return None
    side = np.median(np.r_[v[free][:, 0], v[free][:, -1]])
    return float((low[free] < 172).mean()), float(np.median(low[free])), hit, float(side)


def run(texts, pools, gray, u, W, H, S):
    """(점, 선, 고리의 수) 또는 None"""
    B = [edit.bbox(e, W, H) for e in texts if not e.get("rot") and len(e["text"].strip()) > 1]
    D = _discs(gray, B, u)
    if len(D) < 8:
        return None
    for e in list(texts):                                  # 점을 글자로 읽은 것('e', '①.')
        if len(e["text"].strip()) < 2 and not e.get("rot"):
            b = edit.bbox(e, W, H)
            if any(b[0] < d[0] < b[2] and b[1] < d[1] < b[3] and 2 * d[2] > 0.5 * (b[2] - b[0]) for d in D):
                texts[:] = [k for k in texts if k is not e]
    seen = []                                              # 이름표에 글자로 딸려 간 고리('O M29')
    for e in texts:
        m = re.match(r"[OoQㅇ○0] ?(?=[A-Z]\d)", e["text"])
        if not m or e.get("rot"):
            continue
        X = edit.char_layout(e)[0]
        q = _ring(gray, (X[0][0] + X[0][1]) / 2, e["y"] - 0.36 * e["size"], u, 9)
        if q is None:
            continue
        kin = [k["size"] for k in texts if k is not e and re.fullmatch(r"[A-Z]\d{1,3}", k["text"].strip())]
        x0, x1 = X[m.end()][0], X[-1][1]
        e.update(text=e["text"][m.end():], fit=None, wsp=0.0, x=x0)
        if kin:
            e["y"] += 0.36 * (float(np.median(kin)) - e["size"])
            e["size"] = float(np.median(kin))
        e["x"] += (x0 + x1) / 2 - (e["x"] + edit._right(e)) / 2
        seen.append(q)
    if seen:
        B = [edit.bbox(e, W, H) for e in texts if not e.get("rot")]
    flat = []

    def look(z):
        for e in z:
            if e.get("type") == "group":
                look(e["items"])
            elif "table" not in e and e.get("type") in ("path", "line", "ellipse", "rect", "polygon"):
                flat.append(e)
    for z in pools:
        look(z)
    box = {id(e): edit.bbox(e, W, H) for e in flat}
    rings = seen
    cs, tree = cv2.findContours((gray < 175).astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    for k, c in enumerate(cs):                             # 구멍의 모양으로 고리를 찾는다(선이 지나가도 구멍은 남는다)
        if tree[0][k][3] < 0:
            continue
        x, y, w, h = cv2.boundingRect(c)
        if 8 * u < max(w, h) < 32 * u and max(w, h) < 1.5 * min(w, h) and cv2.contourArea(c) > 0.5 * w * h:
            c = (x + (w - 1) / 2, y + (h - 1) / 2)
            if any(math.hypot(c[0] - q[0], c[1] - q[1]) < 0.8 * q[2] for q in rings) or any(math.hypot(c[0] - d[0], c[1] - d[1]) < d[2] for d in D) or any(q[0] < c[0] < q[2] and q[1] < c[1] < q[3] for q in B):
                continue
            q = _ring(gray, *c, u)
            if q and not any(math.hypot(q[0] - k[0], q[1] - k[1]) < 0.8 * k[2] for k in rings):
                rings.append(q)
    E = []
    for i, a in enumerate(D):
        for b in D[i + 1:]:
            L = math.hypot(b[0] - a[0], b[1] - a[1])
            if not a[2] + b[2] + 9 * u < L < 520 * u:
                continue
            q = _solid(gray, a, b, rings, u)
            if q is None or q[0] < (0.94 if L > 90 * u else 0.87) or q[3] < 200:
                continue
            dx, dy = (b[0] - a[0]) / L, (b[1] - a[1]) / L
            if any(c is not a and c is not b and a[2] < (c[0] - a[0]) * dx + (c[1] - a[1]) * dy < L - b[2] and abs((c[0] - a[0]) * dy - (c[1] - a[1]) * dx) < c[2] + 2 * u for c in D):
                continue                                   # 사이의 점을 거쳐 이어진 것
            if min(abs(b[0] - a[0]), abs(b[1] - a[1])) < 1.2 * u:
                continue                                   # 가로·세로 눈금선 위의 두 점
            E.append((a, b, q[1], q[2], L))
    if len(E) < 5:
        return None
    # 이어진 점들의 그림이 차지한 자리만 손댄다
    M = np.zeros((H, W), np.uint8)
    pt = lambda x, y: (int(round(x)), int(round(y)))
    x0, y0, x1, y1 = min(d[0] for d in D), min(d[1] for d in D), max(d[0] for d in D), max(d[1] for d in D)
    for a, b, *_ in E:
        cv2.line(M, pt(a[0], a[1]), pt(b[0], b[1]), 1, max(3, int(round(14 * u))))
    for d in D:
        cv2.circle(M, pt(d[0], d[1]), int(round(d[2] + 4 * u)), 1, -1)
    for q in rings:
        cv2.circle(M, pt(q[0], q[1]), int(round(q[2] + q[3] / 2 + 3 * u)), 1, -1)
    votes, sws, dot_c, ring_c = {}, [], {}, {}
    drop = set()
    for e in flat:
        b = box[id(e)]
        if e.get("dash") or b[2] - b[0] > 560 * u or b[3] - b[1] > 560 * u:
            continue
        A = edit._el_alpha(e, W, H)
        if A is None:
            continue
        x, y, a = A
        m = a > 0.4
        k = M[y:y + a.shape[0], x:x + a.shape[1]]
        if m.sum() == 0 or k.shape != m.shape or (m & (k > 0)).sum() < (0.55 if max(b[2] - b[0], b[3] - b[1]) < 80 * u else 0.88) * m.sum():
            continue
        drop.add(id(e))
        c = tuple(int(v) for v in e["bgr"]) if e.get("bgr") is not None else None
        if c is None:
            continue
        if e["type"] == "line" or e["type"] == "path" and max(b[2] - b[0], b[3] - b[1]) > 40 * u:
            L = math.hypot(b[2] - b[0], b[3] - b[1])
            votes[c] = votes.get(c, 0) + L
            if e["type"] == "line":
                sws.append((float(e.get("sw") or 2), L))
        elif any(math.hypot((b[0] + b[2]) / 2 - q[0], (b[1] + b[3]) / 2 - q[1]) < 0.6 * q[2] for q in rings):
            ring_c[c] = ring_c.get(c, 0) + 1
        else:
            dot_c[c] = dot_c.get(c, 0) + 1
    near = lambda V, t: np.array(min(V, key=lambda c: abs(np.mean(c) - t) - 0.05 * min(V[c], 200)), np.uint8) if V else np.array([int(t)] * 3, np.uint8)
    # 선의 색: 스캔에서 똑같이 진하면 한 색이다. 가는 선은 번져 옅어지므로 이미 쓰인 색 가운데 길이로 으뜸인 것
    line_c = np.array(max(votes, key=votes.get), np.uint8) if votes else near({}, np.median([e[2] for e in E]))
    if len(sws) >= 3:
        sws.sort()
        c = np.cumsum([l for _, l in sws])
        sw = sws[int(np.searchsorted(c, c[-1] / 2))][0]
    else:
        sw = 2.4 * u
    sw = float(np.clip(sw, 1.4 * u, 4 * u))
    dots = np.array(max(dot_c, key=dot_c.get), np.uint8) if dot_c else np.zeros(3, np.uint8)

    new = []
    for a, b, _, hit, L in E:
        cut = [a[2]] + [v for t, q in sorted(hit, key=lambda k: k[0]) for v in (t - q[2], t + q[2])] + [L - b[2]]
        dx, dy = (b[0] - a[0]) / L, (b[1] - a[1]) / L
        for p, q in zip(cut[::2], cut[1::2]):
            if q - p > 1.5 * u:
                new.append(dict(type="line", x1=a[0] + dx * p + 0.5, y1=a[1] + dy * p + 0.5, x2=a[0] + dx * q + 0.5, y2=a[1] + dy * q + 0.5, sw=round(sw, 2), stroke=True, bgr=line_c.copy()))
    for e in flat:                                         # 점을 지나쳐 삐져나온 점선의 끝은 점의 둘레까지만
        if e["type"] != "line" or not e.get("dash"):
            continue
        for k, o in ((1, 2), (2, 1)):
            x, y, ox, oy = e[f"x{k}"], e[f"y{k}"], e[f"x{o}"], e[f"y{o}"]
            L = math.hypot(ox - x, oy - y)
            if L < 80 * u:
                continue
            dx, dy = (ox - x) / L, (oy - y) / L            # 끝에서 안쪽으로
            for d in D:
                t = (d[0] - x) * dx + (d[1] - y) * dy
                if abs((d[0] - x) * dy - (d[1] - y) * dx) < 0.8 * d[2] + 1 and -60 * u < t < 40 * u:
                    e[f"x{k}"], e[f"y{k}"] = x + dx * (t + d[2]), y + dy * (t + d[2])
                    if t < -d[2]:                          # 끝까지 늘인 자리에 따로 남은 토막
                        for q in flat:
                            b = box[id(q)]
                            c = ((b[0] + b[2]) / 2 - x, (b[1] + b[3]) / 2 - y)
                            if q is not e and max(b[2] - b[0], b[3] - b[1]) < 32 * u and abs(c[0] * dy - c[1] * dx) < 4 * u and t + d[2] < c[0] * dx + c[1] * dy < 6 * u and q["type"] in ("line", "path"):
                                drop.add(id(q))
                    break
    def sift(z):
        for e in list(z):
            if e.get("type") == "group":
                n = len(e["items"])
                sift(e["items"])
                if n and not e["items"]:
                    z[:] = [k for k in z if k is not e]
            elif id(e) in drop:
                z[:] = [k for k in z if k is not e]
    for z in pools:
        sift(z)
    # 점의 크기: 거의 같은 것끼리 한 크기로(별의 등급)
    rs = sorted(d[2] for d in D)
    step = []
    for r in rs:
        if step and r - step[-1][-1] < 0.5 * u and r - step[-1][0] < 1.5 * u:
            step[-1].append(r)
        else:
            step.append([r])
    size = {r: float(np.median(g)) for g in step for r in g}
    for d in D:
        new.append(dict(type="ellipse", cx=d[0] + 0.5, cy=d[1] + 0.5, rx=round(size[d[2]], 2), ry=round(size[d[2]], 2), bgr=dots.copy()))
    if rings:
        r, w = float(np.median([q[2] for q in rings])), float(np.median([q[3] for q in rings]))
        c = np.array(max(ring_c, key=lambda k: ring_c[k] + 0.001 * np.mean(k)), np.uint8) if ring_c else line_c
        for q in rings:
            same = abs(q[2] - r) < 0.25 * r
            new.append(dict(type="ellipse", cx=q[0] + 0.5, cy=q[1] + 0.5, rx=round(r if same else q[2], 2), ry=round(r if same else q[2], 2), sw=round(w, 2), stroke=True, bgr=c.copy()))
    pools[0].extend(new)
    return len(D), len(E), len(rings)
