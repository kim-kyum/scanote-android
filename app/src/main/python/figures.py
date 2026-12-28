"""겹친 도형을 층으로 읽기(1055, 사용자: "도형 레이어 고려를 통한 인식", "행성은 원에다가 위에 호를 그린 느낌으로").
색 나누기는 같은 색끼리 이어진 덩어리만 보므로, 고리가 지나간 행성은 위아래 두 조각이 되고 고리의 완만한 앞쪽은 곧은 괘선으로 펴졌다.
→ 선 펴기·선 찾기·색 나누기보다 먼저, 색칠한 원을 통째로 찾아 [온전한 원 채움 → 테두리 → 그 위를 지나는 획(곧은 선이나 타원의 호)]로
떼어 낸다. 떼어 낸 자리는 그림에서 비워(원 안의 글자는 흰 바탕의 글자로 남긴다) 다른 단계가 조각내지 못하게 한다."""
import math

import cv2
import numpy as np

import fills


def _discs(flat, lab, u):
    """색칠한 원 후보 [(cx, cy, r, 색 Lab)]"""
    H, W = flat.shape[:2]
    paper = np.linalg.norm(lab - np.float32([100, 0, 0]), axis=2) < 9
    fill = (~paper & (lab[..., 0] > 45)).astype(np.uint8)
    fill = cv2.erode(fill, np.ones((3, 3), np.uint8))
    n, cc, st, _ = cv2.connectedComponentsWithStats(fill, 4)
    big = [i for i in range(1, n) if st[i][4] >= (9 * u) ** 2 and max(st[i][2], st[i][3]) <= 0.5 * W]
    big = sorted(big, key=lambda i: -st[i][4])[:120]
    if not big:
        return []
    groups = []   # 비슷한 색끼리
    for i in big:
        x, y, w, h, _ = st[i]
        q = cc[y:y + h, x:x + w] == i
        px = lab[y:y + h, x:x + w][q]
        c = np.median(px, 0)
        far = q & (np.linalg.norm(lab[y:y + h, x:x + w] - c, axis=2) > 14)   # 이어 붙은 다른 색(색 테두리, 햇살)은 채움이 아니다
        cc[y:y + h, x:x + w][far] = 0
        if (np.linalg.norm(px - c, axis=1) < 9).mean() < 0.7:   # 사진·번진 자리
            continue
        g = next((g for g in groups if np.linalg.norm(g[0] - c) < 7), None)
        if g:
            g[1].append(i)
        else:
            groups.append((c, [i]))
    out = []
    k = 2 * int(math.ceil(5 * u)) + 3
    el = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    for c, ids in groups:
        m = np.isin(cc, ids).astype(np.uint8)
        m = cv2.morphologyEx(cv2.copyMakeBorder(m, k, k, k, k, cv2.BORDER_CONSTANT), cv2.MORPH_CLOSE, el)[k:-k, k:-k]
        for cnt in cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
            x, y, w, h = cv2.boundingRect(cnt)
            if min(w, h) < 22 * u or max(w, h) > 1.15 * min(w, h):
                continue
            P = cv2.convexHull(cnt).reshape(-1, 2).astype(np.float64)
            if len(P) < 8:
                continue
            for _ in range(3):   # 원 맞추기(튀는 점은 빼 가며)
                A = np.c_[2 * P, np.ones(len(P))]
                s = np.linalg.lstsq(A, (P ** 2).sum(1), rcond=None)[0]
                r = math.sqrt(max(1.0, s[2] + s[0] ** 2 + s[1] ** 2))
                d = np.abs(np.hypot(P[:, 0] - s[0], P[:, 1] - s[1]) - r)
                keep = d <= max(1.5, 2.0 * np.median(d))
                if keep.all() or keep.sum() < 8:
                    break
                P = P[keep]
            if np.mean(d) > 1.2 + 0.012 * r:
                continue
            disc, body = np.zeros((h + 8, w + 8), np.uint8), np.zeros((h + 8, w + 8), np.uint8)
            cv2.circle(disc, (int(round(s[0] - x + 4)), int(round(s[1] - y + 4))), int(round(r)), 1, -1)
            cv2.drawContours(body, [cnt - [x - 4, y - 4]], -1, 1, -1)
            if (disc & body).sum() < 0.94 * (disc | body).sum():
                continue
            out.append((s[0] + 0.5, s[1] + 0.5, r + 1.0, c))
    return out


def _center(P, wgt, d, o):
    """획의 픽셀 P를 방향 d로 늘어놓고 2px마다 가운데 자리(방향 자리 t, 옆으로 벗어난 n)"""
    t, n = (P - o) @ d, (P - o) @ np.array([-d[1], d[0]])
    b = np.floor(t / 2).astype(int)
    b -= b.min()
    w = np.bincount(b, wgt)
    ok = w > 0
    return np.bincount(b, wgt * t)[ok] / w[ok], np.bincount(b, wgt * n)[ok] / w[ok]


def _line_on(P, wgt, dark, w):
    """곧은 획이면 (끝점1, 끝점2): 안쪽 획으로 방향을 잡고, 어두운 잉크가 이어지는 데까지 늘인다."""
    o = np.average(P, 0, wgt)
    ev, V = np.linalg.eigh(np.cov((P - o).T, aweights=wgt))
    d = V[:, 1]
    if ev[1] < 12 * max(ev[0], 0.3):
        return None
    t, n = _center(P, wgt, d, o)
    if len(t) < 5:
        return None
    a, b = np.polyfit(t, n, 1)
    res = np.convolve(n - (a * t + b), np.ones(3) / 3, "valid")
    if np.abs(res).max() > 1.0:
        return None
    nd = np.array([-d[1], d[0]])
    o, d = o + b * nd, (d + a * nd) / math.hypot(1, a)
    H, W = dark.shape
    ends = []
    for sgn, s0 in ((-1, t.min()), (1, t.max())):
        s, gap, last = s0, 0, s0
        while gap < 4:   # 테두리와 만나는 곳도 어두우므로 그대로 지나간다
            s += sgn
            q = o + d * s
            x, y = int(q[0]), int(q[1])
            if not (1 <= x < W - 1 and 1 <= y < H - 1):
                break
            if dark[y - 1:y + 2, x - 1:x + 2].sum() >= 3:
                last, gap = s, 0
            else:
                gap += 1
        ends.append(last)
    return o + d * ends[0], o + d * ends[1]


def _arc_on(P, w):
    """타원의 호이면 (cx, cy, a, b, 각, 시작 각, 끝 각). 획의 픽셀 거의 모두가 획 굵기 안에 있어야 한다."""
    if len(P) < 30:
        return None
    try:
        (cx, cy), (A, B), ang = cv2.fitEllipse(P.astype(np.float32).reshape(-1, 1, 2))
    except cv2.error:
        return None
    a, b, th = A / 2, B / 2, math.radians(ang)
    if min(a, b) < 3 or max(a, b) > 4000 or not np.isfinite([a, b, cx, cy]).all():
        return None
    X, Y = P[:, 0] - cx, P[:, 1] - cy
    p, q = X * math.cos(th) + Y * math.sin(th), -X * math.sin(th) + Y * math.cos(th)
    t = np.arctan2(q / b, p / a)
    E = np.c_[a * np.cos(t), b * np.sin(t)]
    N = np.c_[np.cos(t) / a, np.sin(t) / b]
    dist = np.abs(((np.c_[p, q] - E) * N).sum(1)) / np.linalg.norm(N, axis=1)
    if (dist <= w / 2 + 1.3).mean() < 0.95:
        return None
    s = np.sort(t)
    gaps = np.diff(np.r_[s, s[0] + 2 * np.pi])
    k = int(gaps.argmax())
    t0, t1 = s[(k + 1) % len(s)], s[k]
    if t1 < t0:
        t1 += 2 * np.pi
    if gaps[k] < math.radians(8):   # 빙 둘러 닫힌 고리
        t0, t1 = 0.0, 2 * np.pi
    return cx, cy, a, b, th, t0, t1


def _arc_pts(A, off=0.0, n=0):
    cx, cy, a, b, th, t0, t1 = A
    n = n or max(16, int(0.4 * (t1 - t0) * max(a, b)))
    t = np.linspace(t0, t1, min(n, 240))
    p, q = a * np.cos(t), b * np.sin(t)
    nx, ny = np.cos(t) / a, np.sin(t) / b
    k = np.hypot(nx, ny)
    p, q = p + off * nx / k, q + off * ny / k
    return np.c_[cx + p * math.cos(th) - q * math.sin(th), cy + p * math.sin(th) + q * math.cos(th)]


def _band_path(A, sw):
    """호를 굵기 sw의 띠로. 닫힌 고리면 바깥·안쪽 두 둘레"""
    o, i = _arc_pts(A, sw / 2), _arc_pts(A, -sw / 2)
    sub = lambda Q: [tuple(Q[0])] + [("L", tuple(p)) for p in Q[1:]]
    if A[6] - A[5] > 2 * np.pi - 0.02:
        return [sub(o[:-1]), sub(i[:-1])]
    return [sub(np.vstack([o, i[::-1]]))]


def arrows(flat, work, rules, u):
    """곧은 선 끝의 화살촉(속이 찬 세모). 선만 뽑아 가면 세모가 위아래 두 조각으로 남아 부서져 보였다(1055).
    찾은 세모는 work에서 지우고, 선 끝은 세모 밑변까지로 줄인다."""
    import drawing
    ink = cv2.cvtColor(flat, cv2.COLOR_BGR2GRAY) < 128
    out = []
    for f in rules:
        if f.get("type") != "line" or f.get("dash"):
            continue
        hz = abs(f["y2"] - f["y1"]) < 0.5
        if not hz and abs(f["x2"] - f["x1"]) > 0.5:
            continue
        sw = float(f.get("sw", 2))
        col = float(fills._lum(f["bgr"]))
        ends = [(f["x1"], f["y1"]), (f["x2"], f["y2"])]
        ln = math.hypot(ends[1][0] - ends[0][0], ends[1][1] - ends[0][1])
        if ln < 25 * u or col > 140:
            continue
        for k in (0, 1):
            d = np.float64(ends[k]) - np.float64(ends[1 - k])
            d /= max(1e-6, np.linalg.norm(d))
            h = drawing.head(ink, np.float64(ends[k]), d, sw, u, 46 * u)
            if h is None:
                continue
            base, tip, pw = h
            nn = np.array([-d[1], d[0]]) * pw / 2
            tri = [tuple(map(float, q)) for q in (base - nn, tip, base + nn)]
            tri = dict(type="path", subpaths=[[tri[0], ("L", tri[1]), ("L", tri[2])]], bgr=np.asarray(f["bgr"], np.uint8))
            if f.get("_arrow") is None:
                f["_arrow"] = len(out) + 1
                out.append(dict(type="group", items=[tri], _arrow=f["_arrow"]))
            else:
                out[f["_arrow"] - 1]["items"].append(tri)
            C = np.round(np.array([base - 1.25 * nn - 3 * d, tip + 3 * d, base + 1.25 * nn - 3 * d])).astype(np.int32)
            cv2.fillConvexPoly(work, C, (255, 255, 255))
            cv2.polylines(work, [C], True, (255, 255, 255), 5)
            e = base + 0.1 * (tip - base)
            if hz:
                f["x1" if k == 0 else "x2"] = float(e[0])
            else:
                f["y1" if k == 0 else "y2"] = float(e[1])
    return out


def _recenter(gray, cx, cy, R, sw, u):
    """테두리의 가장 어두운 자리들로 원을 다시 맞춘다."""
    t = np.linspace(0, 2 * np.pi, 180, endpoint=False)
    s = np.arange(-(sw + 3 * u + 2), sw + 3 * u + 2.1, 0.5)
    X = (cx + (R + s[None]) * np.cos(t)[:, None]).astype(np.float32) - 0.5
    Y = (cy + (R + s[None]) * np.sin(t)[:, None]).astype(np.float32) - 0.5
    g = 255 - cv2.remap(gray, X, Y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float64)
    g = np.maximum(0, g - 0.5 * g.max(1, keepdims=True))
    rr = R + (g * s).sum(1) / np.maximum(1e-6, g.sum(1))
    P = np.c_[cx + rr * np.cos(t), cy + rr * np.sin(t)]
    for _ in range(3):
        q = np.linalg.lstsq(np.c_[2 * P, np.ones(len(P))], (P ** 2).sum(1), rcond=None)[0]
        r = math.sqrt(max(1.0, q[2] + q[0] ** 2 + q[1] ** 2))
        d = np.abs(np.hypot(P[:, 0] - q[0], P[:, 1] - q[1]) - r)
        k = d <= max(0.6, 2 * np.median(d))
        if k.all() or k.sum() < 40:
            break
        P = P[k]
    return (q[0], q[1], r) if math.hypot(q[0] - cx, q[1] - cy) < 4 * u + 2 and abs(r - R) < 4 * u + 2 else (cx, cy, R)


def _rays(img, lab, cx, cy, R, col, clab, u):
    """원 둘레에 빙 둘러 뻗은 같은 색 토막들(햇살) → (선 목록, 지울 자리(crop), 자른 자리). 없으면 None.
    토막마다 따로 두면 길이·굵기가 제각각이 되고, 글자로 잘못 읽히기도 했다(태양 옆에 '토성', 1055)."""
    H, W = lab.shape[:2]
    X0, X1, Y0, Y1 = max(0, int(cx - 2.3 * R)), min(W, int(cx + 2.3 * R) + 1), max(0, int(cy - 2.3 * R)), min(H, int(cy + 2.3 * R) + 1)
    q = lab[Y0:Y1, X0:X1]
    yy, xx = np.mgrid[Y0:Y1, X0:X1]
    dist = np.hypot(xx + 0.5 - cx, yy + 0.5 - cy)
    m = (np.linalg.norm(q - clab, axis=2) < 24) & (dist > R + 1)
    n, cc, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), 8)
    got = []
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if a < 8 * u * u or max(w, h) > 1.3 * R:
            continue
        ys, xs = np.nonzero(cc[y:y + h, x:x + w] == i)
        P = np.c_[xs + x + X0 + 0.5 - cx, ys + y + Y0 + 0.5 - cy]
        o = P.mean(0)
        ev, V = np.linalg.eigh(np.cov((P - o).T))
        if ev[1] < 5 * max(ev[0], 0.2) or abs(V[:, 1] @ o) < 0.975 * np.linalg.norm(o):   # 길쭉하고, 원 가운데를 향한다
            continue
        r = np.hypot(P[:, 0], P[:, 1])
        r0, r1 = np.percentile(r, 1), np.percentile(r, 99)
        if r0 > 1.45 * R or r1 - r0 < 0.12 * R:
            continue
        got.append((math.atan2(o[1], o[0]), r0, r1, a / max(1.0, r1 - r0)))
    if len(got) < 5:
        return None
    G = np.array(sorted(got))
    ln = G[:, 2] - G[:, 1]
    k = (np.abs(ln - np.median(ln)) < 0.35 * np.median(ln)) & (np.abs(G[:, 1] - np.median(G[:, 1])) < 0.12 * R)
    G = G[k]
    if len(G) < 5 or np.diff(np.r_[G[:, 0], G[0, 0] + 2 * np.pi]).max() > math.radians(130):
        return None
    ang, step = G[:, 0], 2 * np.pi / max(1, round(2 * np.pi / np.median(np.diff(np.r_[G[:, 0], G[0, 0] + 2 * np.pi]))))
    off = np.angle(np.exp(1j * ang * (2 * np.pi / step)).mean()) * step / (2 * np.pi)
    snap = off + np.round((ang - off) / step) * step
    if np.abs(snap - ang).max() < math.radians(5):    # 고른 간격이면 딱 맞춘다(스캔 가장자리에 붙어 놓친 것도 채운다)
        if len(ang) >= 0.7 * 2 * np.pi / step:
            snap = off + np.arange(int(round(2 * np.pi / step))) * step
        ang = snap
        if abs(math.remainder(off, step / 2)) < math.radians(1.5):   # 거의 수평·수직에서 시작
            ang = ang - math.remainder(off, step / 2)
    r0, r1, w = float(np.median(G[:, 1])), float(np.median(G[:, 2])), float(np.median(G[:, 3]))
    items, gone = [], np.zeros(m.shape, bool)
    for t in ang:
        d = np.array([math.cos(t), math.sin(t)])
        items.append(dict(type="line", x1=float(cx + r0 * d[0]), y1=float(cy + r0 * d[1]), x2=float(cx + r1 * d[0]), y2=float(cy + r1 * d[1]),
                          sw=round(max(1.0, w), 2), stroke=1, bgr=np.clip(col, 0, 255).astype(np.uint8)))
        al, ac = (xx + 0.5 - cx) * d[0] + (yy + 0.5 - cy) * d[1], np.abs(-(xx + 0.5 - cx) * d[1] + (yy + 0.5 - cy) * d[0])
        gone |= (ac < w / 2 + 3) & (al > r0 - 4) & (al < r1 + 4)
    # 햇살과 맞닿은 검은 글자는 남긴다: 햇살 색에서 종이 색 사이의 픽셀만 지운다
    c = q[..., 1:] - clab[1:] * np.clip((100 - q[..., :1]) / max(1.0, 100 - clab[0]), 0, 1.4)
    return items, gone & (np.linalg.norm(c, axis=2) < 24) & (q[..., 0] > clab[0] - 18), (Y0, Y1, X0, X1)


def find(flat, u, S, log=lambda *_: None):
    """→ (도형 묶음들, 비운 그림, 비운 자리 마스크). 찾은 것이 없으면 ([], flat, None)"""
    k = 0.5 if flat.shape[1] > 1100 else 1.0   # 원을 찾는 데는 반 크기면 넉넉하다(자리는 아래에서 다시 맞춘다)
    small = cv2.resize(flat, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else flat
    D = [(x / k, y / k, r / k, c) for x, y, r, c in _discs(small, S.to_lab(small).astype(np.float32), u * k)]
    if not D:
        return [], flat, None
    H, W = flat.shape[:2]
    gray = cv2.cvtColor(flat, cv2.COLOR_BGR2GRAY)
    out, touched, figs = flat.copy(), np.zeros((H, W), bool), []
    for cx, cy, r, c in D:
        col = S.lab_to_bgr(c)
        e = dict(type="ellipse", cx=cx, cy=cy, rx=r, ry=r, bgr=col)
        fl = fills._lum(col)
        # 둘레 바깥은 종이여야 한다(사진 속의 둥근 것은 사진으로 둔다)
        t = np.linspace(0, 2 * np.pi, 72, endpoint=False)
        xs, ys = np.round(cx + (r + 11 * u + 5) * np.cos(t)).astype(int), np.round(cy + (r + 11 * u + 5) * np.sin(t)).astype(int)
        ok = (xs >= 0) & (xs < W) & (ys >= 0) & (ys < H)
        if ok.sum() < 40 or (gray[ys[ok], xs[ok]] > 225).mean() < 0.55:
            continue
        ring = fills._outline(e, flat, gray, u)
        if ring is None:   # 테두리 없는 색칠 원은 그 위로 지나는 획이 있을 때만 의미가 있다 → 예전 방식으로 둔다
            continue
        base, sw, edge = ring
        cx, cy, R = _recenter(gray, cx, cy, 0.5 * (base["rx"] + base["ry"]), sw, u)
        base["cx"], base["cy"] = cx, cy
        el_ = fills._lum(edge)
        X0, X1 = max(0, int(cx - 2.6 * R)), min(W, int(cx + 2.6 * R) + 1)
        Y0, Y1 = max(0, int(cy - 2.6 * R)), min(H, int(cy + 2.6 * R) + 1)
        g = gray[Y0:Y1, X0:X1].astype(np.float32)
        yy, xx = np.mgrid[Y0:Y1, X0:X1]
        dist = np.hypot(xx + 0.5 - cx, yy + 0.5 - cy) - R
        thr = np.where(dist < 0, 0.5 * (min(el_, 0.6 * fl) + fl), 0.5 * (el_ + 255))
        dark = g < thr
        band = np.abs(dist) <= sw / 2 + 1.5
        n, cc, st, _ = cv2.connectedComponentsWithStats((dark & ~band).astype(np.uint8), 8)
        near = cv2.dilate(band.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        inside = {}
        for i in range(1, n):
            x, y, w, h, a = st[i]
            q = cc[y:y + h, x:x + w] == i
            inside[i] = (float(dist[y:y + h, x:x + w][q].mean()) < 0, bool((q & near[y:y + h, x:x + w]).any()), a)
        wg = np.clip((thr + 20 - g) / 60, 0.05, 1.0)
        items, gone = [], np.zeros(dark.shape, bool)
        for i, (inn, touch, a) in inside.items():
            if not inn or not touch or a < 6 * u * u or max(st[i][2], st[i][3]) < 0.5 * R:
                continue   # 원 안의 글자나 작은 부스러기
            m = cc == i
            ys_, xs_ = np.nonzero(m)
            P = np.c_[xs_ + 0.5, ys_ + 0.5]
            w = a / max(1.0, math.hypot(st[i][2], st[i][3]))
            if w > 0.35 * R:
                continue
            L = _line_on(P, wg[m], dark, w)
            if L is not None:
                p, q = L
                d = (q - p) / max(1e-6, np.linalg.norm(q - p))
                V = np.stack([xx - X0 + 0.5 - p[0], yy - Y0 + 0.5 - p[1]], -1)
                al, ac = V @ d, np.abs(V @ np.array([-d[1], d[0]]))
                gone |= (ac <= w / 2 + 2.5) & (al >= -2.5) & (al <= np.linalg.norm(q - p) + 2.5)
                items.append(dict(type="line", x1=float(p[0] + X0), y1=float(p[1] + Y0), x2=float(q[0] + X0), y2=float(q[1] + Y0),
                                  sw=round(max(1.0, w), 2), stroke=1, bgr=None))
                continue
            # 곧지 않은 획: 테두리를 건너 바깥으로 이어지는 토막까지 모아 타원의 호로 맞춰 본다(행성의 고리)
            reach = cv2.dilate(m.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(sw * 1.5 + 5) + 1,) * 2)) > 0
            part = m.copy()
            for j, (inn2, touch2, a2) in inside.items():
                if j != i and not inn2 and touch2 and (reach & (cc == j)).any() and st[j][4] >= 4:
                    part |= cc == j
            ys_, xs_ = np.nonzero(part)
            P2 = np.c_[xs_ + 0.5, ys_ + 0.5]
            A = _arc_on(P2, w)
            if A is None and part.sum() > m.sum():
                part, A = m, _arc_on(P, w)
            if A is not None:
                A = (A[0] + X0, A[1] + Y0) + tuple(A[2:])
                items.append(dict(type="path", subpaths=_band_path(A, max(1.0, w)), bgr=None, arc=True))
                gone |= cv2.dilate(part.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        # 다시 그린 것이 스캔과 맞아야 쓴다: 남은 어두운 조각이 원 안을 크게 차지하면(복잡한 그림) 그대로 둔다
        left = dark & ~band & ~gone & (dist < -1)
        if left.sum() > 0.35 * math.pi * R * R:
            continue
        black = float(np.ptp(edge)) < 60 and el_ < 150
        ink = np.uint8([0, 0, 0]) if black else np.clip(edge, 0, 255).astype(np.uint8)
        base["rx"] = base["ry"] = R
        line = dict(base, bgr=ink, sw=round(sw, 2), stroke=1)
        for q in items:
            q["bgr"] = ink
        figs.append(dict(type="group", items=[base, line] + items, _fig=True))
        sub = out[Y0:Y1, X0:X1].astype(np.float32)
        inn = dist < 0
        sub[inn] = np.clip(sub[inn] * 255.0 / np.maximum(1.0, np.float32(col)), 0, 255)   # 원 안의 글자를 흰 바탕의 글자로
        soft = inn & (sub.min(2) > 200)
        sub[soft | gone | (np.abs(dist) <= sw / 2 + 3)] = 255
        out[Y0:Y1, X0:X1] = sub.astype(np.uint8)
        touched[Y0:Y1, X0:X1] |= inn | gone | (np.abs(dist) <= sw / 2 + 3)
        if not black:
            lb = S.to_lab(out).astype(np.float32)
            r_ = _rays(out, lb, cx, cy, R, edge, S.to_lab(np.clip(edge, 0, 255).astype(np.uint8).reshape(1, 1, 3))[0, 0].astype(np.float32), u)
            if r_:
                figs[-1]["items"] += r_[0]
                a_, b_, c_, d_ = r_[2]
                out[a_:b_, c_:d_][r_[1]] = 255
                touched[a_:b_, c_:d_] |= r_[1]
    if not figs:
        return [], flat, None
    return figs, out, touched
