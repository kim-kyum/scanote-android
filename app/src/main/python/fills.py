"""도형 채우기 판단(1055, 사용자: "도형 채우기 판단이 좀 활성화돼야"). 색 나누기만으로는 옅은 칸 색이 종이에 묻히고,
번진 테두리가 조각나 채움과 테두리 사이에 틈이 생겼다 → 다 만든 도형을 스캔과 다시 견줘
 ① 채운 네모·원 둘레를 따라 선이 돌면 테두리 하나로 새로 그리고, 채움을 테두리까지 넓힌다(조각은 지운다)
 ② 테두리만 있는 네모·원의 속이 바깥과 고르게 다른 색이면 채운다
 ③ 표의 칸은 칸마다 색을 재서, 같은 색이 이어진 칸들을 칸에 꼭 맞는 네모 하나로 채운다."""
import math

import cv2
import numpy as np


def _pts(e, S):
    """요소의 윤곽 점들 (N, 2). 모르는 꼴이면 None."""
    t = e["type"]
    if t == "rect":
        x, y, w, h = e["x"], e["y"], e["w"], e["h"]
        q = np.linspace(0, 1, 12)
        return np.vstack([np.c_[x + w * q, np.full(12, y)], np.c_[x + w * q, np.full(12, y + h)],
                          np.c_[np.full(12, x), y + h * q], np.c_[np.full(12, x + w), y + h * q]])
    if t == "ellipse":
        return np.asarray(S.ellipse_pts(e["cx"], e["cy"], e["rx"], e["ry"], e.get("angle", 0.0) or 0.0, 48), np.float64).reshape(-1, 2)
    if t == "line":
        q = np.linspace(0, 1, 24)[:, None]
        return np.float64([[e["x1"], e["y1"]]]) * (1 - q) + np.float64([[e["x2"], e["y2"]]]) * q
    if t == "path":
        return np.vstack([S.flatten_subpath(sp, 4) for sp in e["subpaths"]])
    return None


def _sd(e, P):
    """점들이 네모·원의 가장자리에서 얼마나 떨어졌나(바깥 +, 안 -)."""
    if e["type"] == "rect":
        dx = np.maximum(e["x"] - P[:, 0], P[:, 0] - e["x"] - e["w"])
        dy = np.maximum(e["y"] - P[:, 1], P[:, 1] - e["y"] - e["h"])
        return np.where((dx > 0) & (dy > 0), np.hypot(dx, dy), np.maximum(dx, dy))
    a = math.radians(e.get("angle", 0.0) or 0.0)
    X, Y = P[:, 0] - e["cx"], P[:, 1] - e["cy"]
    u, v = X * math.cos(a) + Y * math.sin(a), -X * math.sin(a) + Y * math.cos(a)
    return (np.hypot(u / e["rx"], v / e["ry"]) - 1) * min(e["rx"], e["ry"])


def _ring(e):
    """둘레의 (점, 바깥 방향, 변 번호). 네모는 모서리를 뺀 네 변."""
    if e["type"] == "rect":
        x, y, w, h = e["x"], e["y"], e["w"], e["h"]
        q, o = np.linspace(0.12, 0.88, 40), np.ones(40)
        P = np.vstack([np.c_[x + w * q, y * o], np.c_[(x + w) * o, y + h * q], np.c_[x + w * q, (y + h) * o], np.c_[x * o, y + h * q]])
        N = np.repeat(np.float64([[0, -1], [1, 0], [0, 1], [-1, 0]]), 40, 0)
        return P, N, np.repeat(np.arange(4), 40)
    t = np.linspace(0, 2 * np.pi, 160, endpoint=False)
    a = math.radians(e.get("angle", 0.0) or 0.0)
    R = np.float64([[math.cos(a), math.sin(a)], [-math.sin(a), math.cos(a)]])
    P = np.c_[e["rx"] * np.cos(t), e["ry"] * np.sin(t)] @ R + (e["cx"], e["cy"])
    N = np.c_[np.cos(t) / e["rx"], np.sin(t) / e["ry"]]
    N = (N / np.linalg.norm(N, axis=1, keepdims=True)) @ R
    return P, N, np.zeros(160, int)


def _lum(c):
    return 0.114 * float(c[0]) + 0.587 * float(c[1]) + 0.299 * float(c[2])


def _solid(e):
    return e["type"] in ("rect", "ellipse") and e.get("stroke") is None


def _size(e):
    return (e["w"], e["h"]) if e["type"] == "rect" else (2 * e["rx"], 2 * e["ry"])


def _outline(e, flat, gray, u):
    """채운 도형 둘레에 도는 테두리 선 → (넓힌 도형, 선 굵기, 선 색) 또는 None."""
    P, N, side = _ring(e)
    lim = max(10.0, 5 * u + 4)
    ts = np.arange(-lim, lim + 0.1, 0.5)
    X = (P[:, None, 0] + ts[None] * N[:, None, 0]).astype(np.float32) - 0.5
    Y = (P[:, None, 1] + ts[None] * N[:, None, 1]).astype(np.float32) - 0.5
    g = cv2.remap(gray, X, Y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    ref = min(_lum(e["bgr"]), float(np.median(g[:, -4:])))
    lo, at = g.min(1), g.argmin(1)
    dark = lo < ref - max(25.0, 0.18 * ref)
    # 선은 바깥에서 다시 밝아진다(옆의 더 어두운 면과 맞닿은 것은 테두리가 아니다). 다른 선이 닿은 몇 곳은 눈감는다
    back = g[:, -4:].min(1) > lo + 0.5 * (ref - lo)
    back |= at < len(ts) - 6
    ok = dark & back
    out, wid = dict(e), []
    for s in range(side.max() + 1):
        m = side == s
        if ok[m].mean() < (0.7 if side.max() else 0.72):
            return None
        d = float(np.median(ts[at[m & ok]]))
        if np.abs(ts[at[m & ok]] - d).mean() > 1.6 * u + 1:   # 둘레를 따라 고르게 떨어져 있어야 테두리다
            return None
        half = 0.5 * (lo[m & ok] + ref)[:, None]
        near = np.abs(ts[None] - d) <= 3 * u + 2
        wid.append(float(np.median(((g[m & ok] < half) & near).sum(1))) * 0.5)
        if e["type"] == "rect":
            if s == 0:
                out["y"], out["h"] = out["y"] - d, out["h"] + d
            elif s == 1:
                out["w"] += d
            elif s == 2:
                out["h"] += d
            else:
                out["x"], out["w"] = out["x"] - d, out["w"] + d
        else:
            out["rx"], out["ry"] = out["rx"] + d, out["ry"] + d
    iy, ix = np.nonzero(ok)[0], at[ok]
    px = flat[np.clip(Y[iy, ix].round().astype(int), 0, flat.shape[0] - 1), np.clip(X[iy, ix].round().astype(int), 0, flat.shape[1] - 1)].astype(np.float32)
    lp = px @ np.float32([0.114, 0.587, 0.299])
    return out, max(1.0, float(np.median(wid))), np.median(px[lp <= np.percentile(lp, 40)], 0)


def _tint(lab, x0, y0, x1, y1, inside=None):
    """네모 안의 고른 바탕색(Lab) 또는 None: 네 귀퉁이 조각의 가운데값이 서로 비슷해야 한다."""
    x0, y0, x1, y1 = int(math.ceil(x0)), int(math.ceil(y0)), int(x1), int(y1)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    q = lab[y0:y1, x0:x1]
    m = np.ones(q.shape[:2], bool) if inside is None else inside[y0:y1, x0:x1]
    hy, hx, meds = (y1 - y0) // 2, (x1 - x0) // 2, []
    for a, b in ((0, 0), (0, hx), (hy, 0), (hy, hx)):
        p = q[a:a + hy, b:b + hx][m[a:a + hy, b:b + hx]]
        if len(p) < 12:
            return None
        meds.append(np.median(p, 0))
    meds = np.array(meds)
    med = np.median(q[m], 0)
    if np.linalg.norm(meds - med, axis=1).max() > 3.0:
        return None
    if (np.linalg.norm(q[m] - med, axis=1) < 5).mean() < 0.5:
        return None
    return med


def complete(shapes, illus, tables, flat, u, black, S, log=lambda *_: None):
    """shapes·illus를 그 자리에서 고친다. tables: 표 묶음 요소의 table 정보(cells 등) 목록. 돌려주는 값: 고친 수 dict"""
    H, W = flat.shape[:2]
    gray = cv2.cvtColor(flat, cv2.COLOR_BGR2GRAY)
    lab = S.to_lab(flat).astype(np.float32)
    n = dict(outline=0, fill=0, cells=0, tidy=0)
    lists = [shapes] + [g["items"] for g in illus if g.get("type") == "group"]
    strokes = [np.float32(e["bgr"]) for L in lists for e in L if e.get("stroke") is not None and e.get("bgr") is not None
               and np.ptp(np.float32(e["bgr"])) < 24 and _lum(e["bgr"]) < 140]

    def in_table(e):
        b = S.el_bbox(e, W, H, 0) if e["type"] != "group" else None
        return b is not None and any(t["bbox"][0] - 4 <= b[0] and t["bbox"][1] - 4 <= b[1] and b[2] <= t["bbox"][2] + 4 and b[3] <= t["bbox"][3] + 4
                                     for t in tables)

    # ① 채움 + 둘레의 선
    for L in lists:
        for e in [e for e in L if _solid(e) and min(_size(e)) >= 14 * u and _lum(e["bgr"]) > 70]:
            if in_table(e):
                continue
            r = _outline(e, flat, gray, u)
            if r is None:
                continue
            new, sw, col = r
            if min(_size(new)) <= 0:
                continue
            band = 3 * u + sw + 2
            for M in lists:
                for q in [q for q in M if q is not e and q["type"] != "group" and q.get("text") is None]:
                    if _solid(q) and min(_size(q)) >= 14 * u and _lum(q["bgr"]) > 70:
                        continue
                    P = _pts(q, S)
                    if P is None or not len(P):
                        continue
                    if (np.abs(_sd(new, P)) <= band + (0.5 * q.get("sw", 0) if q.get("stroke") is not None else 0)).mean() >= 0.97:
                        for k_, q_ in enumerate(M):   # numpy가 든 dict라 ==로 못 지운다
                            if q_ is q:
                                del M[k_]
                                break
            k = _lum(col)
            if float(np.ptp(col)) < 60 and k < 150:   # 가는 검은 테두리는 채움 색이 섞여 물들어 보인다
                same = [c for c in strokes if _lum(c) <= k + 10]
                col = np.float32([0, 0, 0]) if black or not same else np.median(np.stack(same), 0)
            e.update({k_: v_ for k_, v_ in new.items() if k_ in ("x", "y", "w", "h", "rx", "ry")})
            o = {k_: v_ for k_, v_ in e.items() if k_ not in ("bgr",)}
            o.update(bgr=np.clip(col, 0, 255).astype(np.uint8), sw=round(sw, 2), stroke=1)
            at = next(i for i, q in enumerate(L) if q is e)
            L.insert(at + 1, o)
            n["outline"] += 1

    # 테두리만 있는 네모·원: 둘레를 따라 남은 토막(겹쳐 보이는 호, 모서리의 점)은 같은 테두리다 → 지우고 자리·굵기를 다시 잰다
    for L in lists:
        for e in [e for e in L if e["type"] in ("rect", "ellipse") and e.get("stroke") is not None and min(_size(e)) >= 20 * u]:
            if in_table(e) or e.get("dash") or not any(q is e for q in L):
                continue
            sw, gone = float(e.get("sw", 1)), 0
            band = 2.5 * u + sw + 1
            for M in lists:
                for k_ in range(len(M) - 1, -1, -1):
                    q = M[k_]
                    if q is e or q["type"] not in ("path", "rect", "ellipse") or q.get("text") is not None or q.get("stroke") is not None:
                        continue
                    if np.linalg.norm(np.float32(q["bgr"]) - np.float32(e["bgr"])) > 230:
                        continue
                    P = _pts(q, S)
                    if P is not None and len(P) and (np.abs(_sd(e, P)) <= band).mean() >= 0.97:
                        del M[k_]
                        gone += 1
            if gone:
                r = _outline(dict({k_: v_ for k_, v_ in e.items() if k_ not in ("stroke", "sw")}, bgr=np.uint8([255, 255, 255])), flat, gray, u)
                if r is not None and min(_size(r[0])) > 0:
                    e.update({k_: v_ for k_, v_ in r[0].items() if k_ in ("x", "y", "w", "h", "rx", "ry")})
                    e["sw"] = round(max(sw, r[1]), 2)
                if e["type"] == "rect" and e.get("rx", 0) < 1:   # 모서리에 남았던 토막이 둥근 모서리였나: 모서리에서 안쪽 대각선으로 처음 만나는 어두운 자리
                    ds = []
                    for sx, sy in ((1, 1), (-1, 1), (1, -1), (-1, -1)):
                        x_, y_ = e["x"] + (e["w"] if sx < 0 else 0), e["y"] + (e["h"] if sy < 0 else 0)
                        t_ = np.arange(-2, 16 * u, 0.5)
                        X_ = np.clip((x_ + sx * t_ - 0.5), 0, gray.shape[1] - 1).astype(np.float32)[None]
                        Y_ = np.clip((y_ + sy * t_ - 0.5), 0, gray.shape[0] - 1).astype(np.float32)[None]
                        v_ = cv2.remap(gray, X_, Y_, cv2.INTER_LINEAR)[0].astype(np.float32)
                        if v_.min() < 0.5 * (255 + _lum(e["bgr"])) + 15:
                            # 꼭짓점 자리에 이미 잉크가 있으면 각진 모서리다: 가장 진한 점은 안쪽 구석의 티일 수 있다(1060)
                            j_ = int(np.argmax(v_ <= 0.5 * (float(np.percentile(v_, 90)) + float(v_.min()))))
                            k_ = j_
                            while k_ + 1 < len(v_) and v_[k_ + 1] <= v_[k_]:
                                k_ += 1
                            ds.append(0.0 if t_[j_] <= 0.5 * e["sw"] + 0.5 else float(t_[k_]))
                    if len(ds) >= 3 and np.ptp(ds) < 3 * u + 1.5 and np.median(ds) > 1.6 * u:
                        e["rx"] = round(min(float(np.median(ds)) / (1 - math.sqrt(0.5)), 0.4 * min(e["w"], e["h"])), 1)
                n["tidy"] += 1

    # ② 테두리만 있는 네모·원의 속
    solid = np.zeros((H, W), np.uint8)
    for L in lists:
        for e in L:
            if e["type"] in ("rect", "ellipse", "path") and e.get("stroke") is None:
                x0, y0, x1, y1 = S.el_bbox(e, W, H, 0)
                if (x1 - x0) * (y1 - y0) > (14 * u) ** 2:
                    solid[y0:y1, x0:x1] = np.maximum(solid[y0:y1, x0:x1], S.shape_mask(e, (y1 - y0, x1 - x0), x0, y0) >= 128)
    add = []
    for L in lists:
        for e in list(L):
            if e["type"] not in ("rect", "ellipse") or e.get("stroke") is None or min(_size(e)) < 16 * u or in_table(e):
                continue
            x0, y0, x1, y1 = S.el_bbox(e, W, H, 0)
            g = int(e.get("sw", 1) / 2 + 3 * u + 2)
            m = S.shape_mask({k_: v_ for k_, v_ in e.items() if k_ not in ("stroke", "sw")}, (y1 - y0, x1 - x0), x0, y0) >= 128
            m = cv2.erode(m.astype(np.uint8), np.ones((2 * g + 1, 2 * g + 1), np.uint8), borderValue=0) > 0
            if m.sum() < 100 or solid[y0:y1, x0:x1][m].mean() > 0.4:
                continue
            full = np.zeros((H, W), bool)
            full[y0:y1, x0:x1] = m
            c = _tint(lab, x0, y0, x1, y1, full)
            if c is None:
                continue
            r = int(12 * u) + g
            X0, Y0, X1, Y1 = max(0, x0 - r), max(0, y0 - r), min(W, x1 + r), min(H, y1 + r)
            o = np.ones((Y1 - Y0, X1 - X0), bool)
            o[max(0, y0 - g - Y0):y1 + g - Y0, max(0, x0 - g - X0):x1 + g - X0] = False
            if o.sum() < 50:
                continue
            out = np.median(lab[Y0:Y1, X0:X1][o], 0)
            if np.linalg.norm(c - out) < 1.6:
                continue
            f = {k_: v_ for k_, v_ in e.items() if k_ not in ("stroke", "sw", "dash", "_fk", "rule", "shape")}
            f["bgr"] = S.lab_to_bgr(c)
            add.append((L, e, f))
    for L, e, f in add:
        L.insert(next(i for i, q in enumerate(L) if q is e), f)
        n["fill"] += 1

    # ③ 표의 칸
    for T in tables:
        cells = [tuple(c) for c in T["cells"]]
        g = 3 * u + 3
        col = [_tint(lab, c[0] + g, c[1] + g, c[2] - g, c[3] - g) for c in cells]
        known = [c for c in col if c is not None]
        if len(known) < 3:
            continue
        base = S.WHITE.astype(np.float32) if np.median([c[0] for c in known]) > 97 else np.median(np.stack(known), 0)
        dist = [None if c is None else float(np.linalg.norm(c - S.WHITE)) for c in col]
        on = [d is not None and d >= 1.2 for d in dist]
        for i, c in enumerate(cells):   # 아주 옅은 칸(조명 얼룩일 수 있다)은 같은 줄·같은 단에 같은 색 칸이 더 있을 때만
            if on[i] and dist[i] < 4:
                on[i] = sum(j != i and on[j] and (abs(d[1] - c[1]) < 4 or abs(d[0] - c[0]) < 4) and np.linalg.norm(col[i] - col[j]) < 1.5
                            for j, d in enumerate(cells)) >= 1
        # 한 줄(머리칸)의 절반 넘게 같은 색인데 한두 칸만 빠졌으면 그 칸도 같은 색이다: 인쇄 망점이 성겨 고르지 않게 재졌을 뿐(1060)
        for y in sorted({round(c[1]) for c in cells}):
            row = [i for i, c in enumerate(cells) if abs(c[1] - y) < 4]
            have = [i for i in row if on[i]]
            if len(have) < 2 or 2 * len(have) < len(row):
                continue
            C = np.median(np.stack([col[i] for i in have]), 0)
            for i in row:
                x0, y0, x1, y1 = [int(v) for v in (cells[i][0] + g, cells[i][1] + g, cells[i][2] - g, cells[i][3] - g)]
                if on[i]:
                    if np.linalg.norm(col[i] - C) < 5:      # 같은 줄의 칸은 같은 잉크다
                        col[i] = C
                elif x1 - x0 > 6 and y1 - y0 > 6:
                    m = np.median(lab[y0:y1, x0:x1].reshape(-1, 3), 0)
                    if np.linalg.norm(m - S.WHITE) > 0.35 * np.linalg.norm(C - S.WHITE) and np.linalg.norm(m - C) < 6:
                        on[i], col[i] = True, C
        if sum(on) == len(cells) and max(d for d in dist if d is not None) < 4:   # 표 전체가 조금 어두운 것은 채움이 아니다
            continue
        runs = []
        for i in sorted((i for i in range(len(cells)) if on[i]), key=lambda i: (cells[i][1], cells[i][0])):
            c = cells[i]
            R = runs[-1] if runs else None
            if R and abs(R["b"][1] - c[1]) < 3 and abs(R["b"][3] - c[3]) < 3 and abs(R["b"][2] - c[0]) < 3 and np.linalg.norm(R["c"][0] - col[i]) < 4:
                R["b"][2] = c[2]
                R["c"].append(col[i])
            else:
                runs.append(dict(b=list(c), c=[col[i]]))
        if not runs:
            continue
        for L in lists:
            for k_ in range(len(L) - 1, -1, -1):
                e = L[k_]
                if e["type"] not in ("rect", "ellipse", "path") or e.get("stroke") is not None or e.get("text") is not None:
                    continue
                b = S.el_bbox(e, W, H, 0)
                a = max(1, (b[2] - b[0]) * (b[3] - b[1]))
                for R in runs:   # 그 칸들을 대신 채우던 조각(얼룩덜룩한 머리칸)
                    q = R["b"]
                    ov = max(0, min(b[2], q[2] + 3) - max(b[0], q[0] - 3)) * max(0, min(b[3], q[3] + 3) - max(b[1], q[1] - 3))
                    if ov >= 0.97 * a and np.linalg.norm(S.to_lab(np.uint8(e["bgr"])[None, None])[0, 0] - R["c"][0]) < 14:
                        del L[k_]
                        break
        for R in reversed(runs):
            b = R["b"]
            shapes.insert(0, dict(type="rect", x=round(b[0], 2), y=round(b[1], 2), w=round(b[2] - b[0], 2), h=round(b[3] - b[1], 2), rx=0,
                                  bgr=S.lab_to_bgr(np.median(np.stack(R["c"]), 0)), _cells=True))
            n["cells"] += 1
    illus[:] = [g for g in illus if g.get("type") != "group" or g["items"]]
    return n


def regions(shapes, illus, others, tables, flat, u, S):
    """선으로 둘러싸인 자리의 아주 옅은 칠(회색 5% 안팎)을 되살린다(1060: 판의 경계 그림이 속 빈 테두리만 남았다).
    색 나누기는 종이와 거의 같은 색을 버리지만, 넓은 자리의 가운데 값은 또렷이 다르다. 채운 자리의 수를 돌려준다"""
    H, W = flat.shape[:2]
    gray = cv2.cvtColor(flat, cv2.COLOR_BGR2GRAY)
    med = cv2.medianBlur(gray, max(5, int(9 * u)) | 1)
    # 망점(성긴 검은 점)은 벽이 아니다: 살짝 흐리게 한 그림에서도 진한 것만 선으로 본다
    wall = cv2.dilate((cv2.GaussianBlur(gray, (0, 0), 1.4) < np.minimum(178, med.astype(np.int16) - 28)).astype(np.uint8), np.ones((3, 3), np.uint8))
    wall |= (med < 130).astype(np.uint8)
    soft = ((med < 250) & (med > 140) & (wall == 0)).astype(np.uint8)
    r = int(3 * u) + 1
    core = cv2.morphologyEx(soft, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
    if not core.any():
        return 0
    free = (wall == 0).astype(np.uint8)
    n, cc, st, _ = cv2.connectedComponentsWithStats(free, connectivity=4)
    hit = np.bincount(cc[core > 0], minlength=n)
    lab, now, k = S.to_lab(flat).astype(np.float32), None, 0
    for i in np.argsort(-hit):
        a, h_ = int(st[i, 4]), int(hit[i])
        if i == 0:
            continue
        if h_ < (16 * u) ** 2:
            break
        x, y, w, h = (int(v) for v in st[i, :4])
        if a > 0.12 * H * W or h_ < 0.45 * a or x < 3 or y < 3 or x + w > W - 3 or y + h > H - 3:
            continue
        if any(t["bbox"][0] - 4 <= x and t["bbox"][1] - 4 <= y and x + w <= t["bbox"][2] + 4 and y + h <= t["bbox"][3] + 4 for t in tables):
            continue
        m = cc[y:y + h, x:x + w] == i
        q = lab[y:y + h, x:x + w][m]
        c = np.median(q, 0) if (np.linalg.norm(q - np.median(q, 0), axis=1) < 6).mean() > 0.6 else q.mean(0)      # 망점이 뚜렷하면 고르게 본 밝기
        d = float(np.linalg.norm(c - S.WHITE))
        z = med[y:y + h, x:x + w][m]
        if d < 2.6 or np.percentile(z, 80) - np.percentile(z, 20) > 14:
            continue
        if now is None:
            now = S.render([e for e in list(shapes) + list(illus) + list(others) if e.get("type") != "text"], W, H)
        if (now[y:y + h, x:x + w][m].min(1) > 250).mean() < 0.7:      # 이미 칠이 있다
            continue
        g = int(1.5 * u) + 2
        X0, Y0, X1, Y1 = max(0, x - 8), max(0, y - 8), min(W, x + w + 8), min(H, y + h + 8)
        M = (cc[Y0:Y1, X0:X1] == i).astype(np.uint8)
        # 속의 글자·작은 그림 자리는 메우고, 테두리 선의 가운데까지 넓힌다
        cn, _ = cv2.findContours(cv2.dilate(M, np.ones((2 * g + 1, 2 * g + 1), np.uint8)), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
        F = np.zeros_like(M)
        big = [t for t in cn if cv2.contourArea(t) >= (14 * u) ** 2]
        cv2.drawContours(F, cn, -1, 1, cv2.FILLED)
        holes = cv2.connectedComponentsWithStats(((F == 0)).astype(np.uint8), connectivity=4)
        for j in range(1, holes[0]):
            bx, by, bw, bh, ba = holes[2][j]
            if bx > 0 and by > 0 and bx + bw < F.shape[1] and by + bh < F.shape[0] and ba < (14 * u) ** 2:
                F[holes[1] == j] = 1
        subs = S.trace_mask(F) if big else None
        if not subs:
            continue
        shapes.insert(0, S.shift_el(dict(type="path", subpaths=subs, bgr=S.lab_to_bgr(c)), X0, Y0))
        k += 1
    return k


def faint_lines(shapes, illus, unread, others, texts, flat, u, S):
    """테두리로 둘러싸인 그림 속에서 아직 그려지지 않은 옅은 선(벌집 무늬 따위, 1060). 여러 토막이 모여 무늬를 이룰 때만 그린다.
    그려 넣은 선의 수를 돌려준다"""
    import drawing
    H, W = flat.shape[:2]
    gray = cv2.cvtColor(flat, cv2.COLOR_BGR2GRAY)
    now = cv2.cvtColor(S.render(list(others) + list(unread) + list(shapes) + list(illus) + list(texts), W, H), cv2.COLOR_BGR2GRAY)
    ink = (now < 200).astype(np.uint8)
    cn, _ = cv2.findContours(cv2.dilate(ink, np.ones((5, 5), np.uint8)), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    k, word = 0, None
    for c in cn:
        x, y, w, h = cv2.boundingRect(c)
        if min(w, h) < 120 * u or w * h > 0.35 * H * W or cv2.contourArea(c) < 0.8 * w * h:
            continue
        m = np.zeros((h, w), np.uint8)
        cv2.drawContours(m, [c - [x, y]], -1, 1, cv2.FILLED)
        base = cv2.erode(m, np.ones((int(5 * u) | 1,) * 2, np.uint8))
        m = cv2.erode(m, np.ones((int(9 * u) | 1,) * 2, np.uint8))
        if word is None:                                  # 글자 자리는 보지 않는다
            word = (S.render(list(texts), W, H).min(2) < 200).astype(np.uint8)
            word = cv2.dilate(word, np.ones((int(7 * u) | 1, int(13 * u) | 1), np.uint8))
        nt = int((word[y:y + h, x:x + w] & m).sum())
        m &= 1 - word[y:y + h, x:x + w]
        if nt > 0.12 * w * h:                             # 글 상자
            continue
        g = cv2.GaussianBlur(gray[y:y + h, x:x + w], (0, 0), 1.2)
        hat = cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(9 * u) | 1,) * 2))
        line = ((hat > 8) & (m > 0)).astype(np.uint8)
        left = line & (1 - cv2.dilate(ink[y:y + h, x:x + w], np.ones((5, 5), np.uint8)))
        left = cv2.morphologyEx(left, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) & m
        n, cc, st, _ = cv2.connectedComponentsWithStats(left, connectivity=8)
        dt = cv2.distanceTransform(left, cv2.DIST_L2, 3)
        size = np.hypot(st[:, 2], st[:, 3])
        keep = [i for i in range(1, n) if size[i] >= 10 * u and st[i, 4] >= 1.6 * size[i] and dt[cc == i].max() < 4.5 * u]
        tot = sum(st[i, 4] for i in keep) / (4 * u)       # 이어 붙인 길이 어림
        wide = np.isin(cc, keep)
        if tot < 500 * u or sum(size[i] >= 30 * u for i in keep) < 3 or \
                np.ptp(np.nonzero(wide.any(0))[0]) < 0.4 * w or np.ptp(np.nonzero(wide.any(1))[0]) < 0.4 * h:
            continue
        # 이미 그려진 것들을 스캔의 진하기로 가른다: 옅은 것은 같은 무늬의 토막이라 버리고 무늬 전체를 한 굵기·한 색으로 다시 그린다
        #  (토막마다 따로 굵기와 진하기가 달라 얼룩덜룩했다)
        ins = []

        def walk(L_, top):
            for q in L_:
                if q["type"] == "group":
                    if not q.get("table"):
                        walk(q["items"], False)
                elif q["type"] in ("path", "line", "ellipse", "rect"):
                    a, b, e, f = S.el_bbox(q, W, H)
                    if a < x - 4 or b < y - 4 or e > x + w + 4 or f > y + h + 4 or (e - a > 0.9 * w and f - b > 0.9 * h):
                        continue
                    M = S.shape_mask(q, (f - b, e - a), a, b) > 160
                    if M.sum() >= 4:
                        ins.append((L_, q, float(np.percentile(gb[b - y0:f - y0, a - x0:e - x0][M], 25)), M, (a, b, e, f)))
        x0, y0 = max(0, x - 12), max(0, y - 12)
        gb = cv2.GaussianBlur(gray[y0:y + h + 12, x0:x + w + 12], (0, 0), 1.0)
        for L_ in (shapes, illus, unread):
            walk(L_, True)
        big = [v for _, _, v, M, _ in ins if M.sum() > 90 * u * u]
        lim = min(122.0, float(np.percentile(big, 10)) + 40) if big else 0.0
        full = ((hat > 8) & (base > 0)).astype(np.uint8)
        full &= 1 - word[y:y + h, x:x + w]
        tone = int(np.clip(np.percentile(gray[y:y + h, x:x + w][wide & (dt > 1.2 * u)], 30), 90, 215))
        if tone < lim + 15:
            continue
        for _, q, v, M, (a, b, e, f) in ins:
            if v <= lim:
                M = cv2.dilate(np.pad(M.astype(np.uint8), 6), np.ones((7, 7), np.uint8))
                a0, b0 = a - 6 - x, b - 6 - y
                X0, Y0, X1, Y1 = max(0, a0), max(0, b0), min(w, a0 + M.shape[1]), min(h, b0 + M.shape[0])
                full[Y0:Y1, X0:X1] &= 1 - M[Y0 - b0:Y1 - b0, X0 - a0:X1 - a0]
        res = drawing.vectorize(full, u)
        if not res:
            continue
        its = [e for e in drawing.elements((max(1.6 * u, 0.45 * res[0]), res[1]), x, y, np.uint8([tone] * 3))
               if np.hypot(*np.subtract(S.el_bbox(e, W, H, 0)[2:], S.el_bbox(e, W, H, 0)[:2])) >= 7 * u]
        if len(its) < 6:
            continue
        for L_, q, v, M, _ in ins:
            if v > lim:
                L_[:] = [t for t in L_ if t is not q]
        for L_ in (illus, unread):
            L_[:] = [t for t in L_ if t["type"] != "group" or t["items"]]
        illus.insert(0, dict(type="group", items=its))
        k += len(its)
    return k


def _spot(t):
    """글 요소의 가운데쯤(px) 또는 None"""
    f = t.get("fit")
    if f is not None:
        return f.x0 + f.W / 2, f.y0 + f.H / 2
    if t.get("x") is not None and t.get("y") is not None:
        z = float(t.get("size", 0) or 0)
        return float(t["x"]) + 0.3 * z, float(t["y"]) - 0.35 * z
    return None


def _missed(R, G, near, shapes, gray, e0, e1, m, u):
    """같은 세로줄에서 모양으로 잡히지 못한 짝(글자로 보고 떼어 낸 막대·딱지)을 스캔에서 찾아 R에 넣고 그 번호들을 돌려준다"""
    t = max(2, int(0.12 * (e1 - e0)))
    xs = [(int(e0) + 2, int(e0) + 2 + t), (int(e1) - 2 - t, int(e1) - 2)]
    # 이미 찾은 짝의 밝기를 기준으로(요소의 색은 잉크색으로 바뀌어 있을 수 있다)
    ref = float(np.median([gray[int(R[j][3]) + 4:int(R[j][5]) - 4, a:b].mean() for j in near for a, b in xs]))
    if ref > 205:
        return []
    out, H = [], gray.shape[0]
    for dx in (0, 2, -2, 4, -4, 6, -6):                   # 스캔이 살짝 기울어 몇 px 옆에 있을 수 있다
        dx = int(round(dx * u))
        if xs[0][0] + dx < 0:
            continue
        ok = np.all([np.abs(gray[:, a + dx:b + dx].mean(1) - ref + 8) < 50 for a, b in xs], 0)
        d = np.flatnonzero(np.diff(np.r_[0, ok.astype(int), 0]))
        for y0, y1 in zip(d[::2], d[1::2]):
            if not 0.8 * m < y1 - y0 < 1.2 * m or any(R[j][3] < y1 and R[j][5] > y0 for j in G + out):
                continue
            # 옆은 종이여야 한다(더 큰 면의 일부가 아니다)
            side = [gray[y0:y1, max(0, int(e0 + dx - 9 * u)):max(1, int(e0 + dx - 6 * u))], gray[y0:y1, int(e1 + dx + 6 * u):int(e1 + dx + 9 * u)]]
            if any(s_.size == 0 or np.median(s_) < 215 for s_ in side):
                continue
            q = dict(type="rect", x=e0, y=float(y0), w=e1 - e0, h=float(y1 - y0), rx=0.0, bgr=R[near[0]][1]["bgr"])
            shapes.append(q)
            R.append([shapes, q, e0, float(y0), e1, float(y1), R[near[0]][6], True])
            out.append(len(R) - 1)
    return out


def alike(shapes, illus, unread, texts, flat, u, S):
    """같은 모양으로 되풀이된 것(제목 앞의 막대, A·B·C 딱지, 나란한 상자)은 크기를 하나로 맞춘다(사용자: "동일 내지 유사한 개체일
    경우 같은 크기 비율이면"). 막대그래프처럼 크기가 곧 값인 것은 건드리지 않는다. 맞춘 개체의 수를 돌려준다"""
    H, W = flat.shape[:2]
    R = []                                                # [목록, 요소, x0, y0, x1, y1, 색, 칠인가]

    def walk(L):
        for q in L:
            if q["type"] == "group":
                if not q.get("table") and not q.get("_fig") and len(q["items"]) <= 12:
                    walk(q["items"])
                continue
            if q.get("bgr") is None or q["type"] not in ("rect", "path"):
                continue
            fill = q.get("stroke") is None
            if q["type"] == "path" and not fill:
                continue
            if q["type"] == "rect":
                b = (q["x"], q["y"], q["x"] + q["w"], q["y"] + q["h"])
            else:
                b = _pts(q, S)
                if b is None or not len(b):
                    continue
                b = (*map(float, b.min(0)), *map(float, b.max(0)))
            w, h = b[2] - b[0], b[3] - b[1]
            if min(w, h) < 5 * u or max(w, h) < 16 * u or max(w, h) > 0.3 * W or max(w, h) > 12 * min(w, h):
                continue
            if q["type"] == "path":
                a = float((S.shape_mask(q, (int(h) + 3, int(w) + 3), int(b[0]) - 1, int(b[1]) - 1) > 110).sum())
                if a < 0.86 * w * h:
                    continue
            R.append([L, q, *b, S.to_lab(np.uint8(q["bgr"])[None, None])[0, 0].astype(np.float32), fill])
    walk(shapes)
    walk(illus)
    gray = cv2.blur(cv2.cvtColor(flat, cv2.COLOR_BGR2GRAY), (3, 5))
    n, used, found, word = 0, set(), len(R), None
    for ax in (0, 1):                                     # 0: 세로로 줄지은 것(왼쪽·오른쪽이 같다), 1: 가로로 나란한 것(위·아래가 같다)
        for i in range(len(R)):
            if i in used:
                continue
            a = R[i]
            p, o = 2 + ax, 3 - ax                         # 맞닿아야 할 변의 자리 / 크기가 흔들리는 쪽
            G = [j for j, b in enumerate(R) if j not in used and b[7] == a[7] and abs(b[p] - a[p]) < 6 * u and abs(b[p + 2] - a[p + 2]) < 6 * u]
            # 왼쪽(위)만 맞고 크기가 다른 개체가 있으면 막대그래프일 수 있다(막대마다 색이 다르기도 하다)
            odd = [j for j, b in enumerate(R) if j not in G and b[7] == a[7] and
                   (abs(b[p] - a[p]) < 6 * u or abs(b[p + 2] - a[p + 2]) < 6 * u) and
                   abs((b[o + 2] - b[o]) - (a[o + 2] - a[o])) < 0.15 * (a[o + 2] - a[o])]
            if len(G) < 2 or odd:
                continue
            G.sort(key=lambda j: R[j][o])
            if any(R[k][o] - R[j][o + 2] < 6 * u for j, k in zip(G, G[1:])):      # 붙어 있는 칸(쌓은 막대, 표의 칠)
                continue
            z = np.array([R[j][o + 2] - R[j][o] for j in G])
            m = float(np.median(z))
            # 셋 이상이면 절반 넘게 거의 같을 때, 한둘은 잘못 늘어난 것으로 본다
            most = (np.abs(z - m) < 0.1 * m + 1.5).mean()
            if (z.max() > 1.6 * z.min() or most < 0.6) if len(G) > 2 else z.max() > 1.15 * z.min():
                continue
            if ax == 1 and z.max() > 1.12 * z.min():
                continue
            e0, e1 = float(np.median([R[j][p] for j in G])), float(np.median([R[j][p + 2] for j in G]))
            # 색: 안의 글자가 다르듯 색도 다를 수 있다(사용자: "색 차이가 규칙적이고 크면 인정해야지"). 인쇄·그늘로 생긴 작은 차이만
            # 하나로 모으고, 뚜렷이 다른 색은 그 색끼리 모아 그대로 둔다
            tone, col = {}, {}
            if a[7]:
                left = sorted(G, key=lambda j: R[j][6][0])
                while left:
                    c_ = np.median([R[j][6] for j in left], 0)
                    c_ = R[min(left, key=lambda j: np.linalg.norm(R[j][6] - c_))][6]
                    near = [j for j in left if np.linalg.norm(R[j][6] - c_) < 16]
                    left = [j for j in left if j not in near]
                    c_ = S.lab_to_bgr(np.median([R[j][6] for j in near], 0))
                    col.update({j: c_ for j in near})
                    tone[near[0]] = near
            same = [R[j][1] for j in G if R[j][1]["type"] == "rect"]
            rx = float(np.median([q.get("rx", 0) for q in same])) if same else 0.0
            sw = float(np.median([q["sw"] for q in same])) if same and not a[7] else None
            if ax == 0 and a[7] and len(G) > 2 and e1 - e0 >= 7 * u:
                for near in tone.values():
                    new = _missed(R, G, near, shapes, gray, e0, e1, m, u) if len(near) > 1 else []
                    col.update({j: col[near[0]] for j in new})
                    G = G + new
            for j in G:
                L, q, x0, y0, x1, y1 = R[j][:6]
                was_path = q["type"] == "path"
                c = 0.5 * ((y0 + y1) if ax == 0 else (x0 + x1))
                b = (e0, c - m / 2, e1, c + m / 2) if ax == 0 else (c - m / 2, e0, c + m / 2, e1)
                new = dict(type="rect", x=round(b[0], 2), y=round(b[1], 2), w=round(b[2] - b[0], 2), h=round(b[3] - b[1], 2), rx=rx, bgr=col.get(j, q["bgr"]))
                keep = {k: v for k, v in q.items() if k not in ("type", "subpaths", "x", "y", "w", "h", "rx", "bgr", "cx", "cy")}
                if sw is not None:
                    keep["sw"] = sw
                q.clear()
                q.update(keep)
                q.update(new)
                used.add(j)
                n += 1
                if not a[7]:
                    continue
                # 딱지의 귀퉁이·가장자리에 남은 검은 티
                for L_ in (shapes, illus, unread):
                    for g in [L_] + [t["items"] for t in L_ if t["type"] == "group" and not t.get("table") and not t.get("_fig")]:
                        for t in list(g):
                            if t is q or t.get("bgr") is None or t["type"] not in (("path",) if j < found else ("path", "ellipse", "line", "rect")) or \
                                    j < found and t.get("stroke") is not None or any(t is R[k_][1] for k_ in G):
                                continue
                            v = S.el_bbox(t, W, H, 0)
                            if v[0] >= b[0] - 4 and v[1] >= b[1] - 4 and v[2] <= b[2] + 4 and v[3] <= b[3] + 4 and \
                                    max(v[2] - v[0], v[3] - v[1]) < 0.35 * min(b[2] - b[0], b[3] - b[1]) + 2 and \
                                    (min(v[0] - b[0], v[1] - b[1], b[2] - v[2], b[3] - v[3]) < 3 * u) and np.mean(t["bgr"]) < np.mean(q["bgr"]) + 10 or \
                                    j >= found and v[2] - v[0] < 1.5 * (b[2] - b[0]) + 8 and v[3] - v[1] < 1.5 * (b[3] - b[1]) + 8 and \
                                    max(0, min(v[2], b[2]) - max(v[0], b[0])) * max(0, min(v[3], b[3]) - max(v[1], b[1])) > \
                                    0.5 * max(1, (v[2] - v[0]) * (v[3] - v[1])) and np.mean(t["bgr"]) < 235:
                                g[:] = [k for k in g if k is not t]
                # 딱지 속 흰 글자: 구멍으로 남아 있던 것(또는 새로 찾은 딱지의 것)을 흰 도형으로 되살린다. 글자로 읽힌 것은 그대로
                if (j >= found or was_path) and min(b[2] - b[0], b[3] - b[1]) > 18 * u:
                    X0, Y0, X1, Y1 = int(b[0]) + 3, int(b[1]) + 3, int(b[2]) - 3, int(b[3]) - 3
                    if word is None:
                        word = [_spot(t) for t in texts]
                    if any(p_ and X0 < p_[0] < X1 and Y0 < p_[1] < Y1 for p_ in word):
                        continue
                    z_ = cv2.cvtColor(flat[Y0:Y1, X0:X1], cv2.COLOR_BGR2GRAY)
                    z_ = cv2.GaussianBlur(z_, (0, 0), 0.8)
                    lo, hi = float(np.percentile(z_, 30)), float(np.percentile(z_, 99))
                    M = (z_ > 0.5 * (lo + hi)).astype(np.uint8)
                    if hi - lo > 60 and 0.03 < M.mean() < 0.45:
                        c_, l_, t_, _ = cv2.connectedComponentsWithStats(M, connectivity=8)
                        M = np.isin(l_, [i_ for i_ in range(1, c_) if t_[i_, 4] > 14 * u * u]).astype(np.uint8)
                        subs = S.trace_mask(np.pad(M, 2))
                        if subs:
                            L.append(S.shift_el(dict(type="path", subpaths=subs, bgr=np.uint8([255, 255, 255])), X0 - 2, Y0 - 2))
    for L_ in (illus, unread):
        L_[:] = [t for t in L_ if t["type"] != "group" or t["items"]]
    return n


CIRCLE = 0.88      # 짧은 지름 ÷ 긴 지름이 이보다 크면 '살짝 눌린 원'이다. 그보다 납작하면 진짜 타원(사용자, 1061)


def same_size(Z, tol=0.08):
    """크기들 [(가로, 세로)] → 비슷한 것끼리 묶은 [(번호들, (가로, 세로))]. alike와 같은 셈: 둘이면 아주 비슷할 때만, 셋부터는 가운데값"""
    left, out = sorted(range(len(Z)), key=lambda i: -Z[i][0] * Z[i][1]), []
    while left:
        a = Z[left[0]]
        near = [i for i in left if abs(Z[i][0] - a[0]) < 1.6 * tol * a[0] and abs(Z[i][1] - a[1]) < 1.6 * tol * a[1]]
        m = [float(np.median([Z[i][k] for i in near])) for k in (0, 1)]
        G = [i for i in near if all(abs(Z[i][k] - m[k]) < tol * m[k] + 1.5 for k in (0, 1))] or [left[0]]
        out.append((G, tuple(float(np.median([Z[i][k] for i in G])) for k in (0, 1))))
        left = [i for i in left if i not in G]
    return out


def ovals(shapes, illus, u):
    """원과 타원(1061, 사용자: "약간만 찌그러진 타원일 경우 그냥 원으로, 완벽한 타원일 경우 그 비율의 타원으로, 유사한 치수의 요소들이
    재등장하면 치수를 통일해"). 고친 개체의 수"""
    R = []

    def walk(L):
        for q in L:
            if q["type"] == "group":
                if not q.get("table"):
                    walk(q["items"])
            elif q["type"] == "ellipse" and min(q["rx"], q["ry"]) >= 9 * u:      # 작은 점(별의 등급)은 크기가 곧 값이다
                R.append(q)
    walk(shapes)
    walk(illus)
    n = set()
    for i, q in enumerate(R):
        if q["rx"] != q["ry"] and min(q["rx"], q["ry"]) > CIRCLE * max(q["rx"], q["ry"]):
            q["rx"] = q["ry"] = round(math.sqrt(q["rx"] * q["ry"]), 2)
            q["angle"] = 0
            n.add(i)
    kind = {}
    for i, q in enumerate(R):
        a = float(q.get("angle") or 0) % 180
        if q["rx"] < q["ry"]:                                    # 긴 쪽의 방향으로 적는다
            a = (a + 90) % 180
        kind.setdefault((q.get("stroke") is None, None if q["rx"] == q["ry"] else int(round(a / 15)) % 12), []).append(i)
    for (_, ang), I in kind.items():
        for G, (w, h) in same_size([(max(R[i]["rx"], R[i]["ry"]), min(R[i]["rx"], R[i]["ry"])) for i in I]):
            if len(G) < 2:
                continue
            for g in G:
                q = R[I[g]]
                b = (w, h) if q["rx"] >= q["ry"] else (h, w)
                b = (round(b[0], 2), round(b[1], 2))
                if (q["rx"], q["ry"]) != b:
                    q["rx"], q["ry"] = b
                    n.add(I[g])
    return len(n)


def tone(els, texts, flat, u, S):
    """까맣게 눌린 넓은 칠의 제 색(1060: 진회색 달·남색 제목 띠가 새까맣게 되었다).
    인쇄 탓인지 진짜 색인지는 그 쪽의 글자 잉크와 견주어 가른다: 글자도 똑같이 옅거나 푸르면 인쇄(토너) 탓이니 검정 그대로,
    칠의 속 색이 글자 잉크보다 뚜렷이 밝거나 색 기운이 다르고 고르면(표준 편차가 작으면) 진짜 색이다. 바꾼 개수"""
    H, W = flat.shape[:2]
    dark = [e["fit"] for e in texts if e.get("fit") is not None and int(np.asarray(e["bgr"]).sum()) < 60]
    pix = []
    for f in dark:
        g = flat[int(f.y0):int(f.y0 + f.H), int(f.x0):int(f.x0 + f.W)].reshape(-1, 3)
        if len(g) > 50:
            v = g.astype(np.int32).sum(1)
            pix.append(np.median(g[v <= np.percentile(v, 3)], axis=0))      # 획 한가운데의 색
    if len(pix) < 5:
        return 0
    ref = np.percentile(np.array(pix), 25, axis=0)
    lr = S.to_lab(np.uint8([[ref]]))[0, 0]
    n = 0
    for el in [x for e in els for x in (e["items"] if e["type"] == "group" else [e])]:
        if el.get("bgr") is None or el.get("stroke") or el["type"] not in ("path", "rect", "ellipse", "circle", "polygon") or int(np.asarray(el["bgr"]).sum()) > 60:
            continue
        x0, y0, x1, y1 = [int(v) for v in S.el_bbox(el, W, H)]
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
        if min(x1 - x0, y1 - y0) < 14 * u:
            continue
        m = (S.shape_mask(el, (y1 - y0, x1 - x0), x0, y0) > 128).astype(np.uint8)
        k = 2 * max(2, int(round(3 * u))) + 1
        m = cv2.erode(cv2.copyMakeBorder(m, 1, 1, 1, 1, cv2.BORDER_CONSTANT), np.ones((k, k), np.uint8))[1:-1, 1:-1]
        p = flat[y0:y1, x0:x1][m > 0]
        if len(p) < 120 * u * u:
            continue
        c = np.median(p, axis=0)
        sd = float(np.median(np.abs(p.astype(np.float32).mean(1) - c.mean()))) * 1.48
        lc = S.to_lab(np.uint8([[c]]))[0, 0]
        if sd > 16 or not (lc[0] - lr[0] > 9 or math.hypot(lc[1] - lr[1], lc[2] - lr[2]) > 8):
            continue
        el["bgr"] = np.clip((c - ref) * 255.0 / (255.0 - ref), 0, 255).round().astype(np.uint8)       # 이 쪽의 '검정'을 0으로 놓고 편다
        n += 1
    return n


def edge_width(g):
    """글 한 줄의 획이 번진 폭(px): 농담 차이 ÷ 가장 가파른 기울기. 또렷한 글은 1.5~2.5, 초점이 나간 글은 그 두 배가 넘는다"""
    g = g.astype(np.float32)
    c = float(np.percentile(g, 95) - np.percentile(g, 4))
    if c < 12:
        return None
    s = np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0) / 8, cv2.Sobel(g, cv2.CV_32F, 0, 1) / 8)
    return c / max(1e-3, float(np.percentile(s, 97)))


def blurry(unread, texts, flat, u, S, others=(), graphs=()):
    """초점이 나가 못 읽은 줄은 윤곽을 따면 까만 얼룩이 된다 → 스캔 그대로 오려 넣는다(1061). 새 사진 상자들 [(x, y, w, h)].
    others: 그 자리에 도형으로 따로 남은 토막도 뺄 목록들"""
    import edit
    H, W = flat.shape[:2]
    g = cv2.cvtColor(flat, cv2.COLOR_BGR2GRAY)
    cut = lambda b: g[max(0, int(b[1])):int(b[3]) + 1, max(0, int(b[0])):int(b[2]) + 1]
    ref = [w for t in texts if not t.get("rot") for w in [edge_width(cut(edit.bbox(t, W, H)))] if w and t.get("size", 0) < 40 * u]
    if len(ref) < 8 or not unread:
        return []
    ref = float(np.percentile(ref, 30))                            # 또렷하게 찍힌 쪽의 번짐
    out, gone, read = [], set(), [edit.bbox(t, W, H) for t in texts]
    for e in unread:
        x0, y0, x1, y1 = e["box"]
        if not 6 <= y1 - y0 < 40 * u or x1 - x0 < 1.5 * (y1 - y0) or x1 - x0 < 45 * u:      # '=' 하나를 사진으로 남기지 않는다
            continue
        if any(b[0] <= x0 + 4 and b[1] <= y0 + 4 and x1 <= b[2] + 4 and y1 <= b[3] + 4 for b in graphs):      # 그래프의 선 위에 사진을 얹지 않는다
            continue
        w = edge_width(cut(e["box"]))
        if w and w > max(1.18 * ref, 2.2):
            # 같은 줄에서 이어지는 글자까지(첫 글자가 따로 떨어져 반쪽만 남지 않게). 제대로 읽은 글 앞에서는 멈춘다
            h, at = y1 - y0, lambda b: b[1] < y1 - 0.3 * h and b[3] > y0 + 0.3 * h
            wall0 = max([0] + [b[2] for b in read if at(b) and b[2] <= x0 + 0.3 * h])
            wall1 = min([W] + [b[0] for b in read if at(b) and b[0] >= x1 - 0.3 * h])
            row = np.nonzero((g[int(y0):int(y1) + 1] < 225).any(0))[0]
            # 위아래로 더 이어지는 세로줄(상자의 변) 앞에서도 멈춘다
            tall = np.nonzero((g[max(0, int(y0 - 0.5 * h)):int(y1 + 0.5 * h) + 1] < 225).mean(0) > 0.9)[0]
            wall0, wall1 = max([wall0] + [int(x) + 2 for x in tall if x < x0]), min([wall1] + [int(x) - 2 for x in tall if x > x1])
            for x in row[row < x0][::-1]:
                if x0 - x > 0.5 * h or x <= wall0:
                    break
                x0 = x
            for x in row[row > x1]:
                if x - x1 > 0.5 * h or x >= wall1:
                    break
                x1 = x
            m = int(round(2 * u))
            x0, y0, x1, y1 = max(0, int(x0) - m), max(0, int(y0) - m), min(W, int(x1) + m), min(H, int(y1) + m)
            gone.add(id(e))
            out.append((x0, y0, x1 - x0, y1 - y0))
    inside = lambda b: any(q[0] <= (b[0] + b[2]) / 2 <= q[0] + q[2] and q[1] <= (b[1] + b[3]) / 2 <= q[1] + q[3] and b[2] - b[0] <= q[2] + 4 and b[3] - b[1] <= 1.3 * q[3] for q in out)
    unread[:] = [e for e in unread if id(e) not in gone and not inside(e["box"])]
    for z in others:
        z[:] = [e for e in z if e.get("_in_cell") or e.get("type") == "line" or not inside(edit.bbox(e, W, H))]
    out = [q for i, q in enumerate(out) if not any(j != i and p[0] <= q[0] and p[1] <= q[1] + 3 and p[0] + p[2] >= q[0] + q[2] and p[1] + p[3] >= q[1] + q[3] - 3
                                                   and (p != q or j < i) for j, p in enumerate(out))]
    return out


def untangle(unread, shapes, rules, flat, u):
    """못 읽은 글 덩어리에 딸려 간 긴 줄을 떼어 제 색의 줄로 둔다(신문의 빨간 줄이 오른쪽만 검게 됐다, 1065).
    남은 글은 멀리 떨어진 것끼리 나눈다('소나무 … 목련 … 수리'). 떼어 낸 줄의 수"""
    import edit
    H, W = flat.shape[:2]
    n, out = 0, []
    for g in unread:
        I = [(e, edit.bbox(e, W, H)) for e in g.get("items") or []]
        bar = [(e, b) for e, b in I if b[2] - b[0] > max(0.12 * W, 25 * (b[3] - b[1])) and b[3] - b[1] < 10 * u]
        if g.get("type") != "group" or not bar:
            out.append(g)
            continue
        for e, b in bar:
            n += 1
            lies = lambda q: q[0] <= b[0] + 3 * u and q[2] >= b[2] - 3 * u and q[1] <= b[1] + 3 * u and q[3] >= b[3] - 3 * u and q[3] - q[1] < 4 * (b[3] - b[1]) + 4 * u
            if any(lies(edit.bbox(q, W, H)) for L in (shapes, rules) for q in L):
                continue                                        # 그 줄은 이미 그려져 있다
            p = flat[int(b[1]):int(b[3]) + 1, int(b[0]):int(b[2]) + 1]
            core = p[np.arange(len(p)) == p.astype(int).sum(2).mean(1).argmin()].reshape(-1, 3)
            e["bgr"] = np.median(core, axis=0).astype(np.uint8)
            shapes.append(e)
        I = sorted(((e, b) for e, b in I if not any(e is q for q, _ in bar)), key=lambda q: q[1][0])
        if not I:
            continue
        y0, y1 = int(min(b[1] for _, b in I)), int(np.ceil(max(b[3] for _, b in I)))
        h, ink = y1 - y0, np.nonzero(flat[y0:y1 + 1].min(2).min(0) < 228)[0]
        while I:
            k, end = 1, I[0][1][2]
            while k < len(I) and I[k][1][0] - end < 3 * h:
                end = max(end, I[k][1][2])
                k += 1
            part, I = I[:k], I[k:]
            x0, x1 = int(part[0][1][0]), int(np.ceil(end))
            for x in ink[ink > x1]:                             # 옅어서 윤곽이 안 잡힌 글자까지('목련'의 점만 남았다)
                if x - x1 > h or I and x >= I[0][1][0]:
                    break
                x1 = int(x)
            out.append({**g, "items": [e for e, _ in part], "ocr": "", "box": [x0, y0, x1, y1]})
    unread[:] = out
    return n


def poor(unread, pools, others, readable, flat, u, S):
    """못 읽은 글을 따라 그린 것이 스캔과 덜 닮았으면(획이 끊기거나 빠졌다) 스캔 그대로 둔다. 새 사진 상자들 [(x, y, w, h)].
    실제 쪽들에서 온전한 윤곽은 0.95를 넘고, 끊긴 것은 0.92 아래였다(1065). pools: 함께 그려지는 도형 목록들, others: 그 밖의 그려지는 것, readable: 읽은 글·식"""
    import edit
    H, W = flat.shape[:2]
    if not unread:
        return []
    g = cv2.cvtColor(flat, cv2.COLOR_BGR2GRAY)
    r = cv2.cvtColor(S.render([e for L in pools for e in L] + list(unread) + list(others) + list(readable), W, H)[..., :3], cv2.COLOR_BGR2GRAY).astype(np.float32)
    T, out, gone = [edit.bbox(t, W, H) for t in readable], [], set()
    over = lambda a, b: max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    for e in unread:
        x0, y0, x1, y1 = [int(v) for v in (e.get("box") or edit.bbox(e, W, H))]
        h = y1 - y0
        if not 10 * u < h < 60 * u or x1 - x0 < 1.4 * h or any(over(b, (x0, y0, x1, y1)) > 0.02 * h * (x1 - x0) for b in T):
            continue
        row = np.nonzero((g[max(0, y0):y1 + 1] < 228).any(0))[0]
        for x in row[row < x0][::-1]:
            if x0 - x > 0.5 * h:
                break
            x0 = int(x)
        for x in row[row > x1]:
            if x - x1 > 0.5 * h:
                break
            x1 = int(x)
        if any(over(b, (x0, y0, x1, y1)) > 0 for b in T):
            x0, x1 = int(e["box"][0]), int(e["box"][2])
        a, b = g[max(0, y0):y1 + 1, max(0, x0):x1 + 1].astype(np.float32), r[max(0, y0):y1 + 1, max(0, x0):x1 + 1]
        if a.size < 80 or a.std() < 4:
            continue
        like = max(float(np.corrcoef(cv2.GaussianBlur(b, (0, 0), s).ravel(), a.ravel())[0, 1]) for s in (0.4, 0.7, 1.0, 1.5)) if b.std() > 0 else 0.0
        if like > 0.93:
            continue
        m = int(round(2 * u))
        q = max(0, x0 - m), max(0, y0 - m), min(W, x1 + m), min(H, y1 + m)
        gone.add(id(e))
        out.append((q[0], q[1], q[2] - q[0], q[3] - q[1]))
    inside = lambda b: any(q[0] <= b[0] + 2 and q[1] <= b[1] + 2 and b[2] <= q[0] + q[2] + 2 and b[3] <= q[1] + q[3] + 2 for q in out)
    unread[:] = [e for e in unread if id(e) not in gone]
    for L in list(pools) + [unread]:
        L[:] = [e for e in L if "table" in e or e.get("_in_cell") or not inside(edit.bbox(e, W, H))]
    return out


def softness(raw, texts, u, W, H):
    """그림이 바로 옆 글자보다 몇 배 흐린가를 재는 함수를 돌려준다(1061, 사용자: "해상도가 낮으면 그냥 냅둬야 할 가능성이 높잖아. 그래프는 아닐 수 있지만").
    실제 스캔에서 사진 1.14~4.3배, 그래프·표 1.0배 아래, 회색으로 칠한 도형 1.0~2.0배 → 이것만으로 정하지 말고 무게로만 쓴다.
    옆 글자까지 흐리면 카메라 탓이라 알 수 없다(None)"""
    import edit
    g = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)
    at = lambda b: edge_width(g[max(0, int(b[1])):int(b[3]) + 1, max(0, int(b[0])):int(b[2]) + 1])
    T = [(b, at(b)) for b in (edit.bbox(t, W, H) for t in texts if not t.get("rot") and t.get("size", 0) < 40 * u and len(t.get("text", "")) > 3)]
    T = [(b, w) for b, w in T if w]
    if len(T) < 8:
        return lambda *b: None
    page = float(np.percentile([w for _, w in T], 30))

    def of(x0, y0, x1, y1):
        out = [t for t in T if not (t[0][0] >= x0 and t[0][1] >= y0 and t[0][2] <= x1 and t[0][3] <= y1)]
        out.sort(key=lambda t: np.hypot(max(x0 - t[0][2], t[0][0] - x1, 0), max(y0 - t[0][3], t[0][1] - y1, 0)))
        near, w = [t[1] for t in out[:6]], at((x0, y0, x1, y1))
        if len(near) < 4 or w is None or np.median(near) > 1.3 * page:
            return None
        return w / float(np.median(near))
    return of


def give_up(shapes, illus, unread, texts, flat, u, S, raw=None):
    """도형으로 바꿔 봤지만 스캔과 다른 그림은 반듯이 편 스캔에서 그 자리를 오려 사진으로 넣는다
    (사용자, 1060: "SVG 형태로 변환을 해보다가 안 될 것 같으면 딱 펴진 사진을 좀 넣어버렸으면"). 새 사진 상자들 [(x, y, w, h)]"""
    import edit                      # 묶음의 자리는 edit.bbox로 잰다(S.el_bbox는 묶음이면 쪽 전체를 돌려줘 이 규칙이 한 번도 안 걸렸다)
    H, W = flat.shape[:2]
    cand = []
    for g in illus:
        if g["type"] != "group":
            continue
        x0, y0, x1, y1 = [int(v) for v in edit.bbox(g, W, H)]
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1 + 1), min(H, y1 + 1)
        if min(x1 - x0, y1 - y0) >= 80 * u:
            cand.append((g, x0, y0, x1, y1, len(g["items"]) >= 12 and (flat[y0:y1, x0:x1].min(2) < 225).mean() > 0.5))
    if not cand:
        return []
    cand.sort(key=lambda c: -(c[3] - c[1]) * (c[4] - c[2]))
    pic = S.render(shapes + illus + unread + texts, W, H)[..., :3]
    out = []
    soft = softness(raw, texts, u, W, H) if raw is not None else lambda *b: None

    def off(x0, y0, x1, y1):
        """색이 틀린 만큼: 스캔이나 그린 것에 색이 있는 자리 가운데 색조가 크게 다른 몫과 넓이.
        벌집 무늬 위의 붉은 화살표와 글자가 무늬 색으로 칠해졌다(0.12~0.23). 제대로 된 그림은 모두 0.03 아래(그림 110개)"""
        a, b = (cv2.cvtColor(cv2.GaussianBlur(q[y0:y1, x0:x1], (0, 0), 1.2 * u).astype(np.float32) / 255, cv2.COLOR_BGR2LAB) for q in (flat, pic))
        ca, cb = np.hypot(a[..., 1], a[..., 2]), np.hypot(b[..., 1], b[..., 2])
        bad = (np.maximum(ca, cb) > 25) & (np.hypot(a[..., 1] - b[..., 1], a[..., 2] - b[..., 2]) > 22)
        return bad.sum() / max(1, ((a[..., 0] < 85) | (ca > 14) | (b[..., 0] < 85)).sum()), bad.sum() / u / u
    for g, x0, y0, x1, y1, dense in cand:
        if any(x0 >= q[0] - 3 and y0 >= q[1] - 3 and x1 <= q[0] + q[2] + 3 and y1 <= q[1] + q[3] + 3 for q in out):
            continue
        k, area = off(x0, y0, x1, y1)
        r = soft(x0, y0, x1, y1) or 0
        # 저해상도로 인쇄된 그림: 조금만 달라도 사진으로 둔다. 선뿐인 그래프는 넓이에서 빠지고, 읽힌 글이 든 것(제목 띠, 쪽 전체를 묶은 것)은 그림이 아니다
        low = r > 1.3 and (flat[y0:y1, x0:x1].min(2) < 225).mean() > 0.25 and (x1 - x0) * (y1 - y0) < 0.4 * W * H and not any(
            len(t.get("text", "")) > 2 and (lambda q: q[0] >= x0 - 3 and q[1] >= y0 - 3 and q[2] <= x1 + 3 and q[3] <= y1 + 3)(edit.bbox(t, W, H)) for t in texts)
        K, C = (0.035, 0.88) if low else (0.07, 0.6)
        dense = dense or low
        if not (k > K and area > 300) and not dense:
            continue
        a, b = (cv2.GaussianBlur(q[y0:y1, x0:x1], (0, 0), 1.6 * u).astype(np.float32).mean(2) for q in (flat, pic))
        ink = (a < 235) | (b < 235)
        if not (k > K and area > 300) and (a[ink].std() < 2 or b[ink].std() > 2 and np.corrcoef(a[ink], b[ink])[0, 1] > C):
            continue
        for q in shapes:                                       # 그림의 테두리 상자까지 사진에
            if q["type"] == "rect" and q.get("stroke"):
                b = edit.bbox(q, W, H)
                m = 0.05 * max(x1 - x0, y1 - y0)
                if b[0] <= x0 + 3 and b[1] <= y0 + 3 and b[2] >= x1 - 3 and b[3] >= y1 - 3 and x0 - b[0] < m and y0 - b[1] < m and b[2] - x1 < m and b[3] - y1 < m:
                    x0, y0, x1, y1 = max(0, int(b[0]) - 1), max(0, int(b[1]) - 1), min(W, int(b[2]) + 2), min(H, int(b[3]) + 2)
                    break
        inside = lambda e: (lambda q: q[0] >= x0 - 3 and q[1] >= y0 - 3 and q[2] <= x1 + 3 and q[3] <= y1 + 3)(edit.bbox(e, W, H))
        for pool in (shapes, illus, unread, texts):
            pool[:] = [e for e in pool if e is not g and ("table" in e or not inside(e))]
        out.append((x0, y0, x1 - x0, y1 - y0))
    return out
