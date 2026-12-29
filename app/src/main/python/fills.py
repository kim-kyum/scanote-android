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
                            ds.append(float(t_[int(v_.argmin())]))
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
