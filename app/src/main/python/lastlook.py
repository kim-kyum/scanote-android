"""그림의 마지막 검사(1061): 다 그린 쪽을 스캔과 겹쳐 보아, 선·칠이 빠지거나 더해진 그림은 곧게 편 스캔을 그대로 오려 넣는다.
사용자: "SVG 형태로 변환을 해보다가 그냥 안 될 것 같으면 그냥 그 사진을 넣어버렸으면". 읽어 낸 글은 글로 남기고 사진에서는 지운다."""
import math
import re

import cv2
import numpy as np

import edit


def _miss(a, b, u):
    """스캔 a에는 있는데 그린 b에는 없는 잉크: 둘레 3칸 안에 잉크가 없거나, 칠이 뚜렷이 옅다"""
    k = np.ones((2 * int(round(3 * u)) + 1,) * 2, np.uint8)
    m = cv2.erode(b, k).astype(np.int16)
    return (a < 195) & ((m > 215) | (m > a.astype(np.int16) + 70))


def _more(a, b, u):
    """그린 b에만 있는 잉크. 인쇄·사진이 옅은 것은 아니다"""
    k = np.ones((2 * int(round(3 * u)) + 1,) * 2, np.uint8)
    return (b < 170) & (cv2.erode(a, k) > 212)


def _pale(flat, pic, u):
    """옅어서 놓친 긴 선(해·지구의 연한 테두리): 둘레보다 어두운 가는 줄이 이어지는데 그린 쪽에는 아무것도 없다"""
    r = 2 * int(round(6 * u)) + 1
    hat = lambda g: cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, np.ones((r, r), np.uint8))
    g = cv2.GaussianBlur(cv2.cvtColor(flat, cv2.COLOR_BGR2GRAY), (0, 0), 1.6 * u)
    p = cv2.GaussianBlur(cv2.cvtColor(pic, cv2.COLOR_BGR2GRAY), (0, 0), 1.6 * u)
    k = 2 * int(round(4 * u)) + 1
    # 칠한 자리의 가장자리(지구 그림의 어두운 반쪽)는 선이 빠진 것이 아니다
    on = ((hat(g) >= 9) & (cv2.dilate(hat(p), np.ones((k, k), np.uint8)) < 6) & (cv2.erode(p, np.ones((k, k), np.uint8)) > 236)).astype(np.uint8)
    n, cc, st, _ = cv2.connectedComponentsWithStats(on, connectivity=8)
    big = np.array([0] + [int(np.hypot(st[i][2], st[i][3]) > 55 * u and st[i][4] > 90 * u * u and st[i][4] < 9 * u * (st[i][2] + st[i][3]) * 1.6) for i in range(1, n)], np.uint8)
    return big[cc] > 0


def _fill(flat, pic, u):
    """칠의 진하기가 딴판인 넓은 자리: 중간 회색을 까맣게 칠했거나(지구의 어두운 반쪽), 옅은 칠에 흰 구멍이 났다(태양)"""
    g, p = (cv2.GaussianBlur(cv2.cvtColor(q, cv2.COLOR_BGR2GRAY), (0, 0), 3.5 * u) for q in (flat, pic))
    on = (((p < 60) & (g > 112)) | ((p > 249) & (g < 229))).astype(np.uint8)
    n, cc, st, _ = cv2.connectedComponentsWithStats(on, connectivity=8)
    big = np.array([0] + [int(st[i][4] > 260 * u * u and min(st[i][2], st[i][3]) > 11 * u) for i in range(1, n)], np.uint8)
    out = big[cc] > 0
    # 작은 칠(젓개)도: 회색 망점을 까맣게 칠한 것
    g, p = (cv2.GaussianBlur(cv2.cvtColor(q, cv2.COLOR_BGR2GRAY), (0, 0), 1.6 * u) for q in (flat, pic))
    on = cv2.morphologyEx(((p < 60) & (g > 108)).astype(np.uint8), cv2.MORPH_OPEN, np.ones((max(3, int(6 * u)),) * 2, np.uint8))
    n, cc, st, _ = cv2.connectedComponentsWithStats(on, connectivity=8)
    big = np.array([0] + [int(st[i][4] > 170 * u * u) for i in range(1, n)], np.uint8)
    return out | (big[cc] > 0)


def mend(texts, maths, images, shapes, illus, unread, rules, flat, u, S):
    """놓친 옅은 눈금선을 선으로 되살린다: 곧은 가로·세로줄이면 같은 그림의 다른 눈금선과 같은 색·굵기·길이로. 되살린 수"""
    H, W = flat.shape[:2]
    pic = S.render([e for z in (images, shapes, illus, unread, rules, texts) for e in z], W, H)[..., :3]
    lost = _pale(flat, pic, u)
    for e in list(texts) + list(maths) + list(images):
        x0, y0, x1, y1 = [int(v) for v in edit.bbox(e, W, H)]
        lost[max(0, y0 - 2):y1 + 3, max(0, x0 - 2):x1 + 3] = False
    P = []

    def look(z):
        for e in z:
            if e.get("type") == "group":
                look(e["items"])
            elif e.get("type") == "line" and "table" not in e and e.get("bgr") is not None:
                P.append(e)
    for z in (rules, shapes, illus):
        look(z)
    n = 0
    for f in (False, True):                                # 가로, 세로
        m = (lost.T if f else lost).astype(np.uint8)
        g = cv2.cvtColor(flat, cv2.COLOR_BGR2GRAY)
        g = g.T if f else g
        k_, cc, st, ct = cv2.connectedComponentsWithStats(m, connectivity=8)
        C = [(int(q[0]), int(q[1]), int(q[2]), int(q[3]), float(c[1])) for q, c in list(zip(st, ct))[1:] if q[3] <= max(7 * u, 0.02 * q[2]) and q[2] > 20 * u]
        rows = []
        for c in sorted(C, key=lambda c: -c[2]):
            r = next((r for r in rows if abs(r[0][4] - c[4]) < 4 * u), None)
            r.append(c) if r else rows.append([c])
        a, b, y_, y2 = ("y1", "y2", "x1", "x2") if f else ("x1", "x2", "y1", "y2")
        for r in rows:
            if sum(c[2] for c in r) < 90 * u:
                continue
            y = float(np.average([c[4] for c in r], weights=[c[2] for c in r])) + 0.5
            x0, x1 = min(c[0] for c in r), max(c[0] + c[2] for c in r)
            if y < 12 * u or y > g.shape[0] - 12 * u or x0 < 6 * u and x1 > g.shape[1] - 6 * u:
                continue
            row = g[max(0, int(y) - 2):int(y) + 3, x0:x1].min(0)
            tone = float(np.median(row))
            if (row < 246).mean() < 0.6:
                continue
            twin = [e for e in P if abs(e[y_] - e[y2]) < 2 * u and np.mean(e["bgr"]) > 150 and min(max(e[a], e[b]), x1) - max(min(e[a], e[b]), x0) > 0.5 * (x1 - x0) and abs(e[y_] - y) < 420 * u and abs(e[y_] - y) > 8 * u]
            if any(abs(e[y_] - y) < 5 * u and min(max(e[a], e[b]), x1) - max(min(e[a], e[b]), x0) > 0.7 * (x1 - x0) for e in P):
                continue
            if twin:
                t = min(twin, key=lambda e: abs(e[y_] - y))
                lo, hi = min(min(e[a], e[b]) for e in twin), max(max(e[a], e[b]) for e in twin)
                x0, x1 = (lo if lo <= x0 + 6 * u else x0), (hi if hi >= x1 - 6 * u else x1)
                e = dict(t)
            elif x1 - x0 > 160 * u:
                v = int(min(225, max(150, tone)))
                e = dict(type="line", sw=2.0 * u, bgr=np.array([v] * 3, np.uint8), stroke=True)
            else:
                continue
            e.pop("id", None)
            e.update({a: float(x0), b: float(x1), y_: y, y2: y})
            rules.insert(0, e)
            P.append(e)
            n += 1
        # 앞이 끊긴 눈금선: 같은 그림의 눈금선이 모두 시작하는 자리(축)까지
        G = [e for e in P if abs(e[y_] - e[y2]) < 2 * u and np.mean(e["bgr"]) > 150 and abs(e[a] - e[b]) > 120 * u]
        for e in G:
            K = [q for q in G if abs(max(q[a], q[b]) - max(e[a], e[b])) < 6 * u and abs(q[y_] - e[y_]) < 420 * u]
            lo = min(min(q[a], q[b]) for q in K)
            if len(K) >= 3 and 6 * u < min(e[a], e[b]) - lo and sum(min(q[a], q[b]) < lo + 6 * u for q in K) >= 1:
                y, x = int(e[y_]), int(min(e[a], e[b]))
                z = g[max(0, y - 2):y + 3, int(lo) + 4:x].min(0)
                if len(z) and (z < 249).mean() > 0.6:
                    e["x1" if not f else "y1"], e[b] = float(lo), max(e[a], e[b])
                    e["_front"] = True
                    n += 1
        moved = [e for e in G if e.pop("_front", False)]   # 늘린 선은 막대 뒤로
        for z in (shapes, rules):
            for e in [q for q in z if any(q is k for k in moved)]:
                z[:] = [q for q in z if q is not e]
                rules.insert(0, e)
    return n


def not_tables(texts, maths, shapes, illus, unread, rules, images, W, H):
    """표로 읽힌 그림(비커와 젓개): 칸 안에 글이 하나도 없고 다른 그림이 들어 있으면 표가 아니다. 푼 수"""
    n = 0
    box = lambda e: edit.bbox(e, W, H)
    mid = lambda e: (lambda b: ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2))(box(e))
    word = [mid(e) for e in list(texts) + list(maths)]
    for z in (shapes, rules):
        for e in list(z):
            t = e.get("table")
            if not isinstance(t, dict) or len(t.get("rows", ())) < 2 or len(t.get("cols", ())) < 2:
                continue
            a, b, c, d = t["cols"][0], t["rows"][0], t["cols"][-1], t["rows"][-1]
            if any(a < x < c and b < y < d for x, y in word):
                continue
            own = [q for p in (shapes, illus, unread, images) for q in p if q is not e and not q.get("_cells") and "table" not in q
                   and a - 6 < mid(q)[0] < c + 6 and b - 6 < mid(q)[1] < d + 6]
            if len(own) < 2:
                continue
            e.pop("table", None)
            e.pop("_table", None)
            for q in shapes:
                if q.get("_cells") and a - 4 < mid(q)[0] < c + 4 and b - 4 < mid(q)[1] < d + 4:
                    q.pop("_cells")
            n += 1
    return n


def _wash(flat, pic, u):
    """옅은 칠(빛줄기)이 통째로 빠진 자리: 조금 흐려 보면 고르게 어두운데 그린 쪽은 흰 종이다"""
    g, p = (cv2.GaussianBlur(cv2.cvtColor(q, cv2.COLOR_BGR2GRAY), (0, 0), 4 * u) for q in (flat, pic))
    on = cv2.morphologyEx(((g < 248) & (p > 253)).astype(np.uint8), cv2.MORPH_OPEN, np.ones((int(9 * u),) * 2, np.uint8))
    n, cc, st, _ = cv2.connectedComponentsWithStats(on, connectivity=8)
    big = np.array([0] + [int(st[i][4] > 1500 * u * u and min(st[i][2], st[i][3]) > 28 * u) for i in range(1, n)], np.uint8)
    return big[cc] > 0


def frames(R, texts, maths, shapes, unread, illus, W, H, u):
    """테두리 상자 하나에 든 그림의 조각들은 한 그림이다(벌집 안의 꿀벌 춤): 함께 판정한다. R은 find의 결과"""
    out = list(R)
    for e in shapes:
        if e.get("type") != "rect" or not e.get("stroke") or "table" in e:
            continue
        a, b, c, d = edit.bbox(e, W, H)
        if min(c - a, d - b) < 90 * u or (c - a) * (d - b) > 0.3 * W * H:
            continue
        word = sum((q[2] - q[0]) * (q[3] - q[1]) for q in (edit.bbox(t, W, H) for t in list(texts) + list(maths)) if q[0] > a and q[1] > b and q[2] < c and q[3] < d)
        if word > 0.1 * (c - a) * (d - b):
            continue                                       # 글상자
        own = [q for q in out if q[0] > a - 6 and q[1] > b - 6 and q[2] < c + 6 and q[3] < d + 6]
        bad = [q for q in own if q[4] > 0.15 and q[5] > 20]
        s = sum(q[5] for q in own)
        if len(own) > 1 and s > 120 and len(bad) >= 2:
            out = [q for q in out if not any(q is k for k in own)] + [(max(4, int(a)), max(4, int(b)), min(W - 4, int(c) + 1), min(H - 4, int(d) + 1), sum(q[4] * q[5] for q in own) / s, s)]
    return out


def kin(R, texts, maths, W, H, u):
    """사진이 될 그림 바로 옆의 그림 조각은 같은 그림이다(손전등 둘과 자): 사이에 글이 없으면 함께 사진으로"""
    ok = lambda q: _bad(q) and min(q[2] - q[0], q[3] - q[1]) >= 60 * u
    word = [edit.bbox(t, W, H) for t in list(texts) + list(maths)]
    R = list(R)
    go = True
    while go:
        go = False
        for p in [q for q in R if ok(q)]:
            for q in R:
                if q is p or min(p[2] - p[0], p[3] - p[1]) > 260 * u:
                    continue
                gx, gy = max(q[0] - p[2], p[0] - q[2], 0), max(q[1] - p[3], p[1] - q[3], 0)
                b = (min(p[0], q[0]), min(p[1], q[1]), max(p[2], q[2]), max(p[3], q[3]))
                if gx > 190 * u or gy > 60 * u or gx and gy or (b[2] - b[0]) * (b[3] - b[1]) > 0.12 * W * H or q[0] < 5 or q[2] > W - 5:
                    continue
                if any(min(t[2], b[2]) - max(t[0], b[0]) > 2 and min(t[3], b[3]) - max(t[1], b[1]) > 0.3 * (t[3] - t[1]) for t in word):
                    continue
                R = [k for k in R if k is not p and k is not q] + [b + (max(p[4], 0.02), p[5] + q[5])]
                go = True
                break
            if go:
                break
    # 쪽 가장자리에 닿은 덩어리(책상·옆 종이)와는 합치지 않는다: 합치면 그림까지 통째로 건너뛰었다
    rim = lambda q: q[0] < 5 or q[1] < 5 or q[2] > W - 5 or q[3] > H - 5
    return _union([q for q in R if not rim(q)], ok, word) + [q for q in R if rim(q)]


def beside(q, images, u, W, H):
    """사진으로 둔 큰 그림에 바로 붙은 작은 조각인가(달의 위상 그림에서 혼자 따라 그린 '상현달'): 한 그림이면 그리는 방식도 같아야 한다"""
    for e in images:
        b = edit.bbox(e, W, H)
        gx, gy = max(q[0] - b[2], b[0] - q[2], 0), max(q[1] - b[3], b[1] - q[3], 0)
        s, t = (q[2] - q[0]) * (q[3] - q[1]), (b[2] - b[0]) * (b[3] - b[1])
        if gx + gy <= 14 * u and not (gx and gy) and s < 0.15 * t and min(b[2] - b[0], b[3] - b[1]) > 200 * u:
            return True
    return False


def _large(R):
    """큰 그림부터: 큰 그림이 사진이 된 다음에야 거기 붙은 작은 조각(beside)을 알아본다"""
    return sorted(R, key=lambda q: -(q[2] - q[0]) * (q[3] - q[1]))


def _bad(q):
    """틀린 그림인가. 맞게 그린 그림은 거의 0이 나온다. 지시선 하나가 빠지고 화살촉이 깨진 판 그림이 0.015였다"""
    return q[4] >= 0.008 and q[5] >= 60


def _union(R, ok, word=()):
    """서로 겹치는 그림은 하나로: 차례로 사진으로 바꾸면 뒤의 것이 앞의 사진을 지워 한쪽이 잘렸다(판의 왼쪽 끝)"""
    # 글이 많이 든 글상자는 그 안의 그림과 합치지 않는다: 상자째 사진이 되어 종이 얼룩까지 들어왔다(교과서의 '탐구')
    def wordy(q):
        a = sum(max(0, min(t[2], q[2]) - max(t[0], q[0])) * max(0, min(t[3], q[3]) - max(t[1], q[1])) for t in word)
        return a > 0.1 * (q[2] - q[0]) * (q[3] - q[1])
    R, i = list(R), 0
    while i < len(R):
        p, j = R[i], i + 1
        while j < len(R):
            q = R[j]
            w, h = min(p[2], q[2]) - max(p[0], q[0]), min(p[3], q[3]) - max(p[1], q[1])
            if w > 0 and h > 0 and (ok(p) or ok(q)) and not (wordy(p) or wordy(q)) and w * h > 0.2 * min((p[2] - p[0]) * (p[3] - p[1]), (q[2] - q[0]) * (q[3] - q[1])):
                p = R[i] = (min(p[0], q[0]), min(p[1], q[1]), max(p[2], q[2]), max(p[3], q[3]), max(p[4], q[4]), p[5] + q[5])
                del R[j]
                j = i + 1
            else:
                j += 1
        i += 1
    return R


def flat_bar(images, shapes, illus, u, W, H):
    """사진으로 남은 막대 하나: 속이 고르고 테두리가 곧으며 같은 폭의 막대가 옆에 있으면 막대로. 바꾼 수"""
    n = 0
    flat_ = list(shapes) + [q for e in illus if e.get("type") == "group" for q in e["items"]]
    bars = [e for e in flat_ if e.get("type") == "rect" and "table" not in e and e.get("bgr") is not None and 20 * u < e["w"] < 160 * u]
    for e in list(images):
        im = e.get("bgr")
        if not isinstance(im, np.ndarray) or im.ndim != 3 or min(im.shape[:2]) < 24 * u or max(im.shape[:2]) > 400 * u:
            continue
        g = cv2.GaussianBlur(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (0, 0), 3 * u)
        h, w = g.shape
        k = int(7 * u)
        core = g[k:h - k, k:w - k]
        like = [q for q in bars if abs(q["w"] - w) < 8 * u and abs(q["y"] + q["h"] - e["y"] - h) < 12 * u and not q.get("stroke")]
        if core.size < 100 or core.std() > 7 or core.mean() > 235 or len(like) < 2:
            continue
        edge = [q for q in bars if q.get("stroke") and any(abs(q["x"] - p["x"]) < 5 * u and abs(q["w"] - p["w"]) < 8 * u for p in like)]
        bw, base = float(np.median([q["w"] for q in like])), float(np.median([q["y"] + q["h"] for q in like]))
        c = np.median(cv2.GaussianBlur(im, (0, 0), 3 * u)[k:h - k, k:w - k].reshape(-1, 3), axis=0).round().astype(np.uint8)
        x, y = e["x"] + (w - bw) / 2, float(e["y"]) + 2
        new = [dict(type="rect", x=x, y=y, w=bw, h=base - y, rx=0.0, bgr=c)]
        if edge:
            new.append({a: b for a, b in dict(edge[0], x=x, y=y, w=bw, h=base - y).items() if a != "id"})
        images[:] = [q for q in images if q is not e]
        shapes.extend(new)
        n += 1
    return n


def find(texts, maths, images, shapes, illus, unread, rules, flat, u, S):
    """[(x0, y0, x1, y1, 틀린 몫, 틀린 넓이)] — 그림 덩어리마다"""
    H, W = flat.shape[:2]
    pic = S.render([e for z in (images, shapes, illus, unread, rules, texts) for e in z], W, H)[..., :3]
    a, b = (cv2.cvtColor(cv2.GaussianBlur(q, (0, 0), 0.8 * u), cv2.COLOR_BGR2GRAY) for q in (flat, pic))
    word = np.zeros((H, W), np.uint8)                      # 글·식의 자리
    for e in list(texts) + list(maths):
        x0, y0, x1, y1 = [int(v) for v in edit.bbox(e, W, H)]
        g = int(0.14 * e.get("size", 20 * u)) + 1
        word[max(0, y0 - g):y1 + g + 1, max(0, x0 - g):x1 + g + 1] = 1
    for e in images:                                       # 사진으로 둔 자리는 볼 것이 없다(다른 도형에 가려 안 보이면 본다)
        x0, y0, x1, y1 = [int(v) for v in edit.bbox(e, W, H)]
        z = pic[max(0, y0):y0 + e["bgr"].shape[0], max(0, x0):x0 + e["bgr"].shape[1]] if isinstance(e.get("bgr"), np.ndarray) and e["bgr"].ndim == 3 else None
        if z is not None and z.shape == e["bgr"].shape and (np.abs(z.astype(np.int16) - e["bgr"]).max(2)[e["alpha"] > 128] > 60).mean() > 0.07:
            continue
        word[max(0, y0 - 2):y1 + 3, max(0, x0 - 2):x1 + 3] = 1
    free = word == 0
    lost = _pale(flat, pic, u) & free
    tone = _fill(flat, pic, u) & free
    wash = _wash(flat, pic, u) & free
    near = np.zeros((H, W), np.uint8)                      # 빛줄기는 그림에 닿아 있다. 그냥 얼룩은 세지 않는다
    for e in list(illus) + list(unread):
        x0, y0, x1, y1 = [int(v) for v in edit.bbox(e, W, H)]
        near[max(0, y0 - 12):y1 + 13, max(0, x0 - 12):x1 + 13] = 1
    n, cc, _, _ = cv2.connectedComponentsWithStats(wash.astype(np.uint8), connectivity=8)
    touch = np.zeros(n, bool)
    touch[np.unique(cc[(near > 0) & wash])] = True
    touch[0] = False
    tone |= touch[cc]
    wrong = (_miss(a, b, u) | _more(a, b, u) | lost | tone) & free
    ink = ((a < 200) | (b < 200) | lost | tone) & free
    # 그림 덩어리: 글자 줄보다 가까이 붙은 획의 모임. 표의 괘선·쪽을 가르는 긴 선은 그림이 아니다
    body = ink.astype(np.uint8)
    n, cc, st, _ = cv2.connectedComponentsWithStats(body, connectivity=8)
    for i in range(1, n):
        w, h, s = st[i][2], st[i][3], st[i][4]
        if w > 0.5 * W and h < 6 * u or h > 0.3 * H and w < 6 * u or s < 4:
            body[cc == i] = 0
    for e in shapes + rules:
        if "table" in e:
            x0, y0, x1, y1 = [int(v) for v in edit.bbox(e, W, H)]
            body[max(0, y0 - 4):y1 + 5, max(0, x0 - 4):x1 + 5] = 0
    r = 2 * int(round(9 * u)) + 1
    n, cc, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(body, np.ones((r, r), np.uint8)), connectivity=8)
    out = []
    for i in range(1, n):
        x, y, w, h, _ = st[i]
        m = (cc[y:y + h, x:x + w] == i) & (body[y:y + h, x:x + w] > 0)
        t = int(m.sum())
        if t < 60 * u * u:
            continue
        ys, xs = np.nonzero(m)
        q = int((wrong[y:y + h, x:x + w] & m).sum())
        out.append((x + int(xs.min()), y + int(ys.min()), x + int(xs.max()) + 1, y + int(ys.max()) + 1, q / t, q / u / u))
    return out


def _hug(b, pools, W, H, u):
    """사진이 될 그림을 바짝 둘러싼 테두리(벌집 그림의 둥근 상자)가 선 서너 개로 갈라져 있으면 테두리까지 사진에 넣는다. 넓힌 상자"""
    L = []

    def look(z):
        for e in z:
            if e.get("type") == "group":
                look(e["items"])
            elif e.get("type") in ("line", "rect", "path") and "table" not in e:
                q = edit.bbox(e, W, H)
                if min(q[2] - q[0], q[3] - q[1]) < 9 * u:
                    L.append(q)
    for z in pools:
        look(z)
    x0, y0, x1, y1 = b
    m, w, h = 12 * u, x1 - x0, y1 - y0
    wide = [q for q in L if abs(q[0] - x0) < 2 * m and abs(q[2] - x1) < 2 * m and q[2] - q[0] > 0.8 * w]
    tall = [q for q in L if abs(q[1] - y0) < 2 * m and abs(q[3] - y1) < 2 * m and q[3] - q[1] > 0.8 * h]
    side = [next((q for q in wide if abs((q[1] + q[3]) / 2 - y0) < m), None), next((q for q in wide if abs((q[1] + q[3]) / 2 - y1) < m), None),
            next((q for q in tall if abs((q[0] + q[2]) / 2 - x0) < m), None), next((q for q in tall if abs((q[0] + q[2]) / 2 - x1) < m), None)]
    side = [q for q in side if q is not None]
    if len(side) < 3:
        return b
    return (max(4, int(min([x0] + [q[0] for q in side]))), max(4, int(min([y0] + [q[1] for q in side]))),
            min(W - 4, int(max([x1] + [q[2] for q in side])) + 1), min(H - 4, int(max([y1] + [q[3] for q in side])) + 1))


def _clear(im, keep=None):
    """종이색(250 위)은 흰색으로, 그 아래 234까지는 비례해서 밝힌다. 236에서 뚝 자르면 옅은 선(벌집의 칸)이 톱니처럼 끊겼다"""
    v = im.astype(np.float32)
    out = np.clip(v + np.clip((v.min(2, keepdims=True) - 234) / 16, 0, 1) * (255 - v), 0, 255).round().astype(np.uint8)
    if keep is not None:
        out[keep] = im[keep]
    return out


def _leaves(es):
    """묶음을 푼 낱낱의 도형"""
    for e in es:
        if e.get("type") == "group":
            yield from _leaves(e["items"])
        else:
            yield e


def margins(texts, pools, W, H):
    """글이 놓인 폭보다 바깥에 떨어진 옅은 선·점: 종이 끝의 그늘이다(신문 왼쪽 끝의 회색 토막들). 뺀 수"""
    X = [edit.bbox(e, W, H) for e in texts if len(e["text"].strip()) > 3]
    if len(X) < 10:
        return 0
    l, r, u, n = min(b[0] for b in X), max(b[2] for b in X), W / 1654, 0
    for pool in pools:
        for e in list(pool):
            if "table" in e or e.get("type") == "image":
                continue
            b = edit.bbox(e, W, H)
            if not (b[2] < l - 0.018 * W or b[0] > r + 0.018 * W) or b[2] - b[0] > 0.02 * W:
                continue
            c = [np.asarray(q["bgr"], int) for q in _leaves([e]) if "bgr" in q]
            if max(b[2] - b[0], b[3] - b[1]) < 9 * u or c and np.mean([v.min() > 150 for v in c]) > 0.5:
                pool[:] = [q for q in pool if q is not e]
                n += 1
    return n


def tinted(images, flat):
    """스캔 그대로 남긴 조각이 잿빛이 된 것에 스캔의 색을 돌려준다(신문의 붉은 동그라미가 회색으로 남았다). 고친 수"""
    n = 0
    for e in images:
        im, x, y = e["bgr"], int(e["x"]), int(e["y"])
        h, w = im.shape[:2]
        f = flat[max(0, y):y + h, max(0, x):x + w]
        if x < 0 or y < 0 or f.shape != im.shape or h * w < 60 or np.abs(im[..., 0].astype(int) - im[..., 2]).max() > 1 or np.abs(im[..., 0].astype(int) - im[..., 1]).max() > 1:
            continue
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.int16)
        ink = (g <= np.percentile(g, 10)) & (g < 215)
        same = np.abs(g - im[..., 1].astype(np.int16)) < 30
        hue = np.ptp(f.astype(int), axis=2)
        if ink.sum() < 6 or same.mean() < 0.6 or np.median(hue[ink]) < 24 and (hue > 60).mean() < 0.03:      # 검은 선 사이의 색 칸(자의 주황 눈금)도(1064)
            continue
        c = np.clip(im.astype(np.int16) + (f.astype(np.int16) - g[..., None]), 0, 255).astype(np.uint8)
        c[im[..., 1] > 250] = 255                          # 옆 글을 지운 자리는 흰색 그대로
        e["bgr"] = c
        n += 1
    return n


def folio(texts, images, pools, flat, u, W, H, S):
    """쪽 머리·꼬리의 큰 쪽 번호가 글로 못 읽혀 동그라미와 획으로 따라 그려진 것(기운 3이 이상한 모양이 됐다): 스캔 그대로. 바꾼 수"""
    n = 0
    for pool in pools:
        for e in list(pool):
            if e.get("type") != "group" or "table" in e:
                continue
            b = edit.bbox(e, W, H)
            w, h = b[2] - b[0], b[3] - b[1]
            if not (b[3] < 0.06 * H or b[1] > 0.94 * H) or not 18 * u < h < 70 * u or w > 1.6 * h or w < 0.2 * h:
                continue
            x0, y0, x1, y1 = max(0, int(b[0]) - 4), max(0, int(b[1]) - 4), min(W, int(b[2]) + 5), min(H, int(b[3]) + 5)
            if any(q[0] < x1 and q[2] > x0 and q[1] < y1 and q[3] > y0 for q in (edit.bbox(t, W, H) for t in texts)):
                continue
            move = S.render([S.shift_el(q, -x0, -y0) for q in _leaves([e])], x1 - x0, y1 - y0).astype(np.float32).min(2)
            g = flat[y0:y1, x0:x1]
            if np.corrcoef(cv2.GaussianBlur(move, (0, 0), 1).ravel(), g.astype(np.float32).min(2).ravel())[0, 1] > 0.9:
                continue
            for q in pools:
                q[:] = [t for t in q if "table" in t or not (lambda z: z[0] >= x0 and z[1] >= y0 and z[2] <= x1 and z[3] <= y1)(edit.bbox(t, W, H))]
            images.append(dict(type="image", id=f"photo-{len(images) + 1}", x=x0, y=y0, bgr=g.copy(), alpha=np.full(g.shape[:2], 255, np.uint8)))
            n += 1
    return n


def inks(texts, pools, flat, W, H, S):
    """붉은 잉크를 쓰는 쪽에서 검정·회색으로 잡힌 긴 줄과 상자 테두리를, 스캔에 그 색기가 있으면 그 색으로. 바꾼 수"""
    C = {}
    for e in list(texts) + list(_leaves([e for p in pools for e in p])):
        if "bgr" in e and e.get("type") != "image" and np.ndim(e["bgr"]) == 1 and np.ptp(np.asarray(e["bgr"], int)) >= 30 and np.max(e["bgr"]) < 190:
            C.setdefault(tuple(int(v) for v in e["bgr"]), []).append(1)
    if not C or sum(map(len, C.values())) < 3:
        return 0
    lab = cv2.cvtColor(flat.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)
    ink = [(np.array(c, np.uint8), cv2.cvtColor(np.float32([[c]]) / 255, cv2.COLOR_BGR2LAB)[0, 0], len(v)) for c, v in C.items()]
    n = 0
    for e in _leaves([e for p in pools for e in p]):
        if e.get("type") not in ("rect", "line") or np.ptp(np.asarray(e["bgr"], int)) > 12 or np.max(e["bgr"]) > 130:
            continue
        b = edit.bbox(e, W, H)
        if max(b[2] - b[0], b[3] - b[1]) < 0.06 * W:
            continue
        x0, y0, x1, y1 = max(0, int(b[0]) - 3), max(0, int(b[1]) - 3), min(W, int(b[2]) + 4), min(H, int(b[3]) + 4)
        if x1 <= x0 or y1 <= y0:
            continue
        m = S.render([S.shift_el(dict(e, bgr=np.zeros(3, np.uint8)), -x0, -y0)], x1 - x0, y1 - y0)[..., 0] < 100      # 쪽 전체를 그리면 선마다 58MB
        q = lab[y0:y1, x0:x1][m]
        if len(q) < 60:
            continue
        c = np.median(q[q[:, 0] <= np.percentile(q[:, 0], 40)], 0)
        v = c[1:] - np.float32([0, -3])                     # 카메라가 검은 잉크를 살짝 푸르게 찍는다
        near = [(k, col) for col, t, k in ink if float(v @ t[1:]) > 0.85 * np.hypot(*v) * np.hypot(*t[1:])]
        if c[0] < 60 and np.hypot(*v) > 8 and near:
            e["bgr"] = max(near, key=lambda t: t[0])[1].copy()
            n += 1
    return n


DBG = None


def corners(pools, flat, W, H, u):
    """칠한 띠 제목의 모서리 둥글기를 스캔에서 다시 잰다. 같은 크기의 띠는 함께 재어 한 둥글기로(셋 가운데 둘이 뾰족해졌다). 바꾼 수"""
    G, n = [], 0
    for e in _leaves([e for p in pools for e in p if "table" not in e]):
        if e.get("type") != "rect" or e.get("stroke") or e.get("rot") or e.get("angle") or not 26 * u < e["h"] < 95 * u or e["w"] < 2.2 * e["h"] or np.max(e["bgr"]) > 200 and np.ptp(np.asarray(e["bgr"], int)) < 60:
            continue
        x, y, w, h = (float(e[k]) for k in "xywh")
        k = int(0.42 * h)
        P = []
        for cx, cy, sx, sy in ((x, y, 1, 1), (x + w, y, -1, 1), (x, y + h, 1, -1), (x + w, y + h, -1, -1)):
            xs, ys = cx + sx * (np.arange(k) + 0.5), cy + sy * (np.arange(k) + 0.5)
            if min(xs.min(), ys.min()) < 0 or xs.max() > W - 1 or ys.max() > H - 1:
                break
            c = np.float32(e["bgr"])
            q = cv2.remap(flat, np.float32(np.tile(xs, (k, 1))) - 0.5, np.float32(np.tile(ys[:, None], (1, k))) - 0.5, cv2.INTER_LINEAR).astype(np.float32)
            P.append(np.clip(np.linalg.norm(255 - q, axis=2) / (np.linalg.norm(255 - c) + 1e-3), 0, 1))
        if len(P) == 4:
            m = np.median(P, 0)                             # 네 귀의 가운데값: 한 귀의 그늘에 흔들리지 않는다
            if m[k // 2:, k // 2:].mean() > 0.7:
                g = next((g for g in G if abs(g[0][0]["w"] / w - 1) < 0.08 and abs(g[0][0]["h"] / h - 1) < 0.15), None)
                (G.append([(e, m)]) if g is None else g.append((e, m)))
    for g in G:
        k = min(len(m) for _, m in g)
        m = np.mean([cv2.resize(m, (k, k), interpolation=cv2.INTER_AREA) for _, m in g], 0)
        s, t = np.arange(k * 4) / 4 + 0.125, []
        for r in np.arange(0, 0.43, 0.03) / 0.42 * k:
            d = np.hypot(np.minimum(s[None] - r, 0), np.minimum(s[:, None] - r, 0)) <= r + 1e-6
            t.append(float(np.abs(cv2.resize(d.astype(np.float32), (k, k), interpolation=cv2.INTER_AREA) - m).mean()))
        i = int(np.argmin(t))
        r = 0.03 * i
        if DBG is not None:
            DBG.append(([(round(e["x"]), round(e["y"]), round(e.get("rx") or 0, 1)) for e, _ in g], round(r, 2), round(t[0], 3), round(t[i], 3)))
        for e, _ in g:
            now = float(e.get("rx") or 0) / e["h"]
            if now < 0.45 and abs(r - now) > 0.05 and (r > 0.07 and t[0] > t[i] + 0.015 or r <= 0.07 and now > 0.12):
                e["rx"] = r * e["h"]
                n += 1
    return n


def logos(texts, maths, images, pools, flat, u, W, H, S):
    """손으로 그린 제호·로고(신문의 '송련소식')를 글꼴로 바꾼 것: 아주 큰 글을 그려 봤을 때 스캔의 잉크가 셋에 하나 가까이 남으면 글자가 아니라 그림이다.
    진짜 제목은 잉크의 0.8 이상이 덮이고 로고는 0.6이었다. 사진으로 바꾼 글"""
    L = [e for e in texts if not e.get("rot") and not e.get("rise") and "_rev" not in e and e["text"].strip()]
    if len(L) < 5:
        return []
    mid = float(np.median([e["size"] for e in L for _ in e["text"].replace(" ", "")]))
    gray, out = cv2.cvtColor(flat, cv2.COLOR_BGR2GRAY), []
    for e in L:
        s = e["size"]
        if s < 2.6 * mid or s < 60 * u or len(e["text"].replace(" ", "")) < 2:
            continue
        b, m = edit.bbox(e, W, H), int(0.6 * s)
        x0, y0, x1, y1 = max(0, int(b[0]) - m), max(0, int(b[1]) - m), min(W, int(b[2]) + m), min(H, int(b[3]) + 2 * m)
        q = dict(e, x=e["x"] - x0, y=e["y"] - y0, bgr=np.zeros(3, np.uint8), fit=None)
        q.pop("id", None)
        p = S.render([q], x1 - x0, y1 - y0)[..., 0] < 128
        g = gray[y0:y1, x0:x1].astype(np.float32)
        lo, hi = float(np.percentile(g, 2)), float(np.percentile(g, 95))
        if hi - lo < 60 or not p.any():
            continue
        n, cc, st, _ = cv2.connectedComponentsWithStats((g < (lo + hi) / 2).astype(np.uint8), connectivity=8)
        other = [edit.bbox(o, W, H) for o in list(texts) + list(maths) if o is not e]
        keep = np.zeros(n, bool)
        for i in range(1, n):
            x, y, w, h = (int(v) for v in st[i][:4])
            if max(w, h) < 0.03 * s or x <= 0 or y <= 0 or x + w >= x1 - x0 or y + h >= y1 - y0 or w > 4 * s or \
                    any(o[0] - 2 <= x0 + x + w / 2 <= o[2] + 2 and o[1] <= y0 + y + h / 2 <= o[3] for o in other):
                continue
            keep[i] = True
        k = keep[cc]
        if not k.any():
            continue
        r = max(1, int(0.05 * s))
        fat, best = np.ones((2 * r + 1,) * 2, np.uint8), 0.0
        for dy in range(-2 * r, 2 * r + 1, r):
            for dx in range(-2 * r, 2 * r + 1, r):
                z = cv2.dilate(np.roll(np.roll(p, dy, 0), dx, 1).astype(np.uint8), fat) > 0
                best = max(best, float((k & z).sum()) / float(k.sum()))
        if best > 0.68:
            if s < 6 * mid:
                continue
            import facefix                                  # 본문의 여섯 배가 넘는 제호는 닮은 둥근 글꼴로도 얼추 덮인다 → 획까지 맞는지 본다(로고 0.64, 제목 0.84~)
            f = facefix._fit(e, gray, S)
            a = f.fine(e["face"]) if f is not None else None
            if a is None or a["score"] > 0.78:
                continue
        py, px = np.nonzero(p)                              # 로고가 앉은 자리 밖의 획(윗줄의 글, 이름표의 테두리)은 로고가 아니다
        zone = (px.min() - 0.12 * s, py.min() - 0.12 * s, px.max() + 0.12 * s, py.max() + 0.12 * s)
        for i in np.nonzero(keep)[0]:
            x, y, w, h = (int(v) for v in st[i][:4])
            mx, my = x + w / 2, y + h / 2
            big = max(w, h) > 0.2 * s and b[0] <= x0 + mx <= b[2] and b[1] <= y0 + my <= b[3]      # 읽기에서 빠진 받침('소려소시')
            keep[i] = big or zone[0] <= mx <= zone[2] and zone[1] <= my <= zone[3] and max(w, h) > 0.12 * s
        k = keep[cc]
        if not k.any():
            continue
        # 글로 읽은 자리 밖의 받침('송려소시'의 ㄴ·ㄱ): 로고 바로 아래에 있는 같은 색의 굵은 획
        ys, xs = np.nonzero(k)
        tone, low = np.median(flat[y0:y1, x0:x1][k], 0), ys.max() + 0.75 * (ys.max() - ys.min())
        for i in range(1, n):
            x, y, w, h = (int(v) for v in st[i][:4])
            if not keep[i] and max(w, h) > 0.2 * s and 0.1 * s < h < 1.3 * s and w < 1.3 * s and x > 0 and y > 0 and x + w < x1 - x0 and y + h < y1 - y0 and \
                    xs.min() - 0.1 * s <= x and x + w <= xs.max() + 0.1 * s and ys.min() <= y + h / 2 <= low and \
                    not any(o[0] - 2 <= x0 + x + w / 2 <= o[2] + 2 and o[1] <= y0 + y + h / 2 <= o[3] for o in other):
                keep[i] = np.abs(np.median(flat[y0:y1, x0:x1][cc == i], 0) - tone).max() < 34
        k = keep[cc]
        ys, xs = np.nonzero(k)
        c = (x0 + int(xs.min()) - 3, y0 + int(ys.min()) - 3, x0 + int(xs.max()) + 4, y0 + int(ys.max()) + 4)
        inside = lambda t: t[0] >= c[0] - 3 and t[1] >= c[1] - 3 and t[2] <= c[2] + 3 and t[3] <= c[3] + 3
        for pool in pools:
            pool[:] = [t for t in pool if "table" in t or not inside(edit.bbox(t, W, H))]
        texts[:] = [t for t in texts if t is not e]
        im = flat[c[1]:c[3], c[0]:c[2]].copy()
        near = cv2.dilate(k.astype(np.uint8), np.ones((7, 7), np.uint8))[c[1] - y0:c[3] - y0, c[0] - x0:c[2] - x0] > 0
        im[~near[: im.shape[0], : im.shape[1]]] = 255
        images.append(dict(type="image", id=f"photo-{len(images) + 1}", x=c[0], y=c[1], bgr=im, alpha=np.full(im.shape[:2], 255, np.uint8)))
        out.append(e["text"])
        # 로고의 글상자가 덮고 있어서 '이미 있는 자리'로 여겨 빠진 옆 글('경기북과학고등학교')은 스캔 그대로
        every = [edit.bbox(o, W, H) for z in [texts, maths, images] + list(pools) for o in z if "table" not in o]
        a, d = np.maximum([x0, y0], [int(b[0]), int(b[1])]), np.minimum([x1, y1], [int(b[2]) + 1, int(b[3]) + 1])
        n, cc, st, _ = cv2.connectedComponentsWithStats(cv2.dilate((g < hi - 0.22 * (hi - lo)).astype(np.uint8), np.ones((3, max(3, int(9 * u))), np.uint8)), connectivity=8)
        for i in range(1, n):
            x, y, w, h = (int(v) for v in st[i][:4])
            q = (x0 + x, y0 + y, x0 + x + w, y0 + y + h)
            if min(w, h) < 8 * u or h > 0.4 * s or x <= 0 or y <= 0 or q[2] >= x1 or q[3] >= y1 or q[2] < a[0] or q[0] > d[0] or q[3] < a[1] or q[1] > d[1] or \
                    any(min(o[2], q[2]) - max(o[0], q[0]) > 0.3 * w and min(o[3], q[3]) - max(o[1], q[1]) > 0.3 * h for o in every):
                continue
            im = flat[q[1]:q[3], q[0]:q[2]].copy()
            im[cv2.dilate((cc[y:y + h, x:x + w] == i).astype(np.uint8), np.ones((5, 5), np.uint8)) == 0] = 255
            images.append(dict(type="image", id=f"photo-{len(images) + 1}", x=q[0], y=q[1], bgr=im, alpha=np.full(im.shape[:2], 255, np.uint8)))
    return out


def lost_white(texts, maths, images, pools, flat, u, W, H):
    """어두운 띠 속의 흰 글자를 끝내 못 읽어 사라진 것(옆 띠의 글자가 인쇄 때 반쯤 잘렸다): 띠를 스캔 그대로 둔다. 바꾼 상자들"""
    R = []

    def look(z):
        for e in z:
            if e.get("type") == "group":
                look(e["items"])
            elif e.get("type") == "rect" and "table" not in e and not e.get("stroke") and e.get("bgr") is not None and np.mean(e["bgr"]) < 185:
                R.append(e)
    for z in pools:
        look(z)
    out, gray = [], cv2.GaussianBlur(flat.min(2), (0, 0), 0.7 * u)
    busy = [edit.bbox(e, W, H) for e in list(texts) + list(maths)]      # 사진은 도형 밑에 깔리므로 띠 속의 글자를 보여 주지 못한다(신문의 '교조')
    for r in R:
        x0, y0, x1, y1 = [int(v) for v in edit.bbox(r, W, H)]
        if min(x1 - x0, y1 - y0) < 20 * u or (x1 - x0) * (y1 - y0) > 0.06 * W * H:
            continue
        over = [q for q in busy if min(q[2], x1) > max(q[0], x0) and min(q[3], y1) > max(q[1], y0)]
        if any(q[0] < x0 - 3 or q[1] < y0 - 3 or q[2] > x1 + 3 or q[3] > y1 + 3 for q in over):
            continue
        m = int(3 * u)
        z = gray[max(0, y0 + m):y1 - m, max(0, x0 + m):x1 - m].astype(np.float32)
        if z.size < 100:
            continue
        lo, hi = float(np.median(z)), float(np.percentile(z, 99.7))
        if hi - lo < 60:
            continue
        n, _, st, _ = cv2.connectedComponentsWithStats((z > lo + 0.55 * (hi - lo)).astype(np.uint8), connectivity=8)
        mark = [s for s in st[1:] if 14 * u * u < s[4] < 0.12 * z.size and max(s[2], s[3]) < 45 * u]
        if over:                                           # 일부만 글이 된 띠('Ⅲ 지구와 우주'의 Ⅲ만): 글로 덮이지 않은 흰 글자가 더 많아야(1064)
            X, Y, all_ = max(0, x0 + m), max(0, y0 + m), len(mark)
            mark = [s for s in mark if not any(q[0] - 2 < X + s[0] + s[2] / 2 < q[2] + 2 and q[1] - 2 < Y + s[1] + s[3] / 2 < q[3] + 2 for q in over)]
            if len(mark) < 4 or len(mark) < 0.5 * all_:
                continue
        if len(mark) < 3 or max(s[1] + s[3] for s in mark) - min(s[1] for s in mark) < 0.3 * z.shape[0] and max(s[0] + s[2] for s in mark) - min(s[0] for s in mark) < 0.3 * z.shape[1]:
            continue
        inside = lambda q: q[0] >= x0 - 3 and q[1] >= y0 - 3 and q[2] <= x1 + 3 and q[3] <= y1 + 3
        for pool in pools:
            for e in list(pool):
                if "table" in e:
                    continue
                if inside(edit.bbox(e, W, H)):
                    pool[:] = [q for q in pool if q is not e]
                elif e.get("type") == "group":
                    e["items"][:] = [q for q in e["items"] if not inside(edit.bbox(q, W, H))]
                    if not e["items"]:
                        pool[:] = [q for q in pool if q is not e]
        for L in (texts, maths):
            L[:] = [e for e in L if not inside(edit.bbox(e, W, H))]
        a, b, c, d = max(0, x0 - 2), max(0, y0 - 2), min(W, x1 + 2), min(H, y1 + 2)
        im = flat[b:d, a:c].copy()
        im = _clear(im)
        images.append(dict(type="image", id=f"photo-{len(images) + 1}", x=a, y=b, bgr=im, alpha=np.full(im.shape[:2], 255, np.uint8)))
        out.append((x0, y0, x1, y1))
    return out


def _wipe(im, x0, y0, x1, y1, u):
    """사진 im에서 글자만 지운다: 상자 안에 다 들어 있는 획만 둘레의 색으로 메우고, 상자를 지나가는 선(호·자의 테두리)은 남긴다"""
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(im.shape[1], x1), min(im.shape[0], y1)
    if x1 - x0 < 3 or y1 - y0 < 3:
        return
    tall = y1 - y0
    m = max(6, int(0.45 * tall))
    X0, Y0, X1, Y1 = max(0, x0 - m), max(0, y0 - m), min(im.shape[1], x1 + m), min(im.shape[0], y1 + m)
    big = im[Y0:Y1, X0:X1]
    soft = cv2.GaussianBlur(big, (0, 0), 0.8 * u)
    g = cv2.cvtColor(soft, cv2.COLOR_BGR2GRAY).astype(np.float32)
    box = np.zeros(g.shape, bool)
    box[y0 - Y0:y1 - Y0, x0 - X0:x1 - X0] = True
    base = float(np.median(g[~box])) if (~box).any() else float(np.percentile(g, 85))
    low = float(np.percentile(g[box], 2))
    if abs(base - low) < 25 and abs(float(np.percentile(g[box], 98)) - base) < 25:
        return
    ink = (np.abs(g - base) > 0.35 * max(base - low, float(np.percentile(g[box], 98)) - base)).astype(np.uint8)
    n, cc, st, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    out = np.zeros(n, bool)
    out[np.unique(cc[~box])] = True                        # 상자 밖으로 나가는 획
    size = np.bincount(cc[box], minlength=n)
    size[0] = 0
    part = np.zeros(n, bool)                               # 글을 줄 맞춰 조금 옮겨 놓았으면 끝 글자가 상자에 걸친다: 그 글자는 통째로 지운다
    for i in np.nonzero(out)[0]:
        x, y, w, h, a = st[i]
        if i and size[i] > 0.3 * a and max(w, h) < 1.15 * tall and x > 0 and y > 0 and x + w < box.shape[1] and y + h < box.shape[0]:
            part[i], out[i] = True, False
    if size[out].sum() > 0.45 * max(1, size.sum()):        # 글자가 선에 닿아 한 덩어리: 상자째 지운다
        hole = box
    else:
        out[0] = True
        hole = cv2.dilate((~out[cc] & box).astype(np.uint8), np.ones((2 * int(round(2 * u)) + 1,) * 2, np.uint8)) > 0
        near = cv2.dilate(part[cc].astype(np.uint8), np.ones((2 * int(round(2 * u)) + 1,) * 2, np.uint8)) > 0
        hole = (hole & box | near) & ~((ink > 0) & out[cc])
    rest = ~hole & ((ink == 0) | ~box)
    c = np.median(cv2.GaussianBlur(big, (0, 0), 2.5)[rest], axis=0) if rest.any() else np.full(3, 255.0)
    big[hole] = 255 if c.min() > 246 else c.round().astype(np.uint8)


def discs(texts, maths, shapes, flat, u, W, H):
    """⊕ ⊗ ○ ● 한 글자로 읽은 것이 스캔에서는 속이 꽉 찬 원(그림의 '삭')이면 원으로 바꾼다. 바꾼 수"""
    n, g = 0, flat.min(2).astype(np.float32)
    for pool in (maths, texts):
        for e in list(pool):
            t = (e.get("text") or "").strip()
            x0, y0, x1, y1 = edit.bbox(e, W, H)
            w, h = x1 - x0, y1 - y0
            if e.get("rot") or min(w, h) < 14 * u or not 0.6 < w / h < 1.6 or pool is texts and t not in ("⊕", "⊗", "⊙", "○", "●", "◎", "◯", "O", "0", "o"):
                continue
            if pool is maths and re.fullmatch(r"[a-zA-Z]|\\(alpha|beta|sigma|delta|rho|omega)", re.sub(r"\\math\w+|[{}\s]", "", e.get("latex") or "")) and (e.get("latex") or "").strip("{} ") not in "oOQ":
                continue                                            # 글자로 또렷이 읽힌 것은 원이 아니다
            a, b, c, d = max(0, int(x0 - 3 * u)), max(0, int(y0 - 3 * u)), min(W, int(x1 + 3 * u)), min(H, int(y1 + 3 * u))
            z = cv2.GaussianBlur(g[b:d, a:c], (0, 0), 1.6 * u)
            if z.size < 50:
                continue
            on = (z < 0.5 * (float(np.percentile(z, 97)) + float(np.percentile(z, 10)))).astype(np.uint8)
            m, cc, st, ce = cv2.connectedComponentsWithStats(on, connectivity=8)
            if m < 2 or float(np.percentile(z, 97)) - float(np.percentile(z, 10)) < 50:
                continue
            i = 1 + int(np.argmax(st[1:, 4]))
            q, r = st[i], (st[i][2] + st[i][3]) / 4
            if not 0.85 < q[2] / q[3] < 1.18 or r < 7 * u or not 0.94 < q[4] / (np.pi * q[2] * q[3] / 4) < 1.08 or q[4] < (0.25 * e["size"] ** 2 if pool is texts else 0.43 * w * h):
                continue
            # 작은 a·e는 흐리게 보면 속이 메워져 꽉 찬 원 같다: 진짜 원은 속이 고르다(수학 시험지의 '상수 a', 1066)
            k_ = max(1, int(round(0.25 * r)))
            v = g[b:d, a:c][cv2.erode((cc == i).astype(np.uint8), np.ones((2 * k_ + 1,) * 2, np.uint8)) > 0]
            if v.size < 9 or np.percentile(v, 90) - np.percentile(v, 10) > 0.3 * (float(np.percentile(z, 97)) - float(np.percentile(v, 10))):
                continue
            tone = np.median(flat[b:d, a:c][cc == i], 0).astype(np.uint8)
            pool[:] = [k for k in pool if k is not e]
            shapes.append(dict(type="ellipse", cx=float(a + ce[i][0]), cy=float(b + ce[i][1]), rx=float(q[2] / 2), ry=float(q[3] / 2), angle=0.0, bgr=tone))
            n += 1
    return n


def twins(R, pools, flat, u, W, H, S):
    """닮은 작은 그림(햇빛 화살표 여섯) 가운데 부서진 것은 잘 그려진 짝을 베껴 놓는다. R은 find의 결과. 고친 수"""
    n, g = 0, cv2.GaussianBlur(flat.min(2), (0, 0), 0.8 * u).astype(np.float32)
    size = lambda q: (q[2] - q[0], q[3] - q[1])
    small = [q for q in R if 24 * u < max(size(q)) < 240 * u and min(size(q)) > 6 * u and q[0] > 4 and q[1] > 4 and q[2] < W - 4 and q[3] < H - 4]

    def own(q):
        """그 자리의 요소들"""
        out, m = [], 4 * u

        def look(z):
            for e in z:
                if "table" in e or e.get("type") in ("text", "math", "image"):
                    continue
                b = edit.bbox(e, W, H)
                if b[0] > q[0] - m and b[1] > q[1] - m and b[2] < q[2] + m and b[3] < q[3] + m:
                    out.append(e)
                elif e.get("type") == "group":
                    look(e["items"])
        for z in pools:
            look(z)
        return out

    def copy(e, dx, dy):
        if e.get("type") == "group":
            return dict({k: v for k, v in e.items() if k != "id"}, items=[copy(i, dx, dy) for i in e["items"]])
        return {k: v for k, v in S.shift_el(e, dx, dy).items() if k != "id"}
    for p in [q for q in small if q[4] > 0.025 and q[5] > 14]:
        w, h = size(p)
        best = None
        for q in small:
            if q is p or q[4] > 0.004 or abs(size(q)[0] - w) > 0.08 * w + 1 or abs(size(q)[1] - h) > 0.12 * h + 1:
                continue
            a = g[int(q[1]):int(q[3]), int(q[0]):int(q[2])]
            m = int(4 * u) + 2
            y, x = int((p[1] + p[3]) / 2 - a.shape[0] / 2) - m, int((p[0] + p[2]) / 2 - a.shape[1] / 2) - m
            b = g[max(0, y):y + a.shape[0] + 2 * m, max(0, x):x + a.shape[1] + 2 * m]
            if y < 0 or x < 0 or b.shape[0] < a.shape[0] or b.shape[1] < a.shape[1]:
                continue
            c = cv2.matchTemplate(b, a, cv2.TM_CCOEFF_NORMED)
            _, v, _, at = cv2.minMaxLoc(c)
            if v > 0.8 and (best is None or v > best[0]):
                best = (v, q, x + at[0] - int(q[0]), y + at[1] - int(q[1]))
        if best is None:
            continue
        src, old = own(best[1]), own(p)
        if not src or not old:
            continue
        for z in pools:
            for e in list(z):
                if any(e is k for k in old):
                    z[:] = [k for k in z if k is not e]
                elif e.get("type") == "group" and "table" not in e:
                    e["items"] = [k for k in e["items"] if not any(k is o for o in old)]
                    if not e["items"]:
                        z[:] = [k for k in z if k is not e]
        flat_ = lambda z: [k for e in z for k in (flat_(e["items"]) if e.get("type") == "group" else [e])]
        # 묶음 속의 묶음은 쓰는 쪽(write_svg·편집)이 모른다 → 한 겹으로 푼다
        pools[1].append(dict(type="group", items=[copy(e, best[2], best[3]) for e in flat_(src)]))
        n += 1
    return n


def run(texts, maths, images, shapes, illus, unread, rules, flat, u, S, scanned=None, hand=()):
    """사진으로 바꾼 그림들 [(x, y, w, h, 틀린 몫)]"""
    H, W = flat.shape[:2]
    out = []
    n = mend(texts, maths, images, shapes, illus, unread, rules, flat, u, S)
    if n:
        S.log(f"    빠진 옅은 눈금선 {n}개를 되살림")
    n = flat_bar(images, shapes, illus, u, W, H)
    if n:
        S.log(f"    사진으로 남은 막대 {n}개를 옆 막대와 같은 모양으로")
    n = len(lost_white(texts, maths, images, (shapes, illus, unread, rules), flat, u, W, H))
    if n:
        S.log(f"    흰 글자를 못 읽은 어두운 띠 {n}개는 스캔 그대로")
    n = not_tables(texts, maths, shapes, illus, unread, rules, images, W, H)
    if n:
        S.log(f"    표로 읽힌 그림 {n}개를 그림으로")
    n = discs(texts, maths, shapes, flat, u, W, H)
    if n:
        S.log(f"    기호로 읽은 꽉 찬 원 {n}개를 원으로")
    seen = find(texts, maths, images, shapes, illus, unread, rules, flat, u, S)
    n = twins(seen, (shapes, illus, unread, rules) + ((hand,) if hand else ()), flat, u, W, H, S)
    if n:
        S.log(f"    부서진 그림 {n}개를 닮은 짝의 모양으로")
        seen = find(texts, maths, images, shapes, illus, unread, rules, flat, u, S)
    for x0, y0, x1, y1, k, area in _large(kin(frames(seen, texts, maths, shapes, unread, illus, W, H, u), texts, maths, W, H, u)):
        if min(x1 - x0, y1 - y0) < 60 * u or x0 < 4 or y0 < 4 or x1 > W - 4 or y1 > H - 4 or (x1 - x0) * (y1 - y0) > 0.45 * W * H:
            continue                                       # 쪽 가장자리에 닿은 것은 옆쪽·그림자다
        part = k >= 0.001 and beside((x0, y0, x1, y1), images, u, W, H)
        if not part and not _bad((x0, y0, x1, y1, k, area)):
            continue
        if k < 0.015:                                      # 조금 틀린 것은 글이 적은 그림일 때만(시험지 머리의 표는 아니다)
            z = [edit.bbox(e, W, H) for e in list(texts) + list(maths)]
            if sum(max(0, min(t[2], x1) - max(t[0], x0)) * max(0, min(t[3], y1) - max(t[1], y0)) for t in z) > 0.08 * (x1 - x0) * (y1 - y0):
                continue
        x0, y0, x1, y1 = _hug((x0, y0, x1, y1), (shapes, illus, unread, rules), W, H, u)
        inside = lambda q: min(q[2], x1 + 4) - max(q[0], x0 - 4) >= 0.8 * (q[2] - q[0]) and min(q[3], y1 + 4) - max(q[1], y0 - 4) >= 0.8 * (q[3] - q[1])
        box = lambda e: edit.bbox(e, W, H)
        # 지우는 선이 네모 밖으로 나가면 사진도 거기까지: 그래프의 대각선이 네모 끝에서 잘렸다(전문수학 15쪽, 1064)
        for _ in range(4):                                 # 넓히면 걸치는 선이 더 생긴다(x축의 오른쪽 끝): 더 안 넓어질 때까지
            out_ = []
            for pool in (shapes, illus, unread, rules):
                for e in pool:
                    if "table" not in e:
                        out_ += [q for q in map(box, [e] if inside(box(e)) or e.get("type") != "group" else e["items"]) if inside(q)]
            was = (x0, y0, x1, y1)
            for q in out_:
                x0, y0, x1, y1 = min(x0, int(q[0])), min(y0, int(q[1])), max(x1, int(math.ceil(q[2]))), max(y1, int(math.ceil(q[3])))
            x0, y0, x1, y1 = max(4, x0), max(4, y0), min(W - 4, x1), min(H - 4, y1)
            if (x0, y0, x1, y1) == was:
                break
        maths[:] = [e for e in maths if not (str(e.get("latex")).strip() in ("\\cdots", "\\ldots", "\\dots") and inside(box(e)))]      # 그림 속 점선의 토막이다
        for pool in (shapes, illus, unread, rules, images):
            for e in list(pool):
                if "table" in e:
                    continue
                if inside(box(e)):
                    pool[:] = [q for q in pool if q is not e]
                elif e.get("type") == "group":
                    e["items"] = [q for q in e["items"] if not inside(box(q))]
                    if not e["items"]:
                        pool[:] = [q for q in pool if q is not e]
        a, b, c, d = x0 - 3, y0 - 3, min(W, x1 + 3), min(H, y1 + 3)
        im = flat[b:d, a:c].copy()
        im = scanned(im, a, b).copy() if scanned else im   # 곧게 옮긴 선은 원래 자리로
        thin = cv2.GaussianBlur(im.min(2), (0, 0), 4 * u) < 250.5       # 넓게 옅은 칠(빛줄기)은 남긴다
        thin = cv2.morphologyEx(thin.astype(np.uint8), cv2.MORPH_OPEN, np.ones((int(9 * u),) * 2, np.uint8)) > 0
        im = _clear(im, thin)                              # 종이의 옅은 얼룩은 흰색으로
        for e in list(texts) + list(maths):                # 글로 읽은 것은 사진에서 지운다
            q = box(e)
            if e.get("type") == "text" and not e.get("rot"):
                q = (q[0], max(q[1], e["y"] - 0.9 * e["size"]), q[2], min(q[3], e["y"] + 0.24 * e["size"]))
            _wipe(im, int(q[0]) - a - 2, int(q[1]) - b - 1, int(q[2]) - a + 3, int(q[3]) - b + 2, u)
        images.append(dict(type="image", id=f"photo-{len(images) + 1}", x=a, y=b, bgr=im, alpha=np.full(im.shape[:2], 255, np.uint8)))
        out.append((x0, y0, x1 - x0, y1 - y0, round(k, 3)))
    return out
