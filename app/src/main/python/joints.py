"""점과 선으로 된 그림(별자리·연결도·꺾은선)의 마지막 다듬기(1061): 잉크 조각으로 남은 곧은 획은 선으로, 둥근 조각은 원으로 바꾸고,
한 쪽 안의 닮은 선·점은 색과 굵기를 하나로 맞춘다. 스캔에서 잰 진하기가 뚜렷이 갈리면 갈래를 나눈다."""
import math

import cv2
import numpy as np

import edit

PLAIN = ("type", "bgr", "id")


def _mask(e, S):
    b = edit.bbox(e, 10 ** 6, 10 ** 6)
    x0, y0 = int(b[0]) - 2, int(b[1]) - 2
    w, h = int(math.ceil(b[2])) - x0 + 3, int(math.ceil(b[3])) - y0 + 3
    return S.shape_mask(e, (h, w), x0, y0) > 128, x0, y0


def simple(e, S, u, dots=()):
    """잉크 조각 하나 → 선·원 요소들 또는 None. 점 테두리의 부스러기가 같이 묶여 있으면 뺀다"""
    b = edit.bbox(e, 10 ** 6, 10 ** 6)
    w, h = b[2] - b[0], b[3] - b[1]
    if max(w, h) > 420 * u or max(w, h) < 4 * u:
        return None
    m, x0, y0 = _mask(e, S)
    n, cc, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    if n < 2:
        return None
    out, scrap = [], []
    for i in range(1, n):
        k = _one(cc == i, x0, y0, e, u)
        if k is None:
            if st[i][4] > 24 * u * u:
                return None
            scrap.append(st[i])
        elif k["type"] == "ellipse" and st[i][4] <= 12 * u * u:
            scrap.append(st[i])
        else:
            out.append(k)
    if not out or _letter(m, out, x0, y0, u):
        return None
    ends = [(d["cx"], d["cy"], max(d["rx"], d["ry"])) for d in list(dots) + out if d["type"] == "ellipse"] + [(q[a], q[b], 0) for q in out if q["type"] == "line" for a, b in (("x1", "y1"), ("x2", "y2"))]
    for x, y, a, b, _ in scrap:
        cx, cy = x + a / 2 + x0, y + b / 2 + y0
        if not any(math.hypot(cx - p, cy - q) < r + 7 * u for p, q, r in ends):
            return None
    return out


def _letter(m, out, x0, y0, u):
    """선·원으로 바꾸면 잃는 것이 있는가: 가운데가 빈 글자(θ가 빗금 하나가 됐다, 전문수학 15쪽)이거나 잉크를 다 덮지 못하면(n의 기둥만 남았다) True"""
    q = np.pad(m, 1).astype(np.uint8)
    n, _, st, _ = cv2.connectedComponentsWithStats(1 - q, connectivity=4)
    if n > 2 and sorted(st[1:, 4])[-2] >= max(3, 3 * u * u):
        return True
    r = np.zeros(q.shape, np.uint8)
    for k in out:
        if k["type"] == "line":
            cv2.line(r, *[tuple(int(round((k[a] - o_ + 0.5) * 16)) for a, o_ in z) for z in ((("x1", x0), ("y1", y0)), (("x2", x0), ("y2", y0)))], 1, max(1, int(round(k["sw"]))) + 2, cv2.LINE_8, 4)
        else:
            cv2.ellipse(r, (int(k["cx"] - x0 + 1), int(k["cy"] - y0 + 1)), (int(k["rx"] + 2), int(k["ry"] + 2)), 0, 0, 360, 1, -1)
    return bool((q & (1 - r)).sum() > 0.22 * q.sum())


def _one(m, x0, y0, e, u):
    """한 덩어리(가면) → 선·원 또는 None"""
    ys, xs = np.nonzero(m)
    if len(xs) < 5:
        return None
    w, h = np.ptp(xs) + 1, np.ptp(ys) + 1
    P = np.c_[xs, ys].astype(np.float64)
    c = P.mean(0)
    val, vec = np.linalg.eigh(np.cov((P - c).T) + 1e-6 * np.eye(2))
    d, q = vec[:, 1], vec[:, 0]
    t, s = (P - c) @ d, (P - c) @ q
    L, area = float(t.max() - t.min() + 1), float(len(P))
    keep = {k: e[k] for k in PLAIN if k in e}
    wd = area / L
    if L >= 4 * wd and 1.2 * u < wd < 5.5 * u and L > 9 * u:
        # 가운데 줄이 곧고 굵기가 고른가
        k = np.clip(((t - t.min()) / L * 8).astype(int), 0, 7)
        mid = np.array([s[k == j].mean() if (k == j).any() else 99 for j in range(8)])
        fat = np.array([np.ptp(s[k == j]) + 1 if (k == j).any() else 99 for j in range(8)])
        if np.abs(mid - np.polyval(np.polyfit(np.arange(8), mid, 1), np.arange(8))).max() < max(0.45 * wd + 0.4, 0.014 * L) and fat[1:-1].max() < 2.0 * wd + 1.5:
            a, z = c + d * (t.min() + 0.3 * wd), c + d * (t.max() - 0.3 * wd)
            return dict(keep, type="line", x1=float(a[0] + x0 + 0.5), y1=float(a[1] + y0 + 0.5), x2=float(z[0] + x0 + 0.5), y2=float(z[1] + y0 + 0.5), sw=round(wd, 2), stroke=True)
    r = math.sqrt(area / math.pi)
    if max(w, h) < 22 * u and L < 1.35 * (np.ptp(s) + 1) and area > 0.86 * math.pi / 4 * L * (np.ptp(s) + 1) and np.hypot(*(P - c).T).max() < 1.3 * r + 0.8:
        return dict(keep, type="ellipse", cx=float(c[0] + x0 + 0.5), cy=float(c[1] + y0 + 0.5), rx=round(r, 2), ry=round(r, 2))
    return None


def _tone(e, gray):
    """스캔에서 잰 그 획·점의 진하기(가운데)"""
    H, W = gray.shape
    if e["type"] == "line":
        L = math.hypot(e["x2"] - e["x1"], e["y2"] - e["y1"])
        k = np.linspace(0.12, 0.88, max(7, int(L / 3)))
        nx, ny = -(e["y2"] - e["y1"]) / max(L, 1e-6), (e["x2"] - e["x1"]) / max(L, 1e-6)
        o = np.arange(-2, 3)
        X = e["x1"] + (e["x2"] - e["x1"]) * k[:, None] + nx * o
        Y = e["y1"] + (e["y2"] - e["y1"]) * k[:, None] + ny * o
        v = gray[np.clip(Y.astype(int), 0, H - 1), np.clip(X.astype(int), 0, W - 1)].min(1)
        return float(np.median(v))
    r = 0.5 * min(e["rx"], e["ry"])
    z = gray[max(0, int(e["cy"] - r)):int(e["cy"] + r) + 1, max(0, int(e["cx"] - r)):int(e["cx"] + r) + 1]
    return float(np.median(z)) if z.size else 255.0


def _split(E, key, gap):
    """값 차례로 늘어놓고 틈이 큰 곳에서 나눈 무리들"""
    E = sorted(E, key=key)
    out = []
    for e in E:
        if out and key(e) - key(out[-1][-1]) < 0.6 * gap and key(e) - key(out[-1][0]) < 2 * gap:
            out[-1].append(e)
        else:
            out.append([e])
    return out


def _gray(c):
    return np.ptp(np.asarray(c, np.int32)) < 30


def even(L, gray, u):
    """닮은 것끼리 한 색·한 굵기. 고친 수"""
    n = 0
    thin = [e for e in L if e["type"] == "line" and not e.get("dash") and e.get("bgr") is not None and _gray(e["bgr"]) and 1.2 * u < float(e.get("sw") or 0) < 5 * u
            and math.hypot(e["x2"] - e["x1"], e["y2"] - e["y1"]) > 8 * u and min(abs(e["x2"] - e["x1"]), abs(e["y2"] - e["y1"])) > 2.5 * u]      # 가로·세로선은 눈금·괘선이다
    dots = [e for e in L if e["type"] == "ellipse" and e.get("stroke") is None and e.get("bgr") is not None and _gray(e["bgr"]) and max(e["rx"], e["ry"]) < 26 * u]
    size = lambda e: math.hypot(e["x2"] - e["x1"], e["y2"] - e["y1"]) if e["type"] == "line" else e["rx"] * e["ry"]
    small = [e for e in dots if max(e["rx"], e["ry"]) < 16 * u]
    if len(small) >= 5 and np.median([max(e["rx"], e["ry"]) / max(0.5, min(e["rx"], e["ry"])) for e in small]) < 1.25:
        for e in small:                                    # 점들은 동그랗다: 번지거나 선에 잘려 살짝 찌그러진 것
            if 1.0 < max(e["rx"], e["ry"]) / max(0.5, min(e["rx"], e["ry"])) < 1.4:
                e["rx"] = e["ry"] = round(math.sqrt(e["rx"] * e["ry"]), 2)
                n += 1
    for Z, gap in ((thin, 26), (dots, 40)):
        if len(Z) < 4:
            continue
        T = {id(e): _tone(e, gray) for e in Z}
        for g in _split(Z, lambda e: T[id(e)], gap):
            if len(g) < 3:
                continue
            votes = {}
            for e in g:
                k = tuple(int(v) for v in e["bgr"])
                votes[k] = votes.get(k, 0) + size(e)
            c = max(votes, key=votes.get)
            for e in g:
                if tuple(int(v) for v in e["bgr"]) != c:
                    e["bgr"] = np.array(c, np.uint8)
                    n += 1
            if g[0]["type"] == "line":
                o = sorted(g, key=lambda e: e["sw"])
                w = np.cumsum([size(e) for e in o])
                sw = o[int(np.searchsorted(w, w[-1] / 2))]["sw"]
                for e in g:
                    if 0.6 < e["sw"] / sw < 1.55 and e["sw"] != sw:
                        e["sw"] = sw
                        n += 1
    return n


def _near(e, l):
    """조각 e의 가운데가 선 l에서 떨어진 거리"""
    b = edit.bbox(e, 10 ** 6, 10 ** 6)
    x, y = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    dx, dy = l["x2"] - l["x1"], l["y2"] - l["y1"]
    k = np.clip(((x - l["x1"]) * dx + (y - l["y1"]) * dy) / max(dx * dx + dy * dy, 1e-6), 0, 1)
    return math.hypot(x - l["x1"] - k * dx, y - l["y1"] - k * dy)


def dashed(pools, u):
    """같은 점선이 조금 어긋난 두 토막으로 잡힌 것을 하나로. 합친 수"""
    D, n = [], 0

    def look(z):
        for e in z:
            if e.get("type") == "group":
                look(e["items"])
            elif e.get("type") == "line" and e.get("dash") and not e.get("_gone"):
                D.append(e)
    for z in pools:
        look(z)
    D.sort(key=lambda e: -math.hypot(e["x2"] - e["x1"], e["y2"] - e["y1"]))
    for i, a in enumerate(D):
        for b in D[i + 1:]:
            if a.get("_gone") or b.get("_gone"):
                continue
            dx, dy = a["x2"] - a["x1"], a["y2"] - a["y1"]
            L = math.hypot(dx, dy)
            if L < 40 * u:
                continue
            dx, dy = dx / L, dy / L
            t = [(x - a["x1"]) * dx + (y - a["y1"]) * dy for x, y in ((b["x1"], b["y1"]), (b["x2"], b["y2"]))]
            s = [abs((x - a["x1"]) * dy - (y - a["y1"]) * dx) for x, y in ((b["x1"], b["y1"]), (b["x2"], b["y2"]))]
            over = min(max(t), L) - max(min(t), 0)
            # 휜 종이의 긴 점선은 두 토막이 서로 살짝 꺾여 있다: 겹치거나 맞닿은 끝에서 가깝고, 기울기 차이가 작으면 한 선
            lb = max(1e-6, abs(t[1] - t[0]))
            if over > -25 * u and min(s) < (11 if over > 0 else 5) * u and abs(s[1] - s[0]) / lb < 0.035 and max(s) < 16 * u:
                P = [(a["x1"], a["y1"]), (a["x2"], a["y2"]), (b["x1"], b["y1"]), (b["x2"], b["y2"])]
                p, q = max(((p, q) for p in P for q in P), key=lambda v: math.hypot(v[0][0] - v[1][0], v[0][1] - v[1][1]))
                a.update(x1=p[0], y1=p[1], x2=q[0], y2=q[1])
                b["_gone"] = True
                n += 1

    def drop(z):
        z[:] = [e for e in z if not e.get("_gone")]
        for e in z:
            if e.get("type") == "group":
                drop(e["items"])
    if n:
        for z in pools:
            drop(z)
    return n


def tones(pools, gray, u):
    """스캔에서 똑같이 진하고 굵기도 같은 획인데 하나만 회색으로 갈린 것(위 화살표는 검정, 아래 화살표는 회색)을 많은 쪽 색으로. 바꾼 수"""
    H, W = gray.shape
    P, n = [], 0

    def look(z):
        for e in z:
            if e.get("type") == "group":
                look(e["items"])
            elif e.get("type") == "path" and e.get("bgr") is not None and _gray(e["bgr"]) and np.mean(e["bgr"]) < 165:
                A = edit._el_alpha(e, W, H)
                if A is None:
                    continue
                x, y, a = A
                m = a > 0.6
                v = gray[y:y + a.shape[0], x:x + a.shape[1]]
                if v.shape != m.shape or m.sum() < 60 * u * u:
                    continue
                w = 2 * float(np.percentile(cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 3)[m], 90))
                if 3.2 * u < w < 11 * u:
                    P.append((e, w, float(np.median(v[m])), int(m.sum()), float(np.mean(e["bgr"]))))
    for z in pools:
        look(z)
    new = []
    for e, w, d, s, c in P:
        K = [q for q in P if q[0] is not e and 0.75 < q[1] / w < 1.33 and abs(q[2] - d) < 15 and s / 6 < q[3] < 6 * s]
        same, other = [q for q in K if abs(q[4] - c) < 40], [q for q in K if abs(q[4] - c) >= 40]
        if other and (len(other) > len(same) + (0 if c > 40 else 1) + (0 if c > 40 else 1)):
            new.append((e, float(np.median([q[4] for q in other]))))
    for e, v in new:
        v = 0 if v < 30 else int(round(v))
        e["bgr"] = np.array([v] * 3, np.uint8)
        n += 1
    return n


def touch(L, u):
    """점 바로 앞에서 끊긴 선의 끝을 점의 테두리까지 잇는다. 이은 수"""
    n = 0
    dots = [e for e in L if e["type"] == "ellipse" and max(e["rx"], e["ry"]) < 26 * u]
    for e in L:
        if e["type"] != "line" or e.get("dash") or not 1.2 * u < float(e.get("sw") or 0) < 5 * u or min(abs(e["x2"] - e["x1"]), abs(e["y2"] - e["y1"])) < 2.5 * u:
            continue
        l = math.hypot(e["x2"] - e["x1"], e["y2"] - e["y1"])
        for a, b, c, d in (("x1", "y1", "x2", "y2"), ("x2", "y2", "x1", "y1")):
            dx, dy = (e[a] - e[c]) / l, (e[b] - e[d]) / l
            best = None
            for q in dots:
                r = 0.5 * (q["rx"] + q["ry"])
                t = (q["cx"] - e[a]) * dx + (q["cy"] - e[b]) * dy
                off = abs((q["cx"] - e[a]) * dy - (q["cy"] - e[b]) * dx)
                gap = math.hypot(q["cx"] - e[a], q["cy"] - e[b]) - r
                if 0.4 < gap < 11 * u and t > 0 and off < r + 1.5 * u and (best is None or gap < best[0]):
                    best = (gap, q, r)
            if best:
                _, q, r = best
                vx, vy = e[c] - q["cx"], e[d] - q["cy"]
                k = r / max(1e-6, math.hypot(vx, vy))
                e[a], e[b] = q["cx"] + vx * k, q["cy"] + vy * k
                n += 1
    return n


def run(pools, gray, u, S):
    """(선·원으로 바꾼 조각 수, 색·굵기를 맞춘 수, 지운 부스러기 수). pools는 제자리에서 고친다"""
    made, lines, flat, dots = dashed(pools, u), [], [], []

    def look(z):
        for e in z:
            if e.get("type") == "group":
                look(e["items"])
            elif e.get("type") == "ellipse" and max(e["rx"], e["ry"]) < 26 * u:
                dots.append(e)
    for z in pools:
        look(z)

    def worded(e):
        """못 읽은 글 한 줄: 낮고 길게 늘어선 조각 셋 이상. 그 획은 글자이지 선이 아니다(n의 기둥 둘, r의 기둥, 1064)"""
        if len(e["items"]) < 3:
            return False
        b = edit.bbox(e, 10 ** 6, 10 ** 6)
        return 12 * u < b[3] - b[1] < 70 * u and b[2] - b[0] > 2 * (b[3] - b[1])

    def walk(z, text=False):
        nonlocal made
        out = []
        for e in z:
            if e.get("type") == "group":
                if text and worded(e):
                    flat.extend(q for q in e["items"] if q.get("type") != "group")
                else:
                    walk(e["items"], text)
                out.append(e)
                continue
            if e.get("type") == "path" and e.get("stroke") is None and e.get("bgr") is not None and "table" not in e:
                k = simple(e, S, u, dots)
                if k is not None:
                    out += k
                    flat.extend(k)
                    made += 1
                    continue
            out.append(e)
            flat.append(e)
        z[:] = out
    for i, z in enumerate(pools):
        walk(z, i == 2)                                    # 셋째 꾸러미가 못 읽은 글이다
    lines = [e for e in flat if e.get("type") == "line" and math.hypot(e["x2"] - e["x1"], e["y2"] - e["y1"]) > 25 * u]
    even_ = tones(pools, gray, u) + even(flat, gray, u) + touch(flat, u)
    gone = 0

    def sift(z):
        nonlocal gone
        keep = []
        for e in z:
            if e.get("type") == "group":
                sift(e["items"])
                if e["items"]:
                    keep.append(e)
                continue
            if e.get("type") in ("rect", "ellipse", "path", "line") and e.get("bgr") is not None and float(np.mean(e["bgr"])) > 150:
                b = edit.bbox(e, 10 ** 6, 10 ** 6)
                if max(b[2] - b[0], b[3] - b[1]) < 9 * u and any(l is not e and _near(e, l) < 3 * u for l in lines):
                    gone += 1                              # 눈금선·점선이 만나는 자리의 옅은 부스러기
                    continue
            if e.get("type") in ("path", "line") and not e.get("dash"):
                b = edit.bbox(e, 10 ** 6, 10 ** 6)
                if max(b[2] - b[0], b[3] - b[1]) < 20 * u and min(b[2] - b[0], b[3] - b[1]) < 9 * u and any(l.get("dash") and _near(e, l) < 3 * u for l in lines):
                    gone += 1                              # 점선 위에 한 번 더 남은 토막
                    continue
            keep.append(e)
        z[:] = keep
    if len(lines) >= 4:
        for z in pools:
            sift(z)
    return made, even_, gone


def corners(pools, gray, u):
    """각지게 그린 상자의 네 귀를 스캔에서 다시 본다: 귀퉁이는 비었고 안쪽 호가 진하면 둥근 상자다. 고친 수"""
    H, W = gray.shape
    g = cv2.GaussianBlur(gray, (0, 0), 0.7 * u)
    n = 0

    def look(z):
        for e in z:
            if e.get("type") == "group":
                yield from look(e["items"])
            elif e.get("type") == "rect" and e.get("stroke") and "table" not in e and float(e.get("rx") or 0) < 2 * u:
                yield e
    for e in [e for z in pools for e in look(z)]:
        x0, y0, x1, y1 = e["x"], e["y"], e["x"] + e["w"], e["y"] + e["h"]
        top = min(30 * u, 0.42 * min(e["w"], e["h"]))
        if min(e["w"], e["h"]) < 30 * u or x0 < 6 or y0 < 6 or x1 > W - 6 or y1 > H - 6:
            continue

        def dark(X, Y):
            """그 자리 둘레 두 칸 안의 가장 진한 값들의 평균"""
            X, Y = np.asarray(X), np.asarray(Y)
            v = [g[np.clip((Y + b).round().astype(int), 0, H - 1), np.clip((X + a).round().astype(int), 0, W - 1)] for a in (-1.5, 0, 1.5) for b in (-1.5, 0, 1.5)]
            return np.min(v, axis=0).astype(np.float32)
        t = np.linspace(0.12, math.pi / 2 - 0.12, 9)
        got = []
        for cx, cy, sx, sy in ((x0, y0, 1, 1), (x1, y0, -1, 1), (x0, y1, 1, -1), (x1, y1, -1, -1)):
            k = np.linspace(0, 1, 6)
            side = np.median(np.r_[dark(cx + sx * (top + 4 + 14 * u * k), np.full(6, cy)), dark(np.full(6, cx), cy + sy * (top + 4 + 6 * u * k))])
            best = None
            for r in np.arange(4 * u, top, 0.5):
                v = dark(cx + sx * (r - r * np.cos(t)), cy + sy * (r - r * np.sin(t)))
                s = float(np.percentile(v, 85))
                if best is None or s < best[0]:
                    best = (s, r)
            q = 0.18 * best[1] if best else 0
            tip = float(np.min(dark([cx + sx * q * 0.3], [cy + sy * q * 0.3])))
            if best and best[0] < side + 45 and side < 228 and tip > best[0] + 0.45 * (255 - best[0]):
                got.append(best[1])
        if len(got) >= 3 and np.ptp(got) < 0.5 * np.median(got) + 2:
            r = float(np.median(got))
            for q in [q for z in pools for q in _rects(z)]:    # 속을 칠한 짝도 함께
                if abs(q["x"] - x0) < 3 * u and abs(q["y"] - y0) < 3 * u and abs(q["w"] - e["w"]) < 5 * u and abs(q["h"] - e["h"]) < 5 * u and "table" not in q:
                    q["rx"], q["_round"] = round(r, 2), True
            n += 1
    return n


def _rects(z):
    for e in z:
        if e.get("type") == "group":
            yield from _rects(e["items"])
        elif e.get("type") == "rect":
            yield e


def grid(pools, texts, gray, u, W, H):
    """가로세로가 엇갈린 옅은 격자(성도·그래프 용지): 토막 난 줄은 하나로 잇고, 스캔에 있으면 끝까지 늘이고, 모두 한 색·한 굵기로. (줄 수, 없앤 토막 수)"""
    P, lists = [], []

    def look(z):
        lists.append(z)
        for e in z:
            if e.get("type") == "group":
                look(e["items"])
            elif e.get("type") == "line" and "table" not in e and not e.get("dash") and e.get("bgr") is not None and np.mean(e["bgr"]) > 170:
                dx, dy = abs(e["x1"] - e["x2"]), abs(e["y1"] - e["y2"])
                if min(dx, dy) < 2 * u and max(dx, dy) > 25 * u:
                    P.append((bool(dx < dy), e))
    for z in pools:
        look(z)
    if len(P) < 6:
        return 0, 0
    g = cv2.GaussianBlur(gray, (0, 0), 0.6 * u)
    ends = lambda f, e: tuple(sorted((e["y1"], e["y2"]) if f else (e["x1"], e["x2"])))
    at = lambda f, e: ((e["x1"] + e["x2"]) if f else (e["y1"] + e["y2"])) / 2
    tb = [edit.bbox(e, W, H) for e in texts]

    def span(f):
        """그쪽 줄들이 함께 시작하는 곳과 함께 끝나는 곳(둘 넘는 줄이 나누는 가장 바깥)"""
        L = [(ends(f, e), at(f, e)) for q, e in P if q == f]

        def edge(i, best):
            c = [q[i] for q, _ in L if len({round(y / (8 * u)) for k, y in L if abs(k[i] - q[i]) < 4 * u}) >= 2]
            return best(c) if c else None
        lo, hi = edge(0, min), edge(1, max)
        return (lo, hi) if lo is not None and hi is not None and hi - lo > 300 * u else None
    R = {f: span(f) for f in (False, True)}
    if not all(R.values()):
        return 0, 0
    rows = []
    for f in (False, True):
        lo, hi = R[f]
        for q, e in P:
            a, b = ends(f, e)
            if q != f or a < lo - 6 * u or b > hi + 6 * u or not R[not f][0] - 8 * u < at(f, e) < R[not f][1] + 8 * u:
                continue
            r = next((r for r in rows if r[0] == f and abs(r[1] - at(f, e)) < 3.2 * u), None)
            r[2].append(e) if r else rows.append([f, at(f, e), [e]])
    size = lambda f, e: ends(f, e)[1] - ends(f, e)[0]
    rows = [r for r in rows if sum(size(r[0], e) for e in r[2]) > 0.3 * (R[r[0]][1] - R[r[0]][0])]
    if len(rows) < 5 or min(sum(r[0] == f for r in rows) for f in (False, True)) < 2:
        return 0, 0
    every = [(np.asarray(e["bgr"], float).mean(), e, size(f, e)) for f, _, L in rows for e in L]
    every.sort(key=lambda k: k[0])
    c = np.cumsum([k[2] for k in every])
    tone = np.asarray(every[int(np.searchsorted(c, c[-1] / 2))][1]["bgr"], np.uint8)
    sw = float(np.median([e.get("sw") or 2 for _, e, _ in every]))
    lost = 0
    for f, y, L in rows:
        lo, hi = R[f]
        main = max(L, key=lambda e: size(f, e))
        y = at(f, main)

        def there(p, q):
            """p~q 사이에 스캔의 선이 있나(글자에 가린 곳은 빼고)"""
            if q - p < 3 * u:
                return True
            t = np.arange(int(p), int(q))
            band = np.arange(int(round(y - 4 * u)), int(round(y + 4 * u)) + 1)
            I, J = np.meshgrid(np.clip(band, 0, (W if f else H) - 1), np.clip(t, 0, (H if f else W) - 1), indexing="ij")
            v = (g[J, I] if f else g[I, J]).min(0)
            free = np.array([not any((b[0] < y < b[2] and b[1] < k < b[3]) if f else (b[0] < k < b[2] and b[1] < y < b[3]) for b in tb) for k in t])
            return free.sum() < 0.1 * len(t) or float((v[free] < 250).mean()) > 0.6
        S_ = sorted(ends(f, e) for e in L)
        runs = [list(S_[0])]
        for a, b in S_[1:]:
            if a <= runs[-1][1] + 1 or there(runs[-1][1], a):
                runs[-1][1] = max(runs[-1][1], b)
            else:
                runs.append([a, b])
        if runs[0][0] - lo > 1 and there(lo, runs[0][0]):
            runs[0][0] = lo
        if hi - runs[-1][1] > 1 and there(runs[-1][1], hi):
            runs[-1][1] = hi
        keep = [main] + [e for e in L if e is not main][:len(runs) - 1]
        for z in lists:
            z[:] = [q for q in z if not any(q is e for e in L) or any(q is e for e in keep)]
        lost += len(L) - len(keep)
        for e, (a, b) in zip(keep, runs):
            e.update(dict(x1=y, x2=y, y1=a, y2=b) if f else dict(x1=a, x2=b, y1=y, y2=y))
            e.update(sw=sw, bgr=tone.copy())
    def crumb(e):
        """격자선 위에 겹쳐 남은 짧은 토막"""
        if "table" in e or e.get("dash") or e.get("type") not in ("line", "path") or (e["type"] == "line") and any(q is e for _, q in P):
            return False
        b = edit.bbox(e, W, H)
        w, h = b[2] - b[0], b[3] - b[1]
        for f, y, _ in rows:
            c, k, t, p = ((b[0] + b[2]) / 2, h, w, b[1]) if f else ((b[1] + b[3]) / 2, w, h, b[0])
            if abs(c - y) < 3 * u and 3 * max(t, 2) < k < 50 * u and t < 7 * u and R[f][0] + 10 * u < p < R[f][1] - k - 10 * u:
                return True
        return False
    for z in lists:
        n = len(z)
        z[:] = [q for q in z if not crumb(q)]
        lost += n - len(z)
    for z in lists:
        z[:] = [q for q in z if q.get("type") != "group" or q["items"]]
    return len(rows), lost


def rim(pools, u, W, H):
    """쪽의 맨 끝에 걸린 책상·옆 종이의 줄(가장자리에서 16px 안)은 이 쪽의 것이 아니다. 뺀 수"""
    m, n = 16 * u, 0
    far = 28 * u                                           # 가늘고 긴 조각은 조금 더 안쪽까지(책상이 비스듬히 보인 자리)
    out = lambda b: b[2] < m or b[3] < m or b[0] > W - m or b[1] > H - m or b[3] - b[1] < 20 * u < 30 * u < b[2] - b[0] and (b[3] < far or b[1] > H - far) \
        or b[2] - b[0] < 20 * u < 30 * u < b[3] - b[1] and (b[2] < far or b[0] > W - far)
    for z in pools:
        for e in list(z):
            if "table" in e or e.get("type") == "image":
                continue
            if out(edit.bbox(e, W, H)):
                z[:] = [q for q in z if q is not e]
                n += 1
            elif e.get("type") == "group":
                keep = [q for q in e["items"] if not out(edit.bbox(q, W, H))]
                n += len(e["items"]) - len(keep)
                e["items"][:] = keep
    return n


def prolong(pools, texts, gray, u, W, H):
    """옅은 가로·세로줄이 초점이 나간 쪽에서 끊겼으면(책의 머리말 밑줄) 스캔에 보이는 끝까지 잇는다. 이은 수"""
    n, L = 0, []

    def look(z):
        for e in z:
            if e.get("type") == "group":
                look(e["items"])
            elif e.get("type") == "line" and not e.get("dash") and "table" not in e:
                L.append(e)
    for z in pools:
        look(z)
    T = [edit.bbox(t, W, H) for t in texts if not t.get("rot")]
    for e in L:
        flat = abs(e["y1"] - e["y2"]) < 0.02 * abs(e["x1"] - e["x2"])
        if not flat and not abs(e["x1"] - e["x2"]) < 0.02 * abs(e["y1"] - e["y2"]):
            continue
        g = gray if flat else gray.T
        A, B = ("x", "y") if flat else ("y", "x")
        i, j = ("1", "2") if e[A + "1"] < e[A + "2"] else ("2", "1")
        a, b, wide = e[A + i], e[A + j], max(1.5, float(e.get("sw") or 1.5))
        if b - a < 220 * u:
            continue
        r, step = int(round(3 + wide)), max(6, int(8 * u))

        def depth(p, y):
            """그 토막에서 줄의 깊이와 자리"""
            y = int(round(y))
            if y - r - 3 < 0 or y + r + 4 > g.shape[0] or p < 0 or p + step > g.shape[1]:
                return 0.0, y
            v = g[y - r - 3:y + r + 4, int(p):int(p) + step].astype(np.float32).mean(1)
            d = float(min(np.median(v[:3]), np.median(v[-3:]))) - v
            k = int(d[2:-2].argmax()) + 2
            return (float(d[k]) if (d > 0.5 * d[k]).sum() <= wide + 3.5 else 0.0), y - r - 3 + k
        for end, p0, way, y0 in ((j, b, 1, e[B + j]), (i, a, -1, e[B + i])):
            mine = [depth(p0 - way * (q + 2) * step - (step if way < 0 else 0) * 0, y0)[0] for q in range(12)]
            base = float(np.median(mine))
            if base < 6:
                continue
            p, y, last, miss = p0, y0, p0, 0
            while miss < 2:
                d, k = depth(p if way > 0 else p - step, y)
                if d > max(4.0, 0.45 * base) and abs(k - y) <= 2.5:
                    y, last, miss = 0.6 * y + 0.4 * k, p + way * step, 0
                else:
                    miss += 1
                p += way * step
            box = (min(p0, last), y - 2, max(p0, last), y + 2)
            hit = any((t[0] < box[2] and t[2] > box[0] and t[1] < box[3] and t[3] > box[1]) if flat else (t[1] < box[2] and t[3] > box[0] and t[0] < box[3] and t[2] > box[1]) for t in T)
            if abs(last - p0) > 40 * u and not hit:
                e[A + end], n = float(last), n + 1
    return n
