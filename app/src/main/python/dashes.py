"""비스듬한 점선·파선(1061): 토막마다 따로 따라 그리면 진하기·길이가 들쭉날쭉하고 군데군데 빠진다(성도의 여름철 대삼각형).
스캔에서 한 직선 위에 고르게 늘어선 토막을 찾아 간격을 재고, 점선 하나로 바꾼다. 가로·세로는 merge_dashes, 타원은 drawing.dashed_ellipse가 맡는다."""
import math

import cv2
import numpy as np

import edit


def pieces(gray, u):
    """가늘고 곧은 토막들 [cx, cy, 방향, 길이, 굵기, 밝기]"""
    paper = float(np.percentile(gray[::4, ::4], 90))
    n, cc, st, ce = cv2.connectedComponentsWithStats((gray < paper - 45).astype(np.uint8), 8)
    ext = np.hypot(st[:, 2], st[:, 3])
    out = []
    for i in np.nonzero((ext >= 7 * u) & (ext <= 60 * u) & (st[:, 4] < 6 * u * ext))[0]:
        x, y, w, h, a = [int(v) for v in st[i]]
        yy, xx = np.nonzero(cc[y:y + h, x:x + w] == i)
        if i == 0 or a < 8:
            continue
        ev, vec = np.linalg.eigh(np.cov(np.stack([xx, yy]).astype(np.float64)))
        if ev[0] > 0.09 * ev[1]:
            continue
        L = math.sqrt(12 * ev[1])
        out.append((x + xx.mean(), y + yy.mean(), math.atan2(vec[1, 1], vec[0, 1]) % math.pi, L, a / L, float(np.median(gray[yy + y, xx + x]))))
    return np.array(out, float).reshape(-1, 6)


def _turn(a, b):
    return np.abs((a - b + math.pi / 2) % math.pi - math.pi / 2)


def straight(gray, u):
    """[(x1, y1, x2, y2, 토막 길이, 틈, 굵기)]"""
    P = pieces(gray, u)
    if len(P) < 5:
        return []
    H, W = gray.shape
    g = cv2.GaussianBlur(gray, (0, 0), 0.6 * u).astype(np.float32)
    free, out = np.ones(len(P), bool), []
    ax = np.minimum(_turn(P[:, 2], 0), _turn(P[:, 2], math.pi / 2))
    for i in np.argsort(-P[:, 3].copy()):       # 떨어져 있는 float32의 부호 바꾸기는 폰(arm64)에서만 죽는다
        if not free[i] or ax[i] < math.radians(2.5):
            continue
        idx, c, th = np.array([i]), P[i, :2], P[i, 2]
        for tol, reach in ((3.0, 4), (2.5, 9), (2.5, 30), (2.5, 200), (2.2, 200)):      # 가까운 토막부터 넓혀 가며 직선을 다시 맞춘다
            d = np.array([math.cos(th), math.sin(th)])
            q = P[:, :2] - c
            s, off = q @ d, np.abs(q @ [-d[1], d[0]])
            ok = free & (off < tol * u) & (_turn(P[:, 2], th) < 0.3) & (np.abs(np.log(P[:, 3] / P[i, 3])) < 0.55) & (np.abs(s) < reach * P[i, 3])
            near = np.nonzero(ok)[0]
            near = near[np.argsort(s[near])]
            k = int(np.nonzero(near == i)[0][0]) if i in near else -1
            if k < 0:
                idx = np.array([], int)
                break
            a = b = k                                      # 이어진 데까지(가로지르는 선에 먹힌 토막 몇 개는 건너뛴다)
            while a > 0 and s[near[a]] - s[near[a - 1]] < 9 * P[i, 3]:
                a -= 1
            while b + 1 < len(near) and s[near[b + 1]] - s[near[b]] < 9 * P[i, 3]:
                b += 1
            idx = near[a:b + 1]
            if len(idx) < 3:
                break
            m = P[idx, :2].mean(0)
            v = np.linalg.svd(P[idx, :2] - m, full_matrices=False)[2][0]
            c, th = m, math.atan2(v[1], v[0]) % math.pi
        if len(idx) < 5 or min(_turn(th, 0), _turn(th, math.pi / 2)) < math.radians(2.5):
            continue
        d = np.array([math.cos(th), math.sin(th)])
        s = np.sort((P[idx, :2] - c) @ d)
        gap = np.diff(s)
        p = float(np.median(gap[gap < 1.4 * np.median(gap)]))
        for _ in range(3):                                 # 토막 가운데 = f + k·p
            k = np.round((s - s[0]) / p)
            if len(np.unique(k)) < 5:
                break
            p, f = np.polyfit(k, s, 1)
        res = np.abs(s - f - k * p)
        on = float(np.median(P[idx, 3]))
        if len(np.unique(k)) < 5 or not 1.15 * on < p < 4 * on or float(np.median(res)) > 0.14 * p or len(idx) < 0.45 * (k[-1] + 1):
            continue
        nr = np.array([-d[1], d[0]])
        x = (P[idx, :2] - c) @ d
        bow = abs(np.polyfit(x, (P[idx, :2] - c) @ nr, 2)[0]) * np.ptp(x) ** 2 / 4
        if bow > max(1.2 * u, 0.01 * np.ptp(x)):           # 한쪽으로 휜 것은 궤도 같은 곡선의 한 도막이다
            continue
        off = np.arange(-2.5, 2.6, 0.5)[:, None] * u

        def dark(t0, t1):
            """줄 위 t0~t1의 밝기(가운데값). 가까이 어긋난 것은 봐준다"""
            t = np.linspace(t0, t1, 9)
            X, Y = (c[0] + t * d[0] + off * nr[0]).astype(np.float32) - 0.5, (c[1] + t * d[1] + off * nr[1]).astype(np.float32) - 0.5
            return float(np.median(cv2.remap(g, X, Y, cv2.INTER_LINEAR, borderValue=255).min(0)))
        ink = float(np.median([dark(v - 0.3 * on, v + 0.3 * on) for v in s]))
        blank = float(np.median([dark(f + v * p + 0.5 * p - 0.25 * (p - on), f + v * p + 0.5 * p + 0.25 * (p - on)) for v in range(int(k[-1]))]))
        if blank - ink < 35:
            continue
        lim = 0.5 * (ink + blank)
        a, b = 0, int(k[-1])
        while dark(f + (a - 1) * p - 0.3 * on, f + (a - 1) * p + 0.3 * on) < lim and a > -6:      # 양 끝에서 다른 그림에 붙은 토막
            a -= 1
        while dark(f + (b + 1) * p - 0.3 * on, f + (b + 1) * p + 0.3 * on) < lim and b < k[-1] + 6:
            b += 1
        t0, t1 = f + a * p - on / 2, f + b * p + on / 2
        free[idx] = False
        q = np.abs((P[:, :2] - c) @ nr)
        free &= ~((q < 2.5 * u) & ((P[:, :2] - c) @ d > t0) & ((P[:, :2] - c) @ d < t1) & (_turn(P[:, 2], th) < 0.35))
        A, B = c + t0 * d, c + t1 * d
        out.append((float(A[0]), float(A[1]), float(B[0]), float(B[1]), on, p - on, float(np.median(P[idx, 4]))))
    return _join(out, u)


def _join(L, u):
    """덜 펴진 종이에서 살짝 꺾여 둘로 나뉜 점선을 하나로: 이어 그은 직선에서 벗어난 정도가 작을 때만"""
    L = list(L)
    while True:
        best = None
        for i, a in enumerate(L):
            for b in L[i + 1:]:
                ta, tb = math.atan2(a[3] - a[1], a[2] - a[0]), math.atan2(b[3] - b[1], b[2] - b[0])
                if _turn(ta, tb) > math.radians(3.5) or not 0.75 < a[4] / b[4] < 1.33 or not 0.75 < (a[4] + a[5]) / (b[4] + b[5]) < 1.33:
                    continue
                Q = np.array([a[:2], a[2:4], b[:2], b[2:4]])
                D = np.hypot(*(Q[:, None] - Q[None]).transpose(2, 0, 1))
                i0, i1 = np.unravel_index(D.argmax(), D.shape)
                d = (Q[i1] - Q[i0]) / D[i0, i1]
                off, s = np.abs((Q - Q[i0]) @ [-d[1], d[0]]), (Q - Q[i0]) @ d
                la, lb = D[0, 1], D[2, 3]
                gap = max(s[0:2].min(), s[2:4].min()) - min(s[0:2].max(), s[2:4].max())
                if off.max() < min(5 * u, 0.012 * D.max()) + 1 and gap < 5 * (a[4] + a[5]) and (best is None or off.max() < best[0]):
                    w = lambda k: (a[k] * la + b[k] * lb) / (la + lb)
                    best = (off.max(), a, b, (*map(float, Q[i0]), *map(float, Q[i1]), w(4), w(5), w(6)))
        if best is None:
            return L
        L = [q for q in L if q is not best[1] and q is not best[2]] + [best[3]]


def run(pools, flat, u):
    """토막으로 그려진 비스듬한 점선 → 점선 하나씩. 바꾼 [(토막 수, 길이)]"""
    gray = cv2.cvtColor(flat, cv2.COLOR_BGR2GRAY)
    H, W = gray.shape
    out = []
    for x1, y1, x2, y2, on, off, sw in straight(gray, u):
        A, L = np.array([x1, y1]), math.hypot(x2 - x1, y2 - y1)
        d = np.array([x2 - x1, y2 - y1]) / L

        def bit(e):
            """이 점선의 토막(둘 넘게 이어 붙은 것도)인가: 상자의 두 대각선 가운데 하나가 줄 위에 있고, 점처럼 둥글지 않다"""
            t = e.get("type")
            if "table" in e or e.get("dash") or e.get("arc") or t not in ("path", "line", "rect", "ellipse", "group"):
                return False
            b = edit.bbox(e, W, H)
            if t == "ellipse":                             # edit.bbox는 기운 타원을 정사각형으로 어림한다
                a = math.radians(e.get("angle", 0.0))
                p, q = math.hypot(e["rx"] * math.cos(a), e["ry"] * math.sin(a)), math.hypot(e["rx"] * math.sin(a), e["ry"] * math.cos(a))
                b = e["cx"] - p, e["cy"] - q, e["cx"] + p, e["cy"] + q
            m = np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2]) - A
            if not -0.6 * on < m @ d < L + 0.6 * on or abs(m @ [-d[1], d[0]]) > 5 * u + 1:
                return False
            w, h = b[2] - b[0], b[3] - b[1]
            if abs(h * abs(d[0]) - w * abs(d[1])) > 5 * u + sw:
                return False
            if t == "group":
                return bool(e["items"]) and all(bit(q) for q in e["items"])
            if t == "ellipse":
                return max(e["rx"], e["ry"]) > 1.8 * min(e["rx"], e["ry"]) or max(w, h) < 5 * u
            if t == "rect":
                return min(w, h) < 5 * u
            if t == "path":                                # 꼭짓점의 점은 길이에 비해 넓다
                import scan2svg
                area = sum(cv2.contourArea(np.asarray(scan2svg.flatten_subpath(q), np.float32).reshape(-1, 1, 2)) for q in e["subpaths"])
                return area < max(2.2 * sw, 5 * u) * max(math.hypot(w, h), 5 * u)
            return True
        hits = [(pool, e) for pool in pools for e in pool if e.get("type") != "group" and bit(e)]
        part = [(pool, e, [q for q in e["items"] if bit(q)]) for pool in pools for e in pool if e.get("type") == "group"]
        part = [q for q in part if q[2]]
        n = len(hits) + sum(len(q[2]) for q in part)
        if n < 3:
            continue
        for pool, e in hits:
            pool[:] = [q for q in pool if q is not e]
        for pool, e, its in part:
            e["items"] = [q for q in e["items"] if not any(q is z for z in its)]
            if not e["items"]:
                pool[:] = [q for q in pool if q is not e]
        t = np.arange(on, L - on, 1.0)                     # 줄 둘레에서 가장 진한 곳들의 색
        nr = np.array([-d[1], d[0]])
        o = np.arange(-4 * u, 4 * u + 0.1, 1.0)[:, None]
        X, Y = np.clip((x1 + t * d[0] + o * nr[0]).astype(int), 0, W - 1), np.clip((y1 + t * d[1] + o * nr[1]).astype(int), 0, H - 1)
        k = gray[Y, X].argmin(0)
        px = flat[Y[k, np.arange(len(t))], X[k, np.arange(len(t))]]
        px = px[np.argsort(px.sum(1))]
        tone = np.median(px[:max(3, int(0.5 * on / (on + off) * len(px)))], 0).astype(np.uint8)
        pools[0].insert(0, dict(type="line", x1=x1, y1=y1, x2=x2, y2=y2, sw=max(1.0, sw), stroke=1, dash=(on, off), bgr=tone))      # 별·꼭짓점보다 아래에
        out.append((n, round(L)))
    return out


def _chains(C, u):
    """가로로 늘어선 작은 토막의 줄 [(x0, x1, 가운데 y, 토막 번호들)]. C: [(x0, y0, x1, y1)]"""
    order = sorted(range(len(C)), key=lambda i: C[i][0])
    used, out = set(), []
    for i in order:
        if i in used:
            continue
        run = [i]
        while True:
            a = C[run[-1]]
            y = (a[1] + a[3]) / 2
            near = [(C[j][0], j) for j in order if j not in used and j not in run and 0 < C[j][0] - a[2] + 1.5 * u < 13 * u and abs((C[j][1] + C[j][3]) / 2 - y) < 2.4 * u]
            if not near:
                break
            run.append(min(near)[1])
        used.update(run)
        out.append([C[run[0]][0], C[run[-1]][2], float(np.median([(C[j][1] + C[j][3]) / 2 for j in run])), run])
    go = True
    while go:                                              # 흐려서 몇 토막 빠진 데를 건너 잇는다
        go = False
        for p in out:
            for q in out:
                if p is not q and 0 < q[0] - p[1] < 60 * u and abs(p[2] - q[2]) < 4 * u and len(p[3]) >= 4 and len(q[3]) >= 4:
                    n, m = len(p[3]), len(q[3])
                    out = [k for k in out if k is not p and k is not q] + [[p[0], q[1], (p[2] * n + q[2] * m) / (n + m), p[3] + q[3]]]
                    go = True
                    break
            if go:
                break
    return [r for r in out if len(r[3]) >= 10 and r[1] - r[0] > 90 * u]


def frames(pools, flat, u):
    """점선으로 두른 네모 칸('풀이 과정'을 쓰는 자리)을 스캔에서 찾아 점선 상자 하나로. 바꾼 상자들"""
    gray = cv2.cvtColor(flat, cv2.COLOR_BGR2GRAY)
    H, W = gray.shape
    paper = float(np.percentile(gray[::4, ::4], 90))
    n, cc, st, _ = cv2.connectedComponentsWithStats((gray < paper - 40).astype(np.uint8), 8)
    small = [i for i in range(1, n) if max(st[i][2], st[i][3]) < 18 * u and min(st[i][2], st[i][3]) < 6 * u and st[i][4] >= 3]
    if len(small) < 60:
        return []
    B = [(float(st[i][0]), float(st[i][1]), float(st[i][0] + st[i][2]), float(st[i][1] + st[i][3])) for i in small]
    hor = _chains([b for b in B if b[3] - b[1] < 6 * u], u)
    if len(hor) < 2:
        return []
    ver = _chains([(b[1], b[0], b[3], b[2]) for b in B if b[2] - b[0] < 6 * u], u)
    out = []
    for t in sorted(hor, key=lambda r: r[2]):
        for b in sorted(hor, key=lambda r: r[2]):
            if b[2] - t[2] < 26 * u or abs(t[0] - b[0]) > 14 * u or abs(t[1] - b[1]) > 14 * u:
                continue
            h = b[2] - t[2]
            side = [next((v for v in ver if abs(v[2] - x) < 16 * u and min(v[1], b[2]) - max(v[0], t[2]) > 0.55 * h), None) for x in ((t[0] + b[0]) / 2, (t[1] + b[1]) / 2)]
            if side[0] is None and side[1] is None:
                continue
            x0 = side[0][2] if side[0] else min(t[0], b[0])
            x1 = side[1][2] if side[1] else max(t[1], b[1])
            out.append((x0, t[2], x1, b[2]))
            break
    done = []
    for x0, y0, x1, y1 in out:
        if any(min(x1, q[2]) > max(x0, q[0]) and min(y1, q[3]) > max(y0, q[1]) for q in done):
            continue
        # 주기: 위·아래 변을 따라 잰 진하기가 가장 잘 되풀이되는 간격
        P = []
        for y in (y0, y1):
            z = gray[max(0, int(y - 4 * u)):int(y + 4 * u) + 1, int(x0 + 6 * u):int(x1 - 6 * u)].min(0).astype(np.float32)
            P.append(paper - z)
        k = min(len(p) for p in P)
        lags = np.arange(max(3, int(4 * u)), int(26 * u))
        if k < 3 * lags[-1]:
            continue
        cor = np.mean([[float(np.corrcoef(p[:-d], p[d:])[0, 1]) for d in lags] for p in P], 0)
        peak = [i for i in range(1, len(lags) - 1) if cor[i] >= cor[i - 1] and cor[i] >= cor[i + 1] and cor[i] > 0.3]
        if not peak:
            continue
        best = next(i for i in peak if cor[i] > 0.8 * max(cor[j] for j in peak))
        pitch = float(lags[best])
        for m in range(8, 1, -1):                          # 여러 주기를 한꺼번에 재면 소수 자리까지 나온다
            far = np.arange(int(m * pitch - 0.4 * pitch), int(m * pitch + 0.4 * pitch) + 1)
            if far[-1] < k / 3:
                c = [np.mean([np.corrcoef(p[:-d], p[d:])[0, 1] for p in P]) for d in far]
                if max(c) > 0.25:
                    pitch = float(far[int(np.argmax(c))]) / m
                    break
        lim = [0.5 * np.percentile(p, 92) for p in P]
        on = float(np.clip(np.mean([np.mean(p > v) for p, v in zip(P, lim)]), 0.25, 0.75)) * pitch
        edge = [q for q in B if (abs((q[1] + q[3]) / 2 - y0) < 4 * u or abs((q[1] + q[3]) / 2 - y1) < 4 * u) and x0 < q[0] and q[2] < x1]
        if len(edge) < 12:
            continue
        sw = float(np.median([q[3] - q[1] for q in edge])) * 0.75
        px = np.concatenate([flat[int(q[1]):int(q[3]), int(q[0]):int(q[2])].reshape(-1, 3) for q in edge])
        px = px[np.argsort(px.sum(1))]
        tone = np.median(px[:max(5, len(px) // 3)], 0).astype(np.uint8)
        m = 5 * u

        def bit(e):
            if "table" in e or e.get("type") in ("image", "text", "group"):
                return False
            a, b, c, d = edit.bbox(e, W, H)
            if e.get("type") == "rect" and e.get("stroke") and abs(a - x0) < 2 * m and abs(c - x1) < 2 * m and abs(b - y0) < 2 * m and abs(d - y1) < 2 * m:
                return True                                # 이미 상자로 잡힌 것
            if a < x0 - m or c > x1 + m or b < y0 - m or d > y1 + m:
                return False
            return c < x0 + m or a > x1 - m or d < y0 + m or b > y1 - m
        for pool in pools:
            for e in list(pool):
                if e.get("type") == "group" and "table" not in e:
                    e["items"] = [q for q in e["items"] if not bit(q)]
                    if not e["items"]:
                        pool[:] = [q for q in pool if q is not e]
                elif bit(e):
                    pool[:] = [q for q in pool if q is not e]
        pools[0].append(dict(type="rect", x=float(x0), y=float(y0), w=float(x1 - x0), h=float(y1 - y0), rx=0.0, sw=max(1.0, sw), stroke=1, dash=(on, pitch - on), bgr=tone))
        done.append((x0, y0, x1, y1))
    return done
