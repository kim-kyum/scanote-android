"""선 그림(그래프, 꺾은선, 포물선, 해의 햇살, 모눈 없는 도형)을 뼈대로 읽어 깨끗한 선으로 다시 그린다(1055).
사용자: "그래프가 연속적으로 이어지는 것을 확인할 수 있도록", "모형들도 깔끔한 svg 원본을 추출할 수 있으면".
예전에는 가로·세로로 곧은 부분만 선으로 뽑고 나머지는 번진 잉크의 윤곽을 따서, 그래프의 꺾이는 곳이 끊기고 획 끝이 뭉툭했다.
→ 이어진 가는 잉크 덩어리의 가운데 줄(뼈대)을 뽑아 마디(교차점·꺾인 곳) 사이를 곧은 선이나 매끈한 곡선으로 맞추고, 만나는 끝은 두 선의
교점으로 옮겨 정확히 잇는다. 다시 그린 것이 스캔과 겹치지 않으면(글씨, 복잡한 그림) 손대지 않는다."""
import math

import cv2
import numpy as np

import fills

_N8 = ((-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1))


def thin(m):
    """Zhang–Suen 뼈대"""
    m = np.pad(m.astype(np.uint8), 1)
    while True:
        n0 = int(m.sum())
        for step in (0, 1):
            p = [np.roll(m, (-a, -b), (0, 1)) for a, b in _N8]
            B = sum(p)
            A = sum(((p[i] == 0) & (p[(i + 1) % 8] == 1)).astype(np.uint8) for i in range(8))
            if step == 0:
                c = (p[0] * p[2] * p[4] == 0) & (p[2] * p[4] * p[6] == 0)
            else:
                c = (p[0] * p[2] * p[6] == 0) & (p[0] * p[4] * p[6] == 0)
            m[(m == 1) & (B >= 2) & (B <= 6) & (A == 1) & c] = 0
        if int(m.sum()) == n0:
            break
    # 계단의 안쪽 모서리 점(위·오른쪽이 함께 있는 점)은 없어도 이어진다 → 빼서 갈래로 잘못 세지 않게
    for a, b, c in ((0, 2, 5), (2, 4, 7), (4, 6, 1), (6, 0, 3)):
        p = [np.roll(m, (-y, -x), (0, 1)) for y, x in _N8]
        far = p[c] | p[(c - 1) % 8] | p[(c + 1) % 8]
        m[(m == 1) & (p[a] == 1) & (p[b] == 1) & (far == 0)] = 0
    return m[1:-1, 1:-1].astype(bool)


def _branches(sk):
    """뼈대 → (마디 중심들, [(마디a, 마디b, 점들 (N,2) xy)]). 닫힌 고리는 마디 -1."""
    H, W = sk.shape
    p = np.pad(sk, 1).astype(np.uint8)
    nb = sum(np.roll(p, (-a, -b), (0, 1)) for a, b in _N8)[1:-1, 1:-1]
    node = sk & (nb != 2)
    # 계단꼴로 이웃이 셋인 점도 마디로 잡힌다 → 붙은 것끼리 한 마디로
    n, cc, _, cen = cv2.connectedComponentsWithStats(node.astype(np.uint8), 8)
    path = sk & ~node
    seen = np.zeros_like(sk)
    out = []

    def walk(y, x):
        pts = [(x, y)]
        seen[y, x] = True
        while True:
            y, x = pts[-1][1], pts[-1][0]
            for a, b in ((0, 1), (1, 0), (0, -1), (-1, 0), (1, 1), (1, -1), (-1, -1), (-1, 1)):
                q, r = y + a, x + b
                if 0 <= q < H and 0 <= r < W and path[q, r] and not seen[q, r]:
                    seen[q, r] = True
                    pts.append((r, q))
                    break
            else:
                return pts

    def node_at(x, y, skip=None):
        q = cc[max(0, y - 1):y + 2, max(0, x - 1):x + 2]
        q = q[q > 0]
        q = q[q != skip] if skip is not None and (q != skip).any() else q
        return int(q[0]) if len(q) else -1
    ys, xs = np.nonzero(path)
    ends = [(y, x) for y, x in zip(ys, xs) if node_at(x, y) > 0]
    for y, x in ends:
        if not seen[y, x]:
            pts = walk(y, x)
            a = node_at(*pts[0])
            b = node_at(*pts[-1], skip=a if len(pts) < 3 else None)
            out.append([a, b, np.float64(pts) + 0.5])
    for y, x in zip(ys, xs):
        if not seen[y, x]:
            out.append([-1, -1, np.float64(walk(y, x)) + 0.5])
    nodes = {i: cen[i] + 0.5 for i in range(1, n)}
    # 갈래가 둘뿐인 마디는 마디가 아니다 → 두 가지를 잇는다
    for i in list(nodes):
        at = [b for b in out if b[0] == i or b[1] == i]
        if len(at) == 2 and all(b[0] != b[1] for b in at):
            p, q = at
            P = p[2] if p[1] == i else p[2][::-1]
            Q = q[2] if q[0] == i else q[2][::-1]
            a, b = (p[0] if p[1] == i else p[1]), (q[1] if q[0] == i else q[0])
            out = [x for x in out if x is not p and x is not q] + [[a, b, np.vstack([P, nodes[i], Q])]]
    return nodes, out


def _tls(P):
    o = P.mean(0)
    _, _, V = np.linalg.svd(P - o, full_matrices=False)
    d = V[0]
    if (P[-1] - P[0]) @ d < 0:
        d = -d
    return o, d, np.abs((P - o) @ np.array([-d[1], d[0]]))


def _corners(P, k):
    """꺾인 자리의 번호들(앞뒤 k걸음의 방향이 25도 넘게 다른 봉우리)"""
    n = len(P)
    if n < 2 * k + 3:
        return []
    P = _smooth(P, 1.5)
    i = np.arange(k, n - k)
    a, b = P[i] - P[i - k], P[i + k] - P[i]
    ang = np.abs(np.degrees(np.arctan2(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], (a * b).sum(1))))
    # 매끈하게 굽은 곳(원)은 이웃도 똑같이 꺾여 있다 → 둘레보다 유난히 꺾인 만큼만 센다
    pad = np.pad(ang, 2 * k, "reflect" if len(ang) > 2 * k else "edge")
    near = np.maximum(pad[:-4 * k], pad[4 * k:])
    h = max(2, k // 2)   # 진짜 꺾인 곳은 짧은 팔로 재도 똑같이 꺾여 있다. 둥근 봉우리는 팔이 짧으면 각도 줄어든다
    a, b = P[i] - P[i - h], P[i + h] - P[i]
    half = np.abs(np.degrees(np.arctan2(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], (a * b).sum(1))))
    half = np.maximum(half, np.maximum(np.r_[half[1:], 0], np.r_[0, half[:-1]]))
    ang = np.where(half < 0.66 * ang, 0, np.where((ang > 60) | (ang > 38) & (half > 0.76 * ang), ang, ang - near))
    out = []
    while len(ang) and ang.max() > 16:
        j = int(ang.argmax())
        out.append(j + k)
        ang[max(0, j - k):j + k + 1] = 0
    return sorted(out)


def _smooth(P, s):
    if len(P) < 5:
        return P
    r = int(min(3 * s, (len(P) - 1) // 2))
    w = np.exp(-0.5 * (np.arange(-r, r + 1) / s) ** 2)
    w /= w.sum()
    Q = np.vstack([2 * P[0] - P[r:0:-1], P, 2 * P[-1] - P[-2:-r - 2:-1]])   # 끝을 뒤집어 붙여 끝점이 그대로 있게
    return np.c_[np.convolve(Q[:, 0], w, "valid"), np.convolve(Q[:, 1], w, "valid")]


def _bowed(seg, w):
    """축에서 잘린 곡선 토막은 덜 휘어 보여 곧은 선이 되곤 한다(포물선의 왼쪽 가지, 1065) → 한쪽으로 고르게 휘었고, 마디 너머의
    곡선과 매끈하게 이어지면 곡선이다. 휜 종이 탓에 살짝 굽은 진짜 곧은 선은 이어지는 곡선이 없어 그대로다"""
    def way(s, n):
        P = s["P"] if s["a"] == n else s["P"][::-1]
        i, j = min(len(P) // 4, int(2.5 * w)), min(len(P) - 1, int(7 * w))
        v = P[j] - P[i]
        return v / (np.linalg.norm(v) + 1e-9)
    k = 0
    for s in seg:
        if not s["line"] or s["L"] < 20 * w:
            continue
        Q = s["Q0"]
        o, d = s["o"], s["d"]
        t, n = (Q - o) @ d, (Q - o) @ np.array([-d[1], d[0]])
        f = np.polyfit(t, n, 2)
        bow = abs(f[0]) * float(np.ptp(t)) ** 2 / 4
        if bow < max(1.5, 0.3 * w) or np.std(n - np.polyval(f, t)) > 0.5 * np.std(n):
            continue
        for e in (s["a"], s["b"]):
            if any(q is not s and not q["line"] and e in (q["a"], q["b"]) and q["L"] > 8 * w and way(s, e) @ way(q, e) < -0.96 for q in seg):
                s["line"] = False
                k += 1
                break
    return k


def _curve(P, tol, u):
    """울퉁불퉁한 가운데 줄 → 몇 개의 3차 곡선으로 맞춘 매끈한 점들"""
    import scan2svg as S
    k = max(2, min(len(P) // 3, int(6 * u) + 2))
    if len(P) < 6:
        return P
    t1, t2 = P[k] - P[0], P[-k - 1] - P[-1]
    t1, t2 = t1 / max(1e-6, np.linalg.norm(t1)), t2 / max(1e-6, np.linalg.norm(t2))
    out = [P[:1]]
    t = None
    for c in S.fit_curve(P[::max(1, len(P) // 220)] if len(P) > 440 else P, t1, t2, tol):
        c = np.asarray(c, np.float64)
        L = np.linalg.norm(np.diff(c, axis=0), axis=1).sum()
        t = np.linspace(0, 1, int(max(4, min(40, L / (4 * u + 1)))) + 1)[1:, None]
        out.append((1 - t) ** 3 * c[0] + 3 * (1 - t) ** 2 * t * c[1] + 3 * (1 - t) * t ** 2 * c[2] + t ** 3 * c[3])
    return np.vstack(out)


def band(P, sw, closed=False):
    """가운데 줄 P를 굵기 sw의 띠(path 조각들)로. 꺾이는 곳은 뾰족하게 이어 붙인다."""
    P = np.asarray(P, np.float64)
    keep = np.r_[True, np.linalg.norm(np.diff(P, axis=0), axis=1) > 1e-3]
    P = P[keep]
    closed = closed and len(P) > 3
    if len(P) < 2:
        x, y = P[0]
        return band([(x - sw / 4, y), (x + sw / 4, y)], sw)
    if closed and np.linalg.norm(P[0] - P[-1]) < 1e-3:
        P = P[:-1]
    d = np.diff(np.vstack([P, P[:1]]) if closed else P, axis=0)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    n = np.c_[-d[:, 1].copy(), d[:, 0]]
    a, b = (np.roll(n, 1, 0), n) if closed else (np.vstack([n[:1], n]), np.vstack([n, n[-1:]]))
    m = a + b
    m /= np.maximum(1e-6, np.linalg.norm(m, axis=1, keepdims=True))
    m *= (sw / 2 / np.maximum(0.35, (m * b).sum(1)))[:, None]
    o, i = P + m, P - m
    sub = lambda Q: [tuple(map(float, Q[0]))] + [("L", tuple(map(float, p))) for p in Q[1:]]
    return [sub(o), sub(i)] if closed else [sub(np.vstack([o, i[::-1]]))]


def _nearest(img, z):
    """z 자리를 가장 가까운 바깥 색으로 메운 그림(흰 종이 위의 선은 희게, 색칠한 면의 테두리는 그 면의 색으로)"""
    _, lb = cv2.distanceTransformWithLabels(z.astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    tab = np.zeros((int(lb.max()) + 1, 3), np.uint8)
    tab[lb[~z]] = img[~z]
    out = img.copy()
    out[z] = tab[lb[z]]
    return out


def head(m, p, d, sw, u, ahead=None):
    """열린 끝 p(바깥 방향 d)에 화살촉이 있으면 (밑변 가운데, 끝, 밑변 폭)"""
    n = np.array([-d[1], d[0]])
    N, R = int(46 * u) + 4, int(26 * u) + 3
    s, t = np.arange(-N, int(8 * u if ahead is None else ahead) + 3, 0.5), np.arange(-R, R + 0.1, 0.5)
    X = p[0] + s[:, None] * d[0] + t[None] * n[0]
    Y = p[1] + s[:, None] * d[1] + t[None] * n[1]
    ix, iy = np.floor(X).astype(int), np.floor(Y).astype(int)
    ok = (ix >= 0) & (iy >= 0) & (ix < m.shape[1]) & (iy < m.shape[0])
    g = np.zeros(X.shape, bool)
    g[ok] = m[iy[ok], ix[ok]]
    c = len(t) // 2
    wid = np.zeros(len(s))
    for i in range(len(s)):
        if g[i, c - 2:c + 3].any():
            a = b = c - 2 + int(np.argmax(g[i, c - 2:c + 3]))
            while a > 0 and g[i, a - 1]:
                a -= 1
            while b < len(t) - 1 and g[i, b + 1]:
                b += 1
            wid[i] = 0 if a == 0 or b == len(t) - 1 else 0.5 * (b - a + 1)
    i = max(0, int(np.searchsorted(s, -3 * u - 2)))
    while i + 1 < len(s) and wid[i + 1] > 0:   # 끝점에서 바깥으로 잉크가 이어지는 데까지
        i += 1   # 바깥 끝에서 안쪽으로 넓어지는 데까지(축의 눈금까지 가지 않게)
    k = i
    while i > 0 and wid[i - 1] >= wid[k] - 2.1 and k - i < 9:
        i -= 1
        if wid[i] > wid[k]:
            k = i
    pw = wid[k]
    if pw < max(2.4 * sw + 1, 7 * u) or pw > 1.7 * R:
        return None
    i = k
    while i + 1 < len(s) and wid[i + 1] > 0.4 * sw + 0.5 and wid[i + 1] <= wid[i] + 1.3:
        i += 1
    L = i - k + 1
    if not 0.5 * pw <= 0.5 * L <= 2.6 * pw:
        return None
    if np.abs(wid[k:k + L] - pw * (1 - np.arange(L) / L)).mean() > 0.17 * pw + 0.8:
        return None
    back = wid[max(0, k - 14):max(1, k - 7)]
    if back.size and back.max() > sw + 0.5 * pw:
        return None
    return p + d * s[k], p + d * (s[min(i, len(s) - 1)] + 0.5), float(pw)


def vectorize(m, u, w=None, skip=None, over=None):
    """가는 선 그림 마스크 → (굵기, [이어진 줄 dict(P=점들, line=곧은 선인가, closed)]) 또는 None. 좌표는 마스크 왼쪽 위 기준.
    over: 다른 색 선까지 합친 잉크(그 밑으로 지나간 것으로 보고 끊긴 곡선을 잇는다)"""
    ov = m if over is None else over
    dt = cv2.distanceTransform(np.pad(m.astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    sk = thin(m)
    if sk.sum() < 6:
        return None
    if w is None and skip is not None and (sk & ~skip).sum() > 12:   # 점 표시(●)는 빼고 잰다
        w = float((m & ~skip).sum()) / max(1.0, 1.12 * (sk & ~skip).sum())
    if w is None:
        # 굵기 = 넓이 ÷ 길이(뼈대의 대각선 걸음은 √2)
        q = np.pad(sk, 1)
        diag = ((q[1:, 1:] & q[:-1, :-1]) & ~(q[1:, :-1] | q[:-1, 1:])).sum() + ((q[1:, :-1] & q[:-1, 1:]) & ~(q[1:, 1:] | q[:-1, :-1])).sum()
        w = float(m.sum()) / max(1.0, sk.sum() + 0.414 * diag)
    nodes, br = _branches(sk)
    deg = {}
    for a, b, P in br:
        deg[a], deg[b] = deg.get(a, 0) + 1, deg.get(b, 0) + 1
    # 가늘게 만나는 자리(원점에서 비스듬히 나가는 선)는 마디가 둘로 갈린다 → 아주 짧은 가지로 이어진 마디끼리는 하나로
    for _ in range(4):
        q = next((b for b in br if b[0] > 0 and b[1] > 0 and b[0] != b[1] and len(b[2]) < 2.2 * w + 3 * u and deg[b[0]] > 2 and deg[b[1]] > 2), None)
        if q is None:
            break
        a, b = q[0], q[1]
        nodes[a] = (nodes[a] + nodes[b]) / 2
        br = [x for x in br if x is not q]
        for x in br:
            x[0], x[1] = (a if x[0] == b else x[0]), (a if x[1] == b else x[1])
        deg[a] = deg[a] + deg[b] - 2
    # 뾰족하게 만나는 두 선(꼬리 끝)은 끝에서 겹쳐 짧은 외줄이 된다 → 외줄을 없애고 두 선을 그 끝에서 만나게
    for q in list(br):
        for n_, end in ((q[0], -1), (q[1], 0)):
            o_ = q[1] if end == -1 else q[0]
            if n_ > 0 and deg.get(n_) == 3 and (o_ < 0 or deg[o_] == 1) and len(q[2]) < 7 * w + 4 * u:
                rest = [b for b in br if b is not q and n_ in (b[0], b[1])]
                if len(rest) != 2 or min(len(b[2]) for b in rest) < 12 * w:
                    continue
                j = int(8 * w)
                v = [(b[2][j] if b[0] == n_ else b[2][-1 - j]) - nodes[n_] for b in rest]
                v = [x / max(1e-6, np.linalg.norm(x)) for x in v]
                t = q[2][end] - nodes[n_]
                t = t / max(1e-6, np.linalg.norm(t))
                if v[0] @ v[1] > 0.7 and max(t @ v[0], t @ v[1]) < -0.7:
                    nodes[n_] = q[2][end] + t * w / 2
                    br = [b for b in br if b is not q]
                    deg[n_] = 2
                    break
    br = [b for b in br if not (len(b[2]) < 0.5 * w + 1.5 and (b[0] < 0 or b[1] < 0 or deg[b[0]] == 1 or deg[b[1]] == 1) and max(deg.get(b[0], 0), deg.get(b[1], 0)) > 2)]   # 잔가지
    # 마디 점까지 붙이고, 꺾인 곳에서 나눈다
    seg, key = [], 0
    k = max(4, int(round(1.6 * w + 3 * u)))
    newn = {}
    for a, b, P in br:
        if a > 0:
            P = np.vstack([nodes[a], P])
        if b > 0:
            P = np.vstack([P, nodes[b]])
        loop = a < 0 and b < 0 and len(P) > 12
        if loop:
            c = _corners(np.vstack([P, P[:2 * k]]), k)
            s = c[0] % len(P) if c else 0
            P = np.vstack([P[s:], P[:s + 1]])
        cs = _corners(P, k)
        ids = [("n", a) if a > 0 else ("e", key, 0)] + [("c", key, j) for j in range(len(cs))] + [("n", b) if b > 0 else ("e", key, 1)]
        if loop:
            ids[0] = ids[-1] = ("l", key)
        key += 1
        for i, (p, q) in enumerate(zip([0] + cs, cs + [len(P) - 1])):
            if q > p:
                seg.append(dict(a=ids[i], b=ids[i + 1], P=P[p:q + 1]))
    # 조각마다 곧은 선인지 곡선인지
    for s in seg:
        P = s["P"]
        L = float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum())
        far = int(2.5 * w + 4 * u)   # 다른 선과 비스듬히 만나는 끝은 뼈대가 휜다 → 넉넉히 떼고 잰다
        ca, cb = (min(int(0.3 * len(P)), far if n_[0] == "n" and deg.get(n_[1], 0) > 2 else int(w) + 1) for n_ in (s["a"], s["b"]))
        Q = P[ca:len(P) - cb] if len(P) > 8 else P
        o, d, r = _tls(Q)
        q = _smooth(Q, 2.0)
        r2 = np.abs((q - o) @ np.array([-d[1], d[0]]))
        if len(P) < 12 * w + 6 and L > 3 * w:   # 짧은 조각은 가운데 부분만 보고 곧은지 정한다
            r2 = np.sort(r2)[:max(3, int(0.8 * len(r2)))]
        s["line"] = bool(r2.max() <= max(0.8, 0.25 * w, 0.5 + 0.006 * L) and np.linalg.norm(P[-1] - P[0]) > 0.9 * L * 0.9)
        if s["line"]:
            for ax in (0, 1):   # 가로·세로에 아주 가까우면 똑바로
                if abs(d[1 - ax]) < 0.022:
                    d = np.eye(2)[ax] * np.sign(d[ax])
            s["o"], s["d"] = o, d
        s["L"], s["Q0"] = L, Q
        if not s["line"] and L > 8 * w:   # 원·타원의 호면 그 모양 그대로(손으로 그린 원도 반듯하게)
            import figures
            A = figures._arc_on(_smooth(Q, 1.5), 0.6 * w)
            if A is None:   # 손으로 그려 조금 울퉁불퉁한 원: 거의 한 바퀴를 돌 때만 너그럽게
                A = figures._arc_on(_smooth(Q, 1.5), w + 0.035 * float(np.ptp(Q, 0).max()))
                if A is not None and A[6] - A[5] <= math.radians(285):
                    A = None
            if A is not None and max(A[2], A[3]) < 12 * min(A[2], A[3]) and max(A[2], A[3]) < 3 * L:
                full = A[6] - A[5] > math.radians(285)
                if full:
                    a_, b_ = A[2], A[3]
                    if abs(a_ - b_) < 0.09 * max(a_, b_):
                        a_ = b_ = (a_ + b_) / 2
                    s["ell"] = dict(cx=A[0], cy=A[1], rx=a_, ry=b_, angle=0.0 if a_ == b_ else math.degrees(A[4]))
                elif A[6] - A[5] > math.radians(12):
                    s["arc"] = A
    _bowed(seg, w)
    E_ = [s for s in seg if "ell" in s]
    if E_:   # 맞닿은 원 사이의 짧은 이음은 원의 일부다
        def on(p):
            return any(abs(fills._sd(dict(type="ellipse", **s["ell"]), np.asarray(p)[None])[0]) < w + 2 for s in E_)
        seg = [s for s in seg if "ell" in s or not (s["L"] < 5 * w + 6 * u and on(s["P"][0]) and on(s["P"][-1]))]
    # 마디에서 만나는 곧은 선 가운데 한 줄로 이어지는 것(가로축처럼 교차점을 지나는 선)은 한 선으로
    def ends(s):
        return ((s["a"], 1.0), (s["b"], -1.0))
    changed = True
    while changed:
        changed = False
        at = {}
        for s in seg:
            if s["line"]:
                for n_, sg in ends(s):
                    at.setdefault(n_, []).append((s, sg))
        for n_, L_ in at.items():
            for i in range(len(L_)):
                for j in range(i):
                    (s, p), (t, q) = L_[i], L_[j]
                    if s is t or s["L"] < 3 * w or t["L"] < 3 * w:
                        continue
                    if (s["d"] * p) @ (t["d"] * q) < -math.cos(math.radians(4) + 1.3 / min(s["L"], t["L"])) and abs((t["o"] - s["o"]) @ np.array([-s["d"][1], s["d"][0]])) < 0.5 * w + 1 + 0.03 * min(s["L"], t["L"]):
                        P = np.vstack([s["Q0"][::-1] if p > 0 else s["Q0"], t["Q0"] if q > 0 else t["Q0"][::-1]])
                        o, d, r = _tls(P)
                        if np.percentile(r, 97) > max(1.0, 0.3 * w):
                            continue
                        for ax in (0, 1):
                            if abs(d[1 - ax]) < 0.022:
                                d = np.eye(2)[ax] * np.sign(d[ax])
                        new = dict(a=s["b"] if p > 0 else s["a"], b=t["b"] if q > 0 else t["a"], P=np.vstack([s["P"][::-1] if p > 0 else s["P"], t["P"] if q > 0 else t["P"][::-1]]), Q0=P, line=True, o=o, d=d, L=s["L"] + t["L"], thru=s.get("thru", []) + t.get("thru", []) + [n_])
                        seg = [x for x in seg if x is not s and x is not t] + [new]
                        changed = True
                        break
                if changed:
                    break
            if changed:
                break
    # 마디의 정확한 자리: 만나는 두 선의 교점
    J = {}
    for s in seg:
        for n_ in (s["a"], s["b"]):
            J.setdefault(n_, []).append(s)
    thru = {n_: s for s in seg for n_ in s.get("thru", ())}
    pos = {}
    for n_, L_ in J.items():
        p0 = np.mean([s["P"][0] if s["a"] == n_ else s["P"][-1] for s in L_], 0)
        ls = [s for s in L_ if s["line"]] + ([thru[n_]] if n_ in thru else [])
        ls = sorted(ls, key=lambda s: -s["L"])[:3]
        best = None
        for i in range(len(ls)):
            for j in range(i):
                if best is not None:   # 가장 긴 두 선의 교점이 마디다
                    break
                A = np.c_[ls[i]["d"], -ls[j]["d"]]
                if abs(np.linalg.det(A)) > 0.15:
                    t = np.linalg.solve(A, ls[j]["o"] - ls[i]["o"])
                    x = ls[i]["o"] + t[0] * ls[i]["d"]
                    if np.linalg.norm(x - p0) < 2.2 * w + 4 * u and (best is None or np.linalg.norm(x - p0) < np.linalg.norm(best - p0)):
                        best = x
        if best is None and ls:
            s = ls[0]
            best = s["o"] + ((p0 - s["o"]) @ s["d"]) * s["d"]
        pos[n_] = (best if best is not None else p0, len(L_) + (2 if n_ in thru else 0))
    H, W = m.shape
    for s in seg:
        A, B = pos[s["a"]][0], pos[s["b"]][0]
        if s["line"]:
            Q = np.array([s["o"] + ((A - s["o"]) @ s["d"]) * s["d"], s["o"] + ((B - s["o"]) @ s["d"]) * s["d"]])
            if pos[s["a"]][1] > 1:
                Q[0] = A
            if pos[s["b"]][1] > 1:
                Q[1] = B
        elif "ell" in s:
            s["Q"] = s["P"]
            continue
        elif "arc" in s:
            import figures
            cx, cy, a_, b_, th = s["arc"][:5]

            def par(p):
                X, Y = p[0] - cx, p[1] - cy
                return math.atan2((-X * math.sin(th) + Y * math.cos(th)) / b_, (X * math.cos(th) + Y * math.sin(th)) / a_)
            P = s["P"]
            tt = np.unwrap([par(p) for p in P[::max(1, len(P) // 40)]] + [par(P[-1])])
            Q = figures._arc_pts((cx, cy, a_, b_, th, tt[0], tt[-1]), 0.0, max(8, int(s["L"] / (3 * u + 1))))
            t = np.linspace(0, 1, len(Q))[:, None]
            Q = Q + (A - Q[0]) * np.clip(1 - 5 * t, 0, 1) + (B - Q[-1]) * np.clip(5 * t - 4, 0, 1)
        else:
            Q = _curve(_smooth(s["P"], max(2.0, 0.8 * w)), max(0.9, 0.22 * w), u)
            # 끝을 마디 자리로 부드럽게 옮긴다
            t = np.linspace(0, 1, len(Q))[:, None]
            Q = Q + (A - Q[0]) * np.clip(1 - 4 * t, 0, 1) + (B - Q[-1]) * np.clip(4 * t - 3, 0, 1)
        for e_, n_ in ((0, s["a"]), (-1, s["b"])):   # 열린 끝: 뼈대는 끝에서 굵기 반만큼 짧다 → 잉크가 있는 데까지
            if pos[n_][1] == 1 and n_[0] != "l" and len(Q) > 1:
                v = Q[e_] - Q[1 if e_ == 0 else -2 if len(Q) < 4 else -3]
                v = v / max(1e-6, np.linalg.norm(v))
                x = Q[e_].copy()
                for _ in range(int(1.5 * w) + 2):
                    y = x + v
                    if not (0 <= y[0] < W and 0 <= y[1] < H and m[int(y[1]), int(y[0])]):
                        break
                    x = y
                Q = Q.copy()
                Q[e_] = x + 0.5 * v * (np.linalg.norm(x - Q[e_]) > 0.5)
        s["Q"] = Q
    # 갈라지지 않는 마디로 이어진 조각들은 한 줄로(꺾은선 하나 = 선 하나)
    link = {}
    for n_, L_ in J.items():
        E = []
        for s in L_:
            if s["line"] or "ell" in s or s["a"] == s["b"]:
                continue
            Z = s["Q"] if s["a"] == n_ else s["Q"][::-1]
            r_ = np.linalg.norm(Z - Z[0], axis=1)
            j = int(np.argmax(r_ > 4 * w + 6 * u)) or len(Z) - 1
            E.append((s, (Z[j] - Z[0]) / max(1e-6, r_[j])))
        while len(E) >= 2:
            c, i, j = min((float(E[i][1] @ E[j][1]), i, j) for i in range(len(E)) for j in range(i))
            if c > -0.86:
                break
            link.setdefault(n_, []).append({id(E[i][0]), id(E[j][0])})
            E = [e for k_, e in enumerate(E) if k_ not in (i, j)]
    left, out = list(seg), []
    while left:
        s = left.pop(0)
        if "ell" in s:
            out.append(dict(P=s["P"], line=False, closed=True, w=w, ell=s["ell"]))
            continue
        Q, a, b, line = s["Q"], s["a"], s["b"], s["line"]
        la = lb = s   # 지금 이은 줄의 양 끝에 있는 조각

        def joins(n_, x, y):
            return pos[n_][1] == 2 or any(id(x) in p and id(y) in p for p in link.get(n_, ()))
        go = True
        while go and a != b:
            go = False
            for t in left:
                if "ell" in t:
                    continue
                for x, y, Z in ((t["a"], t["b"], t["Q"]), (t["b"], t["a"], t["Q"][::-1])):
                    if x == b and joins(b, lb, t):
                        Q, b, line, go, lb = np.vstack([Q, Z[1:]]), y, False, True, t
                    elif x == a and joins(a, la, t):
                        Q, a, line, go, la = np.vstack([Z[::-1][:-1], Q]), y, False, True, t
                    if go:
                        break
                if go:
                    left = [q for q in left if q is not t]
                    break
        closed = a == b and len(Q) > 3
        tips = []
        for e_, n_ in ((0, a), (-1, b)):   # 열린 끝의 화살촉
            if closed or pos[n_][1] != 1:
                continue
            j = min(len(Q) - 1, max(1, int(np.argmax(np.linalg.norm((Q if e_ == 0 else Q[::-1]) - Q[e_], axis=1) > 14 * u + 2 * w)) or len(Q) - 1))
            v = Q[e_] - (Q[j] if e_ == 0 else Q[::-1][j])
            v = v / max(1e-6, np.linalg.norm(v))
            h = head(m, Q[e_], v, w, u)
            if h is not None:
                nn = np.array([-v[1], v[0]]) * h[2] / 2
                tips.append(np.array([h[0] - nn, h[1], h[0] + nn]))
                Z = Q if e_ == -1 else Q[::-1]
                keep = (Z - h[0]) @ v < -0.5
                Z = np.vstack([Z[keep], (h[0] + 0.1 * (h[1] - h[0]))[None]]) if keep.any() else Z
                Q = Z if e_ == -1 else Z[::-1]
        out.append(dict(P=Q, line=line, closed=closed, w=w, tips=tips))
    # 축에 살짝 닿는 곡선(꼭짓점이 축 위에 있는 포물선)은 축과 겹친 동안 끊긴다 → 양쪽 끝이 서로를 향하면 매끈하게 잇는다
    while True:
        E = [(s, e_) for s in out if not s["line"] and not s["closed"] and "ell" not in s and len(s["P"]) > 4 for e_ in (0, -1)]

        def tan(s, e_):
            Z = s["P"] if e_ == 0 else s["P"][::-1]
            r_ = np.linalg.norm(Z - Z[0], axis=1)
            j = int(np.argmax(r_ > 5 * w + 8 * u)) or len(Z) - 1
            v = Z[0] - Z[j]
            return Z[0], v / max(1e-6, np.linalg.norm(v))
        best = None
        for i in range(len(E)):
            for j in range(i):
                if E[i][0] is E[j][0]:
                    continue
                (p, v), (q, x) = tan(*E[i]), tan(*E[j])
                d = float(np.linalg.norm(q - p))
                if not 2 < d < 60 * u + 4 * w or (q - p) @ v < 0.72 * d or (p - q) @ x < 0.72 * d:
                    continue
                t = np.linspace(0, 1, 12)[1:-1, None]
                Z = (1 - t) ** 3 * p + 3 * (1 - t) ** 2 * t * (p + v * 0.36 * d) + 3 * (1 - t) * t ** 2 * (q + x * 0.36 * d) + t ** 3 * q
                Z = p + (Z - p) if abs(v @ np.array([-(q - p)[1], (q - p)[0]])) > 0 else Z
                # 겹친 자리의 잉크 위를 지나게: 다리를 잉크 안으로 눌러 본다
                z = np.clip(np.floor(Z).astype(int), 0, (W - 1, H - 1))
                if ov[z[:, 1], z[:, 0]].mean() < 0.6:
                    Z = p + (q - p) * t
                    z = np.clip(np.floor(Z).astype(int), 0, (W - 1, H - 1))
                    if ov[z[:, 1], z[:, 0]].mean() < 0.8:
                        continue
                if best is None or d < best[0]:
                    best = (d, E[i], E[j], Z)
        if best is None:
            break
        _, (s, a), (t_, b), Z = best
        A = s["P"] if a == -1 else s["P"][::-1]
        B = t_["P"] if b == 0 else t_["P"][::-1]
        out = [x for x in out if x is not s and x is not t_] + [dict(P=np.vstack([A, Z, B]), line=False, closed=False, w=w, tips=s["tips"] + t_["tips"])]
    return w, out


def true_width(res, gray, ox, oy):
    """선마다 진짜 굵기를 잰다: 선을 가로질러 가장 어두운 곳과 바탕의 중간 밝기를 넘는 너비.
    어둠 마스크로 잰 굵기는 번진 가장자리까지 들어가 1.3배쯤 굵었다."""
    w, L = res
    H, W = gray.shape
    ws, ln = [], []
    for s in L:
        P = np.asarray(s["P"], np.float64)
        d = np.linalg.norm(np.diff(P, axis=0), axis=1)
        cum = np.r_[0, np.cumsum(d)]
        ln.append(cum[-1])
        ws.append(0.0)
        if cum[-1] < 4 * w:
            continue
        t = np.linspace(0.06, 0.94, 60) * cum[-1]
        X, Y = np.interp(t, cum, P[:, 0]), np.interp(t, cum, P[:, 1])
        i = np.clip(np.searchsorted(cum, t) - 1, 0, len(d) - 1)
        D = np.diff(P, axis=0)[i] / np.maximum(1e-6, d[i])[:, None]
        off = np.arange(-(1.2 * w + 4), 1.2 * w + 4.1, 0.25)
        g = cv2.remap(gray, (X[:, None] - off * D[:, 1:2] + ox - 0.5).astype(np.float32), (Y[:, None] + off * D[:, :1] + oy - 0.5).astype(np.float32),
                      cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
        c, r = len(off) // 2, max(1, int(w / 2 / 0.25))
        got = []
        for q in g:
            k = c - r + int(np.argmin(q[c - r:c + r + 1]))
            tot = 0.0
            for side in (q[k::-1], q[k:]):
                hi = float(side.max())
                over = np.nonzero(side > 0.5 * (hi + q[k]))[0]
                if hi - q[k] < 40 or not len(over):
                    tot = -99
                    break
                j = int(over[0])
                tot += (j - (side[j] - 0.5 * (hi + q[k])) / max(1e-3, side[j] - side[j - 1])) * 0.25
            if tot > 0:
                got.append(tot)
        if len(got) >= 12:
            ws[-1] = float(np.median(got))
    ok = [k for k in range(len(L)) if ws[k] > 0]
    if not ok:
        return
    o = sorted(ok, key=lambda k: ws[k])
    main = ws[o[int(np.searchsorted(np.cumsum([ln[k] for k in o]), 0.5 * sum(ln[k] for k in o)))]]
    for k, s in enumerate(L):   # 비슷한 것은 한 굵기로
        s["w"] = float(np.clip(main if ws[k] <= 0 or abs(ws[k] - main) < 0.15 * main + 0.3 else ws[k], 0.45 * w, 1.1 * w))


def elements(res, ox, oy, bgr, color=None):
    """vectorize 결과 → 요소들. color(점들)를 주면 선마다 그 자리의 색으로"""
    w0, L = res
    out = []
    for s in L:
        w = s.get("w", w0)
        if color is not None:
            bgr = color(s["P"])
        for t in s.get("tips", ()):
            t = t + (ox, oy)
            out.append(dict(type="path", subpaths=[[tuple(map(float, t[0]))] + [("L", tuple(map(float, p))) for p in t[1:]]], bgr=bgr))
        P = s["P"] + (ox, oy)
        if s.get("ell"):
            e = s["ell"]
            out.append(dict(type="ellipse", cx=e["cx"] + ox, cy=e["cy"] + oy, rx=e["rx"], ry=e["ry"], angle=e["angle"], sw=round(max(1.0, w), 2), stroke=1, bgr=bgr))
            continue
        if s["line"]:
            out.append(dict(type="line", x1=float(P[0][0]), y1=float(P[0][1]), x2=float(P[-1][0]), y2=float(P[-1][1]), sw=round(max(1.0, w), 2), stroke=1, bgr=bgr))
        else:
            out.append(dict(type="path", subpaths=band(P, max(1.0, w), s["closed"]), bgr=bgr))
    return out


def _agree(els, m, ox, oy, S, slack=3):
    R = np.zeros(m.shape, np.uint8)
    for e in els:
        R = np.maximum(R, S.shape_mask(e, m.shape, ox, oy))
    R = R > 110
    k = np.ones((slack, slack), np.uint8)
    if not R.any():
        return 0.0
    return min((R & (cv2.dilate(m.astype(np.uint8), k) > 0)).sum() / R.sum(), (m & (cv2.dilate(R.astype(np.uint8), k) > 0)).sum() / max(1, m.sum()))


def _ink_color(px):
    lum = px.astype(np.float32) @ np.float32([0.114, 0.587, 0.299])
    c = np.median(px[lum <= np.percentile(lum, 35)], 0)
    return np.uint8([0, 0, 0]) if float(np.ptp(c)) < 45 and fills._lum(c) < 140 else c.astype(np.uint8)


def _shed(res, q):
    """닫힌 도형(별, 말풍선)에 옆 글자의 획이 닿아 한 덩어리가 된 것: 도형의 둘레만 남기고 글자 획은 놓아준다 → (결과, 남긴 잉크)"""
    w, L = res
    ln = [float(np.linalg.norm(np.diff(s["P"], axis=0), axis=1).sum()) for s in L]
    tot, keep = sum(ln), [i for i, s in enumerate(L) if not s.get("ell")]
    if len(keep) < 3 or len(keep) != len(L):
        return res, q
    key = lambda p: (int(round(p[0])), int(round(p[1])))
    small = [i for i in keep if ln[i] < 0.1 * tot]
    main = [i for i in keep if i not in small]
    deg = {}
    for i in main:
        for p in (key(L[i]["P"][0]), key(L[i]["P"][-1])):
            deg[p] = deg.get(p, 0) + 1
    if not small or not main or sum(ln[i] for i in main) < 0.85 * tot or any(v != 2 for v in deg.values()):
        return res, q
    P, left = L[main[0]]["P"], [L[i]["P"] for i in main[1:]]
    while left:
        j = next((j for j, R in enumerate(left) if key(P[-1]) in (key(R[0]), key(R[-1]))), None)
        if j is None:
            return res, q
        R = left.pop(j)
        P = np.vstack([P, (R if key(R[0]) == key(P[-1]) else R[::-1])[1:]])
    if key(P[0]) != key(P[-1]):
        return res, q
    a, b = np.zeros(q.shape, np.uint8), np.zeros(q.shape, np.uint8)
    cv2.polylines(a, [np.round(P - 0.5).astype(np.int32)], True, 1, int(round(w)) + 3)
    for i in small:
        cv2.polylines(b, [np.round(L[i]["P"] - 0.5).astype(np.int32)], False, 1, int(round(w)) + 5)
    return (w, [dict(P=P, line=False, closed=True, w=w, tips=[])]), q & ~((b > 0) & (a == 0))


def _through(L, q, w):
    """다른 색 선이 위를 지나 끊긴 곧은 선들을 하나로: 한 줄 위에 있고, 끊긴 사이가 모두 잉크(q)일 때"""
    q = cv2.dilate(q.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    H, W = q.shape
    while True:
        ls = [s for s in L if s["line"] and np.linalg.norm(s["P"][-1] - s["P"][0]) > 2 * w]
        for i in range(len(ls)):
            for j in range(i):
                a, b = sorted((ls[i], ls[j]), key=lambda s: -np.linalg.norm(s["P"][-1] - s["P"][0]))
                A, B = a["P"], b["P"]
                n = np.linalg.norm(A[-1] - A[0])
                d = (A[-1] - A[0]) / n
                t, off = (B - A[0]) @ d, (B - A[0]) @ np.array([-d[1], d[0]])
                if np.abs(off).max() > 0.7 * w + 1:
                    continue
                g0, g1 = (n, t.min()) if t.min() > n / 2 else (t.max(), 0.0)          # 끊긴 사이
                if g1 - g0 > 0.5 * n or g1 < g0 - 3 * w:
                    continue
                z = np.clip((A[0] + d * np.linspace(g0, max(g0, g1), 30)[:, None]).astype(int), 0, (W - 1, H - 1))
                if q[z[:, 1], z[:, 0]].mean() < 0.95:
                    continue
                P = np.array([A[0] + d * min(0.0, t.min()), A[0] + d * max(n, t.max())])
                for ax in (0, 1):
                    if abs(d[1 - ax]) < 0.022:
                        P[:, 1 - ax] = P[:, 1 - ax].mean()
                L = [s for s in L if s is not a and s is not b] + [dict(a, P=P, tips=a["tips"] + b["tips"])]
                break
            else:
                continue
            break
        else:
            return L


def _by_color(q, crop, u):
    """색이 다른 선이 겹친 그림(검은 축을 비스듬히 지나는 빨간 곡선): 색마다 따로 읽고, 밑으로 지나간 선은 이어 준다(1057).
    → ((굵기, 줄들), 남긴 잉크) 또는 None(한 가지 색이거나 가를 수 없음)"""
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).astype(np.float32)
    a, b = lab[..., 1] - 128, lab[..., 2] - 128
    c = np.hypot(a, b)
    n = int(q.sum())
    left, parts = q & (c > 22), []
    if not 0.08 * n < left.sum() < 0.94 * n:
        return None
    hue = np.degrees(np.arctan2(b, a))
    for _ in range(3):
        if left.sum() < 0.06 * n:
            break
        h = np.histogram(hue[left], 36, (-180, 180))[0]
        h0 = -175 + 10 * int(np.argmax(h + np.roll(h, 1) + np.roll(h, -1)))
        g = left & (np.abs((hue - h0 + 180) % 360 - 180) < 40)
        left &= ~g
        if g.sum() > 0.06 * n:
            parts.append(cv2.morphologyEx(g.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) > 0)
    if not parts:
        return None
    col = np.any(parts, axis=0)
    parts.append(q & ~(cv2.dilate(col.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & (c < 22))
    out, keep, w0 = [], np.zeros_like(q), []
    for k, g in enumerate(parts):
        n_, cc, st, _ = cv2.connectedComponentsWithStats(g.astype(np.uint8), 8)
        ok = np.zeros(n_, bool)
        big = [i for i in range(1, n_) if max(st[i][2], st[i][3]) >= 34 * u]
        ok[big] = True
        if k == len(parts) - 1:          # 다른 색 선에 잘린 짧은 토막도 살린다: 긴 선의 연장 위에 있는 것만. 글자('O', '²')는 놓아준다
            for i in range(1, n_):
                x, y, w, h, ar = st[i]
                if not ok[i] and min(w, h) <= 6 * u and max(w, h) >= 2.5 * min(w, h):
                    ok[i] = any((w < h and abs(st[j][0] + st[j][2] / 2 - x - w / 2) < 4 * u and st[j][2] <= 8 * u) or
                                (h < w and abs(st[j][1] + st[j][3] / 2 - y - h / 2) < 4 * u) for j in big)
        g = ok[cc]
        if g.sum() < 0.03 * n:
            continue
        r = vectorize(g, u, over=q)
        if not r:
            return None
        L = _through(r[1], q, r[0])
        for s in L:
            s["w"] = s.get("w", r[0])
        out += L
        w0.append((int(g.sum()), r[0]))
        keep |= g
    if len(w0) < 2 or keep.sum() < 0.6 * n:
        return None
    edge = cv2.dilate(keep.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    return (max(w0)[1], out[::-1]), q & edge          # 색 선이 검은 선 위에 놓이게


def _fills(q, crop, sw, u, S, x, y):
    """선들이 에워싼 자리가 고르게 옅은 색이면 그 색 면(정적분 넓이의 회색 칠) → (요소들, 칠한 자리 마스크).
    선 그림을 먼저 떼어 내면 옅은 면은 테두리를 잃고 종이에 묻히므로 여기서 함께 읽는다."""
    h, w = q.shape
    wall = np.pad(cv2.dilate(q.astype(np.uint8), np.ones((3, 3), np.uint8)), 1)
    n, cc, st, _ = cv2.connectedComponentsWithStats(1 - wall, 4)
    lab = S.to_lab(crop).astype(np.float32)
    out = cc[1:-1, 1:-1] == cc[0, 0]
    if out.sum() < 50:
        return [], None
    paper = np.median(lab[out], 0)
    els, mask, k = [], None, int(round(sw / 2)) + 1
    for i in range(1, n):
        if i == cc[0, 0] or st[i, 4] < (16 * u) ** 2 or cc[0, 0] == 0:
            continue
        r = cc[1:-1, 1:-1] == i
        core = cv2.erode(r.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        if core.sum() < 60:
            continue
        c = np.median(lab[core], 0)
        d = np.linalg.norm(lab[core] - c, axis=1)
        if np.linalg.norm(c - paper) < 2.5 or (d < 6).mean() < 0.7:
            continue
        ys, xs = np.nonzero(core)   # 네 쪽이 고른가(그림자처럼 한쪽만 어두운 것이 아닌가)
        mx, my = np.median(xs), np.median(ys)
        if max(np.linalg.norm(np.median(lab[ys[s_], xs[s_]], 0) - c) for s_ in (xs < mx, xs >= mx, ys < my, ys >= my) if s_.any()) > 4:
            continue
        big = np.pad(r.astype(np.uint8), k + 2)
        big = cv2.dilate(big, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1,) * 2))   # 선 가운데까지
        subs = S.trace_mask(big, tol=0.6)
        if not subs:
            continue
        o = np.float64([x - k - 2, y - k - 2])
        mv = lambda p: tuple(np.asarray(p, np.float64) + o)
        els.append(dict(type="path", bgr=S.lab_to_bgr(c),
                        subpaths=[[mv(sp[0])] + [(g[0],) + tuple(mv(p) for p in g[1:]) for g in sp[1:]] for sp in subs]))
        z = cv2.dilate(r.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        z &= (np.linalg.norm(lab - c, axis=2) < 14) | ~core & (lab[..., 0] > c[0] - 14)     # 면 위의 글자는 남겨 둔다
        mask = z if mask is None else mask | z
    return els, mask


def _square(q, P, u, rx, sw):
    """상자 선 마스크 q의 모서리가 각졌나: 두 변을 모서리까지 늘려 만나는 자리에 잉크가 있으면 각진 것이다(셋 이상)"""
    lo, hi, k, n = P.min(0), P.max(0), int(max(18 * u, 1.3 * rx + 4)), 0
    for sx, sy in ((1, 1), (-1, 1), (1, -1), (-1, -1)):
        cx, cy = lo[0] if sx > 0 else hi[0], lo[1] if sy > 0 else hi[1]
        m = int(4 * u) + 3
        xs = (np.arange(-m, k) * sx + int(round(cx))).clip(0, q.shape[1] - 1)
        ys = (np.arange(-m, k) * sy + int(round(cy))).clip(0, q.shape[0] - 1)
        R = q[np.ix_(ys, xs)] > 0
        far = slice(m + 2 * k // 3 - m // 2, None)
        c, r_ = R[far].mean(0), R[:, far].mean(1)
        if c.max() < 0.6 or r_.max() < 0.6:
            continue
        x, y = int(np.median(np.flatnonzero(c > 0.6 * c.max()))), int(np.median(np.flatnonzero(r_ > 0.6 * r_.max())))
        n += bool(R[max(0, y - 1):y + 2, max(0, x - 1):x + 2].any())
    return n >= 3


def graphs(flat, u, S, log=lambda *_: None, rounds=None):
    """그래프처럼 이어진 큰 선 그림을 선 찾기보다 먼저 떼어 낸다 → (묶음들, 비운 그림, 자리 마스크).
    가로·세로 선만으로 된 것(표, 상자)은 표를 읽는 단계에 맡긴다."""
    gray = cv2.cvtColor(flat, cv2.COLOR_BGR2GRAY)
    H, W = gray.shape
    paper = float(np.percentile(gray, 90))
    ink = (gray < paper - 70).astype(np.uint8)
    r = int(round(4.5 * u)) + 2
    thick = cv2.dilate(cv2.erode(ink, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2)), np.ones((2 * r + 5,) * 2, np.uint8))
    # 꺾은선그래프의 점(●): 작고 둥근 덩어리는 선의 일부로 두고 나중에 점으로 그린다
    k1 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * max(2, int(round(3 * u))) + 3,) * 2)
    blob = cv2.morphologyEx(ink, cv2.MORPH_OPEN, k1)
    nb, cb, sb, ceb = cv2.connectedComponentsWithStats(blob, 8)
    dots, dotm = [], np.zeros_like(ink)
    for i in range(1, nb):
        bx, by, bw, bh, ba = [int(v) for v in sb[i]]
        if max(bw, bh) <= 30 * u + 2 and max(bw, bh) <= 1.25 * min(bw, bh) + 1 and 0.7 * bw * bh <= ba <= 0.9 * bw * bh:
            dots.append((ceb[i][0] + 0.5, ceb[i][1] + 0.5, math.sqrt(ba / math.pi), by, bx, bh, bw))
            q = cb[by:by + bh, bx:bx + bw] == i
            dotm[by:by + bh, bx:bx + bw][q] = 1
    dotm = cv2.dilate(dotm, np.ones((2 * r + 9,) * 2, np.uint8)) & ink
    m = ink & np.maximum(1 - thick, dotm)
    n, cc, st, _ = cv2.connectedComponentsWithStats(m, 8)
    figs, out, touched = [], flat, None
    for i in range(1, n):
        x, y, w, h, a = [int(v) for v in st[i]]
        if max(w, h) < 95 * u or min(w, h) < 28 * u or a > 0.12 * w * h or a < 1.2 * (w + h) * 0.6:
            continue
        q = cc[y:y + h, x:x + w] == i
        try:
            sk_ = cv2.dilate(dotm[y:y + h, x:x + w], np.ones((3, 3), np.uint8)) > 0
            two = _by_color(q, flat[y:y + h, x:x + w], u)
            if two is not None and _agree(elements(two[0], x, y, (0, 0, 0)), two[1], x, y, S) > 0.93:
                res, q = two
            else:
                two, res = None, vectorize(q, u, skip=sk_ if sk_.any() else None)
        except Exception as e:
            log(f"    (선 그림 읽기 실패: {type(e).__name__}: {str(e)[:60]})")
            continue
        if not res or res[0] > 9 * u + 1 or len(res[1]) > 30:
            continue
        if two is None:
            res, q = _shed(res, q)
        tot = slant = short = 0.0
        for s in res[1]:
            d = np.diff(s["P"], axis=0)
            ln = np.linalg.norm(d, axis=1)
            tot += ln.sum()
            slant += ln[np.minimum(np.abs(d[:, 0].copy()), np.abs(d[:, 1].copy())) > 0.06 * ln].sum()
            if ln.sum() < 14 * u:
                short += 1
        if rounds is not None and len(res[1]) == 1 and res[1][0]["closed"] and not res[1][0].get("ell") and slant < 0.3 * tot and min(w, h) > 24 * u:
            P = res[1][0]["P"]   # 모서리가 둥근 상자: 넓이가 네모보다 모자란 만큼이 모서리 넷이다
            lo, hi = P.min(0), P.max(0)
            ar = 0.5 * abs(float(np.sum(P[:, 0] * np.roll(P[:, 1], -1) - P[:, 1] * np.roll(P[:, 0], -1))))
            rx = math.sqrt(max(0.0, float(np.prod(hi - lo)) - ar) / (4 - math.pi))
            e = dict(type="rect", x=float(lo[0]) + x, y=float(lo[1]) + y, w=float(hi[0] - lo[0]), h=float(hi[1] - lo[1]), rx=rx, sw=res[0], stroke=1, bgr=None)
            # 변이 살짝 휘면 넓이로 잰 반지름이 크게 나온다 → 몇 가지로 그려 보고 가장 잘 겹치는 것
            best = max((_agree([dict(e, rx=rx * k)], q, x, y, S, 5), rx * k) for k in (0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1))
            e["rx"] = rx = best[1]
            if _square(q, P, u, rx, res[0]):              # 변이 살짝 휜 각진 상자(1060)
                continue
            if 3 * u + 1 < rx < 0.45 * min(w, h) and _agree([e], q, x, y, S, 9) > 0.93:
                rounds.append((e, q, x, y))
                continue
        if slant < 0.15 * tot or slant < 60 * u or tot / max(1, len(res[1])) < 45 * u or short > 0.6 * len(res[1]):
            continue
        # 매끈함: 손글씨는 다시 그린 곡선이 자주 휜다. 곡선은 넉넉히 길고 완만해야 한다
        turn = 0.0
        for s in res[1]:
            if not s["line"] and not s.get("ell"):
                d = np.diff(s["P"], axis=0)
                an = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
                turn += float(np.abs(np.diff(an)).sum())
        if turn > 2 * np.pi * (1.5 + tot / (260 * u)):
            continue
        bgr = _ink_color(flat[y:y + h, x:x + w][q])
        crop = flat[y:y + h, x:x + w]

        def color(P):
            t = np.linspace(0.18, 0.82, 40) * (len(P) - 1) if two is not None and len(P) == 2 else np.linspace(0, len(P) - 1, 40)      # 끝에 닿은 점·축의 색이 섞이지 않게
            i_ = np.minimum(t.astype(int), len(P) - 2)
            p = P[i_] + (P[i_ + 1] - P[i_]) * (t - i_)[:, None]
            p = np.clip(np.floor(p).astype(int), 0, (w - 1, h - 1))
            px = crop[p[:, 1], p[:, 0]]
            return _ink_color(px) if len(px) else bgr
        res = (res[0], [s for s in res[1] if np.linalg.norm(np.diff(s["P"], axis=0), axis=1).sum() > 0.6 * res[0]])
        true_width(res, gray, x, y)
        els = elements(res, x, y, bgr, color)
        for dx_, dy_, dr, by, bx, bh, bw in dots:
            if x <= dx_ < x + w and y <= dy_ < y + h and q[int(dy_) - y, int(dx_) - x]:
                # 선보다 뚜렷이 굵고, 둘레가 비어 있고(선이 지나는 곳만 빼고), 화살촉이 아닌 것만 점이다
                a_ = np.linspace(0, 2 * np.pi, 48, endpoint=False)
                rx_, ry_ = np.clip((dx_ - x + 1.35 * dr * np.cos(a_)).astype(int), 0, w - 1), np.clip((dy_ - y + 1.35 * dr * np.sin(a_)).astype(int), 0, h - 1)
                if dr < 0.95 * res[0] + 1 or q[ry_, rx_].mean() > 0.45 or any(np.linalg.norm(t.mean(0) - (dx_ - x, dy_ - y)) < 1.6 * dr + 4 for s in res[1] for t in s.get("tips", ())):
                    continue
                els.append(dict(type="ellipse", cx=float(dx_), cy=float(dy_), rx=float(dr), ry=float(dr),
                                bgr=_ink_color(flat[by:by + bh, bx:bx + bw].reshape(-1, 3))))
        ag = _agree(els, q, x, y, S)
        if ag < (0.8 if any(s.get("ell") for s in res[1]) else 0.93):
            continue
        try:
            tint, area = _fills(q, crop, res[0], u, S, x, y)
        except Exception as e:
            log(f"    (선 그림 속 칠 읽기 실패: {type(e).__name__}: {str(e)[:60]})")
            tint, area = [], None
        figs.append(dict(type="group", items=tint + els, _fig=True, _box=(x, y, x + w, y + h)))
        if touched is None:
            out, touched = flat.copy(), np.zeros((H, W), bool)
        z = cv2.dilate(q.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        Y0, X0 = max(0, y - 3), max(0, x - 3)
        big = np.zeros((min(H, y + h + 3) - Y0, min(W, x + w + 3) - X0), np.uint8)
        big[y - Y0:y - Y0 + h, x - X0:x - X0 + w] = q
        z = cv2.dilate(big, np.ones((7, 7), np.uint8)) > 0
        sub = out[Y0:Y0 + z.shape[0], X0:X0 + z.shape[1]]
        sub[:] = _nearest(sub, z) if not z.all() else 255
        touched[Y0:Y0 + z.shape[0], X0:X0 + z.shape[1]] |= z
        if area is not None:
            out[y:y + h, x:x + w][area] = 255
            touched[y:y + h, x:x + w] |= area
    return figs, out, touched


def dashed_ellipse(flat, u):
    """점선으로 그린 원·타원(공전 궤도): 흩어진 가는 토막들이 한 타원 위에 있으면 그 타원을 따라 토막을 새로 그린다.
    글자 읽기 전에 해서 토막이 글줄(___, -)로 읽히지 않게 한다. 돌려주는 값: (묶음들, 토막을 지운 그림, 지운 자리)"""
    import figures
    g_ = cv2.cvtColor(flat, cv2.COLOR_BGR2GRAY)
    ink = (g_ < np.percentile(g_[::4, ::4], 90) - 45).astype(np.uint8)
    n_, cc, st, _ = cv2.connectedComponentsWithStats(ink, 8)
    C = []
    ext = np.hypot(st[:, 2], st[:, 3])
    for i in np.nonzero((ext >= 9 * u) & (ext <= 70 * u) & (st[:, 4] < 7 * u * ext) & (st[:, 4] > 0.8 * ext))[0]:
        if i == 0:
            continue
        x, y, w, h = [int(v) for v in st[i][:4]]
        yy, xx = np.nonzero(cc[y:y + h, x:x + w] == i)
        P = np.stack([xx + x + 0.5, yy + y + 0.5], 1).astype(np.float32)
        ev, vec = np.linalg.eigh(np.cov(P.T))
        if ev[0] < 0.1 * ev[1]:   # 가늘고 긴 토막만(글자 획은 대부분 꺾여 있다). 번진 인쇄의 짧은 토막은 통통하다(1061)
            C.append((dict(i=i, d=vec[:, 1], n=float(ext[i]), bgr=np.median(flat[yy + y, xx + x], 0)), P.mean(0), P))
    if len(C) < 12:
        return [], flat, None

    def near(e, M, Dv, tol):
        """타원 위에 있고 방향도 타원의 접선과 같은 토막들"""
        on = np.abs(fills._sd(e, M)) < tol
        c_, s_ = math.cos(math.radians(e["angle"])), math.sin(math.radians(e["angle"]))
        q_ = (M - (e["cx"], e["cy"])) @ np.array([[c_, -s_], [s_, c_]])
        nr = q_ / np.array([e["rx"] ** 2, e["ry"] ** 2]) @ np.array([[c_, s_], [-s_, c_]])
        nr /= np.linalg.norm(nr, axis=1, keepdims=True) + 1e-9
        return on & (np.abs((nr * Dv).sum(1)) < 0.27)
    gray = g_
    H, W = gray.shape
    out, mask = [], None

    def chained():
        """제 방향으로 비슷한 토막이 이어지는 것만(1061): 글자 획 수백 개 사이에서는 궤도의 토막 여섯 개를 우연히 뽑을 수 없다"""
        M_, n_ = np.array([c[1] for c in C], np.float32), np.array([c[0]["n"] for c in C])
        D_ = np.array([c[0]["d"] for c in C])
        V_ = M_[None] - M_[:, None]
        r_ = np.hypot(V_[..., 0], V_[..., 1]) + 1e-6
        al = np.abs((V_ * D_[:, None]).sum(2)) / r_ > 0.93
        ok = al & (np.abs(D_ @ D_.T) > 0.92) & (r_ < 3.4 * n_[:, None]) & (r_ > 0.9 * n_[:, None]) & (np.abs(np.log(n_[None] / n_[:, None])) < 0.45)
        return ok.sum(1) >= 2
    for _ in range(4):
        if len(C) < 12:
            break
        # 색이 비슷한 토막끼리(밝은 토막·검은 토막)
        hue = np.array([float(np.ptp(np.asarray(e["bgr"], np.float32))) > 50 for e, _, _ in C])
        best, link = None, chained()
        for h in (False, True):
            idx = np.nonzero((hue == h) & link)[0]
            if len(idx) < 12:
                continue
            M = np.array([C[i][1] for i in idx], np.float32)
            Dv = np.array([C[i][0]["d"] for i in idx])
            rng = np.random.default_rng(3)
            for t in range(400):
                q = rng.choice(len(M), 6, replace=False)
                try:
                    (cx, cy), (a, b), ang = cv2.fitEllipse(M[q].reshape(-1, 1, 2))
                except cv2.error:
                    continue
                if not (40 * u < min(a, b) and max(a, b) < 1.5 * W and max(a, b) < 8 * min(a, b)):
                    continue
                e_ = dict(type="ellipse", cx=cx, cy=cy, rx=a / 2, ry=b / 2, angle=ang)
                on = near(e_, M, Dv, 3 * u + 1)
                if on.sum() >= 12 and (best is None or on.sum() > best[0]):
                    best = (int(on.sum()), idx[on])
        if best is None:
            break
        idx, on, M = best[1], None, np.array([c[1] for c in C], np.float32)
        Dv = np.array([c[0]["d"] for c in C])
        for t in range(4):   # 찾은 토막으로 타원을 다시 재고, 거기에 맞는 토막을 더 모은다
            (cx, cy), (a, b), ang = cv2.fitEllipse(np.vstack([C[i][2] for i in idx]).astype(np.float32).reshape(-1, 1, 2))
            on = np.nonzero(near(dict(type="ellipse", cx=cx, cy=cy, rx=a / 2, ry=b / 2, angle=ang), M, Dv, 4 * u + 1))[0]
            if len(on) < 12:
                break
            idx = on
        best = (len(idx), idx)
        P = np.vstack([C[i][2] for i in best[1]]).astype(np.float32)
        (cx, cy), (a, b), ang = cv2.fitEllipse(P.reshape(-1, 1, 2))
        a, b, th = a / 2, b / 2, math.radians(ang)
        if abs(ang % 90) < 2.5 or abs(ang % 90) > 87.5:
            th = math.radians(90 * round(ang / 90))
        n = int(2 * math.pi * max(a, b))
        t = np.linspace(0, 2 * np.pi, n, endpoint=False)
        E = figures._arc_pts((cx, cy, a, b, th, 0.0, 2 * np.pi * (1 - 1 / n)), 0.0, 0)
        p, q = a * np.cos(t), b * np.sin(t)
        X, Y = cx + p * math.cos(th) - q * math.sin(th), cy + p * math.sin(th) + q * math.cos(th)
        nx, ny = np.cos(t) / a, np.sin(t) / b
        nl = np.hypot(nx, ny)
        nx, ny = (nx * math.cos(th) - ny * math.sin(th)) / nl, (nx * math.sin(th) + ny * math.cos(th)) / nl
        off = np.arange(-4 * u - 1, 4 * u + 1.1, 0.5)
        g = np.vstack([cv2.remap(gray, (X[j:j + 8000, None] + off * nx[j:j + 8000, None]).astype(np.float32) - 0.5, (Y[j:j + 8000, None] + off * ny[j:j + 8000, None]).astype(np.float32) - 0.5,
                                 cv2.INTER_LINEAR, borderValue=255) for j in range(0, n, 8000)]).astype(np.float32)   # 한 번에 32767줄까지만 된다
        lo = g.min(1)
        ink = float(np.percentile(lo[lo < 200], 30)) if (lo < 200).sum() > 30 else 0.0
        on = lo < 0.5 * (ink + 250)
        runs, i = [], 0
        s0 = int(np.argmin(on))
        on2 = np.roll(on, -s0)
        while i < n:
            if on2[i]:
                k = i
                while k + 1 < n and (on2[k + 1] or k + 2 < n and on2[k + 2]):
                    k += 1
                runs.append((i, k))
                i = k + 1
            else:
                i += 1
        ln = [k - i for i, k in runs]
        used = [C[i] for i in best[1]]
        C = [c for i, c in enumerate(C) if i not in set(best[1].tolist())]
        if len(runs) < 12 or not 0.2 < on.mean() < 0.9:
            continue
        med = float(np.median(ln))
        gap = np.diff([i for i, _ in runs])
        # 글자 획 몇 개가 우연히 타원에 걸린 것이 아닌가: 토막 길이와 간격이 고르고, 빙 둘러 있어야 한다
        ul = np.array([e["n"] for e, _, _ in used])
        oct_ = np.histogram(np.arctan2(*(np.array([m for _, m, _ in used]) - (cx, cy)).T), 8, (-np.pi, np.pi))[0]
        if (np.abs(ul - np.median(ul)) < 0.35 * np.median(ul)).mean() < 0.7 or (oct_ > 0).sum() < 6 or \
                (np.abs(gap - np.median(gap)) < 0.4 * np.median(gap)).mean() < 0.6:
            continue
        half = 0.5 * (lo + 250)[:, None]
        sw = float(np.median(((g < half).sum(1) * 0.5)[on]))
        px = flat[np.clip(Y[on].astype(int), 0, H - 1), np.clip(X[on].astype(int), 0, W - 1)]
        c = np.median(px[np.argsort(px.sum(1))[:max(5, len(px) // 2)]], 0).astype(np.uint8)
        its = []
        mask = np.zeros((H, W), bool) if mask is None else mask
        for i, k in runs:
            if k - i < 0.35 * med or k - i > 2.2 * med:   # 지나가는 다른 획(글자, 행성)
                continue
            t0, t1 = 2 * np.pi * (i + s0) / n, 2 * np.pi * (k + s0) / n
            its.append(dict(type="path", subpaths=band(figures._arc_pts((cx, cy, a, b, th, t0, t1), 0.0, 8), max(1.0, sw)), bgr=c, arc=True))
        if len(its) < 10:
            continue
        ids = [e["i"] for e, _, _ in used]
        mask |= np.isin(cc, ids)
        out.append(dict(type="group", items=its, _fig=True))
    if not out:
        return [], flat, None
    mask = cv2.dilate(mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    flat = flat.copy()
    flat[mask] = 255
    return out, flat, mask


def tidy(lists, flat, u, S):
    """번진 잉크의 윤곽으로 남은 외톨이 획(햇살, 축, 화살대)을 깨끗한 선으로 바꾼다. 바꾼 수를 돌려준다."""
    n = 0

    def one(e):
        if e.get("type") != "path" or e.get("arc") or e.get("stroke") is not None:
            return None
        P = fills._pts(e, S)
        if P is None or not len(P):
            return None
        x0, y0 = np.floor(P.min(0)).astype(int) - 2
        x1, y1 = np.ceil(P.max(0)).astype(int) + 2
        w, h = x1 - x0, y1 - y0
        if math.hypot(w, h) < 16 * u or max(w, h) > 900 * u or w * h > 9e5:
            return None
        m = S.shape_mask(e, (h, w), x0, y0) > 110
        a = int(m.sum())
        if a < 20 or a > 0.75 * w * h and min(w, h) > 12 * u:
            return None
        res = vectorize(m, u)
        if not res or len(res[1]) != 1:
            return None
        s = res[1][0]
        L = float(np.linalg.norm(np.diff(s["P"], axis=0), axis=1).sum())
        if L < 3.2 * res[0] or res[0] > 10 * u + 1:
            return None
        els = elements(res, x0, y0, e["bgr"])
        # 화살표는 몸통과 촉 두 요소다: 첫째 것만 돌려주어 굽은 화살표의 몸통이 사라졌다(1060)
        return els if _agree(els, m, x0, y0, S) >= (0.86 if s["line"] or s.get("ell") else 0.93) else None
    for L in lists:
        for k, e in enumerate(L):
            its = e["items"] if e["type"] == "group" and not e.get("_fig") and not e.get("table") else None
            if its is not None:
                for j in range(len(its) - 1, -1, -1):
                    r = one(its[j])
                    if r is not None:
                        its[j:j + 1] = r
                        n += 1
            elif e["type"] == "path":
                r = one(e)
                if r is not None:
                    L[k] = r[0] if len(r) == 1 else dict(type="group", items=r)
                    n += 1
    return n
