"""펴기 모델(UVDoc)로 사진에서 종이를 찾아 바로 편다: 휜 책·구겨진 종이·진한 제목 띠처럼 색 하나로는 종이를 가를 수 없는 사진.
모델은 종이가 화면을 거의 채울 때 정확하다 → 시작 자리 몇 군데에서 짚어 보고, 짚은 곳으로 다시 잘라 한 번 더 짚는다.
네 변을 따라 안쪽과 바깥쪽이 얼마나 뚜렷이 갈리는지로 믿을 만한지 정한다."""
import math

import cv2
import numpy as np

import crumple


def _lab(img, side=640):
    k = side / float(max(img.shape[:2]))
    sm = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(cv2.GaussianBlur(sm, (0, 0), 1.2).astype(np.float32) / 255, cv2.COLOR_BGR2LAB), k


def border(G):
    """격자(px, 45x31x2)의 네 변: 위(왼→오), 오른쪽(위→아래), 아래(오→왼), 왼쪽(아래→위)"""
    return [G[0], G[:, -1], G[-1, ::-1], G[::-1, 0]]


def edge_score(lab, k, G, reach=(0.010, 0.022), sides=None):
    """변마다: 바로 안쪽과 바로 바깥쪽의 색이 갈리는 점의 몫 [위, 오른쪽, 아래, 왼쪽]. 사진 밖으로 나간 점은 뺀다"""
    H, W = lab.shape[:2]
    es = [np.asarray(e) * k for e in (sides or border(G))]
    D = math.hypot(*np.ptp(np.concatenate(es), axis=0))
    out = []
    for e in es:
        s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(e, axis=0), axis=1))])
        t = np.linspace(0.04, 0.96, 48) * s[-1]
        p = np.stack([np.interp(t, s, e[:, i]) for i in (0, 1)], 1)
        d = np.gradient(p, axis=0)
        n = np.stack([d[:, 1], -d[:, 0].copy()], 1) / np.maximum(1e-6, np.linalg.norm(d, axis=1))[:, None]   # 바깥쪽
        ok = np.zeros(48)
        see = np.zeros(48, bool)
        best = np.zeros(48)
        for r in reach:                                # 가는 어긋남은 봐준다
            a, b = p - n * r * D, p + n * r * D
            see |= (b[:, 0] >= 0) & (b[:, 1] >= 0) & (b[:, 0] < W - 1) & (b[:, 1] < H - 1)
            S = lambda q: cv2.remap(lab, q[None, :, 0].astype(np.float32), q[None, :, 1].astype(np.float32), cv2.INTER_LINEAR,
                                    borderMode=cv2.BORDER_REPLICATE)[0] * np.float32([1, 1.5, 1.5])
            best = np.maximum(best, np.linalg.norm(S(a) - S(b), axis=1))
        ok = best > 9
        out.append(float(ok[see].mean()) if see.sum() >= 12 else -1.0)
    return out


def _starts(img, lab, k):
    """시작 자리(왼, 위, 오, 아래): 노란 기(나무 바닥·책상과 종이가 그늘·진한 띠와 상관없이 갈린다), 색의 세기, 밝기로 가른 가장 큰 덩어리의 둘레.
    속이 꽉 찬 덩어리부터, 마지막은 사진 전체"""
    h, w = img.shape[:2]
    o = []
    # .copy(): 폰(arm64)의 numpy 1.26은 칸을 건너뛰며 놓인 float32의 부호를 바꿀 때 배열 끝을 넘겨 읽는다. 배열이 메모리 구역의
    # 맨 끝에 놓이면 앱째 꺼진다(1058, 폴드7). -x·abs·sqrt·isnan·**2에 x[..., k]를 바로 넣지 않는다 — dev/tests/strided.py가 찾는다
    for a in (-lab[..., 2].copy(), -np.hypot(lab[..., 1], lab[..., 2]), lab[..., 0]):
        a = cv2.GaussianBlur(a, (0, 0), 2)
        p, q = np.percentile(a, (1, 99))
        if q - p < 3:
            continue
        u = np.uint8(np.clip((a - p) / (q - p) * 255, 0, 255))
        _, m = cv2.threshold(u, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        r = max(3, int(0.012 * max(m.shape)))
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((r, r), np.uint8))
        c, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not c:
            continue
        c = max(c, key=cv2.contourArea)
        s = cv2.contourArea(c)
        if not 0.06 * m.size < s < 0.93 * m.size:
            continue
        x, y, a_, b_ = [int(v / k) for v in cv2.boundingRect(c)]
        mx, my = 0.06 * a_, 0.06 * b_
        o.append((s / max(1.0, cv2.contourArea(cv2.convexHull(c))),
                  (max(0, int(x - mx)), max(0, int(y - my)), min(w, int(x + a_ + mx)), min(h, int(y + b_ + my)))))
    o.sort(key=lambda t: -t[0])
    out = []
    for f, b in o:                                              # 거의 같은 자리는 한 번만
        if f > 0.8 and all(max(abs(p - q) for p, q in zip(b, c)) > 0.05 * max(h, w) for c in out):
            out.append(b)
    return out + [(0, 0, w, h)]


DEBUG = False
GOOD = 0.75      # 이만큼 뚜렷해야 종이로 믿는다


def sides_of(q, edges=None):
    """네 꼭짓점(TL TR BR BL) 또는 휜 변 네 개 → 변마다 점 31·45개"""
    if edges is None:
        edges = [np.stack([q[i], q[(i + 1) % 4]]) for i in range(4)]
    o = []
    for i, e in enumerate(edges):
        e = np.asarray(e, np.float64)
        s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(e, axis=0), axis=1))])
        t = np.linspace(0, s[-1], 45 if i % 2 else 31)
        o.append(np.stack([np.interp(t, s, e[:, j]) for j in (0, 1)], 1))
    return o


def of_quad(img, q):
    """네 꼭짓점의 곧은 테두리가 얼마나 뚜렷한지(find의 score와 같은 잣대)"""
    lab, k = _lab(img)
    e = sides_of(np.asarray(q, np.float64))
    return _total(edge_score(lab, k, None, sides=e)) * _strip(lab, k, e)


def better(img, r, q, edges=None):
    """펴기 모델이 찾은 종이(r)를 지금까지 찾은 테두리(q, edges) 대신 쓸까. (쓸까, 까닭)"""
    v = r["score"]
    if v < GOOD:
        return False, f"테두리가 흐림({v:.2f})"
    if r.get("top"):
        return True, "겹친 종이에서 맨 위 장"
    if q is None:
        return True, f"테두리 {v:.2f}" + (f", 흐린 변({r['why']})" if r.get("ratio") else "")
    lab, k = _lab(img)
    e = sides_of(np.asarray(q, np.float64), edges)
    s0 = _total(edge_score(lab, k, None, sides=e)) * _strip(lab, k, e)
    sz = lab.shape[:2]
    M, Q = np.zeros(sz, np.uint8), np.zeros(sz, np.uint8)
    cv2.fillPoly(M, [np.int32(np.concatenate(border(r["grid"])) * k)], 1)
    cv2.fillPoly(Q, [np.int32(np.concatenate(e) * k)], 1)
    miss, extra = float((M & ~Q & 1).sum()) / max(1, M.sum()), float((Q & ~M & 1).sum()) / max(1, Q.sum())
    msg = f"테두리 {v:.2f}, 앞의 것 {s0:.2f}, 빠뜨린 곳 {miss:.1%}, 더 넣은 곳 {extra:.1%}"
    if max(miss, extra) < 0.03:                                  # 같은 종이다
        return False, msg
    if r.get("ratio"):                                           # 비율과 글줄로 믿는 것: 앞의 것도 흐릴 때만
        return s0 < 0.72, msg + f", 흐린 변({r['why']})"
    if miss >= extra:                                            # 앞의 것은 종이의 토막(진한 제목 띠에서 잘린 것 등)
        return v >= max(0.85, s0 - 0.05), msg
    return v >= 0.85 and s0 < v - (0.03 if v >= 0.97 else 0.08), msg


def _total(s):
    v = [q for q in s if q >= 0]
    return (0.6 * float(np.mean(v)) + 0.4 * min(v)) if len(v) >= 3 else 0.0


def spines(small):
    """네모로 편 작은 그림(폭 400 안팎)에서 책 가운데 골일 만한 세로 자리(0..1), 그럴듯한 것부터. 골은 쪽의 맨 위부터 맨 아래까지
    이어지고(인쇄된 가운데 줄은 여백에서 끝난다), 거기서 밝기가 꺾이거나 어두워진다"""
    g = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 1.2)
    H, W = g.shape
    d = max(3, W // 70)
    c = np.zeros_like(g)
    a, b, m = g[:, :-2 * d], g[:, 2 * d:], g[:, d:-d]
    c[:, d:-d] = (np.maximum(0, np.minimum(a, b) - m) * 2 + np.abs(a - b)) / np.maximum(40, np.maximum(a, b))
    n = 12
    part = np.stack([np.median(c[i * H // n:(i + 1) * H // n], axis=0) for i in range(n)])
    part = cv2.dilate(part, np.ones((1, 2 * d + 1), np.uint8))           # 골이 조금 기울거나 휘어도
    v = np.minimum(np.percentile(part, 25, axis=0), 2 * np.minimum(part[0], part[-1]) + 0.02)
    v = cv2.GaussianBlur(v[None], (0, 0), 2)[0]
    out = []
    for i in np.argsort(-v):
        if v[i] < 0.02 or len(out) >= 3:
            break
        if all(abs(i - j) > 0.06 * W for j in out):
            out.append(int(i))
    return [i / W for i in out]


def _seam(w, t):
    """편 그림에서 골의 자리(줄마다 x). 글자를 지운 종이만의 밝기가 꺾이는 곳을 따라가되, 글자와 그림은 가로지르지 못한다.
    (글 단의 끝도 세로로 곧아서, 밝기만 보면 골 대신 그것을 따라가 끝 글자가 잘렸다)"""
    g = cv2.cvtColor(w, cv2.COLOR_BGR2GRAY)
    H, W = g.shape
    x0, x1 = int((t - 0.07) * W), min(W - 1, int((t + 0.07) * W))
    pap = cv2.morphologyEx(g, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    ink = cv2.blur(((pap.astype(np.int16) - cv2.medianBlur(g, 3) > 14)).astype(np.float32), (9, 5))
    pic = pap < 0.6 * np.percentile(pap, 80)                      # 닫아도 어두운 곳은 사진·띠
    P = cv2.GaussianBlur(pap.astype(np.float32), (0, 0), sigmaX=1.0, sigmaY=6)
    d = 5
    a, b, m = P[:, x0 - d:x1 - d], P[:, np.minimum(np.arange(x0, x1) + d, W - 1)], P[:, x0:x1]
    s = np.minimum(1, (np.maximum(0, np.minimum(a, b) - m) * 2 + np.abs(a - b)) / 14)
    c = s - 6 * np.minimum(ink[:, x0:x1], 0.5) - 3 * cv2.dilate(pic.astype(np.uint8), np.ones((3, 9), np.uint8))[:, x0:x1]
    back = np.zeros(c.shape, np.int8)
    v = c[0].copy()
    n = len(v)
    for i in range(1, H):
        k = np.stack([np.r_[-1e9, v[:-1]] - 0.25, v, np.r_[v[1:], -1e9] - 0.25])
        j = k.argmax(0)
        back[i] = j - 1
        v = k[j, np.arange(n)] + c[i]
    x = np.zeros(H, int)
    x[-1] = int(v.argmax())
    for i in range(H - 1, 0, -1):
        x[i - 1] = x[i] + back[i, x[i]]
    on = np.arange(H), x
    if s[on].mean() < 0.12 or ink[on[0], x + x0].mean() > 0.06:   # 뚜렷한 골이 없다
        return None
    return cv2.GaussianBlur((x + x0).astype(np.float64)[:, None], (0, 0), 8, borderType=cv2.BORDER_REPLICATE)[:, 0]


def gutter(img, r):
    """세 변은 또렷한데 한 변만 가운데 골을 조금 넘어 옆쪽까지 들어간 펼친 책·신문(1061): 골을 위에서 아래로 따라가 거기서 끊는다.
    모델이 짚은 휜 모양은 그대로 두고 가로로만 줄인다. 고칠 것이 없으면 받은 그대로"""
    G, s, v = r
    side = int(np.argmin(s))
    rest = [s[i] for i in range(4) if i != side]
    if side not in (1, 3) or s[side] > 0.6 or min(rest) < 0.9:
        return r
    w = warp(img, G, (400, 520))
    if side == 3:
        w = w[:, ::-1]
    t = next((t for t in spines(w) if 0.8 < t < 0.985), None)
    if t is None:
        return r
    w = warp(img, G, (800, 1040))
    if side == 3:
        w = w[:, ::-1]
    x = _seam(w, t)
    if x is None:
        return r
    H, W = w.shape[:2]
    # 접힌 자리는 곧다. 구불구불한 대로 줄마다 가로로 늘리면 멀쩡하던 세로줄이 출렁인다 → 곧은 선으로 끊는다(글자를 자르지 않게 조금 바깥쪽)
    y = np.arange(H) / H
    p = np.polyfit(y, x, 1)
    for _ in range(4):
        p = np.polyfit(y, x, 1, w=1 / (1 + (np.abs(np.polyval(p, y) - x) / 4) ** 2))
    e = float(np.percentile(x - np.polyval(p, y), 85))
    cut = np.minimum(0.998, (np.polyval(p, np.linspace(0, 1, G.shape[0])) + max(0.0, e)) / W)
    G = G if side == 1 else G[:, ::-1]
    u = np.linspace(0, 1, G.shape[1])
    G = np.stack([np.stack([np.interp(u * cut[i], u, G[i, :, j]) for j in (0, 1)], 1) for i in range(G.shape[0])])
    G = G if side == 1 else G[:, ::-1]
    s = list(s)
    s[side] = 0.85
    return G, s, max(v, _total(s))


def _snap(lab, k, e, D):
    """변 위의 점들을 바로 둘레(±2.2%)에서 종이와 바닥이 가장 뚜렷이 갈리는 자리로 옮긴다. (점들, 뚜렷한가)"""
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(e, axis=0), axis=1))])
    t = np.linspace(0.01, 0.99, 80) * s[-1]
    p = np.stack([np.interp(t, s, e[:, i]) for i in (0, 1)], 1) * k
    d = cv2.GaussianBlur(np.gradient(p, axis=0), (0, 0), 3, borderType=cv2.BORDER_REPLICATE)
    n = np.stack([d[:, 1], -d[:, 0].copy()], 1) / np.maximum(1e-6, np.linalg.norm(d, axis=1))[:, None]
    r = 0.022 * D
    o = np.arange(-r - 2, r + 2.01, 0.5)
    q = p[:, None] + n[:, None] * o[None, :, None]
    v = cv2.remap(lab, q[..., 0].astype(np.float32), q[..., 1].astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    v = v * np.float32([1, 1.5, 1.5])
    g = np.linalg.norm(v[:, 6:] - v[:, :-6], axis=2)                       # 3화소 사이의 차이
    c = o[3:-3]
    H, W = lab.shape[:2]
    on = (p[:, 0] > 3) & (p[:, 1] > 3) & (p[:, 0] < W - 4) & (p[:, 1] < H - 4)
    top = g.max(axis=1, keepdims=True)
    far = np.where(g > 0.6 * top, c[None], -1e9).argmax(axis=1)            # 뚜렷한 자리가 여럿이면 가장 바깥(종이의 끝)
    return (p + n * c[far][:, None]) / k, on & (top[:, 0] > 7)


def _line(p, ok, tol):
    """점들을 지나는 곧은 선(점, 방향)과 그 선 위에 있는 점의 몫. 두 점을 골라 잇는 선 가운데 가장 많이 맞는 것"""
    q = p[ok]
    if len(q) < 24:
        return None
    best = None
    for i in range(0, len(q) // 2, 3):
        for j in range(len(q) // 2, len(q), 3):
            d = q[j] - q[i]
            L = np.hypot(*d)
            if L < 1e-6:
                continue
            r = np.abs((q[:, 0] - q[i, 0]) * d[1] - (q[:, 1] - q[i, 1]) * d[0]) / L
            m = r < tol
            if best is None or m.sum() > best.sum():
                best = m
    c = q[best].mean(0)
    d = np.linalg.svd(q[best] - c)[2][0]
    r = np.abs((q[:, 0] - c[0]) * d[1] - (q[:, 1] - c[1]) * d[0])
    return c, d, r


def flat_quad(img, G):
    """네 변이 모두 곧은 종이인가: 그러면 변을 곧게 이은 네 꼭짓점과, 가려졌거나 접혀 없는 귀퉁이(다각형들)를 돌려준다. 휜 종이면 None.
    스테이플러로 넘긴 장이 덮은 귀퉁이는 모델 격자가 그쪽으로 당겨지므로, 귀퉁이 가까운 점은 빼고 잇는다"""
    lab, k = _lab(img, 1000)
    D = math.hypot(*np.ptp(G.reshape(-1, 2), axis=0))
    tol = 0.0032 * D
    L, P, soft = [], [], False
    for e in border(G):
        p, ok = _snap(lab, k, e, D * k)
        P.append(p)
        a = _line(p, ok, tol)
        if a is None:
            return None
        c, d, r = a
        # 온전한 변은 거의 다 선 위에 있고, 귀퉁이가 가려진 변은 한쪽 끝의 이어진 도막만 벗어난다
        idx = np.nonzero(ok)[0]
        bad = idx[r > 2.0 * tol]
        mid = [i for i in bad if 24 <= i < 56]
        if len(mid) > 3 or len(bad) > 0.3 * len(idx) or ((np.asarray(bad) < 40).sum() > 3 and (np.asarray(bad) >= 40).sum() > 3 and len(bad) > 0.2 * len(idx)):
            if len(bad) > 0.62 * len(idx):
                return None
            soft = True                                         # 조금 휜 변: 귀퉁이 하나가 크게 가려진 종이일 때만 곧은 네모로 본다
        L.append((c, d))

    def cross(a, b):
        t = np.linalg.solve(np.stack([a[1], -b[1]], 1), b[0] - a[0])
        return a[0] + a[1] * t[0]
    try:
        q = np.array([cross(L[3], L[0]), cross(L[0], L[1]), cross(L[1], L[2]), cross(L[2], L[3])])
    except np.linalg.LinAlgError:
        return None
    g = np.array([G[0, 0], G[0, -1], G[-1, -1], G[-1, 0]])
    o_ = np.sort(np.linalg.norm(q - g, axis=1)) / D            # 하나는 크게 가려질 수 있다. 나머지는 제자리여야 한다
    if o_[3] > 0.22 or o_[3] > 0.06 and o_[2] > 0.02 or not cv2.isContourConvex(np.float32(q)):
        return None
    off = np.sort(np.linalg.norm(q - g, axis=1)) / D
    if DEBUG: print('   꼭짓점 어긋남', (np.linalg.norm(q - g, axis=1) / D).round(3), '흐림' if soft else '')
    if soft and not (off[3] > 0.03 and off[2] < 0.018):
        return None
    holes = []
    dist = lambda p, l: np.abs((p[:, 0] - l[0][0]) * l[1][1] - (p[:, 1] - l[0][1]) * l[1][0])
    for i in range(4):                                          # 꼭짓점 i: 변 i-1의 끝, 변 i의 처음
        a, b = P[i - 1][40:], P[i][:40]
        u = np.nonzero(dist(a, L[i - 1]) > 2.5 * tol)[0]
        v = np.nonzero(dist(b, L[i]) > 2.5 * tol)[0]
        far = np.linalg.norm(q[i] - g[i]) > 0.022 * D
        if not far or len(u) + len(v) < 3:
            continue
        a = a[max(0, (u[0] if len(u) else 39) - 1):]
        b = b[:(v[-1] if len(v) else 0) + 2]
        holes.append(np.concatenate([[q[i]], a, b]))
    if len(holes) > 1:                                          # 귀퉁이가 여럿 어긋나면 가려진 것이 아니라 휜 것이다
        return None
    return q, holes


def flat_warp(img, q, holes, wh):
    """곧은 네모로 펴고, 없는 귀퉁이는 둘레 종이의 색으로 채운다"""
    W, H = wh
    M = cv2.getPerspectiveTransform(np.float32(q), np.float32([[0, 0], [W, 0], [W, H], [0, H]]))
    out = cv2.warpPerspective(img, M, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    for h in holes:
        p = cv2.perspectiveTransform(np.float64(h)[None], M)[0]
        m = np.zeros((H // 8 + 1, W // 8 + 1), np.uint8)
        p = p / 8
        for a, b in zip(p[1:-1], p[2:]):
            cv2.fillConvexPoly(m, np.int32(np.round([p[0], a, b])), 1)
        out = _fill(out, _spare(out, m, max(1, int(0.012 * max(W, H) / 8))))
    return out


def _spare(img, m, r):
    """가린 곳을 r만큼 넓히되(넘긴 장의 끝 그늘) 거기 걸친 글자·선은 남긴다"""
    big = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)[:m.shape[0] * 8, :m.shape[1] * 8]
    w = cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, np.ones((25, 25), np.uint8))                 # 가늘고 어두운 것 = 잉크
    ink = cv2.resize((w > 45).astype(np.float32), (m.shape[1], m.shape[0]), interpolation=cv2.INTER_AREA) > 0.08
    n, cc, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(ink.astype(np.uint8), np.ones((3, 5), np.uint8)), 8)
    keep = np.zeros_like(m)
    for i in range(1, n):                                        # 종이 쪽에 몸통이 있는 잉크만(넘긴 장의 글자·끝 선은 지운다)
        c = cc == i
        if not (c & (big > 0)).any():
            continue
        x, y, a, b = st[i, :4]
        if min(x, y) <= 3 or x + a >= m.shape[1] - 3 or y + b >= m.shape[0] - 3:     # 쪽 끝에 닿은 것은 넘긴 장의 끝·바닥 그늘
            continue
        if (c & (m > 0)).sum() < 0.35 * c.sum():
            keep |= c.astype(np.uint8)
    return np.where(cv2.dilate(keep, np.ones((3, 3), np.uint8)) > 0, 0, big).astype(np.uint8)


def _fill(img, m):
    """가린 곳(m: 8분의 1 크기)을 바로 둘레 종이의 색으로: 둘레의 밝은 쪽 색을 안으로 부드럽게 이어 간다. 가린 곳의 둘레만 다룬다"""
    ys, xs = np.nonzero(m)
    H, W = img.shape[:2]
    g = max(20, int(0.6 * max(np.ptp(xs), np.ptp(ys))))
    x0, y0, x1, y1 = max(0, xs.min() - g), max(0, ys.min() - g), min(W // 8, xs.max() + g), min(H // 8, ys.max() + g)
    part = img[y0 * 8:y1 * 8, x0 * 8:x1 * 8]
    m = m[y0:y1, x0:x1]
    s = cv2.dilate(cv2.resize(part, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA), np.ones((5, 5), np.uint8)).astype(np.float32)
    M = cv2.dilate(m, np.ones((5, 5), np.uint8))
    ring = (cv2.dilate(M, np.ones((9, 9), np.uint8)) > 0) & (M == 0)
    L = s.sum(2)
    a = (M == 0).astype(np.float32)
    if ring.any():                                               # 둘레의 글자·띠·그늘은 빼고 종이만
        a *= L >= 0.93 * np.percentile(L[ring], 85)
    o, w = np.zeros_like(s), np.zeros(a.shape, bool)
    for q in (2, 5, 12, 30, 80):
        b, c = cv2.GaussianBlur(a, (0, 0), q), cv2.GaussianBlur(s * a[..., None], (0, 0), q)
        t = ~w & (b > 0.02)
        o[t] = c[t] / b[t][:, None]
        w |= t
    if not w.all():
        o[~w] = np.median(s[a > 0], axis=0) if (a > 0).any() else 255
    sz = (part.shape[1], part.shape[0])
    f = cv2.resize(cv2.GaussianBlur(o, (0, 0), 2), sz, interpolation=cv2.INTER_LINEAR)
    al = cv2.resize(cv2.GaussianBlur(cv2.dilate(m, np.ones((3, 3), np.uint8)).astype(np.float32), (0, 0), 1.0), sz, interpolation=cv2.INTER_LINEAR)[..., None]
    out = img.copy()
    out[y0 * 8:y1 * 8, x0 * 8:x1 * 8] = np.clip(part * (1 - al) + f * al, 0, 255).astype(np.uint8)
    return out


def page_of(img, r, focal, aspect, max_side, a4=False, f=None):
    """찾은 종이(find의 결과)를 편 그림과 '곧은 종이인가'"""
    f = None if r.get("bent") else f or flat_quad(img, r["grid"])
    G = r["grid"]
    if f is not None:
        u, v = np.meshgrid(np.linspace(0, 1, 31), np.linspace(0, 1, 45))
        q = f[0]
        G = ((1 - u) * (1 - v))[..., None] * q[0] + (u * (1 - v))[..., None] * q[1] + (u * v)[..., None] * q[2] + ((1 - u) * v)[..., None] * q[3]
    W, H = size(img, G, focal, aspect, max_side)
    if a4 and PAPER[0] <= max(H / W, W / H) <= PAPER[1]:
        W, H = (int(round(H / math.sqrt(2))), H) if H > W else (W, int(round(W / math.sqrt(2))))
    if f is not None:
        return flat_warp(img, f[0], f[1], (W, H)), True, len(f[1])
    return warp(img, G, (W, H)), False, 0


def _beside(runner, img, lab, k, r):
    """옆쪽이 사진 밖으로 잘린 책(한 변만 흐릿하고 그 변이 사진 끝): 옆쪽은 버리고 가운데 골에서 끊어 온전한 쪽만 다시 짚는다"""
    G, s, v = r
    h, w = img.shape[:2]
    best = r
    for side in (3, 1):                                        # 왼쪽, 오른쪽
        rest = [s[i] for i in range(4) if i != side]
        e = G[:, 0] if side == 3 else G[:, -1]
        off = np.median(e[:, 0]) / w if side == 3 else 1 - np.median(e[:, 0]) / w
        if s[side] > 0.6 or min(rest) < 0.7 or off > 0.12:
            continue
        for t in spines(warp(img, G, (400, 520))):
            t = t if side == 3 else 1 - t
            if not 0.06 < t < 0.7:
                continue
            c = G[:, int(round(30 * (t if side == 3 else 1 - t)))][:, 0]
            x0, y0 = G.reshape(-1, 2).min(0)
            x1, y1 = G.reshape(-1, 2).max(0)
            m = 0.05 * (x1 - x0)
            b = [max(0, int(x0 - m)), max(0, int(y0 - m)), min(w, int(x1 + m)), min(h, int(y1 + m))]
            if side == 3:
                b[0] = max(0, int(np.median(c) - 0.4 * m))
            else:
                b[2] = min(w, int(np.median(c) + 0.4 * m))
            n = _run(runner, img, lab, k, b)
            if n[2] > best[2] + 0.1:
                best = n
            if best[2] > 0.85:
                return best
    return best


def _run(runner, img, lab, k, b):
    x0, y0, x1, y1 = b
    g = crumple.grid(runner, img[y0:y1, x0:x1])
    G = np.stack([(g[0] + 1) / 2 * (x1 - x0 - 1) + x0, (g[1] + 1) / 2 * (y1 - y0 - 1) + y0], -1).astype(np.float64)
    s = edge_score(lab, k, G)
    return G, s, _total(s) * (0.5 if _inner(lab, k, G) else 1.0) * _strip(lab, k, border(G))


def _strip(lab, k, sides):
    """테두리 바로 안쪽 띠가 종이와 다른 색(책상·바닥이 딸려 들어옴)인 변이 있으면 깎는다"""
    H, W = lab.shape[:2]
    p = np.concatenate(sides) * k
    c = p.mean(0)
    D = math.hypot(*np.ptp(p, axis=0))
    m = np.zeros((H, W), np.uint8)
    cv2.fillPoly(m, [np.int32(c + (p - c) * 0.85)], 1)
    q = lab[m > 0]
    if len(q) < 400:
        return 1.0
    pap = np.median(q[q[:, 0] >= np.percentile(q[:, 0], 40)], axis=0)[1:]     # 종이의 색기(밝기는 그늘 때문에 안 본다)
    o = 1.0
    for e in sides:
        e = np.asarray(e) * k
        d = np.gradient(e, axis=0)
        n = np.stack([-d[:, 1].copy(), d[:, 0]], 1) / np.maximum(1e-6, np.linalg.norm(d, axis=1))[:, None]     # 안쪽
        n = n if ((c - e) * n).sum(1).mean() > 0 else -n
        a = e[3:-3] + n[3:-3] * 0.012 * D
        on = (a[:, 0] >= 0) & (a[:, 1] >= 0) & (a[:, 0] < W - 1) & (a[:, 1] < H - 1)
        if on.sum() < 8:
            continue
        v = lab[a[on, 1].astype(int), a[on, 0].astype(int), 1:]
        if (np.linalg.norm(v - pap, axis=1) > 8).mean() > 0.4:
            o *= 0.7
    return o


def _inner(lab, k, G):
    """찾은 네모가 종이가 아니라 종이 안의 색칠한 상자인가: 바깥 둘레가 안쪽 둘레보다 더 하얗다"""
    H, W = lab.shape[:2]
    c = G.reshape(-1, 2).mean(0) * k
    v = []
    for f in (0.94, 1.05):
        p = c + (np.concatenate(border(G)) * k - c) * f
        on = (p[:, 0] >= 0) & (p[:, 1] >= 0) & (p[:, 0] < W - 1) & (p[:, 1] < H - 1)
        if on.sum() < 60:
            return False
        q = lab[p[on, 1].astype(int), p[on, 0].astype(int)]
        v.append(float(np.median(q[:, 0] - np.hypot(q[:, 1], q[:, 2]))))
    return v[1] > v[0] + 1.5


SQRT2 = (1.24, 1.6)     # 백은비(1:√2) 규격의 종이를 사진에서 쟀을 때의 비율(재는 오차까지)
PAPER = (1.18, 1.68)        # 종이 테두리로 편 쪽을 백은비(1:√2)로 맞추는 범위. 종이의 99%는 백은비다(1066, 사용자). 정사각 메모지·영수증만 잰 비율 그대로


def _trust(runner, img, r, aspect, focal, lines=None):
    """흰 책상 위의 흰 종이·스프링 책(1066, 천천서): 모델은 맞게 짚는데 변의 안팎 색이 같아 점수만 낮다. 종이는 거의 다 백은비라
    (사용자: "예외가 솔직히 1% 이하야") 비율이 맞고, 둘레를 다시 잘라 짚어도 같은 자리이고, 글줄을 가로지르지 않으면 믿는다.
    돌려주는 값: (격자, 까닭) 또는 (None, 까닭)"""
    h, w = img.shape[:2]

    def look(G):
        p = np.concatenate(border(G))
        q = np.float32([G[0, 0], G[0, -1], G[-1, -1], G[-1, 0]])
        a = aspect(q, img.shape, focal)
        a = a or 0.0
        return max(a, 1 / a) if a else 0.0, cv2.contourArea(np.float32(p)) / (h * w), cv2.isContourConvex(q), p
    G = np.asarray(r["grid"], np.float64)
    a, s, ok, p = look(G)
    if not ok or not SQRT2[0] <= a <= SQRT2[1] or s < 0.2:
        return None, f"비율 {a:.2f}, 넓이 {s:.0%}"
    rim = [p[:, 0].min() / w, p[:, 1].min() / h, 1 - p[:, 0].max() / w, 1 - p[:, 1].max() / h]
    if sum(v < 0.012 for v in rim) >= 3:                        # 사진 전체를 짚었다: 이미 잘라 낸 그림일 때가 많다
        return None, "사진 끝까지"
    if sum(v >= 0.75 for v in r["sides"]) < 1:
        return None, "뚜렷한 변이 없음"
    (x0, y0), (x1, y1) = p.min(0), p.max(0)
    mx, my = 0.07 * (x1 - x0), 0.07 * (y1 - y0)
    b = (max(0, int(x0 - mx)), max(0, int(y0 - my)), min(w, int(x1 + mx)), min(h, int(y1 + my)))
    g = crumple.grid(runner, img[b[1]:b[3], b[0]:b[2]])
    G2 = np.stack([(g[0] + 1) / 2 * (b[2] - b[0] - 1) + b[0], (g[1] + 1) / 2 * (b[3] - b[1] - 1) + b[1]], -1).astype(np.float64)
    a2, _, ok2, p2 = look(G2)
    k = 500.0 / max(h, w)
    A, B = np.zeros((int(h * k) + 1, int(w * k) + 1), np.uint8), np.zeros((int(h * k) + 1, int(w * k) + 1), np.uint8)
    cv2.fillPoly(A, [np.int32(p * k)], 1)
    cv2.fillPoly(B, [np.int32(p2 * k)], 1)
    iou = float((A & B).sum()) / max(1, int((A | B).sum()))
    if iou < 0.93 or not ok2:
        return None, f"다시 짚으면 다른 자리(겹침 {iou:.0%})"
    G = G2 if abs(a2 - math.sqrt(2)) <= abs(a - math.sqrt(2)) + 0.03 else G
    L = lines(img) if lines else None
    if L is not None and len(L) >= 8:                           # 글줄: 안에 거의 다 있고, 테두리를 가로지르는 것이 드물다
        c = np.float32(np.concatenate(border(G))).reshape(-1, 1, 2)
        D = math.hypot(x1 - x0, y1 - y0)
        d = [[cv2.pointPolygonTest(c, (float(q[i]), float(q[i + 1])), True) for i in (0, 2)] for q in L]
        cut = sum(min(v) < -0.01 * D and max(v) > 0.01 * D for v in d)
        if cut > max(1, 0.06 * len(L)):
            return None, f"글줄 {cut}개를 가로지름"
    return G, f"비율 {a2:.2f}, 다시 짚어도 같은 자리({iou:.0%})"


def find(runner, img, hint=None, aspect=None, focal=None, lines=None):
    """종이를 짚고, 다른 종이 위에 놓였으면 맨 위 장만 다시 짚는다(onepaper). top: 겹친 종이에서 골라냈나"""
    r = _find(runner, img, hint)
    try:
        import onepaper
        t = onepaper.top_sheet(runner, img, r["grid"])
    except Exception:
        t = None
    if t is not None:
        r = dict(grid=t[0], sides=[float(x) for x in t[1]["support"]], score=max(0.92, r["score"]), top=True)
    elif 0.35 < r["score"] < GOOD:
        # 흰 종이들 위의 흰 종이: 둘레도 종이라 테두리가 흐리게 나오지만 네 변을 따라 옅은 그늘 줄이 이어지면 맞게 짚은 것이다.
        # 앞의 방법이 종이를 아예 못 찾았을 때만 쓰인다(better가 0.85 아래는 덮어쓰지 않는다). 전에는 글 둘레만 잘라 쪽 번호가 잘렸다(1061)
        try:
            now = onepaper.straight(img, r["grid"])[1]
            if min(now) >= 0.62 and sum(now) / 4 >= 0.78:
                g = np.asarray(r["grid"], np.float64)
                c = g.reshape(-1, 2).mean(0)                    # 변이 조금 부풀어 옆 종이의 글자가 끝에 비친다 → 변마다 0.8%쯤 들인다
                r = dict(r, grid=c + (g - c) * 0.984, score=0.8, faint=True)
        except Exception:
            pass
    if aspect is not None and r["score"] < GOOD:
        G, why = _trust(runner, img, r, aspect, focal, lines)
        if G is not None:
            r = dict(grid=G, sides=r["sides"], score=0.8, ratio=True, bent=r.get("bent"))
        r["why"] = why
    return r


def _find(runner, img, hint=None):
    """돌려주는 값: dict(grid (45,31,2) 사진 px, sides 변마다의 뚜렷함, score). hint: 종이가 있을 만한 네 꼭짓점(없어도 된다)"""
    lab, k = _lab(img)
    h, w = img.shape[:2]

    def run(b):
        return _run(runner, img, lab, k, b)
    best, tight = None, False
    todo = _starts(img, lab, k)
    if hint is not None:
        (a, c), (e, f) = np.asarray(hint).min(0), np.asarray(hint).max(0)
        m = 0.06 * max(e - a, f - c)
        todo.insert(1, (max(0, int(a - m)), max(0, int(c - m)), min(w, int(e + m)), min(h, int(f + m))))
    for b in todo:
        G, s, v = run(b)
        if best is None or v > best[2]:
            best, tight = (G, s, v), b != (0, 0, w, h)
        if v > 0.9:
            break
    if tight and best[2] > 0.95 and _total(edge_score(lab, k, best[0], (0.006,))) > 0.9:   # 이미 종이 끝에 딱 맞는다
        return dict(grid=best[0], sides=best[1], score=best[2])
    for _ in range(2 if best[2] > 0.55 else 0):                 # 짚은 곳 둘레로 다시(종이 끝이 안 보이는 사진이면 그만둔다)
        x0, y0 = best[0].reshape(-1, 2).min(0)
        x1, y1 = best[0].reshape(-1, 2).max(0)
        mx, my = 0.05 * (x1 - x0), 0.05 * (y1 - y0)
        G, s, v = run((max(0, int(x0 - mx)), max(0, int(y0 - my)), min(w, int(x1 + mx)), min(h, int(y1 + my))))
        if v <= best[2] - 0.02:
            break
        done = v < best[2] + 0.03 and _total(edge_score(lab, k, G, (0.006,))) > 0.9
        best = (G, s, v)
        if done:
            break
    if best[2] < 0.9:
        best = _beside(runner, img, lab, k, best)
    cut = gutter(img, best) if best[2] < GOOD else best
    return dict(grid=cut[0], sides=cut[1], score=cut[2], bent=cut is not best)      # bent: 골 쪽으로 말린 쪽(곧은 네모로 보지 않는다)


def size(img, G, focal, aspect, max_side):
    """편 쪽의 크기(px)와 세로/가로 비율"""
    ln = lambda e: float(np.linalg.norm(np.diff(e, axis=0), axis=1).sum())
    t, r, b, l = [ln(e) for e in border(G)]
    q = np.float32([G[0, 0], G[0, -1], G[-1, -1], G[-1, 0]])
    a = aspect(q, img.shape, focal) or (r + l) / max(1.0, t + b)
    W = min(max((t + b) / 2, (r + l) / 2 / a), max_side / max(1.0, a))
    return int(round(W)), int(round(W * a))


def _cubic(n, N):
    """점 n개를 N개로 늘리는 3차 보간 행렬(N×n). cv2.remap은 칸을 32로만 나눠 읽어서, 지도를 늘리는 데 쓰면 글자가 3px쯤씩 계단지게 밀린다"""
    t = np.linspace(0, n - 1, N)
    i = np.minimum(t.astype(int), n - 2)
    u = t - i
    w = np.stack([-0.5 * u + u ** 2 - 0.5 * u ** 3, 1 - 2.5 * u ** 2 + 1.5 * u ** 3, 0.5 * u + 2 * u ** 2 - 1.5 * u ** 3, -0.5 * u ** 2 + 0.5 * u ** 3], 1)
    A = np.zeros((N, n + 2))
    k = np.arange(N)
    for j in range(4):
        A[k, i + j] += w[:, j]
    A[:, 1] += 2 * A[:, 0]                     # 밖의 점은 곧게 이어 짐작한다
    A[:, 2] -= A[:, 0]
    A[:, n] += 2 * A[:, n + 1]
    A[:, n - 1] -= A[:, n + 1]
    return A[:, 1:n + 1]


def warp(img, G, wh, border_value=None):
    W, H = wh
    ax, ay = _cubic(G.shape[1], W), _cubic(G.shape[0], H)
    mx, my = [(ay @ G[..., i] @ ax.T).astype(np.float32) for i in (0, 1)]
    return cv2.remap(img, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
