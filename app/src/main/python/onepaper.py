"""겹친 종이에서 맨 위 장 찾기(1058, 사용자: "저럴 때 처참하네"). 흰 종이 밑에 흰 종이가 깔리면 펴기 모델은 둘을 한 장으로 잡는다.
맨 위 장의 네 변에는 끊기지 않는 그늘·밝기 차이가 있다(안쪽이 밝고 바로 바깥이 어둡다). 대강 편 그림에서 변마다 그런 길을 몇 개 찾고,
네 길이 서로 만나는 데까지 끊김 없이 이어지는 네모를 고른다. 인쇄한 선은 양쪽 밝기가 같아서 걸러진다."""
import itertools
import math

import cv2
import numpy as np

PW, PH, MG = 480, 660, 0.14      # 대강 편 쪽의 크기(px)와 둘레에 더 보는 폭(몫)


def _widen(G, m=MG):
    """격자(45x31x2)를 둘레로 m만큼 늘린다(끝 두 칸의 방향으로)"""
    def ext(a, n):
        k = max(1, int(round(m * (n - 1))))
        d0, d1 = (a[0] - a[6]) / 6, (a[-1] - a[-7]) / 6
        return np.concatenate([[a[0] + d0 * i for i in range(k, 0, -1)], a, [a[-1] + d1 * i for i in range(1, k + 1)]])
    g = ext(np.asarray(G, np.float64), 45)
    return ext(g.transpose(1, 0, 2), 31).transpose(1, 0, 2)


def _paperish(lab):
    """종이색에 가까운 곳(0..1). 종이색은 가운데의 밝은 곳에서, 밝기는 둘레의 밝은 곳과 견준다(그늘진 종이도 종이)"""
    H, W = lab.shape[:2]
    c = lab[H // 4:3 * H // 4, W // 4:3 * W // 4].reshape(-1, 3)
    c = c[c[:, 0] > np.percentile(c[:, 0], 50)]
    m = np.median(c, axis=0)
    q = cv2.blur(cv2.dilate(lab[..., 0], np.ones((7, 7), np.uint8)), (5, 5))
    ab = cv2.blur(lab[..., 1:], (7, 7))
    d = np.hypot(ab[..., 0] - m[1], ab[..., 1] - m[2])
    return np.clip((11 - d) / 4, 0, 1) * np.clip((q / max(1.0, m[0]) - 0.55) / 0.12, 0, 1)


def _response(L, paper):
    """오른쪽 변일 만한 정도(H, W): 왼쪽(안)이 밝고 바로 오른쪽이 어둡다. 글자는 밝은 쪽으로 불려 지운다"""
    P = cv2.dilate(L, np.ones((9, 1), np.uint8))                    # 세로로 불려 글자 획을 지운다(세로로 이어진 그늘은 남는다)
    A = cv2.blur(cv2.dilate(L, np.ones((9, 3), np.uint8)), (4, 5))
    sh = lambda a, k: cv2.warpAffine(a, np.float32([[1, 0, k], [0, 1, 0]]), (a.shape[1], a.shape[0]), borderMode=cv2.BORDER_REPLICATE)
    ins = np.minimum(sh(A, 5), sh(A, 9))
    drop = ins - np.minimum(sh(P, 0), sh(P, -1))
    step = sh(A, 4) - sh(A, -8) - 0.8 * np.maximum(0, sh(A, 18) - sh(A, 5))      # 골 쪽으로 서서히 어두워지는 데 인쇄된 줄은 뺀다
    # 책 골: 안쪽이 골로 갈수록 어두워지다가 바깥(옆쪽·밑종이)에서 갑자기 밝아진다
    gut = np.minimum(sh(A, -5), sh(A, -9)) - np.minimum(sh(P, 0), sh(P, 1))
    gut = gut * np.clip((np.minimum(sh(A, 45), sh(A, 30) + 3) - sh(A, 6) - 3) / 4, 0, 1) * sh(paper, 30)
    cut = np.abs(sh(A, 5) - sh(A, -7))                               # 부호를 안 가린 갈림(변이 귀퉁이를 지나서도 이어지는지 볼 때)
    return drop * sh(paper, 5), step, gut, cut


def _paths(drop, x0, x1, n=6):
    """x0..x1 사이를 위에서 아래로 지나는 그럴듯한 길들(행마다 x). 하나 찾을 때마다 그 길을 지우고 다음 길을 찾는다"""
    R = np.clip(drop, -2, 9)[:, x0:x1] / 9.0
    H, W = R.shape
    if W < 8:
        return []
    out, ix = [], np.arange(W)
    for _ in range(n):
        B = np.zeros((H, W), np.int8)
        S, pad = R[0].copy(), np.full(W + 2, -1e6, np.float32)
        for y in range(1, H):
            pad[1:-1] = S
            a, c = pad[:-2] - 0.1, pad[2:] - 0.1
            k = np.where(a > S, -1, 0)
            m = np.maximum(a, S)
            k[c > m] = 1
            B[y] = k
            S = R[y] + np.maximum(m, c)
        x = int(S.argmax())
        if S[x] < 0.35 * H:
            break
        p = np.zeros(H, int)
        p[-1] = x
        for y in range(H - 1, 0, -1):
            p[y - 1] = p[y] + B[y, p[y]]
        out.append(p + x0)
        R[np.abs(ix[None] - p[:, None]) <= 5] = -0.2
    return out


def _halves(drop, p, x0, x1):
    """크게 휜 길(가운데서 연필 따위로 갈아탄 것): 위 반과 아래 반을 저마다 곧게 이은 자리 둘레에서 다시 찾는다"""
    H = len(p)
    a, b = int(H * 0.13), int(H * 0.87)
    c = p[a:b]
    if np.abs(c - np.linspace(c[0], c[-1], len(c))).max() < 0.035 * (b - a):
        return []
    out, y, x = [], np.arange(H), np.arange(drop.shape[1])
    for i0, i1 in ((a, (a + b) // 2), ((a + b) // 2, b)):
        f = np.polyfit(y[i0:i1], p[i0:i1], 1)
        if np.median(np.abs(np.polyval(f, y[i0:i1]) - p[i0:i1])) > 3:
            continue
        wide = 8 + 0.05 * np.maximum(0, np.maximum(i0 - y, y - i1))             # 멀어질수록 넓게 본다
        out += _paths(np.where(np.abs(x[None] - np.polyval(f, y)[:, None]) <= wide[:, None], drop, -1.8), x0, x1, 1)
    return out


def _smooth(p, w):
    """길을 매끄러운 곡선(4차)으로. 종이 변은 갑자기 꺾이지 않는다"""
    p, w = np.nan_to_num(np.asarray(p, np.float64)), np.nan_to_num(np.asarray(w, np.float64))
    y = np.linspace(-1, 1, len(p))
    V = np.vander(y, 5)
    w = w + 0.02
    I = 1e-6 * np.eye(5)
    for _ in range(4):
        c = np.linalg.solve(V.T @ (V * (w ** 2)[:, None]) + I, V.T @ (p * w ** 2))
        w2 = w / (1 + (np.abs(V @ c - p) / 2.0) ** 2)
        c = np.linalg.solve(V.T @ (V * (w2 ** 2)[:, None]) + I, V.T @ (p * w2 ** 2))
        w = w2 + 1e-3
    return (V @ c).astype(np.float32)


def _side(L, paper):
    """오른쪽 변의 후보들: [(행마다 x, 행마다 받침 0..1)]"""
    H, W = L.shape
    drop, step, gut, cut = _response(L, paper)
    cut = cv2.dilate(cut, np.ones((1, 5), np.uint8))
    out_ = np.min([cv2.warpAffine(paper, np.float32([[1, 0, -v], [0, 1, 0]]), (W, H), borderMode=cv2.BORDER_REPLICATE) for v in (7, 10, 14)], axis=0)
    dark = lambda f: float(1 - out_[y, np.clip(np.round(f).astype(int), 0, W - 1)][H // 6:-H // 6].mean())
    on_ = lambda f: np.clip((cut[y, np.clip(np.round(f).astype(int), 0, W - 1)] - 4) / 6.0, 0, 1).astype(np.float32)
    e0 = W * (1 - MG / (1 + 2 * MG))                                 # 지금 테두리의 자리
    o, y = [], np.arange(H)
    x0 = int(e0 - 0.30 * W)
    st = cv2.blur(step, (1, 21))
    best = cv2.dilate(drop, np.ones((1, 5), np.uint8))
    # 지금 테두리도 후보로: 책 골처럼 안쪽이 더 어두운 변은 위의 규칙으로 못 찾는다(밝기 차이의 부호를 안 본다)
    x = int(round(e0))
    far = np.abs(cv2.blur(L, (4, 5))[:, x - 7] - cv2.blur(L, (4, 5))[:, min(W - 1, x + 7)])
    o.append((np.full(H, x, np.float32), (0.9 * np.clip((far - 3) / 5.0, 0, 1)).astype(np.float32), None, on_(np.full(H, x)), dark(np.full(H, x))))
    look = drop * np.clip((step + 0.5) / 2.0, 0, 1)
    ps = _paths(look, x0, W - 9)
    for p in ps + [h for p in ps[:3] for h in _halves(look, p, x0, W - 9)]:
        q = np.clip(p, 0, W - 1)
        f = _smooth(p.astype(np.float64), np.clip(drop[y, q] / 6, 0, 1))
        if f.min() < x0 - 20 or f.max() > W - 4:
            f = np.clip(f, 0, W - 5)
        z = np.clip(np.round(f).astype(int), 0, W - 1)
        on = np.clip((best[y, z] - 1.5) / 3.0, 0, 1) * np.clip((st[y, z] - 0.3) / 1.5, 0, 1)
        if all(np.abs(f - g[0]).mean() > 3 for g in o):
            o.append((f, on.astype(np.float32), (p.astype(np.float64), np.clip(drop[y, q] / 6, 0, 1)), on_(f), dark(f)))
    gb = cv2.dilate(gut, np.ones((1, 5), np.uint8))
    for p in _paths(gut, x0, W - 9, 2):
        q = np.clip(p, 0, W - 1)
        w = np.clip(gut[y, q] / 6, 0, 1)
        f = np.clip(_smooth(p.astype(np.float64), w), 0, W - 5)
        on = 0.95 * np.clip((gb[y, np.clip(np.round(f).astype(int), 0, W - 1)] - 1.5) / 3.0, 0, 1)
        if on.mean() > 0.5:
            o.append((f, on.astype(np.float32), (p.astype(np.float64), w), on_(f), dark(f)))
    o.sort(key=lambda c: -float(c[1].mean()))
    return o[:8]


def crossed(img, G):
    """엇갈려 겹친 두 장(위 장의 귀퉁이가 다 보인다): 종이 덩어리의 윤곽이 네모가 아닐 때, 튀어나온 귀퉁이 넷을 이은 네모 가운데
    네 변이 모두 윤곽이거나 종이 속의 그늘진 변인 것. 아래 장은 변이 위 장에 가려 끊기므로 뽑히지 않는다. 사진 px의 네 점 또는 None"""
    k = 700.0 / max(img.shape[:2])
    sm = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    h, w = sm.shape[:2]
    lab = cv2.cvtColor(sm.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)
    L = lab[..., 0].copy()
    m = np.zeros((h, w), np.uint8)
    cv2.fillPoly(m, [np.int32(np.concatenate([G[0], G[:, -1], G[-1, ::-1], G[::-1, 0]]) * k)], 1)
    c = lab[m > 0]
    if len(c) < 0.05 * h * w or len(c) > 0.97 * h * w:
        return None
    c = c[c[:, 0] > np.percentile(c[:, 0], 50)]
    c = np.median(c, axis=0)
    ab = cv2.blur(lab[..., 1:], (5, 5))
    d = np.hypot(ab[..., 0].copy() - c[1], ab[..., 1].copy() - c[2])
    q = cv2.blur(cv2.dilate(L, np.ones((5, 5), np.uint8)), (3, 3))
    out = d[m == 0]
    if len(out) < 0.03 * h * w:
        return None
    t = float(np.clip(0.5 * np.median(out), 4, 9))                      # 바탕색과 종이색의 가운데
    b = ((d < t) & (q > 0.62 * c[0])).astype(np.uint8)
    b = cv2.morphologyEx(cv2.morphologyEx(b, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8)), cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    n, lb, st, _ = cv2.connectedComponentsWithStats(b)
    if n < 2:
        return None
    i = 1 + int(st[1:, 4].argmax())
    cs, _ = cv2.findContours((lb == i).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    o = max(cs, key=cv2.contourArea)
    A, hull = cv2.contourArea(o), cv2.convexHull(o)
    if A < 0.08 * h * w or A > 0.95 * cv2.contourArea(hull):
        return None
    v = cv2.approxPolyDP(o, 0.007 * cv2.arcLength(o, True), True)[:, 0].astype(np.float32)
    e = np.roll(v, -1, 0) - v
    a = np.roll(e, 1, 0)
    x = a[:, 0] * e[:, 1] - a[:, 1] * e[:, 0]                          # 귀퉁이마다 꺾는 쪽. 대부분이 꺾는 쪽이 튀어나온 귀퉁이
    turn = float(np.sign(np.arctan2(x, (a * e).sum(1)).sum()))
    P = [p for p, y in zip(v, x) if y * turn > 0 and 6 < p[0] < w - 7 and 6 < p[1] < h - 7]
    if len(P) < 4 or len(P) > 16:
        return None
    edge = np.full((h, w), 255, np.uint8)
    cv2.drawContours(edge, [o], -1, 0, 1)
    far = cv2.distanceTransform(edge, cv2.DIST_L2, 3)
    S = cv2.blur(cv2.dilate(L, np.ones((3, 3), np.uint8)), (3, 3))
    at = lambda M, z: M[np.clip(np.round(z[:, 1].copy()).astype(int), 0, h - 1), np.clip(np.round(z[:, 0].copy()).astype(int), 0, w - 1)]
    memo = {}

    def side(i, j):
        """P[i]→P[j] 변의 받침(윤곽이거나, 안쪽보다 바로 바깥이 어둡다). 안쪽은 진행 방향의 turn 쪽"""
        if (i, j) not in memo:
            u = P[j] - P[i]
            l = float(np.linalg.norm(u))
            r = np.linspace(0.03, 0.97, max(8, int(l / 3)))[:, None]
            nrm = np.float32([-u[1], u[0]]) / max(l, 1e-6) * turn
            z = P[i] + u * r
            best = 0.0
            for bow in (0.0, -0.012, 0.012):                            # 조금 휜 변
                y = z + nrm * (bow * l * 4 * r * (1 - r))
                on = at(far, y) < 3.5
                ins = np.minimum(at(S, y + 5 * nrm), at(S, y + 8 * nrm))
                gap = ins - np.min([at(L, y + g * nrm) for g in (-3, -2, -1, 0, 1)], axis=0)
                gap = np.convolve(np.pad(gap, 3, mode="edge"), np.ones(7) / 7, "valid")
                best = max(best, float(np.where(on, 1.0, np.clip((gap - 0.8) / 1.6, 0, 1)).mean()))
            memo[i, j] = best
        return memo[i, j]
    best = None
    for I in itertools.combinations(range(len(P)), 4):
        z = np.float32([P[i] for i in I])
        ar = cv2.contourArea(z)
        if ar < 0.3 * A or not cv2.isContourConvex(z):
            continue
        u = np.roll(z, -1, 0) - z
        l = np.linalg.norm(u, axis=1)
        co = [abs(float((u[i] * u[i - 1]).sum())) / (l[i] * l[i - 1]) for i in range(4)]
        if max(co) > 0.42 or min(l[0], l[2]) < 0.6 * max(l[0], l[2]) or min(l[1], l[3]) < 0.6 * max(l[1], l[3]):
            continue
        f = [side(I[i], I[(i + 1) % 4]) for i in range(4)]
        g = np.zeros((h, w), np.uint8)
        cv2.fillConvexPoly(g, np.int32(z), 1)
        if float((b & g).sum()) < 0.96 * ar:
            continue
        v_ = min(f) + 0.5 * float(np.mean(f)) - 0.3 * max(co) + 0.15 * ar / A
        if min(f) > 0.7 and (best is None or v_ > best[0]):
            best = (v_, z, f)
    if best is None:
        return None
    return best[1] / k


def straight(img, G, dbg=None):
    """엇갈려 겹친 두 장에서 한 변만 아래 장으로 샌 것: 받침이 약한 변을 곧은 선(책상과 만나는 토막 + 밑종이 위의 옅은 그늘 줄)으로 다시 찾는다.
    (고친 네 변 또는 None, 변마다의 받침)"""
    k0 = min(1.0, 1300.0 / max(img.shape[:2]))
    sm = cv2.resize(img, None, fx=k0, fy=k0, interpolation=cv2.INTER_AREA)
    h, w = sm.shape[:2]
    lab = cv2.cvtColor(sm.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)
    g = np.asarray(G, np.float64) * k0
    c0 = g[8:-8, 6:-6].reshape(-1, 2).astype(int)
    c0 = c0[(c0[:, 0] >= 0) & (c0[:, 1] >= 0) & (c0[:, 0] < w) & (c0[:, 1] < h)]
    if len(c0) < 50:
        return None, [1.0] * 4
    pp = lab[c0[:, 1], c0[:, 0]]
    pp = np.median(pp[pp[:, 0] > np.percentile(pp[:, 0], 50)], axis=0)
    ab = cv2.blur(lab[..., 1:], (7, 7))
    d = np.hypot(ab[..., 0] - pp[1], ab[..., 1] - pp[2])
    S = cv2.blur(cv2.dilate(lab[..., 0].copy(), np.ones((7, 7), np.uint8)), (5, 5))
    paper = (np.clip((9 - d) / 4, 0, 1) * np.clip((S / max(1.0, pp[0]) - 0.6) / 0.1, 0, 1)).astype(np.float32)
    ctr = g.reshape(-1, 2).mean(0)
    N, OUT, IN = 440, 0.07, 0.17                       # 변의 길이를 440칸으로, 바깥·안쪽으로 보는 폭
    B = [g[0], g[:, -1], g[-1, ::-1], g[::-1, 0]]
    new, rep, any_, vis = [], [], False, []
    for b in B:
        a, z = b[0], b[-1]
        l = float(np.linalg.norm(z - a))
        u = (z - a) / max(l, 1e-6)
        n = np.array([-u[1], u[0]])
        n = n if (ctr - (a + z) / 2) @ n > 0 else -n
        st = l / N
        nx = int((OUT + IN) * N)
        t, o = np.meshgrid(np.arange(N, dtype=np.float32), np.arange(nx, dtype=np.float32), indexing="ij")
        q = (IN * N - o) * st                           # 줄마다 안쪽(+)에서 바깥(-)으로
        X = (a[0] + u[0] * t * st + n[0] * q).astype(np.float32)
        Y = (a[1] + u[1] * t * st + n[1] * q).astype(np.float32)
        sz = max(1, int(round(st)))
        L_ = cv2.remap(cv2.blur(lab[..., 0].copy(), (sz, sz)), X, Y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        P_ = cv2.remap(paper, X, Y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        off = (X < 2) | (Y < 2) | (X > w - 3) | (Y > h - 3)
        drop, step, _, _ = _response(L_, P_)
        sh = lambda A, v: cv2.warpAffine(A, np.float32([[1, 0, v], [0, 1, 0]]), (nx, N), borderMode=cv2.BORDER_REPLICATE)
        i_, o_ = np.minimum(sh(P_, 5), sh(P_, 9)), np.maximum(sh(P_, -5), sh(P_, -9))
        dr = cv2.blur(cv2.dilate(drop, np.ones((1, 3), np.uint8)), (1, 9))
        faint = np.clip((dr - 0.35) / 1.0, 0, 1) * np.clip((9 - dr) / 3, 0.15, 1)      # 밑종이 위의 옅은 그늘 줄. 인쇄된 진한 선은 덜 친다
        E = np.where(i_ < 0.5, -0.6, np.where(o_ < 0.5, 1.0, 0.75 * faint)).astype(np.float32)
        desk = (i_ > 0.5) & (o_ < 0.5)
        E[off] = np.nan
        i = np.arange(N)
        cx = np.interp(i * st, np.maximum.accumulate((b - a) @ u), IN * N - (b - a) @ n / st)
        V = [E[i, np.clip(np.round(cx + v).astype(int), 0, nx - 1)] for v in (-3, 0, 3)]
        ok = np.isfinite(V[1])
        now = 1.0 if ok.mean() < 0.6 else float(np.nanmean(np.fmax(np.fmax(V[0], V[1]), V[2])))
        far = P_[:, 2] < 0.5
        got = None
        if now < 0.8 and ok.mean() >= 0.6:
            F = np.where(np.isfinite(E), E, 0.6)
            r = i[6:-6:2] / (N - 1)
            s = np.arange(4, nx - 8, 1.5)
            A, Z = np.meshgrid(s, s, indexing="ij")
            m = np.abs(A - Z) < 0.16 * N
            A, Z = A[m], Z[m]
            al = []
            for bow in (0.0, -0.005, 0.005, -0.01, 0.01):
                x = A[:, None] * (1 - r) + Z[:, None] * r + bow * N * 4 * r * (1 - r)
                xi = np.clip(np.round(x).astype(int), 0, nx - 1)
                e = F[i[6:-6:2][None], xi]
                dk = desk[i[6:-6:2][None], xi]
                sc = e.mean(1) - 1.0 * abs(bow)
                pp_ = np.where(dk, 0, e).sum(1) / np.maximum(8, (~dk).sum(1))
                al.append(np.stack([sc, dk.mean(1), pp_, A, Z, np.full(len(A), bow)], 1))
            al = np.concatenate(al)
            al = al[np.argsort(-(al[:, 0].copy()))]
            t0 = al[0]
            far_ = al[(np.abs(al[:, 3] - t0[3]) > 6) | (np.abs(al[:, 4] - t0[4]) > 6)]
            got = (t0[0], t0[0], t0[0] - far_[0][0], t0[3], t0[4], t0[5], t0[1], t0[2])
            if got[1] >= max(0.64, now + 0.12) and got[2] >= 0.04 and got[6] >= 0.12 and got[7] >= 0.5:
                any_ = True
                r = np.linspace(0, 1, len(b))
                x = got[3] * (1 - r) + got[4] * r + got[5] * N * 4 * r * (1 - r)
                new.append((a + u * (r * l)[:, None] + n * ((IN * N - x) * st)[:, None]) / k0)
                rep.append((round(now, 2), [round(float(v), 2) for v in got], 'NEW')); vis.append(E); continue
        new.append(b / k0); rep.append((round(now, 2), got and [round(float(v), 2) for v in got])); vis.append(E)
    if dbg is not None:
        dbg.update(rep=rep, new=new, vis=vis)
    if any_ and min([q[0] for q in rep if len(q) < 3] or [1.0]) < 0.55:      # 나머지 변도 흐릿하면(둘레가 안 보이는 사진) 겹친 종이라 할 수 없다
        any_ = False
    return (new if any_ else None), [q[0] for q in rep]


def top_sheet(runner, img, G):
    """다른 종이 위에 놓인 맨 위 장만 다시 짚은 격자, 또는 None(겹친 종이가 아니다)"""
    h, w = img.shape[:2]
    k = min(1.0, 800.0 / max(h, w))
    A, B = [np.zeros((int(h * k) + 1, int(w * k) + 1), np.uint8) for _ in "ab"]
    import locate
    lab, kl = locate._lab(img)
    e = locate.edge_score(lab, kl, G)
    P = None if min(np.ravel(e)) >= 0.9 else crossed(img, G)      # 네 변이 다 또렷하면 엇갈려 겹친 것이 아니다(벽에 세운 이름표, 1060)
    q, now = (None, None) if P is not None else straight(img, G)
    if P is not None or q is not None:          # 엇갈려 겹친 두 장
        r = dict(support=[1.0] * 4)
        P = P if P is not None else np.float32(np.concatenate(q))
        cv2.fillPoly(A, [np.int32(P * k)], 1)
    else:
        r = quad(img, G)
        if r is None or min(r["support"]) < 0.66 or r["value"] < r["now"] + 0.03 or r["area"] < 0.68:
            return None
        # 한 변만 안으로 크게 들였는데 버리는 변이 책상과 또렷이 만나면, 새 변은 표나 상자의 선이다(1060: 교과서 아래 3분의 1이 잘렸다)
        far = [m > 0.08 * e for m, e in zip(r["moved"], (PH, PW, PH, PW))]
        if sum(far) == 1:
            i = far.index(True)
            if now[i] >= 0.9 or now[i] >= 0.75 and now[i] > r["support"][i] + 0.1:      # 뒤엣것: 어두운 제목 띠의 윗선을 종이 끝으로 봤다
                return None
        P = np.concatenate(r["sides"])
        old = np.concatenate([G[0], G[:, -1], G[-1, ::-1], G[::-1, 0]])
        cv2.fillPoly(A, [np.int32(P * k)], 1)
        cv2.fillPoly(B, [np.int32(old * k)], 1)
        if float((A & B).sum()) / max(1, (A | B).sum()) > 0.975:
            return None
        # 옮긴 변 가운데 바깥도 종이인 것이 있어야 겹친 종이다(아니면 앞의 규칙이 정한 대로 둔다)
        if not any(m > 5 and d < 0.5 for m, d in zip(r["moved"], r["dark"])):
            return None
    # 맨 위 장만 남기고 가린 사진을 모델에 다시 보여 안쪽 굴곡까지 짚는다
    import crumple
    (x0, y0), (x1, y1) = P.min(0), P.max(0)
    mx, my = 0.05 * (x1 - x0), 0.05 * (y1 - y0)
    x0, y0, x1, y1 = max(0, int(x0 - mx)), max(0, int(y0 - my)), min(w, int(x1 + mx)), min(h, int(y1 + my))
    m = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.fillPoly(m, [np.int32(P - [x0, y0])], 255)
    g = crumple.grid(runner, np.where(m[..., None] > 0, img[y0:y1, x0:x1], np.uint8([60, 60, 60])))
    N = np.stack([(g[0] + 1) / 2 * (x1 - x0 - 1) + x0, (g[1] + 1) / 2 * (y1 - y0 - 1) + y0], -1).astype(np.float64)
    B[:] = 0
    cv2.fillPoly(B, [np.int32(np.concatenate([N[0], N[:, -1], N[-1, ::-1], N[::-1, 0]]) * k)], 1)
    if float((A & B).sum()) / max(1, (A | B).sum()) < 0.94:
        return None
    return N, r


def quad(img, G, dbg=None):
    """맨 위 장의 네 변 [위, 오른쪽, 아래, 왼쪽](사진 px, border와 같은 차례)과 받침, 또는 None"""
    g = _widen(G)
    n, m = g.shape[:2]
    W, H = int(PW * (1 + 2 * MG)), int(PH * (1 + 2 * MG))
    k = min(1.0, 1500.0 / max(img.shape[:2]))
    sm = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else img
    M = np.stack([cv2.resize(g[..., i].astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR) for i in (0, 1)], -1) * k
    pic = cv2.remap(sm, M[..., 0], M[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    lab = cv2.cvtColor(pic.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)
    L, paper = lab[..., 0], _paperish(lab)
    # 네 방향을 모두 '오른쪽 변'으로 돌려 본다
    turn = lambda a: [np.ascontiguousarray(np.rot90(a, k)) for k in (-1, 0, 1, 2)]
    V = list(zip(turn(L), turn(paper)))          # 위, 오른쪽, 아래, 왼쪽
    C = []
    for i, (a, pp) in enumerate(V):
        h, w = a.shape
        c = []
        for p, on, raw, more, dk in _side(a, pp):
            t = np.arange(h, dtype=np.float32)
            if i == 1:
                xy = np.stack([p, t], 1)
            elif i == 0:                                             # rot90(-1): a[y, x] = L[H-1-x, y]
                xy = np.stack([t, H - 1 - p], 1)
            elif i == 2:                                             # rot90(1): a[y, x] = L[x, W-1-y]
                xy = np.stack([W - 1 - t, p], 1)
            else:
                xy = np.stack([W - 1 - p, H - 1 - t], 1)
            f = xy[np.argsort(xy[:, 1 if i in (1, 3) else 0])]
            o = on if i in (0, 1) else on[::-1]
            z = f[:, 0] if i in (1, 3) else f[:, 1]                  # 세로 변: 행마다 x / 가로 변: 열마다 y
            if raw is not None:                                      # 다듬기 전의 길도 같은 방향으로
                r_ = raw[0] if i in (1, 2) else (H - 1 - raw[0] if i == 0 else W - 1 - raw[0])
                raw = (r_, raw[1]) if i in (0, 1) else (r_[::-1], raw[1][::-1])
            c.append((z, o, raw, more if i in (0, 1) else more[::-1], dk))
        C.append(c)
    if any(not c for c in C):
        return None
    top, right, bot, left = C
    area0 = PW * PH

    def meet(h_, v_):
        """가로 변(열마다 y)과 세로 변(행마다 x)이 만나는 (x, y)"""
        x, y = 0.5 * W, 0.5 * H
        for _ in range(6):
            y = float(h_[int(np.clip(x, 0, W - 1))])
            x = float(v_[int(np.clip(y, 0, H - 1))])
        return x, y
    X = {}
    for a, hs in (("t", top), ("b", bot)):
        for b, vs in (("l", left), ("r", right)):
            for i, h_ in enumerate(hs):
                for j, v_ in enumerate(vs):
                    X[a, i, b, j] = meet(h_[0], v_[0])
    best, now = [], -1.0
    cur = [next((j for j, c in enumerate(cs) if c[2] is None), -1) for cs in C]
    for t, r, b, l in itertools.product(range(len(top)), range(len(right)), range(len(bot)), range(len(left))):
        q = np.float32([X["t", t, "l", l], X["t", t, "r", r], X["b", b, "r", r], X["b", b, "l", l]])
        if q[1, 0] - q[0, 0] < 0.45 * PW or q[2, 1] - q[1, 1] < 0.45 * PH or q[2, 0] - q[3, 0] < 0.45 * PW or q[3, 1] - q[0, 1] < 0.45 * PH:
            continue
        f, ends, bent = [], [], 0.0
        for c_, u, v in ((top[t][0], q[0, 0], q[1, 0]), (right[r][0], q[1, 1], q[2, 1]), (bot[b][0], q[3, 0], q[2, 0]), (left[l][0], q[0, 1], q[3, 1])):
            i0, i1 = int(max(0, u)), int(min(len(c_) - 1, v))
            if i1 - i0 > 60:                                         # 종이 변은 크게 휘지 않는다(연필 따위로 갈아탄 길을 거른다)
                z_ = c_[i0:i1:12]
                bent += max(0.0, float(np.abs(z_ - np.linspace(z_[0], z_[-1], len(z_))).max()) / (i1 - i0) - 0.03)
        for (o, u, v) in ((top[t][1], q[0, 0], q[1, 0]), (right[r][1], q[1, 1], q[2, 1]), (bot[b][1], q[3, 0], q[2, 0]), (left[l][1], q[0, 1], q[3, 1])):
            s = o[int(max(0, u)) + 6:int(v) - 5]
            f.append(float(s.mean()) if len(s) > 20 else 0.0)
            ends += [float(s[:20].mean()), float(s[-20:].mean())] if len(s) > 60 else [0.0, 0.0]      # 인쇄된 띠는 종이 끝까지 가지 않는다
        ar = float(cv2.contourArea(q)) / area0
        # 옆 두 변이 귀퉁이를 지나서도 나란히 이어지면 거기는 귀퉁이가 아니다(어두운 머리띠의 아랫선 따위)
        past = 0.0
        for dk, (z1, a1, d1), (z2, a2, d2) in ((top[t][4], (left[l][3], q[0, 1], -1), (right[r][3], q[1, 1], -1)), (bot[b][4], (left[l][3], q[3, 1], 1), (right[r][3], q[2, 1], 1)),
                                           (left[l][4], (top[t][3], q[0, 0], -1), (bot[b][3], q[3, 0], -1)), (right[r][4], (top[t][3], q[1, 0], 1), (bot[b][3], q[2, 0], 1))):
            e = []
            for z, a, d in ((z1, a1, d1), (z2, a2, d2)):
                i = np.arange(6, 26) * d + int(a)
                e.append(float(z[i].mean()) if i.min() >= 0 and i.max() < len(z) else 0.0)
            past += dk * max(0.0, min(e) - 0.5)
        lay = [(1 - c[4]) * x for c, x in zip((top[t], right[r], bot[b], left[l]), f)]     # 바로 바깥도 종이인데 그늘이 이어지는 변 = 겹친 자리
        best.append((-2.0 * bent - 0.1 * float(np.mean(np.sort(1 - np.array(ends))[-3:])) + 0.15 * float(np.mean(lay)) - 0.35 * past + 0.6 * float(np.mean(f)) + 0.4 * min(f) - 0.25 * ar, f, ar, (t, r, b, l), q))
        if [t, r, b, l] == cur:
            now = best[-1][0]
    if not best:
        return None
    best.sort(key=lambda z: -z[0])
    v, f, ar, (t, r, b, l), q = best[0]
    e0 = [H * MG / (1 + 2 * MG), W * (1 - MG / (1 + 2 * MG)), H * (1 - MG / (1 + 2 * MG)), W * MG / (1 + 2 * MG)]
    moved = [float(abs(np.median(c[0][len(c[0]) // 5:-len(c[0]) // 5]) - e)) for c, e in zip((top[t], right[r], bot[b], left[l]), e0)]
    dark = [c[4] for c in (top[t], right[r], bot[b], left[l])]
    if dbg is not None:
        dbg.update(pic=pic, C=C, best=best[:5])
    # 고른 네 변을 귀퉁이 사이의 점만으로 다시 맞춘다(귀퉁이 밖의 다른 종이에 끌려간 것을 되돌린다)
    S = [list(top[t]), list(right[r]), list(bot[b]), list(left[l])]
    for _ in range(2):
        lim = [(q[0, 0], q[1, 0]), (q[1, 1], q[2, 1]), (q[3, 0], q[2, 0]), (q[0, 1], q[3, 1])]
        for z, (u, w_) in zip(S, lim):
            if z[2] is None:
                continue
            i0, i1 = int(np.clip(u + 3, 0, len(z[0]) - 30)), int(np.clip(w_ - 2, 30, len(z[0])))
            if i1 - i0 < 60:
                continue
            f_ = _smooth(z[2][0][i0:i1], z[2][1][i0:i1])
            e0_, e1_ = (f_[0] - f_[8]) / 8, (f_[-1] - f_[-9]) / 8
            z[0] = np.concatenate([f_[0] + e0_ * np.arange(i0, 0, -1), f_, f_[-1] + e1_ * np.arange(1, len(z[0]) - i1 + 1)]).astype(np.float32)
        q = np.float32([meet(S[0][0], S[3][0]), meet(S[0][0], S[1][0]), meet(S[2][0], S[1][0]), meet(S[2][0], S[3][0])])
    top, right, bot, left, t, r, b, l = [S[0]], [S[1]], [S[2]], [S[3]], 0, 0, 0, 0
    # 네 변을 사진 자리로
    out = []
    for c, u, w_, hor in ((top[t][0], q[0, 0], q[1, 0], True), (right[r][0], q[1, 1], q[2, 1], False), (bot[b][0], q[2, 0], q[3, 0], True), (left[l][0], q[3, 1], q[0, 1], False)):
        a = np.linspace(u, w_, 31 if hor else 45)
        z = np.interp(a, np.arange(len(c)), c)
        out.append(np.stack([a, z] if hor else [z, a], 1))
    E = [np.stack([cv2.remap(g[..., i].astype(np.float32), ((e[None, :, 0] + 0.5) * m / W - 0.5).astype(np.float32), ((e[None, :, 1] + 0.5) * n / H - 0.5).astype(np.float32),
                             cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[0] for i in (0, 1)], 1) for e in out]
    return dict(sides=E, support=f, area=ar, value=v, now=now, moved=moved, dark=dark)
