"""남은 휨을 끝까지 펴기(1053).
종이가 휜 것인지, 원래 물결인 그림인지는 '둘레가 같이 휘었나'로 가른다: 어떤 줄을 빼고 둘레 줄만으로 구한 휨이 그 줄도 곧게 만들면
종이가 휜 것이고, 둘레는 곧은데 그 줄만 휘었으면 원래 그런 모양이다(그 줄은 근거에서 빼고, 펴지도 않는다)."""
import math

import cv2
import numpy as np


def _basis(px, py, W, H, nx, ny):
    """점마다 격자 마디 네 개의 무게(쌍선형)"""
    gx, gy = np.clip(px / W * (nx - 1), 0, nx - 1 - 1e-6), np.clip(py / H * (ny - 1), 0, ny - 1 - 1e-6)
    ix, iy = gx.astype(int), gy.astype(int)
    fx, fy = gx - ix, gy - iy
    A = np.zeros((len(px), nx * ny))
    r = np.arange(len(px))
    for dx, dy, w in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)), (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
        A[r, (iy + dy) * nx + ix + dx] += w
    return A


_SM = {}


def _smooth(nx, ny, lam, axis):
    """둘째 차분(휨의 휨)을 작게 + 아주 약하게 제자리"""
    if (nx, ny, lam, axis) in _SM:
        return _SM[nx, ny, lam, axis]
    I = np.arange(nx * ny).reshape(ny, nx)
    R = []
    for j in range(ny):
        for i in range(nx):
            if 0 < i < nx - 1:
                v = np.zeros(nx * ny); v[I[j, i - 1]] = v[I[j, i + 1]] = 1; v[I[j, i]] = -2; R.append(v)
            if 0 < j < ny - 1:
                v = np.zeros(nx * ny); v[I[j - 1, i]] = v[I[j + 1, i]] = 1; v[I[j, i]] = -2; R.append(v)
            if i and j:
                v = np.zeros(nx * ny); v[I[j, i]] = v[I[j - 1, i - 1]] = 1; v[I[j - 1, i]] = v[I[j, i - 1]] = -1; R.append(v)
    R, G = np.array(R), []
    # 종이는 늘거나 줄지 않는다: 줄을 옮기는 방향으로 이웃 마디의 옮김이 다르면(눌리거나 늘어남) 값을 치른다
    for a, b in (zip(I[:-1].ravel(), I[1:].ravel()) if axis else zip(I[:, :-1].ravel(), I[:, 1:].ravel())):
        v = np.zeros(nx * ny); v[a], v[b] = -1, 1; G.append(v)
    G = np.array(G)
    _SM[nx, ny, lam, axis] = lam * R.T @ R + 0.4 * G.T @ G + 1e-3 * np.eye(nx * ny)
    return _SM[nx, ny, lam, axis]


def _fit(As, cs, ws, S, iters=4):
    """줄마다 (좌표 + 옮김)이 일정하게 되는 격자 옮김"""
    rows = [(a - a.mean(0), -(c - c.mean()), w) for a, c, w in zip(As, cs, ws)]
    A, b = np.vstack([r[0] for r in rows]), np.concatenate([r[1] for r in rows])
    w0 = np.concatenate([np.full(len(r[1]), r[2]) for r in rows])
    w = w0.copy()
    for it in range(iters):
        q = np.linalg.solve((A * w[:, None]).T @ A + S, (A * w[:, None]).T @ b)
        e = np.abs(A @ q - b)
        t = max(2.5 * np.median(e) + 0.4, (24.0, 10.0, 5.0, 3.0)[min(it, 3)])   # 처음엔 크게 어긋난 끝부분도 믿고(종이 끝만 말린 쪽), 차차 조인다
        w = w0 / (1 + (e / t) ** 2)
    return q


def _dev(a, c, q=None):
    v = c if q is None else c + a @ q
    return float(np.sqrt(np.mean((v - v.mean()) ** 2)))


def edge_tracks(img, side=2000):
    """색칠된 띠·표 선·그림 테두리의 긴 가장자리(휜 채로 따라간 점들). 돌려주는 값: (가로 목록, 세로 목록). 글자는 짧아서 빠진다"""
    H, W = img.shape[:2]
    k = min(1.0, side / max(H, W))
    im = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else img
    im = cv2.GaussianBlur(im, (0, 0), 1.2)
    out = []
    for ax in (1, 0):                       # 1: 가로로 긴 것
        a = im if ax else im.transpose(1, 0, 2)
        d = np.abs(cv2.Sobel(a, cv2.CV_32F, 0, 1, ksize=3)).max(2)
        e = np.abs(cv2.Sobel(a, cv2.CV_32F, 1, 0, ksize=3)).max(2)
        pk = (d > 14) & (d >= np.roll(d, 1, 0)) & (d > np.roll(d, -1, 0)) & (d > 1.5 * e)
        n, cc, st, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(pk.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((1, 5), np.uint8)), 8)
        L = []
        for i in np.flatnonzero((st[:, 2] > 0.09 * a.shape[1]) & (st[:, 3] < 0.3 * st[:, 2])):
            if i == 0:
                continue
            x, y, w, h, _ = st[i]
            if y < 4 or y + h > a.shape[0] - 4:
                continue
            m = (cc[y:y + h, x:x + w] == i) & pk[y:y + h, x:x + w]
            c = m.sum(0)
            if (c > 0).mean() < 0.7 or (c > 1).mean() > 0.2:
                continue
            Y = (m * np.arange(h)[:, None]).sum(0) / np.maximum(c, 1)
            st_ = max(8, int(0.012 * a.shape[1]))
            J = np.arange(0, max(1, w - st_ // 2), st_)
            on = np.add.reduceat((c > 0).astype(float), J)
            t = np.stack([x + J + st_ / 2, y + np.add.reduceat(Y * (c > 0), J) / np.maximum(on, 1)], 1)[on > 0]
            if len(t) >= 4:
                t = t / k
                L.append(t if ax else t[:, ::-1])
        out.append(L)
    return out[0], out[1]


def _calm(t, axis, part=0.3):
    """느린 휨인가(3차 곡선이면 거의 설명된다). 물결·글씨처럼 오르내리는 것은 아니다"""
    x, y = t[:, 1 - axis], t[:, axis]
    x = (x - x.mean()) / (np.ptp(x) + 1e-6)
    y = y - np.polyval(np.polyfit(x, y, 1), x)
    z = y - np.polyval(np.polyfit(x, y, min(3, max(1, len(x) - 2))), x)
    return (z ** 2).sum() <= part * (y ** 2).sum() + 1.0 * len(y)


def _banded(ts, axis, ext):
    """둘레에 견줄 줄이 없는 가장자리 묶음이 '곧아야 할 것'인가: 길고, 나란한 짝이 있고(띠·표), 휨이 느리다(물결 그림은 빠르다)"""
    D = []
    for t in ts:                                  # 쪽을 거의 가로지르는 선이 아주 느리고 얕게 휜 것은 그림이 아니라 휜 괘선·띠
        if np.ptp(t[:, 1 - axis]) > 0.6 * ext and np.ptp(t[:, axis]) < (0.015 if _calm(t, axis) else 0.008) * ext:
            return True
    for t in ts:
        x, y = t[:, 1 - axis], t[:, axis]
        if np.ptp(x) < 0.35 * ext:
            continue
        x = (x - x.mean()) / np.ptp(x)
        y = y - np.polyval(np.polyfit(x, y, 1), x)
        z = y - np.polyval(np.polyfit(x, y, min(3, len(x) - 2)), x)
        if (z ** 2).sum() > 0.2 * (y ** 2).sum() + 0.1 * len(y):
            return False
        D.append((t[:, 1 - axis], y))
    for i in range(len(D)):
        for j in range(i):
            v = np.interp(D[i][0], *D[j])
            if len(v) > 3 and np.std(v) > 0.2 and np.corrcoef(v, D[i][1])[0, 1] > 0.85:
                return True
    return False


def field(tracks, axis, W, H, edges=(), lams=(6.0, 1.0, 0.15), memo=None, few=False):
    """tracks: 가로 줄(axis=1)이나 세로 선(axis=0)의 점들. 돌려주는 값: (격자 옮김 또는 None, 정보)"""
    ext, oth = (W, H) if axis else (H, W)
    nx, ny = (21, 8) if axis else (8, 21)          # 줄을 따라가는 쪽은 촘촘히(종이 끝만 가파르게 말린다), 줄과 줄 사이는 성기게
    E = [t for t in edges if len(t) >= 4]
    T = E + [t for t in tracks if len(t) >= 3 and np.ptp(t[:, 1 - axis]) > 0.08 * ext]
    info = dict(n=len(T), before=0.0, after=0.0, own=[], keep=[(t, i < len(E)) for i, t in enumerate(T)])
    ne, need = len(E), (5 if few else 8) if axis else 4
    if len(T) < need:
        # 줄이 몇 개뿐이면(단 나눔 선 하나 등) 둘레와 견줄 수 없다: 길고 느리게 휜 가장자리만 믿고 편다
        k = [i for i in range(ne) if np.ptp(T[i][:, 1 - axis]) > 0.25 * ext and _calm(T[i], axis) and np.ptp(T[i][:, axis]) < 0.05 * oth]
        dv = [_dev(None, T[i][:, axis]) for i in k]
        if not k or max(dv) < 0.7:
            return None, info
        info.update(before=float(np.mean(dv)), after=0.0)
        S = _smooth(nx, ny, 1.0, axis)
        q = _fit([_basis(T[i][:, 0], T[i][:, 1], W, H, nx, ny) for i in k], [T[i][:, axis] for i in k], [9.0 / len(T[i]) for i in k], S)
        return q.reshape(ny, nx), info
    As, cs = [_basis(t[:, 0], t[:, 1], W, H, nx, ny) for t in T], [t[:, axis] for t in T]
    ws = [min(1.5, np.ptp(t[:, 1 - axis]) / (0.3 * ext)) * 6.0 / len(t) * (3.0 if i < ne else 1.0) for i, t in enumerate(T)]
    # 네 묶음으로 나눠, 셋으로 구한 휨이 나머지 하나도 곧게 하는지 본다(가까운 줄이 서로 다른 묶음에 들게)
    order = np.argsort([t[:, axis].mean() for t in T])
    fold = np.empty(len(T), int); fold[order] = np.arange(len(T)) % 4
    # 서로 붙어 있는 가장자리(물결 그림의 나란한 선들, 띠의 위아래)는 서로의 증인이 될 수 없다 → 한 묶음으로
    grp = np.arange(ne)
    for i in range(ne):
        for j in range(i):
            a, b = T[i], T[j]
            lap = min(a[:, 1 - axis].max(), b[:, 1 - axis].max()) - max(a[:, 1 - axis].min(), b[:, 1 - axis].min())
            if lap > 0 and abs(a[:, axis].mean() - b[:, axis].mean()) < 0.05 * oth:
                grp[grp == grp[i]] = grp[j]
    for f_, g_ in enumerate(np.unique(grp)):
        fold[:ne][grp == g_] = f_ % 4
    # 얼마나 부드럽게 볼지(lam)는 쪽마다 고른다: 빼 둔 줄까지 가장 곧아지는 값. 종이 끝만 말린 쪽은 덜 부드러워야 펴진다
    b0, pick = np.array([_dev(a, c) for a, c in zip(As, cs)]), None
    for lam in ([memo[axis]] if memo and axis in memo else lams):
        S_, b_ = _smooth(nx, ny, lam, axis), np.zeros(len(T))
        for f in range(4):
            tr = [i for i in range(len(T)) if fold[i] != f]
            q = _fit([As[i] for i in tr], [cs[i] for i in tr], [ws[i] for i in tr], S_)
            for i in np.flatnonzero(fold == f):
                b_[i] = _dev(As[i], cs[i], q)
        sc = float(np.average(np.minimum(b_, 0.01 * W), weights=np.array(ws) * [len(t) for t in T]))
        if pick is None or sc < 0.97 * pick[0]:
            pick = (sc, S_, b_, lam)
    _, S, b1, lam = pick
    if memo is not None:
        memo[axis] = lam
    noise = float(np.median(b1[ne:] if len(T) - ne >= 6 else b1))
    own = b1 > np.maximum(max(3 * noise, 2.0), 0.6 * b0)          # 둘레로 설명되지 않는 휨 = 원래 그런 모양
    for g_ in np.unique(grp):
        k = np.flatnonzero(grp == g_)
        if own[k].any() and _banded([T[i] for i in k], axis, ext):
            own[k] = False
            b1[k] = np.minimum(b1[k], noise)          # 증인은 없지만 곧아야 할 띠: 마지막 맞춤에 넣는다
    for i in np.flatnonzero(own):                 # 글자 줄은 둘레와 달리 기울어도 곧은 줄이다. 물결 그림 조각을 글자로 본 것만 빼고
        if i >= ne and _calm(T[i], axis):
            a0, a1, c0, c1 = T[i][:, 1 - axis].min(), T[i][:, 1 - axis].max(), T[i][:, axis].min(), T[i][:, axis].max()
            if not any(own[j] and T[j][:, 1 - axis].min() < a1 and T[j][:, 1 - axis].max() > a0 and T[j][:, axis].min() - 0.01 * oth < c1
                       and T[j][:, axis].max() + 0.01 * oth > c0 for j in range(ne)):
                own[i] = False
    info.update(before=float(np.average(b0[~own], weights=np.array(ws)[~own])), after=float(np.average(b1[~own], weights=np.array(ws)[~own])),
                own=[(T[i].min(0), T[i].max(0)) for i in np.flatnonzero(own)])
    # 크게 휜 쪽(few)의 외딴 글줄: 둘레로 설명되지 않아도 글자는 곧게 찍힌 것이다 → 맞춤에는 안 넣되 마지막에 그 줄만 세운다
    lone = [i for i in np.flatnonzero(own) if few and axis and i >= ne and abs(np.polyfit(T[i][:, 0], T[i][:, 1], 1)[0]) < 0.12]
    info["keep"] = [(T[i], i < ne) for i in sorted(list(np.flatnonzero(~own)) + lone)]
    if (~own).sum() < need or info["before"] - info["after"] < 0.25 or info["after"] > 0.85 * info["before"]:
        return None, info
    k = np.flatnonzero(~own)
    return _fit([As[i] for i in k], [cs[i] for i in k], [ws[i] for i in k], S).reshape(ny, nx), info


def _ruled(L, i, w, W):
    """괘선인가: 쪽의 절반 넘게 가고, 바로 옆(0.8% 안)에 나란한 가장자리가 있다(선의 위아래). 사진 가장자리는 짝이 없다"""
    a, ya, e = L[i]
    if not e or len(a) < 0.5 * w / 8 or np.ptp(ya) > 0.015 * W:
        return False
    for j, (b, yb, f) in enumerate(L):
        x0, x1 = max(a[0], b[0]), min(a[-1], b[-1])
        if j == i or not f or x1 - x0 < 0.8 * len(a):
            continue
        v = np.interp(np.arange(x0, x1 + 1), a, ya) - np.interp(np.arange(x0, x1 + 1), b, yb)
        if 1 < abs(v.mean()) < 0.008 * W and np.abs(v - v.mean()).max() < 0.002 * W:
            return True
    return False


def snap(keep, axis, W, H, few=False):
    """줄마다 완전히 한 높이로(사용자 1053: "텍스트도 한 줄에 있는 것처럼, 칸들도 그냥 직사각형으로"). 줄 바로 둘레만 옮기고 멀어지면 0.
    같은 줄이 띄어쓰기에서 끊긴 토막들은 같은 높이로 모은다"""
    q = 8
    w, h = (W, H) if axis else (H, W)
    nw, nh = w // q + 2, h // q + 2
    L = []
    for t, edge in keep:
        o = np.argsort(t[:, 1 - axis])
        x, y = t[o, 1 - axis], t[o, axis]
        d = min(6 if edge else 4, len(x) - 2, 1 + int(np.ptp(x) / (0.1 * w)))
        u = (x - x.mean()) / (np.ptp(x) + 1e-6)
        ww = np.ones(len(x))
        for _ in range(4):
            c = np.polyfit(u, y, max(1, d), w=ww)
            e = np.abs(np.polyval(c, u) - y)
            ww = 1 / (1 + (e / (2 * np.median(e) + 0.3)) ** 2)
        gx = np.arange(int(x.min() // q), int(x.max() // q) + 1)
        gy = np.polyval(c, (np.clip(gx * q, x.min(), x.max()) - x.mean()) / (np.ptp(x) + 1e-6))
        if edge:                                              # 가장자리는 잰 자리가 정확하다 → 어림한 곡선 말고 잰 대로(튄 점만 빼고)
            m = np.convolve(np.pad(y, 2, "reflect", reflect_type="odd"), [.1, .2, .4, .2, .1], "valid")
            m = np.where(np.abs(m - np.polyval(c, u)) < 0.004 * W, m, np.polyval(c, u))
            gy = np.interp(np.clip(gx * q, x.min(), x.max()), x, m)
        L.append([gx, gy, edge])
    if not L:
        return None
    # 같은 줄 토막 묶기: 맞닿는 쪽 끝 높이가 거의 같은 것
    tol, par = 0.0035 * W, list(range(len(L)))
    def root(i):
        while par[i] != i:
            i = par[i]
        return i
    for i in range(len(L)):
        for j in range(i):
            a, b = (L[i], L[j]) if L[i][0][0] < L[j][0][0] else (L[j], L[i])
            gap = b[0][0] - a[0][-1]
            if L[i][2] == L[j][2] and 0 <= gap < 0.12 * nw and abs(a[1][-1] - b[1][0]) < tol:
                par[root(i)] = root(j)
    tgt = {}
    for i, l in enumerate(L):
        tgt.setdefault(root(i), []).append(l[1])
    num, den = np.zeros((nh, nw), np.float32), np.full((nh, nw), 1e-4, np.float32)
    sg = 0.0075 * max(W, H)
    Y = (np.arange(nh) * q)[:, None]
    for i, (gx, gy, edge) in enumerate(L):
        c = float(np.mean(np.concatenate(tgt[root(i)])))
        far = float(np.abs(c - gy).max())
        # 크게 휜 쪽의 글줄은 이웃이 없으면(맨 위 제목, 문제 사이의 한 줄) 덜 펴진다 → 6도까지는 비스듬해도 세운다
        long_ = few and not edge and len(gx) > 0.08 * nw and far < 0.05 * len(gx) * q
        if far > (0.025 if long_ else 0.012 if _ruled(L, i, w, W) else 0.0045) * W:                  # 부드러운 펴기 뒤에도 이만큼 남았으면 비스듬한 사진 가장자리 같은 것: 억지로 세우면 옆 글자가 찌그러진다
            continue
        ex = int(0.03 * nw)                                   # 줄 끝에서 조금 더 이어 준다
        gx2 = np.arange(gx[0] - ex, gx[-1] + ex + 1)
        gy2 = np.interp(gx2, gx, gy)
        ok = (gx2 >= 0) & (gx2 < nw)
        gx2, gy2 = gx2[ok], gy2[ok]
        fade = np.clip(1 - np.maximum(gx[0] - gx2, gx2 - gx[-1]) / (ex + 1), 0.02, 1)
        wt = np.exp(-((Y - gy2) / max(sg, 3.5 * far)) ** 2) * fade * (12 if edge else 1)
        num[:, gx2] += wt * (c - gy2)
        den[:, gx2] += wt
    f = num / den
    return cv2.GaussianBlur(f, (0, 0), sigmaX=0.8, sigmaY=0.6) if axis else cv2.GaussianBlur(f, (0, 0), sigmaX=0.8, sigmaY=0.6).T


def _at(f, x, y, q):
    """격자 그림 f(q px마다)를 점들에서 읽는다(쌍선형)"""
    sh = np.shape(x)
    x, y = np.asarray(x, np.float64).ravel() / q, np.asarray(y, np.float64).ravel() / q
    x, y = np.clip(x, 0, f.shape[1] - 1.001), np.clip(y, 0, f.shape[0] - 1.001)
    i, j = x.astype(int), y.astype(int)
    a, b = x - i, y - j
    return ((f[j, i] * (1 - a) + f[j, i + 1] * a) * (1 - b) + (f[j + 1, i] * (1 - a) + f[j + 1, i + 1] * a) * b).astype(np.float32).reshape(sh)


def _solve(flat, tracker, max_frac, rounds, log, few=False):
    """거꾸로 가는 격자 지도(8px마다)와 가장 크게 옮긴 거리"""
    H, W = flat.shape[:2]
    q = 8
    lx, ly = np.meshgrid(np.arange(W // q + 2, dtype=np.float32) * q, np.arange(H // q + 2, dtype=np.float32) * q)
    gh, gw = lx.shape
    htr, vtr = tracker(flat)
    he, ve = edge_tracks(flat)
    pts = [[np.asarray(t, np.float64).copy() for t in g] for g in (htr, vtr, he, ve)]
    memo = {}
    lams = (6.0, 1.0, 0.15, 0.03) if few else (6.0, 1.0, 0.15)      # 크게 휜 쪽은 위쪽 몇 줄만 따로 휘기도 한다
    PX, PY = lx.copy(), ly.copy()                 # 격자점들이 옮겨 간 자리
    at = lambda f, x, y: _at(f, x, y, q)
    for r in range(rounds + 1):
        fy, iy = field(pts[0], 1, W, H, pts[2], lams, memo, few)
        fx, ix = field(pts[1], 0, W, H, pts[3], memo=memo)
        last = r == rounds or (fy is None and fx is None)
        log(f"    남은 휨 {r + 1}: 가로 줄 {iy['n']}개 {iy['before']:.2f}→{iy['after']:.2f}px, 세로 {ix['n']}개 {ix['before']:.2f}→{ix['after']:.2f}px"
            f", 원래 모양으로 둔 것 {len(iy['own']) + len(ix['own'])}개" + (" → 줄마다 곧게" if last else ""))
        if last:
            fy, fx = snap(iy["keep"], 1, W, H, few), snap(ix["keep"], 0, W, H, few)
            up = lambda f: np.zeros((gh, gw), np.float32) if f is None else f.astype(np.float32)
        else:
            up = lambda f: np.zeros((gh, gw), np.float32) if f is None else _bicubic(f, W, H, lx, ly)
        dx, dy = up(fx), up(fy)
        ax, ay = at(dx, PX, PY), at(dy, PX, PY)
        PX, PY = PX + ax, PY + ay
        for g in pts:
            for t in g:
                mx, my = at(dx, t[:, 0], t[:, 1]), at(dy, t[:, 0], t[:, 1])
                t[:, 0] += mx
                t[:, 1] += my
        if last:
            break
    DX, DY = PX - lx, PY - ly
    total = float(np.hypot(DX, DY).max())
    if total > max_frac * max(W, H):
        log(f"    (너무 크게 옮겨야 해서 그만둠: {total:.0f}px)")
        return None, None, 0.0
    if total < 0.7:
        return None, None, 0.0
    ux, uy = lx - DX, ly - DY                     # 거꾸로(나온 자리 → 들어온 자리)
    for _ in range(8):
        ux, uy = lx - at(DX, ux, uy), ly - at(DY, ux, uy)
    return ux, uy, total


def unbend(flat, tracker, max_frac=0.05, rounds=3, log=lambda s: None, few=False):
    """휜 줄·가장자리를 곧게 편다. 줄은 한 번만 찾고 점들만 옮겨 가며 되풀이한 뒤, 편 그림에서 한 번 더 재서 남은 1~2px을 맞춘다.
    그림은 언제나 처음 것에서 한 번만 옮긴다(두 번 옮기면 흐려진다). few: 크게 휜 것이 확실한 쪽이라 줄이 몇 개뿐이어도 믿는다.
    돌려주는 값: (그림, 가장 크게 옮긴 거리 px)"""
    H, W = flat.shape[:2]
    X, Y = np.meshgrid(np.arange(W, dtype=np.float32) / 8, np.arange(H, dtype=np.float32) / 8)
    draw = lambda a, b: cv2.remap(flat, cv2.remap(a, X, Y, 1), cv2.remap(b, X, Y, 1), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    ux, uy, mv = _solve(flat, tracker, max_frac, rounds, log, few)
    if ux is None:
        return flat, 0.0
    out = draw(ux, uy)
    for _ in range(2):
        vx, vy, m2 = _solve(out, tracker, 0.03 if few else 0.01, 0, log, few)
        if vx is None:
            break
        ux, uy = _at(ux, vx, vy, 8), _at(uy, vx, vy, 8)
        out = draw(ux, uy)
        if m2 < 1.2:
            break
    return out, mv


def _bicubic(f, W, H, x, y):
    ny, nx = f.shape
    return cv2.remap(f.astype(np.float32), x / W * (nx - 1), y / H * (ny - 1), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
