"""종이의 굴곡을 '확실히 아는 곳'만으로 알아낸다: 글줄·표 선은 종이 위에서 곧은 가로·세로이므로 그 선이 지나는 칸의 기울기는 안다.
빈 곳은 모르는 칸으로 두고 아는 칸들 사이를 매끈하게 잇는다. 기울기가 갑자기 바뀌는 곳(접힌 자리·책 가운데)은 꺾임을 허락한다.
찍자마자 보여 줄 스캔에서도 쓸 만큼 가볍다(1초 안팎)."""
import cv2
import numpy as np

NX, NY = 22, 30      # 칸의 꼭짓점 수(가로, 세로)


def _weights(p, w, h):
    """점마다 둘러싼 꼭짓점 네 개의 번호와 몫"""
    fx, fy = np.clip(p[:, 0] / w, 0, 1) * (NX - 1), np.clip(p[:, 1] / h, 0, 1) * (NY - 1)
    i, j = np.minimum(fx.astype(int), NX - 2), np.minimum(fy.astype(int), NY - 2)
    u, v = fx - i, fy - j
    n = j * NX + i
    return np.stack([n, n + 1, n + NX, n + NX + 1], 1), np.stack([(1 - u) * (1 - v), u * (1 - v), (1 - u) * v, u * v], 1)


def _normal(idx, c, wt):
    """성긴 식들(줄마다 꼭짓점 번호 idx, 계수 c, 무게 wt)의 정규 방정식 행렬"""
    n = NX * NY
    a = np.repeat(idx, idx.shape[1], 1) * n + np.tile(idx, (1, idx.shape[1]))
    v = np.repeat(c, c.shape[1], 1) * np.tile(c, (1, c.shape[1])) * wt[:, None]
    return np.bincount(a.ravel(), weights=v.ravel(), minlength=n * n).reshape(n, n)


def _smooth():
    """꺾임(이웃 세 꼭짓점의 두 번 차분·뒤틀림)과 기울기(한 번 차분) 식"""
    I = np.arange(NX * NY).reshape(NY, NX)
    b = np.concatenate([np.stack([I[:, :-2], I[:, 1:-1], I[:, 2:], I[:, 2:]], -1).reshape(-1, 4),
                        np.stack([I[:-2], I[1:-1], I[2:], I[2:]], -1).reshape(-1, 4)])
    q = np.stack([I[:-1, :-1], I[:-1, 1:], I[1:, :-1], I[1:, 1:]], -1).reshape(-1, 4)
    idx = np.concatenate([b, q])
    c = np.concatenate([np.tile([1.0, -2, 1, 0], (len(b), 1)), np.tile([1.0, -1, -1, 1], (len(q), 1))])
    G = []
    for s in (np.stack([I[:, :-1], I[:, 1:]], -1).reshape(-1, 2), np.stack([I[:-1], I[1:]], -1).reshape(-1, 2)):
        G.append(_normal(s, np.tile([-1.0, 1], (len(s), 1)), np.ones(len(s))))
    return idx, c, G


_S = None


def _solve(tracks, k, w, h, soft=0.35, rounds=3):
    """한 선 위의 점들은 고친 뒤 k축 값(0: x, 1: y)이 같아야 한다 → 꼭짓점마다 옮길 양(px)"""
    global _S
    if _S is None:
        _S = _smooth()
    ai, ac, (Gx, Gy) = _S
    # 선을 따라가는 쪽 기울기는 재서 알고, 줄과 줄 사이 간격은 거의 그대로라고 본다(모르는 쪽으로 멋대로 늘어나지 않게)
    BB = 3e-4 * (Gx if k else Gy) + 0.06 * (Gy if k else Gx)
    BB[np.diag_indices_from(BB)] += 1e-5
    a0, c0 = _weights(np.concatenate([t[:-1] for t in tracks]), w, h)
    a1, c1 = _weights(np.concatenate([t[1:] for t in tracks]), w, h)
    ri, rc = np.concatenate([a1, a0], 1), np.concatenate([c1, -c0], 1)
    d = -np.concatenate([np.diff(t[:, k]) for t in tracks])
    s = 0.0012 * max(w, h)          # 한 토막에서 이만큼은 읽기 오차
    e, f = np.ones(len(ai)), np.ones(len(d))
    x = np.zeros(NX * NY)
    for _ in range(rounds):
        M = _normal(ri, rc, f) + soft * _normal(ai, ac, e) + BB
        x = np.linalg.solve(M, np.bincount(ri.ravel(), weights=(rc * (f * d)[:, None]).ravel(), minlength=NX * NY))
        f = 1 / np.maximum(1, np.abs((x[ri] * rc).sum(1) - d) / (2 * s))     # 어긋나는 줄은 덜 믿는다
        e = 1 / np.maximum(1, np.abs((x[ai] * ac).sum(1)) / (3 * s))         # 크게 꺾인 곳은 접힌 자리로 보고 놓아준다
    return x.reshape(NY, NX)


def _known(tracks, w, h):
    """아는 칸의 몫"""
    g = np.zeros((14, 10), bool)
    for t in tracks:
        g[np.minimum((t[:, 1] / h * 14).astype(int), 13), np.minimum((t[:, 0] / w * 10).astype(int), 9)] = True
    return float(g.mean())


def _field(tracks, w, h, least, sure=False):
    """고친 자리(칸 꼭짓점) → 원래 자리 (sx, sy)와 가장 크게 옮긴 양. 아는 곳이 너무 적거나 고칠 것이 없으면 None"""
    H = [np.asarray(t, np.float64) for t in tracks[0] if len(t) >= 3]
    V = [np.asarray(t, np.float64) for t in tracks[1] if len(t) >= 3]
    if not (sure and len(H) >= 4) and (len(H) < 6 or _known(H, w, h) < 0.12):
        return None
    v = _solve(H, 1, w, h)
    v = v - np.median(v)
    u = _solve(V, 0, w, h) if len(V) >= 2 else np.zeros_like(v)
    u = u - np.median(u)
    big = float(max(np.abs(u).max(), np.abs(v).max()))
    if big < least * max(w, h) or big > 0.12 * max(w, h):
        return None
    gx, gy = _mesh(w, h)
    U, W_ = u.astype(np.float32), v.astype(np.float32)
    sx, sy = gx.copy(), gy.copy()
    for _ in range(6):               # (x+u, y+v) = 고친 자리 → 되풀이해 거꾸로 찾는다
        a, b = sx / (w - 1) * (NX - 1), sy / (h - 1) * (NY - 1)
        sx = gx - cv2.remap(U, a, b, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        sy = gy - cv2.remap(W_, a, b, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return sx, sy, big


def _mesh(w, h):
    gx, gy = np.meshgrid(np.linspace(0, w - 1, 4 * NX), np.linspace(0, h - 1, 4 * NY))
    return gx.astype(np.float32), gy.astype(np.float32)


def _full(mx, my, w, h):
    """칸 꼭짓점의 표 → 화소마다의 표(꼭짓점이 그림의 양 끝에 놓이게)"""
    ax, ay = _linear(mx.shape[1], w), _linear(mx.shape[0], h)     # cv2.remap으로 늘리면 칸을 32로만 나눠 글자가 계단진다
    return [(ay @ m @ ax.T).astype(np.float32) for m in (mx, my)]


def _linear(n, N):
    """점 n개를 N개로 늘리는 1차 보간 행렬(N×n)"""
    t = np.linspace(0, n - 1, N)
    i = np.minimum(t.astype(int), n - 2)
    A = np.zeros((N, n))
    k = np.arange(N)
    A[k, i], A[k, i + 1] = 1 - (t - i), t - i
    return A


def bands(page):
    """진하게 칠한 넓은 띠(제목 띠·표 머리)의 윗변과 아랫변 — 글이 적은 쪽에서도 확실히 곧아야 하는 선"""
    k = 800.0 / max(page.shape[:2])
    g = cv2.resize(cv2.cvtColor(page, cv2.COLOR_BGR2GRAY), None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    h, w = g.shape
    m = cv2.morphologyEx((g < 0.62 * np.percentile(g, 85)).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))   # 띠 안의 흰 글자를 메운다
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((max(5, h // 90), w // 12), np.uint8))
    n, cc, st, _ = cv2.connectedComponentsWithStats(m, 8)
    out = []
    for i in range(1, n):
        x, y, bw, bh, a = st[i]
        if bw < 0.3 * w or bh > 0.2 * h or a < 0.4 * bw * bh:
            continue
        c = cc[y:y + bh, x:x + bw] == i
        t, b = c.argmax(0).astype(np.float64) + y, y + bh - c[::-1].argmax(0).astype(np.float64)
        th = b - t
        ok = np.abs(th - np.median(th)) < 0.2 * np.median(th) + 1.5            # 다른 것과 붙은 자리는 뺀다
        ok[:max(2, bw // 60)] = ok[-max(2, bw // 60):] = False
        xs = np.nonzero(ok)[0]
        if len(xs) < 0.6 * bw:
            continue
        for e in (t, b):
            q = np.linspace(0, len(xs) - 1, 26).astype(int)
            v = [float(np.median(e[xs[max(0, j - 5):j + 6]])) for j in q]
            out.append(np.stack([(xs[q] + x + 0.5) / k, np.array(v) / k], 1))
    return out


def _off(tracks):
    """아는 가로 줄들이 곧은 가로에서 벗어난 정도(px): 줄 길이로 무게를 준 70 % 자리"""
    v = []
    for t in tracks:
        t = np.asarray(t, np.float64)
        if len(t) >= 3:
            v.append((float(np.sqrt(np.mean((t[:, 1] - t[:, 1].mean()) ** 2))), float(np.ptp(t[:, 0]))))
    if not v:
        return 0.0
    v.sort()
    c = np.cumsum([b for _, b in v])
    return v[int(np.searchsorted(c, 0.7 * c[-1]))][0]


def flatten(page, tracker, passes=2, border=None, least=0.0015):
    """page를 편 그림(고칠 것이 없으면 그대로)과 가장 크게 옮긴 양(px). tracker(그림) → (가로 줄들, 세로 선들): 점 목록들.
    펼 때마다 아는 줄을 다시 재어, 뚜렷이 더 곧아지지 않았으면 그 앞의 것을 쓴다. 이미 곧은 쪽은 건드리지 않는다"""
    h, w = page.shape[:2]
    cur, mx, my, most, was, best = page, None, None, 0.0, None, page
    for n in range(passes + 1):
        H, V = tracker(cur)
        B = bands(cur)
        T = [t for t in H if len(t) >= 3] + B * 3                 # 띠의 변은 글줄보다 또렷하다
        off = _off(T)
        if was is not None:
            if off > 0.93 * was[0]:
                break
            best, most = cur, was[1]
        if n == passes or off < 0.0007 * max(w, h):
            break
        got = _field((T, V), w, h, least, bool(B))
        if got is None:
            break
        sx, sy, big = got
        if mx is None:
            mx, my = sx, sy
        else:                        # 앞서 편 표를 거쳐 처음 그림의 자리로(그림을 두 번 다시 뜨면 흐려진다)
            a, b = sx / (w - 1) * (mx.shape[1] - 1), sy / (h - 1) * (mx.shape[0] - 1)
            ox, oy = _mesh(w, h)     # 그림 밖으로 나간 만큼은 그대로 이어 간다
            dx, dy = mx - ox, my - oy
            mx = sx + cv2.remap(dx, a, b, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            my = sy + cv2.remap(dy, a, b, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        X, Y = _full(mx, my, w, h)
        kw = dict(borderMode=cv2.BORDER_REPLICATE) if border is None else dict(borderMode=cv2.BORDER_CONSTANT, borderValue=border)
        cur = cv2.remap(page, X, Y, cv2.INTER_CUBIC, **kw)
        was = off, max(most, big)
    return best, most
