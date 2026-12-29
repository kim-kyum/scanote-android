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


def top_sheet(runner, img, G):
    """다른 종이 위에 놓인 맨 위 장만 다시 짚은 격자, 또는 None(겹친 종이가 아니다)"""
    r = quad(img, G)
    if r is None or min(r["support"]) < 0.66 or r["value"] < r["now"] + 0.03 or r["area"] < 0.68:
        return None
    h, w = img.shape[:2]
    k = min(1.0, 800.0 / max(h, w))
    A, B = [np.zeros((int(h * k) + 1, int(w * k) + 1), np.uint8) for _ in "ab"]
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
