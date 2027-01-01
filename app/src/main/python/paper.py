"""종이 색으로 종이 찾기: 사진에서 한 가지 옅은 색으로 이어진 큰 덩어리를 찾아, 그 윤곽이 네 변 꼴에 아주 잘 맞을 때만 돌려준다.
scan2svg.find_page_quad(밝기 경계·긴 직선)는 쪽 위의 진한 제목 띠, 옆에 놓인 공책, 스프링에 자주 속았다(제목 띠 아래만 종이로 봐서
윗부분을 잘라 버림). 여기서는 글자·그림·띠를 구멍 메우기로 안에 넣고, 스프링처럼 가는 것은 깎아 낸다.
흰 책상 위의 흰 종이처럼 색으로 가를 수 없으면 None(그때는 예전 방법을 쓴다)."""
import math

import cv2
import numpy as np


def _shrink(m, r):   # 원판으로 깎기·불리기를 거리 그림으로(반지름이 커도 빠르다)
    return (cv2.distanceTransform(m, cv2.DIST_L2, 5) > r).astype(np.uint8)


def _grow(m, r):
    return (cv2.distanceTransform(1 - m, cv2.DIST_L2, 5) <= r).astype(np.uint8)


def _biggest(m):
    cn = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    return max(cn, key=cv2.contourArea) if cn else None


def _fill(shape, c):
    m = np.zeros(shape, np.uint8)
    cv2.drawContours(m, [np.int32(np.round(c)).reshape(-1, 1, 2)], -1, 1, -1)
    return m


def _iou(a, b):
    return float((a & b).sum()) / max(1, int((a | b).sum()))


def _order(q):
    c = q.mean(0)
    q = q[np.argsort(np.arctan2(q[:, 1] - c[1], q[:, 0] - c[0]))]
    return np.roll(q, -int(np.argmin(q.sum(1))), axis=0)


def _hull_quad(c):
    """볼록 껍질을 네 변으로: 변 하나를 없애고 이웃 두 변을 늘려 만나게 하기를, 넓이가 가장 덜 늘어나는 것부터"""
    P = cv2.convexHull(c)
    P = cv2.approxPolyDP(P, 0.004 * cv2.arcLength(P, True), True).reshape(-1, 2).astype(np.float64)
    if len(P) < 4:
        return None
    while len(P) > 4:
        n, best = len(P), None
        for i in range(n):
            a, b, c_, d = P[i - 1], P[i], P[(i + 1) % n], P[(i + 2) % n]
            u, v, w = b - a, c_ - d, d - a
            den = u[0] * v[1] - u[1] * v[0]
            if abs(den) < 1e-6:
                continue
            t, s = (w[0] * v[1] - w[1] * v[0]) / den, (w[0] * u[1] - w[1] * u[0]) / den
            if t < 1 - 1e-6 or s < 1 - 1e-6:
                continue
            X = a + t * u
            e, f = b - X, c_ - X
            ar = abs(e[0] * f[1] - e[1] * f[0]) / 2
            if best is None or ar < best[0]:
                best = (ar, i, X)
        if best is None:
            return None
        _, i, X = best
        j = (i + 1) % n
        P = np.array([X if k == i else P[k] for k in range(n) if k != j])
    return _order(P)


def _side(C, a, b, tol, deg, lo=0.05):
    """외곽선 점 C 가운데 변 a→b 둘레(tol 안)의 것에 곡선을 맞춘다(스프링 구멍처럼 움푹한 곳에 끌리지 않게 절댓값 오차로).
    돌려주는 값: t(0..1)를 넣으면 점을 주는 함수, 없으면 None"""
    d = b - a
    ln = float(np.linalg.norm(d))
    d = d / max(ln, 1e-9)
    n = np.array([-d[1], d[0]])
    t, o = (C - a) @ d / ln, (C - a) @ n
    s = (t > lo) & (t < 1 - lo) & (np.abs(o) < tol)
    if s.sum() < 25 or np.ptp(t[s]) < 0.6:
        return None
    T, O = t[s] * 2 - 1, o[s]
    w = np.ones(len(T))
    for _ in range(12):
        cf = np.polyfit(T, O, deg, w=w)
        w = 1 / np.sqrt(np.maximum(np.abs(O - np.polyval(cf, T)), 0.02 * tol))
    return lambda u: a + np.outer(u, b - a) + np.outer(np.polyval(cf, np.asarray(u) * 2 - 1), n)


def _curvy(c, q, diag):
    """많이 휜 쪽(펼친 공책)의 꼭짓점 넷과 휜 변 넷. 네모에서 얼마나 벗어났는지로 고르지 않고, 윤곽을 꼭짓점에서 잘라 토막마다 곡선을 맞춘다.
    돌려주는 값: (꼭짓점, [변마다 65점]) 또는 None"""
    C = c.reshape(-1, 2).astype(np.float64)
    seg = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.vstack([C, C[:1]]), axis=0), axis=1))]
    n = 1200
    u = np.linspace(0, seg[-1], n, endpoint=False)
    P = np.stack([np.interp(u, seg, np.r_[C[:, i], C[0, i]]) for i in (0, 1)], 1)
    m = max(3, int(0.03 * diag / (seg[-1] / n)))
    a, b = np.roll(P, m, 0) - P, np.roll(P, -m, 0) - P
    ang = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-9)          # 클수록 뾰족하다
    ix = []
    for p in q:                                                                  # 네모 꼭짓점 가까이에서 가장 뾰족한 자리
        d = np.linalg.norm(P - p, axis=1)
        ix.append(int(np.argmax(np.where(d < 0.10 * diag, ang - 1.5 * d / diag, -9))))
    if len(set(ix)) < 4:
        return None
    step = np.diff(np.r_[ix, ix[0]])
    if (np.mod(step, n) > n / 2).sum() > 1:                                      # 윤곽이 거꾸로 도는 것이면 뒤집는다
        P, ix = P[::-1], [n - 1 - i for i in ix]
    ch = []
    for i in range(4):
        L = (ix[(i + 1) % 4] - ix[i]) % n
        if L < 0.05 * n:
            return None
        ch.append(P[(ix[i] + np.arange(L + 1)) % n])
    # 꼭짓점: 둥글게 깎인 자리 밖에서 두 변을 이어 만나는 곳
    cor = []
    for i in range(4):
        L = []
        for h in (ch[i - 1][::-1], ch[i]):
            t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(h, axis=0), axis=1))]
            k = (t > 0.012 * diag) & (t < 0.05 * diag)
            if k.sum() < 4:
                return None
            v = np.polyfit(t[k], h[k], 1)
            L.append((v[1], v[0]))
        (p, d), (r_, e) = L
        den = d[0] * e[1] - d[1] * e[0]
        w = r_ - p
        x = p + (w[0] * e[1] - w[1] * e[0]) / den * d if abs(den) > 0.2 else P[ix[i]]
        g = x - P[ix[i]]                                                         # 윤곽은 반지름 0.008로 둥글게 깎였다 → 진짜 꼭짓점은 거기서 0.41배 거리 안
        cor.append(P[ix[i]] + g * min(1.0, 0.006 * diag / max(np.linalg.norm(g), 1e-6)))
    cor, out = np.array(cor), []
    T = np.linspace(-1, 1, 65)
    for i in range(4):                                                           # 두 꼭짓점을 꼭 지나는 곡선
        a, b = cor[i], cor[(i + 1) % 4]
        d = b - a
        ln = np.linalg.norm(d)
        nr = np.array([-d[1], d[0]]) / ln
        t, o = (ch[i] - a) @ d / ln ** 2 * 2 - 1, (ch[i] - a) @ nr
        k = (t > -0.9) & (t < 0.9)
        if k.sum() < 12:
            return None
        V = lambda x: (1 - x ** 2)[:, None] * np.stack([x ** j for j in range(5)], 1)
        w = np.ones(k.sum())
        for _ in range(8):
            cf = np.linalg.lstsq(V(t[k]) * w[:, None], o[k] * w, rcond=None)[0]
            w = 1 / np.sqrt(np.maximum(np.abs(o[k] - V(t[k]) @ cf), 0.0008 * diag))
        out.append(a + np.outer((T + 1) / 2, d) + np.outer(V(T) @ cf, nr))
    return cor, out


def _straight(c, q, diag):
    """네 변을 외곽선 점에 곧은 선으로 다시 맞춘 꼭짓점"""
    C, L = c.reshape(-1, 2).astype(np.float64), []
    for i in range(4):
        f = _side(C, q[i], q[(i + 1) % 4], 0.03 * diag, 1, 0.08)
        p = f([0.0, 1.0]) if f else np.array([q[i], q[(i + 1) % 4]])
        L.append((p[0], p[1] - p[0]))
    out = []
    for i in range(4):
        (p, u), (r, v) = L[i - 1], L[i]
        den = u[0] * v[1] - u[1] * v[0]
        if abs(den) < 1e-3 * np.linalg.norm(u) * np.linalg.norm(v):
            return q
        w = r - p
        out.append(p + (w[0] * v[1] - w[1] * v[0]) / den * u)
    return np.array(out)


def _lab(img, side):
    k = side / float(max(img.shape[:2]))
    sm = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else img
    lab = cv2.cvtColor(sm.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)
    return cv2.GaussianBlur(cv2.medianBlur(lab, 5), (0, 0), 0.8), min(k, 1.0)


def _blob(lab, col, T, cut=0.022):
    """색 col(±T)의 가장 큰 덩어리: 글자·그림을 메우고 가는 것(스프링)을 깎은 윤곽. 없으면 None"""
    H, W = lab.shape[:2]
    D = math.hypot(H, W)
    g, r = int(0.05 * D), cut * D
    m = ((np.hypot(lab[..., 1] - col[1], lab[..., 2] - col[2]) < T)
         & (lab[..., 0] > 0.62 * col[0]) & (lab[..., 0] < 1.35 * col[0])).astype(np.uint8)
    m = cv2.copyMakeBorder(m, g, g, g, g, cv2.BORDER_CONSTANT)
    m = _shrink(_grow(m, 0.008 * D), 0.008 * D + 1.5)
    c = _biggest(m)
    if c is None or cv2.contourArea(c) < 0.05 * H * W:
        return None
    m = _grow(_fill(m.shape, c), 1.5)
    # 사진 가장자리에 닿은 종이는 바깥까지 이어진 것으로 보고 깎는다(모서리가 둥글게 깎이지 않게)
    m[:g], m[-g:] = m[g], m[-g - 1]
    m[:, :g], m[:, -g:] = m[:, g:g + 1], m[:, -g - 1:-g]
    c = _biggest(_shrink(m, r))
    if c is None:
        return None
    return _biggest(_grow(_fill(m.shape, c), r)[g:-g, g:-g].copy())


def spine(img, side=900):
    """펼친 스프링 공책의 스프링 줄. 고리마다 생기는 어두운 구멍이 한 줄로, 같은 간격으로 늘어선 것을 찾는다.
    돌려주는 값: (한쪽 끝, 다른 끝, 고리 반너비) — img의 px, 또는 None"""
    k = side / float(max(img.shape[:2]))
    g = cv2.cvtColor(cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    H, W = g.shape
    bg = cv2.GaussianBlur(cv2.morphologyEx(g, cv2.MORPH_CLOSE, np.ones((31, 31), np.uint8)), (0, 0), 8).astype(np.float32)
    m = ((g < 0.7 * bg) & (bg > 60)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))            # 글자 획은 여기서 사라진다
    n, _, st, cen = cv2.connectedComponentsWithStats(m, 8)
    ok = [i for i in range(1, n) if 9 <= st[i][4] <= 500 and max(st[i][2], st[i][3]) <= 0.05 * side]
    if not 12 <= len(ok) <= 900:
        return None
    P = cen[ok]
    best = None
    rng = np.random.default_rng(3)
    for t in range(1500):
        i, j = rng.integers(0, len(P), 2)
        d = P[j] - P[i]
        L = math.hypot(*d)
        if L < 0.25 * side:
            continue
        d = d / L
        off = np.abs((P[:, 0] - P[i, 0]) * d[1] - (P[:, 1] - P[i, 1]) * d[0])
        s_ = np.sort(((P - P[i]) @ d)[off < 0.009 * side])
        if len(s_) < 12:
            continue
        s_ = s_[np.r_[True, np.diff(s_) > 0.006 * side]]                       # 한 고리에서 둘로 나뉜 구멍은 하나로
        gap = np.diff(s_)
        step = float(np.median(gap))
        if not 0.012 * side <= step <= 0.06 * side or len(s_) < 12 or np.ptp(s_) < 0.36 * side:
            continue
        g2 = np.pad(gap, 3, "edge")                                             # 비스듬히 찍으면 간격이 서서히 달라진다 → 이웃 간격과 견준다
        loc = np.median(np.stack([g2[q_:q_ + len(gap)] for q_ in range(7)]), axis=0)
        near = float((np.abs(gap - loc) < 0.18 * loc).mean())
        if near < 0.7:
            continue
        q = len(s_) * near
        if best is None or q > best[0]:
            best = (q, P[i] + d * s_[0], P[i] + d * s_[-1], step, len(s_))
    if best is None:
        return None
    return best[1] / k, best[2] / k, best[3] / k


def cut_spread(img):
    """펼친 공책을 비스듬히 찍어 옆쪽이 조금 같이 들어온 사진: 스프링 줄 너머(종이가 적게 보이는 쪽)를 까맣게 칠한 사진을 돌려준다.
    스프링이 없거나, 너머에 종이가 거의 없으면(쪽 하나만 찍은 것) None"""
    r = spine(img)
    if r is None:
        return None
    a, b, step = r
    H, W = img.shape[:2]
    d = (b - a) / math.hypot(*(b - a))
    nrm = np.array([-d[1], d[0]])
    far = 3.0 * max(H, W)
    lab = cv2.cvtColor(img.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)
    mid = _fill((H, W), np.array([a + nrm * 2 * step, b + nrm * 2 * step, b - nrm * 2 * step, a - nrm * 2 * step])) > 0
    top = lab[mid][lab[mid][:, 0] >= np.percentile(lab[mid][:, 0], 60)]
    col = np.median(top, axis=0)                                                # 스프링 둘레의 종이 색(책상은 색이 다르다)
    lit = ((lab[..., 0] > 0.68 * col[0]) & (np.hypot(lab[..., 1] - col[1], lab[..., 2] - col[2]) < 9)).astype(np.uint8)
    area = []
    for sg in (1, -1):
        poly = np.array([a - d * far, b + d * far, b + d * far + sg * nrm * far, a - d * far + sg * nrm * far])
        area.append(int((_fill((H, W), poly) * lit).sum()))
    small = int(np.argmin(area))
    if area[small] < 0.04 * H * W or area[small] > 0.7 * area[1 - small]:
        return None
    sg = (1, -1)[small]
    o = -sg * nrm * 0.75 * step                                                 # 고리까지 넣어 자른다
    poly = np.array([a - d * far + o, b + d * far + o, b + d * far + sg * nrm * far, a - d * far + sg * nrm * far])
    out = img.copy()
    out[_fill((H, W), poly) > 0] = 0
    return out


def _seen(q, W, H):
    """네 변마다 사진 안에 보이는 길이의 몫"""
    t = np.linspace(0, 1, 101)[:, None]
    out = []
    for i in range(4):
        p = q[i] * (1 - t) + q[(i + 1) % 4] * t
        out.append(float(((p[:, 0] > 0) & (p[:, 1] > 0) & (p[:, 0] < W - 1) & (p[:, 1] < H - 1)).mean()))
    return out


def find(img, side=480, fine=1200, n=16, min_iou=0.985, spread=True):
    """돌려주는 값: dict(quad (4,2) TL TR BR BL, edges 변 네 개 [(n+1,2)], poly 윤곽, iou, area(사진 대비), color) 또는 None. 좌표는 img의 px."""
    cut = cut_spread(img) if spread else None
    if cut is not None:                                                         # 옆쪽이 같이 찍힌 펼친 공책: 스프링에서 잘라 큰 쪽만
        # 네 변이 다 보이는 온전한 종이 한 장이면 스프링이 아니라 줄지은 글자였다(1057: 문제 번호 줄에서 종이 왼쪽이 잘렸다)
        r = find(img, side, fine, n, min_iou, False)
        if r is not None and (r["quad"] > 3).all() and (r["quad"] < np.float64(img.shape[1::-1]) - 3).all():
            return r
        r = find(cut, side, fine, n, 0.93, False)
        if r is not None:
            r["cut"] = True
            return r
    lab, k = _lab(img, side)
    H, W = lab.shape[:2]
    D = math.hypot(H, W)
    wt = np.float32([0.5, 1.2, 1.2])
    Z = (lab[::5, ::5].reshape(-1, 3) * wt).astype(np.float32)
    cv2.setRNGSeed(1)
    _, lb, ce = cv2.kmeans(Z, 7, None, (3, 12, 0.8), 1, cv2.KMEANS_PP_CENTERS)
    cnt, ce = np.bincount(lb.ravel(), minlength=7) / float(len(lb)), ce / wt
    res, loose = [], []
    for i in np.argsort(-cnt):
        if cnt[i] < 0.04 or ce[i][0] < 45 or math.hypot(ce[i][1], ce[i][2]) > 28:   # 아주 어둡거나 색이 진한 것은 종이가 아니다
            continue
        last, near = None, []
        for T in (5, 8, 12):
            c = _blob(lab, ce[i], T)
            if c is None:
                continue
            A = cv2.contourArea(c) / (H * W)
            near.append(A)
            if not 0.08 <= A <= 0.93 or last and abs(A - last) < 0.003:
                continue
            last = A
            p = c.reshape(-1, 2)
            edge = (p[:, 0] <= 1) | (p[:, 1] <= 1) | (p[:, 0] >= W - 2) | (p[:, 1] >= H - 2)
            if edge.mean() > 0.15:   # 종이가 사진 밖으로 넘친다 → 네 변을 다 볼 수 없다
                continue
            q = _hull_quad(c)
            if q is None:
                continue
            q = _straight(c, q, D)
            # 모서리 하나가 사진 밖으로 조금 나간 것(1054: 표 아래 40%가 통째로 잘렸다)은 보이는 변을 이어 모서리를 짐작한다
            if edge.mean() > 0.04 and (min(_seen(q, W, H)) < 0.6 or (q < -0.03 * D).any() or (q > np.float64([W, H]) + 0.03 * D).any()):
                continue
            M, Q = _fill((H, W), c), _fill((H, W), q)
            v = _iou(M, Q)
            if v >= min_iou:
                res.append((A, T, v, ce[i], q, Q))
            elif v >= 0.965 and not edge.any():
                loose.append((A, T, v, ce[i], q, Q, near, M))
    if not res:
        # 귀가 말리거나 여러 장을 겹쳐 네모에서 조금 벗어난 종이(1057: 0.984가 기준 0.985에 걸려 바닥까지 종이로 봤다):
        # 색을 넉넉히 잡아도 넓이가 그대로이고 둘레와 뚜렷이 갈리면 종이다
        for r in loose:
            m = r[7]
            ring = (_grow(m, 0.03 * D) > 0) & (_grow(m, 0.008 * D) == 0)
            a, b = np.median(lab[_shrink(m, 0.02 * D) > 0], 0), np.median(lab[ring], 0)
            near = (np.hypot(lab[..., 1] - r[3][1], lab[..., 2] - r[3][2]) < 8) & (lab[..., 0] > 0.7 * r[3][0]) & ring
            if len(r[6]) == 3 and max(r[6]) < 1.04 * min(r[6]) and near.sum() < 0.12 * ring.sum() and \
                    (a[0] - b[0] > 10 or math.hypot(a[1] - b[1], a[2] - b[2]) > 9):
                res.append(r[:6])
    if not res:
        return None
    top = max(res, key=lambda r: r[0])
    A, T, v, col, q, Q = min((r for r in res if _iou(r[5], top[5]) > 0.94), key=lambda r: (r[1], -r[2]))
    # 고른 색으로 더 큰 그림에서 윤곽을 다시: 휜 테두리까지 그대로
    lab2, k2 = _lab(img, fine) if fine > side and max(img.shape[:2]) > 1.2 * side else (lab, k)
    # 스프링에서 자른 쪽은 스프링이 이미 없으니 조금만 깎는다(모서리가 덜 둥글어진다)
    c = _blob(lab2, col, T, 0.008 if min_iou < 0.985 else 0.022)
    if c is None:
        return None
    D2, q2 = math.hypot(*lab2.shape[:2]), q * (k2 / k)
    if lab2 is not lab:
        # 제목 띠 위의 좁은 여백(종이 높이의 1~2%)은 작은 그림에서 사라져 띠 아래를 종이 끝으로 봤다(1052) → 큰 그림의 윤곽이 더 넓으면 그것으로
        F = _fill(lab2.shape[:2], c)
        if F.sum() > 1.012 * _fill(lab2.shape[:2], q2).sum():
            q3 = _hull_quad(c)
            if q3 is not None:
                q3 = _straight(c, q3, D2)
                if _iou(F, _fill(lab2.shape[:2], q3)) >= min_iou:
                    q2 = q3
    C = c.reshape(-1, 2).astype(np.float64)
    q2 = _straight(c, q2, D2)
    h2, w2 = lab2.shape[:2]                                                      # 사진 끝에 걸린 점은 종이 끝이 아니다
    inn = (C[:, 0] > 2) & (C[:, 1] > 2) & (C[:, 0] < w2 - 3) & (C[:, 1] < h2 - 3)
    if 0.04 < 1 - inn.mean():
        C = C[inn]
    fs = [_side(C, q2[i], q2[(i + 1) % 4], 0.03 * D2, 5 if fine else 3) for i in range(4)]
    u = np.linspace(0, 1, 65)
    cur = [f(u) if f else np.linspace(q2[i], q2[(i + 1) % 4], 65) for i, f in enumerate(fs)]
    # 꼭짓점: 이웃한 두 곡선의 끝을 평균하고, 곡선 끝을 거기에 맞춘다
    cor = np.array([(cur[i - 1][-1] + cur[i][0]) / 2 for i in range(4)])
    if min_iou < 0.985:                                                          # 스프링에서 자른 펼친 공책: 변이 많이 휜다
        cv_ = _curvy(c, q2, D2)
        if cv_ is not None:
            cor, cur = cv_
    out = []
    for i in range(4):
        p, t = cur[i], u[:, None]
        p = p + (1 - t) * (cor[i] - p[0]) + t * (cor[(i + 1) % 4] - p[-1])
        out.append(p[np.round(np.linspace(0, 64, n + 1)).astype(int)] / k2)
    return dict(quad=cor / k2, edges=out, poly=C / k2, iou=v, area=A, color=col)


def fit_of(poly, edges, shape, side=480):
    """네 변(꺾은선)으로 두른 곳이 종이 윤곽 poly와 겹치는 정도(0~1)"""
    k = side / float(max(shape[:2]))
    wh = (int(shape[0] * k) + 1, int(shape[1] * k) + 1)
    return _iou(_fill(wh, np.asarray(poly) * k), _fill(wh, np.concatenate(edges) * k))


def outside_uniform(img, poly, edges, side=300):
    """edges 안이지만 종이(poly) 밖인 곳이 한 가지 색인가: 색 있는 종이 안의 흰 상자를 종이로 잘못 본 것일 수 있다"""
    k = side / float(max(img.shape[:2]))
    sm = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(sm.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)
    a, b = _fill(sm.shape[:2], np.concatenate(edges) * k), _fill(sm.shape[:2], np.asarray(poly) * k)
    m = (a > 0) & (_grow(b, 2) == 0)
    if m.sum() < 0.03 * max(1, a.sum()):
        return False
    P = lab[m]
    return float(np.percentile(np.linalg.norm(P - np.median(P, 0), axis=1), 85)) < 8.0   # 책상·공책·그늘이 섞였으면 넓다


def drop_streaks(page, depth=0.06):
    """편 쪽의 변에 남은 줄무늬(사진 밖을 펴느라 맨 끝 색이 그대로 늘어난 것)와 거기 이어진 책상을 종이 색으로 덮는다(1065 신문).
    늘어난 자리는 변에서 안쪽으로 값이 똑같다: 인쇄한 띠·사진은 결이 있어 걸리지 않는다. 돌려주는 값: (그림, 덮은 변 수)"""
    out, n_done = page, 0
    for rot in range(4):
        z = np.rot90(out, rot)
        H, W = z.shape[:2]
        d = int(depth * H)
        q = z[:d].astype(np.float32)
        L, c = q.mean(2), q.max(2) - q.min(2)
        same = np.abs(np.diff(q[:7], axis=0)).max((0, 2)) < 1.6
        dark = (L[0] < 246) | (c[0] > 8)
        deep = (L[0] < 205) | (c[0] > 40)
        on = same & dark
        if (on & deep).sum() < 0.01 * W or (deep & ~same).sum() > 0.5 * (on & deep).sum():
            continue
        clear = (L > 232) & (c < 16)                                   # 안쪽으로 가며 처음 만나는 종이(석 줄 이어서)
        clear = clear[:-2] & clear[1:-1] & clear[2:]
        at = np.where(clear.any(0), clear.argmax(0), -1)
        at = np.where(on & (at >= 0), at, 0)
        r = max(4, int(0.012 * W))
        at = np.where(on, cv2.dilate(np.float32(at)[None], np.ones((1, 2 * r + 1)))[0], 0) if at.any() else at     # 띠의 흐린 옆자락은 옆 칸의 깊이만큼
        if not at.any():
            continue
        m = (np.arange(d)[:, None] < (at + 4 * (at > 0))[None]).astype(np.float32)
        m = np.clip(cv2.GaussianBlur(cv2.dilate(m, np.ones((1, 7))), (0, 0), 1.2), 0, 1)[..., None]
        m[: max(1, int(at.max()) // 2)] = np.maximum(m[: max(1, int(at.max()) // 2)], (at > 0)[None, :, None])
        if out is page:
            out = page.copy()
        np.rot90(out, rot)[:d] = np.clip(q * (1 - m) + 255 * m, 0, 255).astype(np.uint8)
        n_done += 1
    return out, n_done


def drop_under(page, depth=0.04):
    """편 쪽(조명 고르기 전)의 네 변 안쪽에서, 그 쪽 밑에 깔린 다른 종이·책상이 드러난 띠를 찾아 종이 색으로 덮는다.
    변을 40칸으로 나눠 칸마다 '갑자기 색이 달라져 변까지 계속 다른' 자리를 찾고, 그 자리들이 매끈한 선일 때만.
    돌려주는 값: (그림, 덮은 변 수)"""
    lab_ = cv2.GaussianBlur(cv2.cvtColor(page.astype(np.float32) / 255, cv2.COLOR_BGR2LAB), (0, 0), 1.5)
    out, n_done = page.copy(), 0
    px = lab_[::8, ::8].reshape(-1, 3)
    white = np.median(px[px[:, 0] >= np.percentile(px[:, 0], 50)], axis=0)       # 이 쪽의 종이 색
    for rot in range(4):   # 아래 변만 보고, 그림을 돌려 가며
        lab, o = np.rot90(lab_, rot), np.rot90(out, rot)
        H, W = lab.shape[:2]
        d = int(depth * H)
        B = np.linspace(0, W, 41).astype(int)
        cut, xs = np.zeros(40), (B[:-1] + B[1:]) / 2.0
        for j in range(40):
            z = np.median(lab[H - 2 * d:, B[j]:B[j + 1]], axis=1)          # 칸의 가로 가운데값: 글자 획에 안 끌린다
            w_ = z * np.float32([1, 2, 2])                                  # 색 차이는 두 배로(밝기는 그늘로도 달라진다)
            # 위에서부터: 바로 위 종이와 견줘 갑자기(8px 안에) 달라지고, 거기서 변까지 다시 같아지지 않는 첫 자리
            for k in range(d, 2 * d - 4):
                ref = np.median(w_[k - 24:k - 4], axis=0)
                if np.linalg.norm(w_[k + 3] - ref) < 4 or np.linalg.norm(w_[k - 4] - ref) > 2.5:
                    continue
                if ref[0] < 0.6 * white[0] or np.hypot(ref[1] / 2 - white[1], ref[2] / 2 - white[2]) > 7:
                    continue            # 바로 위가 종이가 아니라 제목 띠·그림이면 그 아래(밖)가 오히려 종이다
                if (np.linalg.norm(w_[k + 3:] - ref, axis=1) > 3.5).mean() >= 0.92:
                    cut[j] = 2 * d - k + 3
                    break
        ok = (cut >= 0.003 * H) & (cut < 0.95 * d)
        if ok.sum() < 26:
            continue
        w = ok.astype(float)
        for _ in range(8):
            cf = np.polyfit(xs / W, cut, 2, w=w)
            e = np.abs(cut - np.polyval(cf, xs / W))
            w = ok / np.sqrt(np.maximum(e, 1.0))
        if (e[ok] < 0.006 * H).sum() < 24:
            continue
        yy = np.polyval(cf, np.arange(W) / float(W)) + 0.0025 * H
        # 덮을 띠 안에 글자가 있으면 쪽의 내용이다(1052: 표 머리의 '문항'과 갈색 제목 띠를 덮어 버렸다) → 그 변은 그대로 둔다
        L_ = lab[H - 2 * d:, :, 0].astype(np.float32)
        # 가로로만 본 획(가로 띠·테두리는 안 걸린다)이 한 줄에 여덟 번 넘게 나타나면 글자 줄이다
        dep, near = 2 * d - np.arange(2 * d), []                              # 아래 변에서 잰 깊이
        for m_ in (cv2.MORPH_BLACKHAT, cv2.MORPH_TOPHAT):
            v_ = cv2.morphologyEx(L_, m_, np.ones((1, 15), np.uint8))
            v_ = v_ > max(8, 0.4 * float(np.percentile(v_, 99.5)))
            runs = (v_[:, 1:] & ~v_[:, :-1]).sum(1)
            near += [int(q) for q in dep[(runs >= 8) & (dep > 2) & (dep < np.percentile(yy, 90) + 2)]]
        if len(near) >= 3:
            lim = min(near) - 2                                               # 글자 바로 앞까지의 깊이
            if not 2 <= lim <= 0.006 * H:
                continue
            yy, cut = np.minimum(yy, lim), np.minimum(cut, lim - 2)           # 사진 끝의 실띠만 덮고 글자 앞에서 멈춘다
        for j in range(40):   # 칸마다 바로 위 종이 색으로
            top = H - int(np.ceil(max(yy[B[j]], yy[B[j + 1] - 1], cut[j] + 2 if ok[j] and e[j] < 0.01 * H else 0)))
            if top >= H:
                continue
            src = o[max(0, top - d):top, B[j]:B[j + 1]].reshape(-1, 3)
            g = src.sum(1)
            o[top:, B[j]:B[j + 1]] = np.median(src[g >= np.percentile(g, 40)], axis=0)
        n_done += 1
    return out, n_done


def drop_corners(flat):
    """크게 휜 쪽을 편 뒤 네 귀퉁이·위아래 끝에 조금 남은 책상·그늘을 종이 색으로 덮는다. 쪽 끝에 인쇄된 색 상자(옆면 찾아보기)는 귀퉁이가 아니라 남는다.
    돌려주는 값: (그림, 덮은 곳 수)"""
    H, W = flat.shape[:2]
    lab = cv2.cvtColor(flat, cv2.COLOR_BGR2LAB).astype(np.float32)
    pap = np.median(lab[::4, ::4].reshape(-1, 3)[lab[::4, ::4, 0].ravel() >= np.percentile(lab[::4, ::4, 0], 60)], axis=0)
    far = np.linalg.norm(cv2.GaussianBlur(lab, (0, 0), 2) - pap, axis=2)
    m = cv2.morphologyEx((far > 14).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    r = max(9, int(0.009 * W))                                                   # 글자 획은 이보다 가늘다 → 글자는 남는다
    m = cv2.copyMakeBorder(m, r, r, r, r, cv2.BORDER_REPLICATE)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (r, r)))[r:-r, r:-r].copy()
    n, cc, st, _ = cv2.connectedComponentsWithStats(m, 8)
    bx, by = 0.12 * W, 0.05 * H
    cover, k = np.zeros((H, W), np.uint8), 0
    for i in range(1, n):
        x, y, w, h, a = st[i]
        on = int(x <= 2) + int(y <= 2) + int(x + w >= W - 2) + int(y + h >= H - 2)
        if not on or on < 2 and a < 0.0012 * W * H and h < 0.05 * H:                        # 작은 것은 끝에 걸린 글자일 수 있다 → 남긴다
            continue
        flatly = (y <= 2 or y + h >= H - 2) and h < by and w > 0.02 * W          # 위나 아래 끝의 띠
        corner = (y + h < 0.2 * H or y > 0.8 * H) and (x <= 2 or x + w >= W - 2) and (w < bx or on >= 2 and w < 2.5 * bx and h < 2 * by)
        thin = (x <= 2 or x + w >= W - 2) and w < 0.022 * W and h > 3 * w          # 옆 끝의 가는 그늘
        if flatly or corner or thin:
            cover[cc == i] = 1
            k += 1
    if not k:
        return flat, 0
    cover = cv2.dilate(cover, np.ones((9, 9), np.uint8))
    a = cv2.GaussianBlur(cover.astype(np.float32), (0, 0), 1.5)[..., None]
    p = cv2.cvtColor(np.uint8([[np.clip(pap, 0, 255)]]), cv2.COLOR_LAB2BGR)[0, 0].astype(np.float32)
    return np.clip(flat * (1 - a) + p * a, 0, 255).astype(np.uint8), k


def drop_rings(flat, band=0.075):
    """조명을 고른 쪽에서, 한 변을 따라 고르게 늘어선 스프링 고리·구멍을 종이 색으로 덮는다(글자 줄의 첫 글자는 걸리지 않게:
    고리는 여덟 개 넘게 거의 같은 간격이고, 크기가 비슷하고, 안쪽으로 이어지는 글이 없다). 돌려주는 값: (그림, 덮은 개수)"""
    lab_ = cv2.cvtColor(flat, cv2.COLOR_BGR2LAB).astype(np.float32)
    paper = np.median(lab_[lab_[..., 0] >= np.percentile(lab_[..., 0], 70)], axis=0)
    ink_ = (np.linalg.norm(lab_ - paper, axis=2) > 14).astype(np.uint8)
    out, total = flat.copy(), 0
    col = cv2.cvtColor(np.uint8([[paper]]), cv2.COLOR_LAB2BGR)[0, 0]
    for rot in range(4):   # 왼쪽 변만 보고, 그림을 돌려 가며
        ink, o = np.rot90(ink_, rot), np.rot90(out, rot)
        H, W = ink.shape
        b = int(band * min(H, W))
        r = max(2, int(0.0022 * H))
        m = cv2.morphologyEx(np.ascontiguousarray(ink[:, :int(1.6 * b)]), cv2.MORPH_CLOSE, np.ones((2 * r + 1, 2 * r + 1), np.uint8))
        n, cc, st, cen = cv2.connectedComponentsWithStats(m, 8)
        it = [i for i in range(1, n) if 0.007 * H <= st[i][3] <= 0.05 * H and 0.006 * H <= st[i][2] and st[i][0] + st[i][2] <= b
              and st[i][4] >= 0.35 * st[i][2] * st[i][3]]
        if len(it) < 8:
            continue
        y = np.array([cen[i][1] for i in it])
        g = np.diff(np.sort(y))
        step = float(np.median(g))
        # 간격: 가운데값의 정수배(가려져 빠진 고리)에 가까운 것이 거의 전부여야 한다
        near = np.abs(g / step - np.round(g / step)) < 0.17
        hs = np.array([st[i][3] for i in it], float)
        if step < 0.015 * H or near.mean() < 0.8 or np.ptp(y) < 0.4 * H or len(it) < 0.55 * np.ptp(y) / step \
                or np.median(np.abs(hs / np.median(hs) - 1)) > 0.3:
            continue
        x1 = int(np.percentile([st[i][0] + st[i][2] for i in it], 90)) + r
        ym = np.zeros(H, bool)
        for i in it:
            ym[st[i][1]:st[i][1] + st[i][3]] = True
        nxt = ink[:, x1 + 2:x1 + 2 + int(0.03 * W)].any(axis=1)
        y0, y1 = int(y.min()), int(y.max())
        if nxt[ym].mean() - nxt[y0:y1][~ym[y0:y1]].mean() > 0.25:   # 고리 옆에만 글이 이어진다 → 고리가 아니라 줄의 첫 글자
            continue
        # 고리가 있는 띠: 그 안에서 끝나는 조각을 모두(부서진 고리 조각, 그림자까지)
        kill = np.zeros(m.shape, np.uint8)
        lim = min(m.shape[1] - 1, int(1.12 * x1) + r)
        for i in range(1, n):
            if st[i][0] + st[i][2] <= lim and st[i][3] <= 0.12 * H or st[i][0] <= 2 and st[i][0] + st[i][2] <= lim:
                kill[cc == i] = 1
        kill = cv2.dilate(kill, np.ones((2 * r + 3, 2 * r + 3), np.uint8))
        o[:, :kill.shape[1]][kill > 0] = col
        total += len(it)
    return out, total


def drop_spiral(flat):
    """펼친 스프링 공책의 고리 줄(쪽 가운데든 가장자리든, 조금 기울었든)을 종이 색으로 덮는다. 돌려주는 값: (그림, 줄 수)
    고리 줄은 세로로 잘라 보면 같은 무늬가 일정한 간격으로 되풀이되고(되풀이 닮음 .8 위: 글줄은 .5 아래), 좌우에 빈 띠가 있다
    (표의 가로줄도 되풀이되지만 옆으로 이어진다)"""
    H0, W0 = flat.shape[:2]
    k = 500.0 / H0
    sm = cv2.resize(flat, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    g = 255 - cv2.cvtColor(sm, cv2.COLOR_BGR2GRAY).astype(np.float32)
    g[g < 25] = 0
    H, W = g.shape
    bw, n = 18, 5
    ch = H // n
    if W < 3 * bw:
        return flat, 0

    def rep(a):
        """되풀이 닮음과 간격: 한 간격 옮긴 것과는 닮고 반 간격 옮긴 것과는 안 닮은 정도"""
        def cc(s):
            u, v = a[:-s] - a[:-s].mean(), a[s:] - a[s:].mean()
            return float((u * v).sum() / (np.sqrt((u * u).sum() * (v * v).sum()) + 1e-6))
        c = {s: cc(s) for s in range(3, 32)}
        return max((c[s] - max(0.0, c[s // 2]), s) for s in range(7, 32))
    cand = []
    for x in range(0, W - bw + 1, 5):
        p = g[:, x:x + bw]
        f = [(p[c * ch:(c + 1) * ch] > 0).mean() for c in range(n)]
        if sum(v > 0.08 for v in f) < 4:
            continue
        r = [rep(p[c * ch:(c + 1) * ch]) if f[c] > 0.08 else (0.0, 0) for c in range(n)]
        v = sorted(q[0] for q in r)
        s = [q[1] for q in r if q[0] > 0.5]
        if v[1] >= 0.6 and v[2] >= 0.78 and len(s) >= 3 and max(s) <= 1.9 * min(s):
            cand.append((v[1] + v[2], x))
    out, total, done = flat, 0, []
    for _, x in sorted(cand, reverse=True):
        if any(abs(x - d) < 3 * bw for d in done):
            continue
        done.append(x)
        # 기울기: 토막마다 잉크의 가운데를 이어 본다
        a, b = 0.0, x + bw / 2
        for w in (1.3 * bw, bw):
            ys, xs = [], []
            for c in range(2 * n):
                y0, y1 = c * H // (2 * n), (c + 1) * H // (2 * n)
                m = a * (y0 + y1) / 2 + b
                l, r = max(0, int(m - w)), min(W, int(m + w) + 1)
                col = g[y0:y1, l:r].sum(0)
                if r - l > 4 and col.sum() > 0:
                    ys.append((y0 + y1) / 2)
                    xs.append(l + float((col * np.arange(r - l)).sum() / col.sum()))
            if len(ys) < 5:
                break
            a = float(np.median([(xs[j] - xs[i]) / (ys[j] - ys[i]) for i in range(len(ys)) for j in range(i + 3, len(ys))]))
            b = float(np.median(np.array(xs) - a * np.array(ys)))
        if abs(a) > 0.12:
            continue
        # 고리 줄을 곧게 세워 좌우 빈 띠를 찾는다
        R = int(2.6 * bw)
        yy, dx = np.mgrid[0:H, -R:R + 1].astype(np.float32)
        st = cv2.remap((g > 0).astype(np.float32), dx + a * yy + b, yy, cv2.INTER_LINEAR, borderValue=0.0)
        frac = cv2.blur(st.mean(0)[None], (3, 1))[0]
        lim = 0.12 * float(frac[R - bw // 2:R + bw // 2].max())
        L = next((d for d in range(3, R) if frac[R - d] <= lim), None)
        Q = next((d for d in range(3, R) if frac[R + d] <= lim), None)
        if L is None or Q is None or L + Q < 6:
            continue
        y = np.arange(H)
        c0 = a * y + b
        poly = np.concatenate([np.stack([c0 - L, y], 1), np.stack([c0 + Q, y], 1)[::-1]]) / k
        poly[[H - 1, H], 1] = H0
        lab = flat[::8, ::8].reshape(-1, 3)
        col = np.median(lab[lab.sum(1) >= np.percentile(lab.sum(1), 60)], axis=0)
        if out is flat:
            out = flat.copy()
        cv2.fillPoly(out, [np.int32(np.round(poly))], col.tolist())
        total += 1
    return out, total


def drop_outside(flat):
    """종이 밖으로 드러난 어두운 바닥·책상(쪽 가장자리에 닿은 비스듬한 큰 어두운 면)을 종이 색으로 덮는다. 돌려주는 값: (그림, 덮은 곳 수)
    인쇄한 띠·사진은 네모반듯하므로(자기 네모를 거의 다 채움) 건드리지 않는다"""
    H0, W0 = flat.shape[:2]
    k = 600.0 / max(H0, W0)
    sm = cv2.resize(flat, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    H, W = sm.shape[:2]
    g = cv2.GaussianBlur(cv2.cvtColor(sm, cv2.COLOR_BGR2GRAY), (0, 0), 2.0)
    raw = cv2.cvtColor(sm, cv2.COLOR_BGR2GRAY)
    sat = sm.max(2).astype(np.float32) - sm.min(2)
    m = cv2.morphologyEx((g < 165).astype(np.uint8), cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    n, cc, st, _ = cv2.connectedComponentsWithStats(m, 8)
    out, hit = flat, 0
    for i in range(1, n):
        x, y, w, h, a = st[i]
        edge = (y == 0) + (x == 0) + (y + h == H) + (x + w == W)
        if not edge or a < 0.0025 * H * W or a > 0.35 * H * W or g[cc == i].mean() > 135:
            continue
        # 닿은 변을 뺀 안쪽 테두리가 비스듬하거나(네모를 덜 채움) 쪽 가장자리의 좁은 띠일 때만
        if a > 0.86 * w * h and min(w, h) > 0.03 * min(H, W):
            continue
        q = (cc == i).astype(np.uint8)
        if sat[q > 0].mean() > 14:   # 색 있는 그림
            continue
        full = np.zeros_like(q)
        cv2.drawContours(full, cv2.findContours(q, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[-2], -1, 1, cv2.FILLED)
        if (raw[cv2.erode(full, np.ones((5, 5), np.uint8)) > 0] > 200).mean() > 0.02:   # 흰 글자가 든 제목 띠
            continue
        z = cv2.dilate(q, np.ones((9, 9), np.uint8))
        z = cv2.resize(z, (W0, H0), interpolation=cv2.INTER_LINEAR) > 0
        if out is flat:
            out = flat.copy()
            lab = flat[::8, ::8].reshape(-1, 3)
            col = np.median(lab[lab.sum(1) >= np.percentile(lab.sum(1), 60)], axis=0)
        out[z] = col
        hit += 1
    return out, hit
