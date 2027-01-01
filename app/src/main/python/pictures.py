"""네모난 사진·그림은 통째로 사진 한 장(1061, 사용자: "사진을 펴서 넣는 시각요소는 사각형 형태인 경우가 많을텐데, 그러면 그 안에 있는 것은 하나도 변환하지 마").
색 나누기로 가르면 흑백에 가까운 건물 사진, 흰 하늘이 든 사진이 회색 덩어리로 부서졌다. 가장 먼저 네모난 자리를 찾아, 그 안의 색이
칠한 상자처럼 한두 가지로 설명되지 않으면 떼어 내고 자리를 비운다 → 다른 단계는 그 안을 아예 보지 못한다."""
import cv2
import numpy as np


REACH = {}            # 사진 네모 (x, y, w, h) → 휜 변이 네모 밖으로 나간 데까지의 자리 (x0, y0, 가면). find가 적는다


def _box(m):
    """덩어리 가면(0/1)의 네모: 네 변 가운데 셋 넘게 반듯하면 (x0, y0, x1, y1), 아니면 None"""
    h, w = m.shape
    r, c = m.mean(1), m.mean(0)
    rs, cs = np.flatnonzero(r > 0.5), np.flatnonzero(c > 0.5)
    if len(rs) < 8 or len(cs) < 8:
        return None
    y0, y1, x0, x1 = rs[0], rs[-1] + 1, cs[0], cs[-1] + 1
    q = m[y0:y1, x0:x1]
    b = 3                                                      # 줄인 그림에서 가장자리 3px 안에 잉크가 있나
    side = [q[:b].max(0).mean(), q[-b:].max(0).mean(), q[:, :b].max(1).mean(), q[:, -b:].max(1).mean()]
    if sorted(side)[1] < (0.7 if q.mean() > 0.9 else 0.85) or min(side) < 0.45 or q.mean() < 0.72:   # 하늘이 하얗게 날아간 귀퉁이는 봐준다
        return _hull(m)
    # 네모 밖으로 삐져나온 것이 많으면(말풍선 꼬리, 이어진 다른 그림) 네모가 아니다
    if m.sum() > 1.1 * q.sum():
        return None
    return int(x0), int(y0), int(x1), int(y1)


def _hull(m):
    """흰 벽·흰 하늘이 많아 둘레가 이 빠진 사진: 볼록하게 감싸면 거의 네모이고 한 변은 온전하다"""
    h, w = m.shape
    c, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    p = cv2.convexHull(np.vstack(c))
    b = 3
    if cv2.contourArea(p) < 0.86 * w * h or m.mean() < 0.55 or max(m[:b].max(0).mean(), m[-b:].max(0).mean(), m[:, :b].max(1).mean(), m[:, -b:].max(1).mean()) < 0.9:
        return None
    return 0, 0, w, h


def _round(m):
    """둥글게 오린 사진(학교 상징처럼): 옆에 붙은 이름표를 떼고 본 덩어리가 원·타원이면 (x0, y0, x1, y1)"""
    h, w = m.shape
    k = int(0.4 * min(h, w)) | 1
    q = cv2.copyMakeBorder(m, k, k, k, k, cv2.BORDER_CONSTANT)
    q = cv2.morphologyEx(q, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))[k:-k, k:-k]
    n, cc, st, _ = cv2.connectedComponentsWithStats(q, connectivity=4)
    if n < 2:
        return None
    i = 1 + int(np.argmax(st[1:, 4]))
    x, y, a, b, area = (int(t) for t in st[i])
    if max(a, b) > 2.5 * min(a, b) or area < 0.6 * m.sum():
        return None
    e = oval(a, b)
    q = cc[y:y + b, x:x + a] == i
    if (q & e).sum() <= 0.93 * (q | e).sum():
        return None
    # 이름표는 한쪽에만 붙는다. 여러 쪽으로 귀가 나온 것(방패 모양 교표)은 원이 아니다
    g = max(2, int(0.03 * a))
    far = m.copy()
    x0, y0, x1, y1 = max(0, x - g), max(0, y - g), min(w, x + a + g), min(h, y + b + g)
    far[y0:y1, x0:x1][oval(a + 2 * g, b + 2 * g)[y0 - y + g:y1 - y + g, x0 - x + g:x1 - x + g]] = 0
    n, _, st, _ = cv2.connectedComponentsWithStats(far, connectivity=8)
    return (x, y, x + a, y + b) if (st[1:, 4] > 0.0015 * a * b).sum() <= 1 else None


def oval(w, h):
    y, x = np.ogrid[:h, :w]
    return ((x + 0.5 - w / 2) / (w / 2)) ** 2 + ((y + 0.5 - h / 2) / (h / 2)) ** 2 <= 1


def _inner(shape):
    """꽉 찬 타원보다 6% 안쪽"""
    h, w = shape
    y, x = np.ogrid[:h, :w]
    return ((x + 0.5 - w / 2) / (0.47 * w)) ** 2 + ((y + 0.5 - h / 2) / (0.47 * h)) ** 2 <= 1


def _photo(lab, g, at=None):
    """칠한 상자·표·선 그림이 아니라 사진인가 → (판정, 잰 값들). lab: 자리의 그림(L 0..100), g: 밝기"""
    if at is None:
        at = np.ones(g.shape, bool)
    P = lab[at]
    P = P[:: max(1, len(P) // 20000)]
    # 가장 흔한 색 하나·셋이 얼마나 덮나
    q = np.round(P / np.float32([5, 5, 5])).astype(np.int32)
    _, i, n = np.unique(q @ np.int32([1, 1000, 1000000]), return_index=True, return_counts=True)
    left, cover = np.ones(len(P), bool), []
    for k in np.argsort(-n)[:12]:
        near = left & (np.linalg.norm(P - P[i[k]], axis=1) < 7)
        cover.append(near.mean())
        left &= ~near
    cover = sorted(cover, reverse=True)
    white = float((P[:, 0] > 95).mean())
    # 고운 결: 평탄하지도(칠) 뚜렷한 경계도(글자·선) 아닌 화소의 몫
    d = cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)) / 4
    mid = float(((d > 2.5) & (d < 22))[at].mean())
    one, three = float(cover[0]), float(sum(cover[:3]))
    return (one < 0.56 and three < 0.78 and mid > 0.3 and white < 0.45), (round(one, 2), round(three, 2), round(mid, 2), round(white, 2))


def _split(on, X0, Y0, X1, Y1, k, v):
    """바짝 붙은 사진 두 장은 사이의 흰 틈에서 나눈다"""
    for ax, ln in ((0, X1 - X0), (1, Y1 - Y0)):
        r = on.mean(ax)
        n = len(r)
        gap = np.flatnonzero(r < 0.12)
        gap = gap[(gap > 0.2 * n) & (gap < 0.8 * n)]
        if len(gap) and gap[-1] - gap[0] < 14 * v:
            a, b = int(gap[0] / k), int(np.ceil((gap[-1] + 1) / k))
            if ax == 0:
                return [(X0, Y0, a, Y1 - Y0), (X0 + b, Y0, X1 - X0 - b, Y1 - Y0)]
            return [(X0, Y0, X1 - X0, a), (X0, Y0 + b, X1 - X0, Y1 - Y0 - b)]
    return [(X0, Y0, X1 - X0, Y1 - Y0)]


def find(flat, u, why=None):
    """네모나 둥근 사진들 [(x, y, w, h, 둥근가)]"""
    H, W = flat.shape[:2]
    REACH.clear()
    k = min(1.0, 900.0 / W)
    im = cv2.resize(flat, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(im.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)
    on = (np.linalg.norm(lab - np.float32([100, 0, 0]), axis=2) > 7).astype(np.uint8)
    v = u * k
    # 둘레의 글과 붙지 않게: 가늘게 이어진 것은 끊고, 속의 흰 틈은 메운다
    r = max(1, int(round(2 * v)))
    fat = cv2.morphologyEx(cv2.morphologyEx(on, cv2.MORPH_CLOSE, np.ones((2 * r + 1,) * 2, np.uint8)), cv2.MORPH_OPEN, np.ones((max(3, int(14 * v)),) * 2, np.uint8))
    n, cc, st, _ = cv2.connectedComponentsWithStats(fat, connectivity=4)
    out, maybe = [], []
    for i in range(1, n):
        x, y, w, h, a = (int(t) for t in st[i])
        if min(w, h) < 60 * v or a < 0.5 * w * h or w * h > 0.75 * on.size:
            continue
        m = (cc[y:y + h, x:x + w] == i).astype(np.uint8)
        c, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(m, c, -1, 1, cv2.FILLED)
        b, rd = _round(m), True
        if b is None:
            b, rd = _box(m) if min(w, h) >= 85 * v else None, False
        if b is None:
            if why is not None:
                why.append((int(x / k), int(y / k), int(w / k), int(h / k), "네모 아님"))
            continue
        x0, y0, x1, y1 = x + b[0], y + b[1], x + b[2], y + b[3]
        e = max(2, int(3 * v))
        q = lab[y0 + e:y1 - e, x0 + e:x1 - e]
        ok, val = _photo(q, q[..., 0] * 2.55, oval(q.shape[1], q.shape[0]) if rd else None)
        X0, Y0, X1, Y1 = max(0, int(x0 / k)), max(0, int(y0 / k)), min(W, int(np.ceil(x1 / k))), min(H, int(np.ceil(y1 / k)))
        if why is not None:
            why.append((X0, Y0, X1 - X0, Y1 - Y0, ("사진 " if ok else "") + str(val)))
        if rd:
            (out if ok and val[1] < 0.7 else maybe).append((X0, Y0, X1 - X0, Y1 - Y0, True))
        elif ok and min(X1 - X0, Y1 - Y0) >= 85 * u:
            S = _split(on[y0:y1, x0:x1], X0, Y0, X1, Y1, k, v)
            out += [q + (False,) for q in S]
            over = m.copy()
            over[b[1]:b[3], b[0]:b[2]] = 0
            if len(S) == 1 and 0.004 * m.sum() < over.sum() and max(b[0], b[1], w - b[2], h - b[3]) < 0.14 * min(w, h):      # 휜 변: 네모 밖의 조각이 따로 그려졌다(체육관 사진 위의 파란 조각)
                REACH[S[0]] = int(x / k), int(y / k), cv2.resize(m, None, fx=1 / k, fy=1 / k, interpolation=cv2.INTER_NEAREST) > 0
    for q in maybe:                                            # 같은 줄에 같은 크기의 둥근 사진이 둘 넘으면 하늘뿐인 것도 그 형제다
        if sum(p[4] and abs(p[1] - q[1]) < 0.12 * q[3] and abs(p[2] - q[2]) < 0.15 * q[2] for p in out) >= 2:
            out.append(q)
    rounds = [p for p in out if p[4]]
    if len(rounds) < 3:                                        # 하나만 사진으로 알아본 줄도(소나무만 잡히고 방패 모양 교표는 부서졌다)
        more = _line(lab, maybe + rounds, k, W, H)
        if more:
            own = lambda p: next((q for q in maybe + rounds if p[4] and max(abs(p[0] + p[2] / 2 - q[0] - q[2] / 2), abs(p[1] + p[3] / 2 - q[1] - q[3] / 2), abs(p[2] - q[2])) < 0.14 * p[2]), p)
            more = [own(p) for p in more]                      # 덩어리로 잰 자리가 있으면 그것이 더 정확하다(새 사진 옆에 푸른 테가 남았다)
            hit = lambda p, q: min(p[0] + p[2], q[0] + q[2]) - max(p[0], q[0]) > 0.3 * min(p[2], q[2]) and min(p[1] + p[3], q[1] + q[3]) - max(p[1], q[1]) > 0.3 * min(p[3], q[3])
            more = [p for p in more if not any(hit(p, q) and q[2] * q[3] > 2 * p[2] * p[3] for q in out)]
            out = [q for q in out if not any(hit(p, q) for p in more)] + more
    out += _pair(lab, on, [p for p in out if not p[4]], k, v, W, H, why)
    return out + _row(lab, [p for p in out if p[4]], k, W, H)


def _pair(lab, on, rects, k, v, W, H, why=None):
    """네모난 사진 바로 옆에 위아래 높이가 똑같이 놓인 사진: 흰 옷·흰 종이를 찍은 것은 거의 하얘서 혼자서는 사진인 줄 모른다.
    글 단이나 표와 달리 안에 빈 가로줄이 없고, 색과 중간 밝기가 섞여 있다"""
    out = []
    g = lab[..., 0]
    for x, y, w, h, _ in rects:
        y0, y1 = int(y * k), int((y + h) * k)
        for side in (1, -1):
            a = int((x + w) * k) + 1 if side > 0 else int(x * k) - 1
            c = on[y0:y1, a:] if side > 0 else on[y0:y1, :a][:, ::-1]
            ink = c.mean(0) > 0.02
            at = np.nonzero(ink)[0]
            at = at[at >= max(1, int(2 * v))]              # 사진의 끝이 조금 삐져나온 것은 넘긴다
            if not len(at) or at[0] > 22 * v:
                continue
            s = e = int(at[0])
            for q in at:                                  # 빈 세로 틈이 나올 때까지
                if q - e > 9 * v:
                    break
                e = int(q)
            n = e - s + 1
            if not 0.45 * h * k < n < 1.8 * h * k:
                continue
            p = slice(a + s, a + e + 1) if side > 0 else slice(a - e - 1, a - s)
            q, m, z = lab[y0:y1, p], g[y0:y1, p], on[y0:y1, p]
            t = max(2, int(0.04 * h * k))
            full = (z[t:-t, t:-t].mean(1) > 0.01).mean()                      # 빈 가로줄이 없는 정도
            edge = min(z[:t].any(0).mean(), z[-t:].any(0).mean())             # 위아래 끝까지 찬 정도
            over = max((on[max(0, y0 - 3 * t):max(1, y0 - t), p]).mean(), (on[y1 + t:y1 + 3 * t, p]).mean() if y1 + t < on.shape[0] else 0.0)
            hue, mid = float((np.hypot(q[..., 1], q[..., 2]) > 12).mean()), float(((m > 35) & (m < 92)).mean())
            ok = full > 0.985 and edge > 0.6 and over < 0.5 and hue > 0.08 and mid > 0.2
            if why is not None:
                why.append((int(p.start / k), y, int(n / k), h, ("옆 사진 " if ok else "옆 ") + str([round(float(r), 2) for r in (full, edge, over, hue, mid)])))
            if ok:
                X0, X1 = max(0, int(p.start / k)), min(W, int(np.ceil(p.stop / k)))
                if not any(min(X1, r[0] + r[2]) - max(X0, r[0]) > 0 and min(y + h, r[1] + r[3]) - max(y, r[1]) > 0 for r in rects + out):
                    out.append((X0, y, X1 - X0, h, False))
    return out


def _line(lab, maybe, k, W, H):
    """둥근 것 하나와 같은 크기의 둥근 테두리가 고른 간격으로 셋 넘게 늘어섰고 그 가운데 사진이 있으면 모두 사진이다(학교 상징: 푸른 하늘의 새만
    원으로 잡혀 파란 동그라미에 검은 새로 따라 그렸다). 테두리가 흰 바탕에 묻힌 것(돌)도 그 간격의 자리에 있으면 네모로 남긴다"""
    g = cv2.GaussianBlur(lab, (0, 0), 0.8)
    t = np.linspace(0, 2 * np.pi, 180, endpoint=False)
    white = np.float32([100, 0, 0])

    def ring(x, y, q):
        s = lambda e: cv2.remap(g, np.float32((x + (q + e) * np.cos(t)) * k)[None], np.float32((y + (q + e) * np.sin(t)) * k)[None], cv2.INTER_LINEAR)[0]
        i, m, o = s(-0.05 * q), s(0), s(0.05 * q)
        d = np.maximum(np.linalg.norm(i - o, axis=1), np.linalg.norm(m - (i + o) / 2, axis=1))
        return float((d > 2.5).mean()) * (float((np.linalg.norm(o - white, axis=1) < 7).mean()) >= 0.6)
    for a in maybe:
        r, cy = (a[2] + a[3]) / 4, a[1] + a[3] / 2
        if r < 0.03 * W:
            continue
        X = np.arange(r, W - r, 0.04 * r)
        q = np.array([max(ring(x, cy + j * 0.06 * r, r) for j in (-1, 0, 1)) for x in X[::2]])
        near = np.repeat(np.maximum(q, np.maximum(np.r_[q[1:], 0], np.r_[0, q[:-1]])) > 0.45, 2)[:len(X)]      # 가망 있는 자리만 자세히
        S = [max((ring(x, cy + j * 0.04 * r, r * z), j, z) for j in (-2, -1, 0, 1, 2) for z in (0.97, 1.0, 1.03)) if ok else (0.0, 0, 1.0) for x, ok in zip(X, near)]
        v, C = np.array([q[0] for q in S]), []
        while v.max() > 0.65:
            i = int(v.argmax())
            C.append((float(X[i]), cy + S[i][1] * 0.04 * r, r * S[i][2]))
            v[np.abs(X - X[i]) < 1.2 * r] = 0
        C.sort()
        if len(C) < 3:
            continue
        gap = np.diff([c[0] for c in C])
        d = float(np.median(gap))
        if d < 2.2 * r or np.abs(gap / d - np.round(gap / d)).max() > 0.08:
            continue

        def cell(x, y, q):
            return lab[max(0, int((y - q) * k)):int((y + q) * k), max(0, int((x - q) * k)):int((x + q) * k)]
        if not any(_photo(p, p[..., 0] * 2.55, oval(p.shape[1], p.shape[0]))[0] for p in (cell(*c) for c in C)):
            continue
        def full(x, y, q):
            """초점이 나가 번진 테두리까지: 바로 바깥이 거의 다 흰 가장 작은 원(새 사진 옆에 푸른 테가 남았다)"""
            for z in np.arange(1.0, 1.13, 0.02):
                p = cv2.remap(lab, np.float32((x + q * z * np.cos(t)) * k)[None], np.float32((y + q * z * np.sin(t)) * k)[None], cv2.INTER_LINEAR)[0]
                if (np.linalg.norm(p - white, axis=1) < 6).mean() > 0.93:
                    return q * z
            return q
        C = [(x, y, full(x, y, q)) for x, y, q in C]
        out = [(int(round(x - q)), int(round(y - q)), int(round(2 * q)), int(round(2 * q)), True) for x, y, q in C]
        at = [c[0] for c in C]
        for x in [at[0] + n * d for n in range(-6, 12)]:
            if x - r < 0 or x + r > W or min(abs(x - c) for c in at) < 0.5 * d:
                continue
            q = (np.linalg.norm(cell(x, cy, r) - white, axis=2) > 4).astype(np.uint8)
            q[~oval(q.shape[1], q.shape[0])] = 0            # 네모 구석의 이름표는 빼고
            n, cc, st, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(q, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)), connectivity=8)
            for i in range(1, n):                           # 테두리에 걸린 이름표 조각도
                if st[i, 4] < 0.08 * q.size and (cc == i)[~_inner(q.shape)].any():
                    q[cc == i] = 0
            ys, xs = np.nonzero(q)
            if q.mean() < 0.1 or np.ptp(ys) < 0.45 * q.shape[0] or np.ptp(xs) < 0.3 * q.shape[1]:      # 글 한 줄은 아니다
                continue
            # 옅은 테두리도 둥근 사진의 것이다: 속만 네모로 오리면 남은 테가 파란 띠로 그려졌다(1065)
            def faint(X, Y, q):
                """옅은 테두리 안팎의 색 차이(흰 바탕에서 조금이라도 어두운 고리)"""
                l = lambda e: np.linalg.norm(cv2.remap(g, np.float32((X + (q + e) * np.cos(t)) * k)[None], np.float32((Y + (q + e) * np.sin(t)) * k)[None], cv2.INTER_LINEAR)[0] - white, axis=1)
                return float(np.median(np.minimum(l(0), 12)) - np.median(np.minimum(l(0.07 * q), 12)))
            v_, X, Y, Q = max((faint(x + i * 0.03 * r, cy + j * 0.03 * r, r * z), x + i * 0.03 * r, cy + j * 0.03 * r, r * z) for i in range(-6, 7) for j in range(-4, 5) for z in (0.95, 0.98, 1.01, 1.04))
            if v_ < 0.5:                                        # 테두리가 아예 없다: 속의 것만 네모로
                x0, y0 = max(0, int((x - r) * k)), max(0, int((cy - r) * k))
                out.append((int((x0 + xs.min()) / k), int((y0 + ys.min()) / k), int((np.ptp(xs) + 1) / k), int((np.ptp(ys) + 1) / k), False))
                continue
            out.append((int(round(X - 1.04 * Q)), int(round(Y - 1.04 * Q)), int(round(2.08 * Q)), int(round(2.08 * Q)), True))
        return out
    return []


def _row(lab, rounds, k, W, H):
    """둥근 사진이 한 줄에 고르게 놓였으면 그 사이·옆 빈자리도 본다: 바탕이 옅거나 흰 것(돌·교표)은 덩어리로는 안 잡혀 따라 그리다 망가졌다(1061)"""
    new, used = [], set()
    for a in rounds:
        R = sorted((p for p in rounds if abs(p[1] + p[3] / 2 - a[1] - a[3] / 2) < 0.15 * a[3] and abs(p[2] - a[2]) < 0.12 * a[2]), key=lambda p: p[0])
        if len(R) < 2 or R[0] in used:
            continue
        used.add(R[0])
        c = np.array([p[0] + p[2] / 2 for p in R])
        d = float(np.median(np.diff(c)))
        if np.abs(np.diff(c) / d - np.round(np.diff(c) / d)).max() > 0.12:
            continue
        r = float(np.median([(p[2] + p[3]) / 4 for p in R]))
        cy = float(np.median([p[1] + p[3] / 2 for p in R]))
        t = np.linspace(0, 2 * np.pi, 180, endpoint=False)
        g = cv2.GaussianBlur(lab, (0, 0), 0.8)

        def ring(x, y, q):
            """둥근 테두리 안팎의 색 차이가 또렷한 몫"""
            s = lambda e: cv2.remap(g, np.float32((x + (q + e) * np.cos(t)) * k)[None], np.float32((y + (q + e) * np.sin(t)) * k)[None], cv2.INTER_LINEAR)[0]
            i, m, o = s(-0.05 * q), s(0), s(0.05 * q)
            v = np.maximum(np.linalg.norm(i - o, axis=1), np.linalg.norm(m - (i + o) / 2, axis=1))
            return float((v > 2.5).mean()), float((np.linalg.norm(o - np.float32([100, 0, 0]), axis=1) < 7).mean())
        for way in (-1, 1):
            x = c[0] if way < 0 else c[-1]
            for _ in range(6):
                x += way * d
                if x - r < 0 or x + r > W:
                    break
                best = max(((*ring(x + i * 0.03 * r, cy + j * 0.03 * r, r * z), i, j, z) for i in range(-6, 7) for j in range(-2, 3) for z in (0.97, 1.0, 1.03)))
                X, Y = x + best[2] * 0.03 * r, cy + best[3] * 0.03 * r
                q = lab[max(0, int((Y - r) * k)):int((Y + r) * k), max(0, int((X - r) * k)):int((X + r) * k)]
                full = float((np.linalg.norm(q - np.float32([100, 0, 0]), axis=2) > 7).mean())
                if best[0] < 0.6 or best[1] < 0.7 or full < 0.25:
                    break
                n = int(round(2 * r * best[4]))
                new.append((int(round(X - n / 2)), int(round(Y - n / 2)), n, n, True))
                x = X
    return [p for p in new if not any(abs(p[0] - q[0]) < r and abs(p[1] - q[1]) < r for q in rounds)] if new else []


def mask(shape, pics, grow=0):
    """사진 자리의 가면"""
    m = np.zeros(shape[:2], bool)
    for x, y, w, h, rd in pics:
        x0, y0, x1, y1 = max(0, x - grow), max(0, y - grow), min(shape[1], x + w + grow), min(shape[0], y + h + grow)
        m[y0:y1, x0:x1] |= oval(x1 - x0, y1 - y0) if rd else True
        if (x, y, w, h) in REACH and not rd:
            a, b, q = REACH[(x, y, w, h)]
            q = q[:shape[0] - b, :shape[1] - a]
            m[b:b + q.shape[0], a:a + q.shape[1]] |= cv2.dilate(q.astype(np.uint8), np.ones((2 * grow + 1,) * 2, np.uint8))[:q.shape[0], :q.shape[1]] > 0
            m[max(0, b - grow):b, a:a + q.shape[1]] |= q[:max(1, grow)].any(0)
    return m


def _edge(on, ax, near):
    """사진 한 변의 자리를 줄마다: on(잉크 가면)에서 바깥부터 안으로 들어가며 처음 만나는 꽉 찬 자리. 부드러운 곡선으로 맞춘다. (곡선 값들, 어긋남) 또는 None"""
    a = on if ax == 0 else on.T                                # 열마다 위에서 아래로 훑는 꼴로
    if not near:
        a = a[::-1]
    h, w = a.shape
    lim = max(4, int(0.3 * h))
    c = np.cumsum(a[:lim + 6].astype(np.int32), 0)
    run = c[6:] - c[:-6]                                        # 이어진 6px가 거의 잉크인 첫 자리
    hit = run >= 5
    ok = hit.any(0)
    y = np.where(ok, hit.argmax(0) + 1, 0).astype(np.float64)
    e = int(0.03 * w) + 1
    ok[:e] = ok[-e:] = False
    if ok.sum() < 0.6 * w:
        return None
    x = np.linspace(-1, 1, w)
    wt = ok.astype(np.float64)
    for _ in range(6):
        p = np.polyfit(x, y, 4, w=wt)
        r = np.abs(np.polyval(p, x) - y)
        t = 1.5 + 2 * np.median(r[ok])
        wt = ok / (1 + (r / t) ** 2)
    v = np.polyval(p, x)
    if (r[ok] < max(3.0, 0.006 * w)).mean() < 0.6:              # 변이 뚜렷하지 않다(하얗게 날아간 하늘)
        return None
    return (v if near else h - v), float(np.median(r[ok]))


def sizes(pics, u):
    """사진마다 나올 네모 (x0, y0, x1, y1): 살짝 눌린 원은 원으로, 비슷한 치수가 되풀이되면 하나로, 거의 나란한 것은 줄을 맞춘다"""
    import fills
    B = []
    for x, y, w, h, rd in pics:
        if rd and min(w, h) > fills.CIRCLE * max(w, h):
            w2 = h2 = (w * h) ** 0.5
        else:
            w2, h2 = w, h
        B.append([x + w / 2, y + h / 2, w2, h2])
    for rd in (True, False):
        I = [i for i, p in enumerate(pics) if p[4] == rd]
        for G, (w, h) in fills.same_size([(B[i][2], B[i][3]) for i in I], 0.08 if rd else 0.05):
            G = [I[g] for g in G]
            if len(G) < 2:
                continue
            for i in G:
                B[i][2:] = w, h
            for ax in (0, 1):                                   # 같은 줄(칸)에 놓인 것끼리 가운데를 맞춘다
                for i in G:
                    J = [j for j in G if abs(B[j][ax] - B[i][ax]) < 8 * u]
                    if len(J) > 1:
                        c = float(np.median([B[j][ax] for j in J]))
                        for j in J:
                            B[j][ax] = c
    return [(int(round(a - w / 2)), int(round(b - h / 2)), int(round(a - w / 2)) + int(round(w)), int(round(b - h / 2)) + int(round(h))) for a, b, w, h in B]


def flat(src, q, u, to=None):
    """사진 한 장을 제 테두리에 맞춰 편 그림: 네모는 네 변의 휜 곡선을 곧게, 원은 살짝 눌린 타원을 동그랗게. 속은 그대로 옮기기만 한다.
    → (x, y, 그림). 변이 이미 곧거나 뚜렷하지 않으면 그대로 오린다"""
    x, y, w, h, rd = q
    H, W = src.shape[:2]
    to = to or (x, y, x + w, y + h)

    def put(im):
        """정한 자리·크기로(쪽 밖으로는 나가지 않게)"""
        tw, th = min(W, to[2] - to[0]), min(H, to[3] - to[1])
        if im.shape[:2] != (th, tw):
            im = cv2.resize(im, (tw, th), interpolation=cv2.INTER_CUBIC)
        return min(max(0, to[0]), W - tw), min(max(0, to[1]), H - th), im.copy()
    if rd or max(w, h) < 40 * u:                                # 작은 표시는 변을 따라 펼 것도 없다
        return put(src[y:y + h, x:x + w])
    m = 4                                                       # 둘레를 조금만 넓게(옆에 붙은 사진이 들지 않게)
    x0, y0, x1, y1 = max(0, x - m), max(0, y - m), min(W, x + w + m), min(H, y + h + m)
    far = REACH.get((x, y, w, h))
    if far is not None:
        x0, y0, x1, y1 = max(0, min(x0, far[0] - m)), max(0, min(y0, far[1] - m)), min(W, max(x1, far[0] + far[2].shape[1] + m)), min(H, max(y1, far[1] + far[2].shape[0] + m))
    part = src[y0:y1, x0:x1]
    lab = cv2.cvtColor(part.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)
    on = np.linalg.norm(lab - np.float32([100, 0, 0]), axis=2) > 9
    if far is not None:                                         # 넓힌 둘레에 걸린 글은 사진이 아니다
        q = np.zeros(on.shape, np.uint8)
        g = far[2][:y1 - far[1], :x1 - far[0]]
        q[far[1] - y0:far[1] - y0 + g.shape[0], far[0] - x0:far[0] - x0 + g.shape[1]] = g
        on &= cv2.dilate(q, np.ones((7, 7), np.uint8)) > 0
    ph, pw = on.shape
    base = (y - y0, y + h - y0, x - x0, x + w - x0)
    E = [_edge(on, 0, True), _edge(on, 0, False), _edge(on, 1, True), _edge(on, 1, False)]
    E = [np.full(pw if i < 2 else ph, float(base[i])) if e is None else e[0] for i, e in enumerate(E)]
    mid = lambda e: e[int(0.03 * len(e)):int(np.ceil(0.97 * len(e)))]
    if max(float(np.ptp(mid(e))) for e in E) < 2.0 * u or max(float(np.ptp(mid(e))) for e in E) > 0.25 * min(w, h):
        return put(src[y:y + h, x:x + w])
    # 나올 네모: 네 변의 가운데 자리
    T, B, L, R = (float(np.median(mid(e))) for e in E)
    X0, Y0, X1, Y1 = (int(round(v)) for v in (L, T, R, B))
    if X1 - X0 < 0.8 * w or Y1 - Y0 < 0.8 * h:
        return put(src[y:y + h, x:x + w])
    gx, gy = np.meshgrid(np.arange(X0, X1, dtype=np.float32), np.arange(Y0, Y1, dtype=np.float32))
    s, t = (gx - X0 + 0.5) / (X1 - X0), (gy - Y0 + 0.5) / (Y1 - Y0)
    mx, my = gx, gy
    at = lambda e, v: np.interp(np.clip(v, 0, len(e) - 1).ravel(), np.arange(len(e)), e).reshape(v.shape).astype(np.float32)
    for _ in range(3):                                          # 마주 보는 두 변 사이를 고르게 나눈다
        my = (1 - t) * at(E[0], mx) + t * at(E[1], mx)
        mx = (1 - s) * at(E[2], my) + s * at(E[3], my)
    return put(cv2.remap(part, mx.astype(np.float32), my.astype(np.float32), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE))


def marks(flat, u):
    """글 앞에 붙는 작은 네모 표시(신문 인터뷰의 'Q'·'A')들 [(x, y, w, h, False)]. 글로 읽으면 '①'·'Ⅱ'·'φ'가 되고 줄 전체를 밀어 놓았다(1061).
    한 색으로 칠한 네모 속에 밝은 글자가 있고, 같은 크기가 셋 이상 되풀이되며 왼쪽 끝이 맞는 것만"""
    H, W = flat.shape[:2]
    z = flat.astype(np.int16)
    ink = (z.min(2) < 222).astype(np.uint8)
    k = max(5, int(round(6 * u))) | 1
    m = cv2.morphologyEx(cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8)), cv2.MORPH_OPEN, np.ones((k + 2, k + 2), np.uint8))
    n, _, st, _ = cv2.connectedComponentsWithStats(m, connectivity=4)
    sure, maybe = [], []
    for x, y, w, h, a in st[1:n]:
        if not (11 * u <= w <= 32 * u and 11 * u <= h <= 32 * u and 0.8 <= w / h <= 1.25 and a > 0.82 * w * h):
            continue
        q, t = ink[y:y + h, x:x + w], max(2, int(round(0.14 * h)))
        sides = [q[1:t + 1, 2:-2], q[-t - 1:-1, 2:-2], q[2:-2, 1:t + 1], q[2:-2, -t - 1:-1]]
        e = np.zeros((h, w), bool)
        e[1:t + 1, 1:-1] = e[-t - 1:-1, 1:-1] = e[1:-1, 1:t + 1] = e[1:-1, -t - 1:-1] = True
        p = z[y:y + h, x:x + w]
        c = np.median(p[e], 0)
        flatness, gap = np.abs(p[e] - c).max(1).mean(), np.percentile(p[t:-t, t:-t].min(2), 95) - c.min()
        core = min(s.mean() for s in sides)
        if core < 0.45 or flatness > 70 or gap < 12 or q[1:-1, 1:-1].mean() < 0.78:      # 글자는 획 사이가 비어 있다
            continue
        s_ = int(round(0.24 * h))
        if (p[s_:-s_, s_:-s_].min(2) > c.min() + 0.5 * gap).mean() > 0.8 or min(w, h) < 14.8 * u:      # 'ㅁ'·빈 네모 칸은 속이 통째로 비었다
            continue
        g = (int(x), int(y), int(w), int(h), c)
        (sure if core >= 0.8 and flatness <= 32 and gap >= 28 else maybe).append(g)
    like = lambda a, b: abs(a[2] / b[2] - 1) < 0.17 and abs(a[3] / b[3] - 1) < 0.17
    kin = [g for g in sure if sum(like(g, b) for b in sure) >= 3 and any(b is not g and abs(b[0] - g[0]) < 5 * u for b in sure)]
    # 흐려서 덜 또렷한 것은 확실한 것들과 크기·색이 같고, 왼쪽 끝이 다른 표시와 맞을 때만(흐린 글자 뭉치가 섞이지 않게)
    more = [g for g in sure + maybe if not any(g is q for q in kin) and any(like(g, b) and np.abs(g[4] - b[4]).max() < 40 for b in kin)]
    return [g[:4] + (False,) for g in kin + [g for g in more if any(b is not g and abs(b[0] - g[0]) < 5 * u for b in kin + more)]]
