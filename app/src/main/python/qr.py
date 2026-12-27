"""QR 코드: 윤곽으로 따면 칸 모서리가 둥글어지고 줄이 어긋나 안 찍힌다(1052, 사용자: "QR도 신경써").
칸(모듈)을 하나하나 검정/흰색으로 읽어 반듯한 네모로 다시 그린다. 다시 그린 것이 스캔에서 읽은 내용과 똑같이 읽힐 때만 쓴다."""
import cv2
import numpy as np

M = 10   # 칸 하나를 몇 px로 펴서 볼지


def _decode(img):
    d = cv2.QRCodeDetector()
    for k in (1.0, 0.5, 0.75, 1.5):
        im = img if k == 1 else cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)
        if min(im.shape[:2]) < 40:
            continue
        try:
            t, p, _ = d.detectAndDecode(im)
        except cv2.error:
            continue
        if t:
            return t, np.asarray(p, np.float32).reshape(-1, 2) / k
    return "", None


def draw(grid, m=8, quiet=4):
    """칸 배열 → 그림(둘레 흰 여백 포함)"""
    g = np.pad(np.where(grid, 0, 255).astype(np.uint8), quiet, constant_values=255)
    return cv2.cvtColor(np.kron(g, np.ones((m, m), np.uint8)), cv2.COLOR_GRAY2BGR)


def _finder():
    f = np.ones((7, 7), bool)
    f[1:6, 1:6] = False
    f[2:5, 2:5] = True
    return f


def _fixed_err(g):
    """세 귀퉁이 눈·점선 칸이 규격과 다른 비율"""
    n, f = len(g), _finder()
    bad = (g[:7, :7] != f).sum() + (g[:7, -7:] != f).sum() + (g[-7:, :7] != f).sum()
    t = np.arange(8, n - 8) % 2 == 0
    bad += (g[6, 8:n - 8] != t).sum() + (g[8:n - 8, 6] != t).sum()
    return float(bad) / (147 + 2 * len(t))


def _sample(gray, quad, n):
    """네 귀퉁이로 펴서 칸 가운데의 밝기로 검정/흰색. (칸 배열, 규격과 다른 비율)"""
    s = n * M
    P = cv2.getPerspectiveTransform(np.float32(quad), np.float32([[0, 0], [s, 0], [s, s], [0, s]]))
    w = cv2.warpPerspective(gray, P, (s, s), flags=cv2.INTER_LINEAR, borderValue=255).astype(np.float32)
    c = w.reshape(n, M, n, M)[:, 3:7, :, 3:7].mean((1, 3))
    lo, hi = np.percentile(c, 10), np.percentile(c, 90)
    if hi - lo < 50:
        return None, 1.0
    g = c < 0.5 * (lo + hi)
    return g, _fixed_err(g)


def _read(gray, quad):
    best = (None, 0.12, None)
    c = quad.mean(0)
    for n in range(21, 100, 4):
        e0 = _sample(gray, quad, n)[1]
        if e0 > 0.3:
            continue
        for k in (1.0, 0.985, 1.015, 0.97, 1.03):   # 귀퉁이를 조금 안쪽·바깥쪽으로 잡았을 때
            q = c + (quad - c) * k
            g, e = _sample(gray, q, n)
            if g is not None and e < best[1]:
                best = (g, e, q)
    return best


def eyes(gray):
    """QR 귀퉁이 눈(검은 테 안의 흰 테 안의 검은 네모)처럼 생긴 것들 [(가운데 x, y, 한 변)]. QR 없는 쪽에서 오래 찾지 않게 먼저 본다"""
    best = []
    for side in (1200, 2400):
        k = min(1.0, side / max(gray.shape))
        g = cv2.resize(gray, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else gray
        b = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
        cs, hi = cv2.findContours(b, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)[-2:]
        if hi is None:
            continue
        hi, n = hi[0], []
        for i, c in enumerate(cs):
            j = hi[i][2]                      # 흰 구멍
            m = hi[j][2] if j >= 0 else -1    # 그 안의 검은 덩어리
            if m < 0 or len(c) < 4:
                continue
            A, B, C = (cv2.contourArea(cs[v]) for v in (i, j, m))
            (o, (w, h), _) = cv2.minAreaRect(c)
            if min(w, h) < 8 or max(w, h) > 1.5 * min(w, h) or C <= 0:
                continue
            if 1.3 < A / max(1, B) < 3.2 and 1.7 < B / C < 5.0:   # 규격: 49:25:9
                n.append((o[0] / k, o[1] / k, (w + h) / 2 / k))
        best = max(best, n, key=len)
        if len(best) >= 3 or k == 1:
            break
    return best


def _from_eyes(es):
    """눈 셋이 직각이등변으로 놓인 것마다 QR 전체의 네 귀퉁이(왼위·오른위·오른아래·왼아래)"""
    for i in range(len(es)):
        for j in range(len(es)):
            for k in range(len(es)):
                if len({i, j, k}) < 3:
                    continue
                a, b, c = (np.array(es[v][:2]) for v in (i, j, k))
                x, y, s = b - a, c - a, [es[v][2] for v in (i, j, k)]
                lx, ly, m = np.linalg.norm(x), np.linalg.norm(y), float(np.mean(s))
                if x[0] * y[1] - x[1] * y[0] <= 0.95 * lx * ly or max(lx, ly) > 1.1 * min(lx, ly) or max(s) > 1.25 * min(s) or lx < 1.8 * m:
                    continue
                # 눈 한 변은 7칸, 눈 가운데에서 귀퉁이까지는 3.5칸
                n = round((lx + ly) / 2 / (m / 7)) + 7
                f = 3.5 / (n - 7)
                yield np.float32([a - f * x - f * y, b + f * x - f * y, b + y + f * x + f * y, c - f * x + f * y])


def find(bgr, limit=6):
    """[dict(quad, grid, text)]. 그림에서 QR을 찾아 칸까지 확실히 읽힌 것만"""
    out, im = [], bgr.copy()
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    es = eyes(gray)
    if len(es) < 2 or len(es) > 40:   # 눈 하나쯤은 글자에 붙어 못 볼 수 있다
        return out
    got = []
    for q in _from_eyes(es):
        if len(got) >= limit or any(cv2.pointPolygonTest(p[1].astype(np.float32), tuple(map(float, q.mean(0))), False) >= 0 for p in got):
            continue
        g, e, q2 = _read(gray, q.astype(np.float64))
        if g is not None:
            g = _repair(g)
            t = _decode(draw(g))[0]
            if t:
                got.append((g, q2, t))
                cv2.fillConvexPoly(im, np.int32(np.round(q2)), (255, 255, 255))
    if not got or len(es) >= 3 * len(got) + 2:
        for _ in range(limit):
            k = min(1.0, 2400.0 / max(im.shape[:2]))
            sm = cv2.resize(im, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else im
            text, q = _decode(sm)
            if not text or q is None or len(q) != 4:
                break
            q = q / k
            cv2.fillConvexPoly(im, np.int32(np.round(q)), (255, 255, 255))   # 다음 것을 찾게 지운다
            g, e, q2 = _read(gray, q)
            if g is not None and _decode(draw(_repair(g)))[0] == text:
                got.append((_repair(g), q2, text))
    for g, q2, text in got:
        # 반듯한 정사각형으로(기울기는 살린다)
        c = q2.mean(0)
        ax = (q2[1] - q2[0] + q2[2] - q2[3]) / 2
        ay = (q2[3] - q2[0] + q2[2] - q2[1]) / 2
        ang = np.arctan2(ax[1], ax[0])
        turn = np.round(ang / (np.pi / 2)) * np.pi / 2
        if abs(ang - turn) < np.radians(2.5):   # 거의 바르면 딱 바르게
            ang = turn
        side = (np.linalg.norm(ax) + np.linalg.norm(ay)) / 2
        ex = np.array([np.cos(ang), np.sin(ang)]) * side / len(g)
        ey = np.array([-ex[1], ex[0]])
        o = c - (ex + ey) * len(g) / 2
        out.append(dict(quad=q2, grid=g, text=text, o=o, ex=ex, ey=ey))
    return out


def _repair(g):
    """눈·점선 칸은 규격이 정해져 있다 → 잘못 읽었어도 규격대로"""
    g, n, f = g.copy(), len(g), _finder()
    for ys, xs in ((slice(0, 8), slice(0, 8)), (slice(0, 8), slice(n - 8, n)), (slice(n - 8, n), slice(0, 8))):
        g[ys, xs] = False
    g[:7, :7] = g[:7, -7:] = g[-7:, :7] = f
    t = np.arange(8, n - 8) % 2 == 0
    g[6, 8:n - 8] = t
    g[8:n - 8, 6] = t
    return g


def blank(bgr, q):
    """QR이 있던 자리를 흰색으로(다른 단계가 글자·도형으로 다시 보지 않게)"""
    c = q["quad"].mean(0)
    p = c + (q["quad"] - c) * (1 + 1.2 / len(q["grid"]))
    cv2.fillConvexPoly(bgr, np.int32(np.round(p)), (255, 255, 255))


def subpaths(q):
    """검은 칸 덩어리의 윤곽(칸 모서리만 꼭짓점). 구멍은 evenodd로 비운다"""
    g = q["grid"]
    n = len(g)
    p = np.pad(g, 1)
    nxt = {}
    for y in range(n):
        for x in range(n):
            if not g[y, x]:
                continue
            # 검은 쪽을 오른쪽에 두고 도는 변
            for on, a, b in ((p[y, x + 1], (x, y), (x + 1, y)), (p[y + 1, x + 2], (x + 1, y), (x + 1, y + 1)),
                             (p[y + 2, x + 1], (x + 1, y + 1), (x, y + 1)), (p[y + 1, x], (x, y + 1), (x, y))):
                if not on:
                    nxt.setdefault(a, []).append(b)
    out = []
    while nxt:
        a = next(iter(nxt))
        loop, cur, d0 = [a], a, None
        while True:
            c = nxt[cur]
            i = 0
            if len(c) > 1 and d0 is not None:   # 모서리끼리만 닿은 곳: 같은 칸을 따라 돈다(오른쪽으로)
                i = max(range(len(c)), key=lambda j: d0[0] * (c[j][1] - cur[1]) - d0[1] * (c[j][0] - cur[0]))
            b = c.pop(i)
            if not c:
                del nxt[cur]
            d0 = (b[0] - cur[0], b[1] - cur[1])
            cur = b
            if cur == a:
                break
            loop.append(cur)
        k = len(loop)
        keep = [loop[i] for i in range(k) if (loop[i][0] - loop[i - 1][0], loop[i][1] - loop[i - 1][1]) !=
                (loop[(i + 1) % k][0] - loop[i][0], loop[(i + 1) % k][1] - loop[i][1])]
        out.append([q["o"] + q["ex"] * x + q["ey"] * y for x, y in keep])
    return out
