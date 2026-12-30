"""그림의 마지막 검사(1061): 다 그린 쪽을 스캔과 겹쳐 보아, 선·칠이 빠지거나 더해진 그림은 곧게 편 스캔을 그대로 오려 넣는다.
사용자: "SVG 형태로 변환을 해보다가 그냥 안 될 것 같으면 그냥 그 사진을 넣어버렸으면". 읽어 낸 글은 글로 남기고 사진에서는 지운다."""
import cv2
import numpy as np

import edit


def _miss(a, b, u):
    """스캔 a에는 있는데 그린 b에는 없는 잉크: 둘레 3칸 안에 잉크가 없거나, 칠이 뚜렷이 옅다"""
    k = np.ones((2 * int(round(3 * u)) + 1,) * 2, np.uint8)
    m = cv2.erode(b, k).astype(np.int16)
    return (a < 195) & ((m > 215) | (m > a.astype(np.int16) + 70))


def _more(a, b, u):
    """그린 b에만 있는 잉크. 인쇄·사진이 옅은 것은 아니다"""
    k = np.ones((2 * int(round(3 * u)) + 1,) * 2, np.uint8)
    return (b < 170) & (cv2.erode(a, k) > 212)


def _pale(flat, pic, u):
    """옅어서 놓친 긴 선(해·지구의 연한 테두리): 둘레보다 어두운 가는 줄이 이어지는데 그린 쪽에는 아무것도 없다"""
    r = 2 * int(round(6 * u)) + 1
    hat = lambda g: cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, np.ones((r, r), np.uint8))
    g = cv2.GaussianBlur(cv2.cvtColor(flat, cv2.COLOR_BGR2GRAY), (0, 0), 1.6 * u)
    p = cv2.GaussianBlur(cv2.cvtColor(pic, cv2.COLOR_BGR2GRAY), (0, 0), 1.6 * u)
    k = 2 * int(round(4 * u)) + 1
    # 칠한 자리의 가장자리(지구 그림의 어두운 반쪽)는 선이 빠진 것이 아니다
    on = ((hat(g) >= 9) & (cv2.dilate(hat(p), np.ones((k, k), np.uint8)) < 6) & (cv2.erode(p, np.ones((k, k), np.uint8)) > 236)).astype(np.uint8)
    n, cc, st, _ = cv2.connectedComponentsWithStats(on, connectivity=8)
    big = np.array([0] + [int(np.hypot(st[i][2], st[i][3]) > 55 * u and st[i][4] > 90 * u * u and st[i][4] < 9 * u * (st[i][2] + st[i][3]) * 1.6) for i in range(1, n)], np.uint8)
    return big[cc] > 0


def _fill(flat, pic, u):
    """칠의 진하기가 딴판인 넓은 자리: 중간 회색을 까맣게 칠했거나(지구의 어두운 반쪽), 옅은 칠에 흰 구멍이 났다(태양)"""
    g, p = (cv2.GaussianBlur(cv2.cvtColor(q, cv2.COLOR_BGR2GRAY), (0, 0), 3.5 * u) for q in (flat, pic))
    on = (((p < 60) & (g > 112)) | ((p > 249) & (g < 229))).astype(np.uint8)
    n, cc, st, _ = cv2.connectedComponentsWithStats(on, connectivity=8)
    big = np.array([0] + [int(st[i][4] > 260 * u * u and min(st[i][2], st[i][3]) > 11 * u) for i in range(1, n)], np.uint8)
    return big[cc] > 0


def mend(texts, maths, images, shapes, illus, unread, rules, flat, u, S):
    """놓친 옅은 눈금선을 선으로 되살린다: 곧은 가로·세로줄이면 같은 그림의 다른 눈금선과 같은 색·굵기·길이로. 되살린 수"""
    H, W = flat.shape[:2]
    pic = S.render([e for z in (images, shapes, illus, unread, rules, texts) for e in z], W, H)[..., :3]
    lost = _pale(flat, pic, u)
    for e in list(texts) + list(maths) + list(images):
        x0, y0, x1, y1 = [int(v) for v in edit.bbox(e, W, H)]
        lost[max(0, y0 - 2):y1 + 3, max(0, x0 - 2):x1 + 3] = False
    P = []

    def look(z):
        for e in z:
            if e.get("type") == "group":
                look(e["items"])
            elif e.get("type") == "line" and "table" not in e and e.get("bgr") is not None:
                P.append(e)
    for z in (rules, shapes, illus):
        look(z)
    n = 0
    for f in (False, True):                                # 가로, 세로
        m = (lost.T if f else lost).astype(np.uint8)
        g = cv2.cvtColor(flat, cv2.COLOR_BGR2GRAY)
        g = g.T if f else g
        k_, cc, st, ct = cv2.connectedComponentsWithStats(m, connectivity=8)
        C = [(int(q[0]), int(q[1]), int(q[2]), int(q[3]), float(c[1])) for q, c in list(zip(st, ct))[1:] if q[3] <= max(7 * u, 0.02 * q[2]) and q[2] > 20 * u]
        rows = []
        for c in sorted(C, key=lambda c: -c[2]):
            r = next((r for r in rows if abs(r[0][4] - c[4]) < 4 * u), None)
            r.append(c) if r else rows.append([c])
        a, b, y_, y2 = ("y1", "y2", "x1", "x2") if f else ("x1", "x2", "y1", "y2")
        for r in rows:
            if sum(c[2] for c in r) < 90 * u:
                continue
            y = float(np.average([c[4] for c in r], weights=[c[2] for c in r])) + 0.5
            x0, x1 = min(c[0] for c in r), max(c[0] + c[2] for c in r)
            if y < 12 * u or y > g.shape[0] - 12 * u or x0 < 6 * u and x1 > g.shape[1] - 6 * u:
                continue
            row = g[max(0, int(y) - 2):int(y) + 3, x0:x1].min(0)
            tone = float(np.median(row))
            if (row < 246).mean() < 0.6:
                continue
            twin = [e for e in P if abs(e[y_] - e[y2]) < 2 * u and np.mean(e["bgr"]) > 150 and min(max(e[a], e[b]), x1) - max(min(e[a], e[b]), x0) > 0.5 * (x1 - x0) and abs(e[y_] - y) < 420 * u and abs(e[y_] - y) > 8 * u]
            if any(abs(e[y_] - y) < 5 * u and min(max(e[a], e[b]), x1) - max(min(e[a], e[b]), x0) > 0.7 * (x1 - x0) for e in P):
                continue
            if twin:
                t = min(twin, key=lambda e: abs(e[y_] - y))
                lo, hi = min(min(e[a], e[b]) for e in twin), max(max(e[a], e[b]) for e in twin)
                x0, x1 = (lo if lo <= x0 + 6 * u else x0), (hi if hi >= x1 - 6 * u else x1)
                e = dict(t)
            elif x1 - x0 > 160 * u:
                v = int(min(225, max(150, tone)))
                e = dict(type="line", sw=2.0 * u, bgr=np.array([v] * 3, np.uint8), stroke=True)
            else:
                continue
            e.pop("id", None)
            e.update({a: float(x0), b: float(x1), y_: y, y2: y})
            rules.insert(0, e)
            P.append(e)
            n += 1
        # 앞이 끊긴 눈금선: 같은 그림의 눈금선이 모두 시작하는 자리(축)까지
        G = [e for e in P if abs(e[y_] - e[y2]) < 2 * u and np.mean(e["bgr"]) > 150 and abs(e[a] - e[b]) > 120 * u]
        for e in G:
            K = [q for q in G if abs(max(q[a], q[b]) - max(e[a], e[b])) < 6 * u and abs(q[y_] - e[y_]) < 420 * u]
            lo = min(min(q[a], q[b]) for q in K)
            if len(K) >= 3 and 6 * u < min(e[a], e[b]) - lo and sum(min(q[a], q[b]) < lo + 6 * u for q in K) >= 1:
                y, x = int(e[y_]), int(min(e[a], e[b]))
                z = g[max(0, y - 2):y + 3, int(lo) + 4:x].min(0)
                if len(z) and (z < 249).mean() > 0.6:
                    e["x1" if not f else "y1"], e[b] = float(lo), max(e[a], e[b])
                    e["_front"] = True
                    n += 1
        moved = [e for e in G if e.pop("_front", False)]   # 늘린 선은 막대 뒤로
        for z in (shapes, rules):
            for e in [q for q in z if any(q is k for k in moved)]:
                z[:] = [q for q in z if q is not e]
                rules.insert(0, e)
    return n


def find(texts, maths, images, shapes, illus, unread, rules, flat, u, S):
    """[(x0, y0, x1, y1, 틀린 몫, 틀린 넓이)] — 그림 덩어리마다"""
    H, W = flat.shape[:2]
    pic = S.render([e for z in (images, shapes, illus, unread, rules, texts) for e in z], W, H)[..., :3]
    a, b = (cv2.cvtColor(cv2.GaussianBlur(q, (0, 0), 0.8 * u), cv2.COLOR_BGR2GRAY) for q in (flat, pic))
    word = np.zeros((H, W), np.uint8)                      # 글·식의 자리
    for e in list(texts) + list(maths):
        x0, y0, x1, y1 = [int(v) for v in edit.bbox(e, W, H)]
        g = int(0.14 * e.get("size", 20 * u)) + 1
        word[max(0, y0 - g):y1 + g + 1, max(0, x0 - g):x1 + g + 1] = 1
    for e in images:                                       # 사진으로 둔 자리는 볼 것이 없다
        x0, y0, x1, y1 = [int(v) for v in edit.bbox(e, W, H)]
        word[max(0, y0 - 2):y1 + 3, max(0, x0 - 2):x1 + 3] = 1
    free = word == 0
    lost = _pale(flat, pic, u) & free
    tone = _fill(flat, pic, u) & free
    wrong = (_miss(a, b, u) | _more(a, b, u) | lost | tone) & free
    ink = ((a < 200) | (b < 200) | lost | tone) & free
    # 그림 덩어리: 글자 줄보다 가까이 붙은 획의 모임. 표의 괘선·쪽을 가르는 긴 선은 그림이 아니다
    body = ink.astype(np.uint8)
    n, cc, st, _ = cv2.connectedComponentsWithStats(body, connectivity=8)
    for i in range(1, n):
        w, h, s = st[i][2], st[i][3], st[i][4]
        if w > 0.5 * W and h < 6 * u or h > 0.3 * H and w < 6 * u or s < 4:
            body[cc == i] = 0
    for e in shapes + rules:
        if "table" in e:
            x0, y0, x1, y1 = [int(v) for v in edit.bbox(e, W, H)]
            body[max(0, y0 - 4):y1 + 5, max(0, x0 - 4):x1 + 5] = 0
    r = 2 * int(round(9 * u)) + 1
    n, cc, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(body, np.ones((r, r), np.uint8)), connectivity=8)
    out = []
    for i in range(1, n):
        x, y, w, h, _ = st[i]
        m = (cc[y:y + h, x:x + w] == i) & (body[y:y + h, x:x + w] > 0)
        t = int(m.sum())
        if t < 60 * u * u:
            continue
        ys, xs = np.nonzero(m)
        q = int((wrong[y:y + h, x:x + w] & m).sum())
        out.append((x + int(xs.min()), y + int(ys.min()), x + int(xs.max()) + 1, y + int(ys.max()) + 1, q / t, q / u / u))
    return out


def run(texts, maths, images, shapes, illus, unread, rules, flat, u, S, scanned=None):
    """사진으로 바꾼 그림들 [(x, y, w, h, 틀린 몫)]"""
    H, W = flat.shape[:2]
    out = []
    n = mend(texts, maths, images, shapes, illus, unread, rules, flat, u, S)
    if n:
        S.log(f"    빠진 옅은 눈금선 {n}개를 되살림")
    for x0, y0, x1, y1, k, area in find(texts, maths, images, shapes, illus, unread, rules, flat, u, S):
        if min(x1 - x0, y1 - y0) < 60 * u or x0 < 4 or y0 < 4 or x1 > W - 4 or y1 > H - 4 or (x1 - x0) * (y1 - y0) > 0.45 * W * H:
            continue                                       # 쪽 가장자리에 닿은 것은 옆쪽·그림자다
        if k < 0.015 or area < 100:
            continue
        inside = lambda q: min(q[2], x1 + 4) - max(q[0], x0 - 4) >= 0.8 * (q[2] - q[0]) and min(q[3], y1 + 4) - max(q[1], y0 - 4) >= 0.8 * (q[3] - q[1])
        box = lambda e: edit.bbox(e, W, H)
        for pool in (shapes, illus, unread, rules, images):
            for e in list(pool):
                if "table" in e:
                    continue
                if inside(box(e)):
                    pool[:] = [q for q in pool if q is not e]
                elif e.get("type") == "group":
                    e["items"] = [q for q in e["items"] if not inside(box(q))]
                    if not e["items"]:
                        pool[:] = [q for q in pool if q is not e]
        a, b, c, d = x0 - 3, y0 - 3, min(W, x1 + 3), min(H, y1 + 3)
        im = flat[b:d, a:c].copy()
        im = scanned(im, a, b).copy() if scanned else im   # 곧게 옮긴 선은 원래 자리로
        im[im.min(2) > 236] = 255                          # 종이의 옅은 얼룩은 흰색으로
        for e in list(texts) + list(maths):                # 글로 읽은 것은 사진에서 지운다
            q, g = box(e), int(0.12 * e.get("size", 20 * u)) + 1
            p = [max(0, int(q[0]) - g - a), max(0, int(q[1]) - g - b), min(c - a, int(q[2]) + g + 1 - a), min(d - b, int(q[3]) + g + 1 - b)]
            if p[2] > p[0] and p[3] > p[1]:
                z = im[p[1]:p[3], p[0]:p[2]]
                z[:] = np.percentile(z.reshape(-1, 3), 85, axis=0).astype(np.uint8)
        images.append(dict(type="image", id=f"photo-{len(images) + 1}", x=a, y=b, bgr=im, alpha=np.full(im.shape[:2], 255, np.uint8)))
        out.append((x0, y0, x1 - x0, y1 - y0, round(k, 3)))
    return out
