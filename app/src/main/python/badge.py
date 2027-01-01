"""둥근 이름표(알약 모양): 갈색 딱지 속 흰 '교훈·교표·교목', 테두리만 있는 '학교비전·교육목표'(1061).
사용자: "저렇게 유사한 모형이면 동일하게 하도록 하라고". 하나씩 윤곽을 따면 같은 모양이 저마다 울퉁불퉁해진다 →
스캔에서 먼저 찾아 떼어 내고(글자만 남긴다), 닮은 것끼리 한 벌로 크기·둥글기·선 굵기·색을 정해 둥근 네모로 그린다. 속의 글도 한 글꼴·한 크기로 한가운데에."""
import cv2
import numpy as np


def _pill(w, h, r, pad=2):
    """w×h 둥근 네모를 채운 그림(둘레 pad)"""
    m = np.zeros((h + 2 * pad, w + 2 * pad), np.uint8)
    r = int(min(r, h / 2, w / 2))
    cv2.rectangle(m, (pad + r, pad), (pad + w - 1 - r, pad + h - 1), 1, -1)
    cv2.rectangle(m, (pad, pad + r), (pad + w - 1, pad + h - 1 - r), 1, -1)
    for cx in (pad + r, pad + w - 1 - r):
        for cy in (pad + r, pad + h - 1 - r):
            cv2.circle(m, (cx, cy), r, 1, -1)
    return m


def _iou(a, b):
    return float((a & b).sum()) / max(1, int((a | b).sum()))


def _shape(c):
    """윤곽 → (상자, 가장 맞는 둥글기, 겹침, 네모·타원보다 뚜렷이 나은가)"""
    x, y, w, h = cv2.boundingRect(c)
    full = np.zeros((h + 4, w + 4), np.uint8)
    cv2.drawContours(full, [c - [x - 2, y - 2]], -1, 1, -1)
    # 가장자리의 그늘·부스러기 한두 점은 상자를 넓힌다: 잉크가 옅은 끝줄은 뺀다
    ys, xs = np.nonzero(full.sum(1) > 0.12 * w)[0], np.nonzero(full.sum(0) > 0.12 * h)[0]
    if len(ys) < 8 or len(xs) < 8:
        return None
    y0, y1, x0, x1 = ys[0], ys[-1] + 1, xs[0], xs[-1] + 1
    x, y, w, h = x + int(x0) - 2, y + int(y0) - 2, int(x1 - x0), int(y1 - y0)
    q = cv2.copyMakeBorder(full[y0:y1, x0:x1], 2, 2, 2, 2, cv2.BORDER_CONSTANT)
    box, k = (x, y, w, h), w - int(2.4 * h)
    if k > 0:                                               # 긴 것은 가운데를 빼고 두 끝만 견준다: 이름이 든 긴 네모 칸이 알약이 되었다
        q = np.hstack([q[:, :(w + 4 - k) // 2], q[:, (w + 4 - k) // 2 + k:]])
        w -= k
    fit = [(_iou(q, _pill(w, h, r * h)), r) for r in (0.5, 0.42, 0.34, 0.27)]
    s, r = max(fit)
    e = np.zeros_like(q)
    cv2.ellipse(e, (2 + w // 2, 2 + h // 2), (w // 2, h // 2), 0, 0, 360, 1, -1)
    sharp = _iou(q, _pill(w, h, 0))
    if k > 0 and sharp > s - 0.005:                         # 모서리가 뾰족한 칸
        return None
    return box, r, s, s > sharp + 0.02 and s > _iou(q, e) + 0.01


def find(flat, u, raw=None):
    """→ (이름표들, 글자만 남긴 그림, 손댄 자리). 이름표 dict(x, y, w, h, r, fill 또는 stroke·width)
    raw: 또렷하게 고치기 전 그림. 고치면서 가는 테두리가 끊기기도 하고 흐린 것이 살아나기도 해서 둘 다 본다"""
    H, W = flat.shape[:2]
    z = flat.astype(np.int16)
    got, loose = [], []
    for z_, close in [(q.astype(np.int16), c) for q in ([flat] if raw is None or raw is flat else [raw, flat]) for c in (3, 7)]:
        lo = z_.min(2)
        m = cv2.morphologyEx((lo < 215).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((close, close), np.uint8))
        for c in cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
            x, y, w, h = cv2.boundingRect(c)
            if not (18 * u <= h <= 95 * u and 1.15 * h <= w <= 14 * h) or len(c) < 1.2 * (w + h):
                continue
            q = _shape(c)
            if q is None or q[2] < 0.8:
                continue
            (x, y, w, h), r, s, better = q
            if h < 17 * u or w < 1.12 * h:
                continue
            b = _look(z_, lo, x, y, w, h, r, u)
            if b is None:
                continue
            b["score"] = s
            (got if s >= 0.93 and better and b.get("ring", 1.0) > 0.9 else loose).append(b)
    def new(b, L):
        return not any(abs(b["x"] + b["w"] / 2 - o["x"] - o["w"] / 2) < 0.4 * o["w"] and abs(b["y"] + b["h"] / 2 - o["y"] - o["h"] / 2) < 0.6 * o["h"] for o in L)
    out = []
    for b in sorted(got, key=lambda b: -b["score"]):
        if new(b, out):
            out.append(b)
    # 테두리가 끊기거나 그늘이 붙어 모양이 덜 맞는 것도 또렷한 형제가 있으면 한 벌이다
    for b in sorted(loose, key=lambda b: -b["score"]):
        if new(b, out) and any(_kin(b, o, 0.16) for o in out if o["score"] >= 0.93 and o.get("ring", 1.0) > 0.9):
            out.append(b)
    # 홀로 있는 것은 더 또렷이 옆으로 긴 알약일 때만(글자·동그라미 번호와 헷갈리지 않게)
    out = [b for b in out if b["w"] >= 1.5 * b["h"] and b["h"] >= 22 * u or any(o is not b and _kin(b, o, 0.16) for o in out)]
    if not out:
        return [], flat, None
    _unify(out, u)
    img, at = flat.copy(), np.zeros((H, W), bool)
    for b in out:
        _clear(img, at, z, b, u)
    return out, img, at


def odd(flat, u):
    """알약도 네모도 아닌 색 딱지(동그라미가 달린 주황 '준비학습'): 속의 흰 글을 떼면 딱지가 사라지고 글만 주황으로 남는다 → 통째로 그림으로 둔다.
    → 사진처럼 둘 자리 [(x, y, w, h, 0)]"""
    H, W = flat.shape[:2]
    hsv = cv2.cvtColor(flat, cv2.COLOR_BGR2HSV)
    m = cv2.morphologyEx(((hsv[..., 1] > 90) & (hsv[..., 2] > 60)).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    out = []
    for c in cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
        x, y, w, h = cv2.boundingRect(c)
        if not (24 * u <= h <= 110 * u and 2 * h <= w <= 9 * h) or x < 2 or y < 2 or x + w > W - 2 or y + h > H - 2:
            continue
        full = np.zeros((h, w), np.uint8)
        cv2.drawContours(full, [c - [x, y]], -1, 1, -1)
        if not 0.6 < full.mean() < 0.93 or cv2.contourArea(c) < 0.86 * cv2.contourArea(cv2.convexHull(c)):
            continue                                       # 꽉 찬 네모(표·형광)이거나 구불구불한 글자·그림
        part = flat[y:y + h, x:x + w]
        on = (m[y:y + h, x:x + w] > 0) & (full > 0)
        col = np.median(part[on], 0)
        near = (np.abs(part.astype(np.int16) - col).max(2) < 60) & (full > 0)
        light = (full > 0) & (part.min(2) > 170)
        n, _, st, _ = cv2.connectedComponentsWithStats(light.astype(np.uint8), 8)
        if near.sum() < 0.5 * full.sum() or not 0.06 < light.sum() / full.sum() < 0.45 or sum(q[3] > 0.2 * h for q in st[1:]) < 3:
            continue                                       # 한 색으로 칠하고 흰 글이 든 것만
        out.append((x - 2, y - 2, w + 4, h + 4, 0))
    if out:                                                # 둥근 이름표로 그릴 수 있는 것은 그쪽에 맡긴다
        P = find(flat, u)[0]
        out = [q for q in out if not any(b["x"] < q[0] + q[2] and q[0] < b["x"] + b["w"] and b["y"] < q[1] + q[3] and q[1] < b["y"] + b["h"] for b in P)]
    return out


def _look(z, lo, x, y, w, h, r, u):
    """속이 칠해졌나 테두리뿐인가, 색과 굵기"""
    H, W = lo.shape
    if x < 1 or y < 1 or x + w >= W - 1 or y + h >= H - 1:
        return None
    p = _pill(w, h, r * h, 0)
    d = cv2.distanceTransform(cv2.copyMakeBorder(p, 1, 1, 1, 1, cv2.BORDER_CONSTANT), cv2.DIST_L2, 3)[1:-1, 1:-1]
    a, L = z[y:y + h, x:x + w], lo[y:y + h, x:x + w]
    rim = (d > 0) & (d <= max(3.0, 0.09 * h))
    deep = (d > max(4.0, 0.13 * h)) & (d <= max(7.0, 0.26 * h))           # 글자가 거의 닿지 않는 안쪽 띠
    if deep.sum() < 20:
        return None
    ink = L < 200
    if ink[deep].mean() > 0.72:                                          # 칠한 것
        v = a[deep & ink]
        col = np.median(v, 0)
        off = np.abs(v - col).max(1)
        if np.median(off) > 26 or col.min() > 175:
            return None
        light = L > col.min() + 0.55 * (250 - col.min())
        hole = light[d > 0.2 * h].mean()
        c_, _, t_, _ = cv2.connectedComponentsWithStats((light & (d > 2)).astype(np.uint8), 8)
        if c_ > 1:                                                       # 가운데 구멍 하나가 매끈하게 뚫린 것은 굵은 글자 'ㅇ'·'0'이다
            q = t_[1 + int(t_[1:, 4].argmax())]
            if q[4] > 0.8 * t_[1:, 4].sum() and q[4] > 0.62 * q[2] * q[3] and q[2] > 0.25 * w and q[3] > 0.25 * h:
                return None
        return dict(x=x, y=y, w=w, h=h, r=r, fill=col, stroke=None, width=0.0, ring=_ring(L, d, 0.5 * (250 + float(col.min())), 0.13)) if hole > 0.03 else None   # 글이 없는 알약(막대그래프)은 두고 본다
    if ink[deep].mean() > 0.3:
        return None
    if ink[rim].mean() < 0.35 or ink[d > 0.24 * h].mean() < 0.04:         # 속이 빈 고리는 글자 'ㅇ'이다
        return None
    # 테두리: 안쪽으로 들어가며 잰 진하기로 굵기를, 가장 진한 자리에서 색을
    cov = np.array([np.clip((235 - L[(d > k) & (d <= k + 1)]) / 235.0, 0, 1).mean() for k in range(int(max(4, 0.13 * h)))])
    top = float(cov.max())
    if top < 0.12:
        return None
    k = int(cov.argmax())
    v = a[(d > max(0, k - 1)) & (d <= k + 2)]                            # 가는 선은 번져 옅어진다: 진한 넷 중 하나가 제 색에 가깝다
    v = np.median(v[v.min(1) <= np.percentile(v.min(1), 25)], 0)
    width = float(np.clip(cov.sum() * 235.0 / max(40.0, 235.0 - v.min()), 1.2 * u, 0.09 * h + 1))
    return dict(x=x, y=y, w=w, h=h, r=r, fill=None, stroke=v, width=width, ring=_ring(L, d, 0.5 * (250 + float(v.min()))))


def _ring(L, d, t, deep=0.22):
    """테두리가 한 줄로 이어져 상자를 두르나: 이어진 잉크 하나가 덮는 너비·높이의 비율.
    붙어 선 숫자 '250'·'80'·'60'은 흐리게 찍히면 윤곽이 알약 꼴이지만 저마다 떨어진 덩어리다(1062: 보고서의 수에 둥근 상자가 그려졌다)"""
    h, w = L.shape
    n, lab, q, _ = cv2.connectedComponentsWithStats(((L < t) & (d > 0)).astype(np.uint8), 8)
    if n < 2:
        return 0.0
    i = 1 + int(np.argmax(np.minimum(q[1:, 2] / w, q[1:, 3] / h)))
    # 번져서 서로 붙은 두 숫자는 사이가 위아래로 옴폭하다. 테두리라면 가운데 어디서나 위쪽과 아래쪽에 줄이 있다
    c, e = lab[:, int(0.3 * w):max(int(0.3 * w) + 1, int(0.7 * w))] == i, max(2, int(round(deep * h)))
    flat = float((c[:e].any(0) & c[-e:].any(0)).mean())
    return min(q[i, 2] / w, q[i, 3] / h, 1.0 if flat > 0.95 else flat)


def _kin(a, b, tol):
    """같은 구실의 이름표인가: 칠·테두리가 같고 높이와 색이 비슷하다"""
    if (a["fill"] is None) != (b["fill"] is None) or not 1 - tol < a["h"] / b["h"] < 1 + tol:
        return False
    k = "stroke" if a["fill"] is None else "fill"
    return float(np.abs(a[k] - b[k]).max()) < 70


def _unify(L, u):
    G = []
    for b in sorted(L, key=lambda b: -b["score"]):
        g = next((g for g in G if _kin(b, g[0], 0.16)), None)
        G.append([b]) if g is None else g.append(b)
    for n, g in enumerate(G):
        best = g[:max(1, (len(g) + 1) // 2)]
        h, r = float(np.median([b["h"] for b in best])), float(np.median([b["r"] for b in best]))
        r = 0.5 if r > 0.4 else r
        wd = float(np.median([b["width"] for b in best]))
        k = "stroke" if g[0]["fill"] is None else "fill"
        col = np.median([b[k] for b in best], 0)
        # 너비가 비슷한 것끼리는 너비도
        W_ = []
        for b in sorted(g, key=lambda b: b["w"]):
            if W_ and b["w"] < 1.13 * W_[-1][0]["w"]:
                W_[-1].append(b)
            else:
                W_.append([b])
        for q in W_:
            w = float(np.median([b["w"] for b in q]))
            for b in q:
                b["cx"], b["cy"], b["w2"] = b["x"] + b["w"] / 2, b["y"] + b["h"] / 2, w
        for b in g:
            b.update(h2=h, r2=r * h, width=wd, own=b["width"], group=n)
            b[k] = col
        for key, at in (("cy", "h2"), ("cx", "w2")):                      # 나란한 것은 줄을 맞춘다
            s = sorted(g, key=lambda b: b[key])
            i = 0
            while i < len(s):
                j = i + 1
                while j < len(s) and s[j][key] - s[i][key] < 0.3 * h:
                    j += 1
                if j - i > 1:
                    v = float(np.median([b[key] for b in s[i:j]]))
                    for b in s[i:j]:
                        b[key] = v
                i = j


def _clear(img, at, z, b, u):
    """그림에서 이름표를 지우고 속의 글자만 흰 바탕의 검은 글자로 남긴다"""
    H, W = img.shape[:2]
    m = int(np.ceil(max(3 * u, 0.09 * b["h"])))
    x, y, w, h = b["x"], b["y"], b["w"], b["h"]
    X0, Y0, X1, Y1 = max(0, x - m), max(0, y - m), min(W, x + w + m), min(H, y + h + m)
    p = np.zeros((Y1 - Y0, X1 - X0), np.uint8)
    p[y - Y0:y - Y0 + h, x - X0:x - X0 + w] = _pill(w, h, b["r"] * h, 0)
    d = cv2.distanceTransform(cv2.copyMakeBorder(p, 1, 1, 1, 1, cv2.BORDER_CONSTANT), cv2.DIST_L2, 3)[1:-1, 1:-1]
    near = cv2.dilate(p, np.ones((2 * m + 1, 2 * m + 1), np.uint8)) > 0
    a = img[Y0:Y1, X0:X1]
    if b["fill"] is not None:
        c = np.asarray(b["fill"], np.float32)
        t = np.clip(((z[Y0:Y1, X0:X1] - c) @ (250 - c)) / float((250 - c) @ (250 - c)), 0, 1)       # 0 칠 .. 1 흰 글자
        lo_ = 0.3
        t = np.clip((t - lo_) / (0.9 - lo_), 0, 1)
        t[d <= max(2.5, 0.12 * h)] = 0
        a[near] = (255 * (1 - t))[near][:, None]
    else:
        # 테두리 띠만 지운다. 띠에 닿은 글자 획은 거의 없다
        a[near & (d <= min(0.2 * h, max(b["width"], b["own"]) + max(2.0, 0.09 * h)))] = 255
    at[Y0:Y1, X0:X1] |= near


def shapes(L, n0=0):
    out = []
    for i, b in enumerate(L):
        w, h = b["w2"], b["h2"]
        s = b["width"] if b["fill"] is None else 0.0
        e = dict(type="rect", id=f"badge-{n0 + i + 1}", x=b["cx"] - w / 2 + s / 2, y=b["cy"] - h / 2 + s / 2, w=w - s, h=h - s, rx=max(0.0, b["r2"] - s / 2))
        if b["fill"] is None:
            e.update(bgr=b["stroke"].astype(np.uint8), stroke=1, sw=round(s, 2))
        else:
            e.update(bgr=b["fill"].astype(np.uint8))
        out.append(e)
    return out


def clear(img, L, u):
    """다른 그림(또렷하게 고치기 전)에서도 같은 이름표를 지운다"""
    out, at = img.copy(), np.zeros(img.shape[:2], bool)
    for b in L:
        _clear(out, at, img.astype(np.int16), b, u)
    return out


def inside(b, q):
    """상자 q의 가운데가 이름표 b 안인가"""
    return abs((q[0] + q[2]) / 2 - b["cx"]) < b["w2"] / 2 and abs((q[1] + q[3]) / 2 - b["cy"]) < b["h2"] / 2


def crumbs(boxes, lists, W, H):
    """한 줄로 모은 제목의 자리에 도형으로 남은 부스러기를 지운다. 지운 수"""
    import edit
    n = 0
    for x0, y0, x1, y1 in boxes:
        h = y1 - y0
        for l in lists:
            keep = []
            for e in l:
                q = edit.bbox(e, W, H)
                if x0 - 2 <= q[0] and q[2] <= x1 + 2 and y0 - 2 <= q[1] and q[3] <= y1 + 2 and max(q[2] - q[0], q[3] - q[1]) < 0.4 * h:
                    n += 1
                else:
                    keep.append(e)
            l[:] = keep
    return n


def unread_ones(L, texts, images, pools, src, W, H):
    """칠한 이름표 속의 글을 끝내 못 읽었으면 이름표째 스캔 조각으로 둔다(칠한 도형이 속에 붙인 스캔 조각을 덮어 빈 이름표가 됐다: '교조'). 그런 것의 수"""
    import edit
    n = 0
    for b in [b for b in L if b["fill"] is not None]:
        if any(inside(b, edit.bbox(e, W, H)) for e in texts):
            continue
        if not any(inside(b, edit.bbox(e, W, H)) for z in list(pools) + [images] for e in z if "table" not in e):
            continue                                                     # 본디 빈 칸
        x0, y0 = max(0, int(b["cx"] - b["w2"] / 2) - 4), max(0, int(b["cy"] - b["h2"] / 2) - 4)
        x1, y1 = min(W, int(b["cx"] + b["w2"] / 2) + 5), min(H, int(b["cy"] + b["h2"] / 2) + 5)
        im = src[y0:y1, x0:x1].copy()
        if min(im.shape[:2]) < 8:
            continue
        for z in list(pools) + [images]:
            z[:] = [e for e in z if "table" in e or not inside(b, edit.bbox(e, W, H))]
        images.append(dict(type="image", id=f"photo-{len(images) + 1}", x=x0, y=y0, bgr=im, alpha=np.full(im.shape[:2], 255, np.uint8)))
        L[:] = [q for q in L if q is not b]
        n += 1
    return n


def finish(L, texts, unread, W, H, others=()):
    """속의 글: 칠한 이름표에서는 흰 글자로, 같은 벌은 한 글꼴·한 크기로 한가운데에. 맞춘 글의 수"""
    import edit
    white = np.array([255, 255, 255], np.uint8)
    n = 0
    for b in L:                                                          # 글로 읽지 못해 도형으로 남은 획도 흰 글자다
        if b["fill"] is None:
            continue
        for e in [e for l in others for e in l]:
            if inside(b, edit.bbox(e, W, H)):
                for q in e["items"] if e["type"] == "group" else [e]:
                    if q.get("bgr") is not None:
                        q["bgr"] = white.copy()
    for g in sorted({b["group"] for b in L}):
        B = [b for b in L if b["group"] == g]
        own = []
        for b in B:
            t = [e for e in texts if inside(b, edit.bbox(e, W, H))]
            if b["fill"] is not None:
                for e in t:
                    e["bgr"] = white.copy()
                for e in unread:
                    if inside(b, e["box"]):
                        for q in e["items"]:
                            if q.get("bgr") is not None:
                                q["bgr"] = white.copy()
            if len(t) == 1 and not t[0].get("rot") and not t[0].get("wrap"):
                own.append((b, t[0]))
        if len(own) > 1:
            vote = {}
            for _, e in own:
                vote[e["face"]] = vote.get(e["face"], 0.0) + max(0.05, e.get("score") or 0.05) * len(e["text"])
            for face in sorted(vote, key=lambda f: -vote[f]):
                if all(face.supports(c) for _, e in own for c in e["text"] if c != " "):
                    break
            else:
                face = None
            size = float(np.median([e["size"] for _, e in own]))
            col = np.median([e["bgr"] for _, e in own], 0).astype(np.uint8)
            for _, e in own:
                if face is not None:
                    e["face"] = face
                e["size"], e["bgr"] = size, col.copy()
                if " " not in e["text"].strip():
                    e["wsp"] = 0.0
                e.pop("_same", None)
                n += 1
        up = [(e["y"] - b["cy"]) / e["size"] for b, e in own]
        k = float(np.clip(np.median(up), 0.3, 0.42)) if up else 0.36
        for b, e in own:
            q = edit.bbox(e, W, H)
            if q[2] - q[0] < 0.96 * b["w2"]:
                e["x"] += b["cx"] - (q[0] + q[2]) / 2
            e["y"] = b["cy"] + k * e["size"]
    return n
