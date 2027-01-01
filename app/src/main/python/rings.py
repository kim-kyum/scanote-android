"""색으로 찍힌 동그라미 번호(①②③, 1056).
교과서의 탐구 순서 번호는 고리가 숫자보다 훨씬 옅어, 색을 나누면 고리는 종이로 지고 숫자만 조각으로 남았다.
고리와 그 안의 숫자를 함께 알아보고 '①' 글자 하나로 새로 쓴다. 검은 ①은 글자 읽기가 잘 읽으므로 건드리지 않는다.
한 쪽에서 세로로 나란한 고리는 번호가 하나씩 커진다는 것까지 함께 본다."""
import cv2
import numpy as np


def spots(flat, u, black=False):
    """작은 고리 후보 [(왼쪽, 위, 폭, 높이, 줄 그림)]. black이면 무채색 고리만(옅은 회색이든 검정이든)."""
    lab = cv2.cvtColor(flat, cv2.COLOR_BGR2LAB)
    L = lab[..., 0].astype(np.int16)
    a, b = lab[..., 1].astype(np.int16) - 128, lab[..., 2].astype(np.int16) - 128
    paper = int(np.percentile(L[::4, ::4], 90))
    tint = np.abs(a) + np.abs(b)                           # 고리마다 쪽 전체를 다시 계산하지 않게 한 번만(1064)
    ink = ((paper - L > 14) if black else (paper - L > 9) & (tint > 6)).astype(np.uint8)
    n, cc, st, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    lo, hi, out = 17 * u, 46 * u, []
    for i in np.flatnonzero((st[:, 2] >= lo) & (st[:, 2] <= hi) & (st[:, 3] >= lo) & (st[:, 3] <= hi)):
        x, y, w, h, area = (int(v) for v in st[i])
        if i == 0 or abs(w - h) > 0.15 * max(w, h) + 1:
            continue
        ys, xs = np.nonzero(cc[y:y + h, x:x + w] == i)
        R = (w + h) / 4
        dx, dy = xs - (w - 1) / 2, ys - (h - 1) / 2
        d = np.hypot(dx, dy) / R
        rim = d > 0.74
        if black and float(np.median(tint[y:y + h, x:x + w][ys[rim], xs[rim]])) > 8:
            continue
        turn = np.unique(((np.arctan2(dy, dx) + np.pi) / (2 * np.pi) * 24).astype(int)[rim] % 24)
        band = float(((d > 0.62) & (d <= 0.74)).sum()) / (np.pi * R * R * (0.74 ** 2 - 0.62 ** 2))
        if black and band > 0.55:              # 제목 속의 굵은 고리(③): 빈 자리가 더 안쪽에 있다(1058)
            r_ = _inner(d, np.ones(len(d)), R)
            if r_:
                band = float(((d > r_ - 0.05) & (d <= r_)).sum()) / (np.pi * R * R * (r_ ** 2 - (r_ - 0.05) ** 2))
        if len(turn) < 23 or band > 0.55:      # 고리가 한 바퀴 이어지고, 고리와 숫자 사이는 비어 있다
            continue
        # 고리 밖으로 이어진 잉크가 없다(글자의 ㅇ이 아니다)
        y0, y1, x0, x1 = max(0, y - 3), y + h + 3, max(0, x - 3), x + w + 3
        around = cc[y0:y1, x0:x1]
        if ((around > 0) & (around != i)).mean() > 0.2:
            continue
        out.append((x, y, w, h, np.clip(paper - L[y:y + h, x:x + w], 0, None).astype(np.float32)))
    return out


def _inner(d, v, R):
    """고리와 숫자 사이 빈 자리의 반지름(고리 반지름의 몇 배): 반지름마다 채워진 정도로 찾는다. 없으면 None"""
    for r in np.arange(0.74, 0.49, -0.03):
        if float(v[(d > r - 0.05) & (d <= r)].sum()) / (np.pi * R * R * (r ** 2 - (r - 0.05) ** 2)) < 0.3:
            return float(r)
    return None


def light(s):
    """고리가 그 안의 숫자보다 뚜렷이 옅은가(가늘게 찍혀 회색이 된 고리): 색을 나누면 숫자만 글자 줄에 남는다"""
    ink = s[4]
    h, w = ink.shape
    yy, xx = np.mgrid[:h, :w]
    d = np.hypot(xx - (w - 1) / 2, yy - (h - 1) / 2) / ((w + h) / 4)
    t = (np.arctan2(yy - (h - 1) / 2, xx - (w - 1) / 2) + np.pi) / (2 * np.pi) * 16
    rim = [float(ink[(d > 0.7) & (d < 1.1) & (t.astype(int) == k)].max(initial=0)) for k in range(16)]
    return float(np.median(rim)) < 0.68 * float(np.percentile(ink[d < 0.6], 97))


def in_line(ws, box, dark, T):
    """검은 고리 번호(③)를 글자 읽기가 '3'이나 'C3'으로 읽었으면 고리째 한 글자로 바로잡는다(1057, '정보 수행평가 ③ —')"""
    for x, y, w, h, ink in dark:
        cx, cy = x + w / 2, y + h / 2
        if not (box[0] - 2 <= x and x + w <= box[2] + 2 and box[1] <= cy <= box[3] and h >= 0.45 * (box[3] - box[1])):
            continue
        q = _score(ink, T)
        o = sorted(q.items(), key=lambda t: -t[1])
        if not o or o[0][1] < 0.8 or len(o) > 1 and o[0][1] < o[1][1] + (0.015 if o[0][1] >= 0.9 else 0.03):
            continue
        ch, X0, X1 = chr(0x245F + o[0][0]), x - box[0], x + w - box[0]
        hit = [i for i, v in enumerate(ws) if "x" in v and float(v["x"]) < X1 - 0.25 * w and float(v["x"]) + float(v["w"]) > X0 + 0.25 * w]
        if any(0x2460 <= ord(c) <= 0x24FF for i in hit for c in ws[i]["text"]):
            continue
        new = dict(text=ch, x=float(X0), w=float(w), h=float(h), conf=90.0)
        if ws and "y" in ws[0]:
            new["y"] = float(y - box[1])
        out, done = [], False
        for i, v in enumerate(ws):
            if i not in hit:
                if not done and "x" in v and float(v["x"]) >= X1 - 0.25 * w:
                    out.append(new)
                    done = True
                out.append(v)
                continue
            t, a, b = v["text"], float(v["x"]), float(v["x"]) + float(v["w"])
            n = max(1, len(t))
            pre = "".join(c for k, c in enumerate(t) if a + (k + 0.5) * (b - a) / n < X0)
            # 고리 자리에 있어도 고리를 읽은 글자(그 번호, 0·@·C 같은 동그란 것)가 아니면 낱말의 글자다: 번호를 아예 못 읽고 낱말의
            # 폭만 번호까지 늘어난 것('포도당이', '(가)', '6초')
            post, cut = "", False
            for k, c in enumerate(t):
                m = a + (k + 0.5) * (b - a) / n
                if m > X1 or m >= X0 and not (c == str(o[0][0]) or c in "0OoQ@©®CGeㅇ◎○●⊙" or c in ").," and cut):
                    post, cut = post + c, False
                elif m >= X0:
                    cut = True
            if pre and (X0 - a) > 0.3 * w:
                out.append(dict(v, text=pre, w=X0 - a))
            if not done:
                out.append(new)
                done = True
            if post and (b - X1) > 0.3 * w:
                out.append(dict(v, text=post, x=X1, w=b - X1))
        if not done:
            out.append(new)
        ws = out
    return ws


def _digits(faces, S):
    T = {}
    want = [fc for fam in ("Noto Sans KR", "NanumGothic", "Noto Serif CJK KR", "HCR Batang") for fc in faces
            if fc.family == fam and not fc.italic and fc.weight in (400, 700)][:8]
    for fc in want or faces[:3]:
        for k in range(1, 10):
            r = S.render_ref(fc, str(k))
            if r is not None:
                T.setdefault(k, []).append(r[0])
    return T


def _score(ink, T):
    """고리 안의 숫자가 1~9와 닮은 정도 {번호: 0..1}"""
    h, w = ink.shape
    yy, xx = np.mgrid[:h, :w]
    R = (w + h) / 4
    d = np.hypot(xx - (w - 1) / 2, yy - (h - 1) / 2) / R
    r_ = _inner(d, ink > 0.4 * float(ink.max(initial=1)), R) or 0.68
    ins = d < min(0.68, r_)
    g = np.where(ins, ink, 0)
    top = float(np.percentile(g[ins], 97))
    if top < 15:
        return {}
    ys, xs = np.nonzero(g > 0.4 * top)
    if len(ys) < 6 or not 0.3 * h <= ys.max() - ys.min() + 1 <= 0.78 * h:
        return {}
    c = g[ys.min():ys.max() + 1, xs.min():xs.max() + 1] / top
    c = cv2.copyMakeBorder(c, 4, 4, 4, 4, cv2.BORDER_CONSTANT)
    out = {}
    for k, gl in T.items():
        for t in gl:
            for m in (0.94, 1.0, 1.06):
                s = m * (c.shape[0] - 8) / t.shape[0]
                q = cv2.resize(t, (max(2, int(round(t.shape[1] * s))), max(2, int(round(t.shape[0] * s)))), interpolation=cv2.INTER_AREA)
                q = cv2.GaussianBlur(cv2.copyMakeBorder(q, 2, 2, 2, 2, cv2.BORDER_CONSTANT), (0, 0), 0.8)
                if q.shape[0] > c.shape[0] or q.shape[1] > c.shape[1]:
                    p = [max(0, q.shape[j] - c.shape[j]) for j in (0, 1)]
                    z = cv2.copyMakeBorder(c, p[0], p[0], p[1], p[1], cv2.BORDER_CONSTANT)
                else:
                    z = c
                v = float(cv2.matchTemplate(z, q, cv2.TM_CCORR).max() / np.sqrt((q * q).sum() * (z * z).sum()))
                out[k] = max(out.get(k, 0.0), v)
    return out


def find(flat, u, faces_of, S):
    """→ (글자 요소들, 번호를 비운 그림, 비운 자리). 번호가 없으면 ([], flat, None). faces_of()는 글꼴 목록(후보가 있을 때만 부른다)."""
    sp = spots(flat, u)
    sp += [s for s in spots(flat, u, True) if light(s) and not any(abs(s[0] - q[0]) < 4 and abs(s[1] - q[1]) < 4 for q in sp)]
    if not sp:
        return [], flat, None
    faces = faces_of()
    T = _digits(faces, S)
    good = [(s, q) for s, q in ((s, _score(s[4], T)) for s in sp) if q and max(q.values()) > 0.6]
    groups = []
    for s, q in sorted(good, key=lambda v: v[0][1]):
        for g in groups:
            r = g[-1][0]
            if abs(r[0] - s[0]) < 0.4 * s[2] and abs(r[2] - s[2]) < 0.2 * s[2]:
                g.append((s, q))
                break
        else:
            groups.append([(s, q)])
    els, at, out = [], None, flat
    for g in groups:
        if len(g) > 1:
            v, k0 = max((float(np.mean([q.get(k + i, 0.0) for i, (_, q) in enumerate(g)])), k) for k in range(1, 11 - len(g)))
            if v < 0.72 or v < float(np.mean([max(q.values()) for _, q in g])) - 0.05:
                continue
        else:
            o = sorted(g[0][1].items(), key=lambda t: -t[1])
            if o[0][1] < 0.86 or o[0][1] < o[1][1] + 0.05:
                continue
            k0 = o[0][0]
        W = float(np.median([(s[2] + s[3]) / 2 for s, _ in g]))
        px = []
        for (x, y, w, h, ink), _ in g:
            yy, xx = np.mgrid[:h, :w]
            m = (np.hypot(xx - (w - 1) / 2, yy - (h - 1) / 2) < 0.62 * W / 2)
            m &= ink >= np.percentile(ink[m], 95)
            px.append(np.median(flat[y:y + h, x:x + w][m], 0))
        bgr = np.clip(255 - (255 - np.median(px, 0)) / 0.75, 0, 255).astype(np.uint8)   # 가는 획은 번져서 제 색보다 옅게 찍힌다
        # ① 모양은 글꼴마다 다르다 → 겹쳐 보고 고른다(한 줄로 선 번호는 모두 같은 글꼴·크기)
        ch = [chr(0x2460 + k0 + i - 1) for i in range(len(g))]
        best = None
        seen = {}
        for fc in faces:   # 글꼴 가족마다 하나씩만(① 모양은 굵기에 따라 크게 다르지 않다)
            if fc.italic or fc.weight not in (400, 500) or seen.setdefault(fc.family, fc) is not fc or not all(fc.supports(c) for c in ch):
                continue
            try:
                r = S.render_ref(fc, ch[0])
            except OSError:   # 그 글자만 그리지 못하는 글꼴
                continue
            if r is None or abs(r[0].shape[0] - r[0].shape[1]) > 0.1 * r[0].shape[0]:
                continue
            a = cv2.resize(r[0], (g[0][0][2], g[0][0][3]), interpolation=cv2.INTER_AREA)
            i_ = np.minimum(g[0][0][4] / max(1.0, float(np.percentile(g[0][0][4], 97))), 1)
            v = float((a * i_).sum() / max(1e-6, np.sqrt((a * a).sum() * (i_ * i_).sum())))
            if best is None or v > best[0]:
                best = (v, fc)
        if best is None:
            continue
        fc = best[1]
        for ((x, y, w, h, _), _), c in zip(g, ch):
            arr, off = S.render_ref(fc, c)[:2]
            s = W / arr.shape[1]
            els.append(dict(type="text", text=c, face=fc, size=S.REF * s, wsp=0.0, bgr=bgr, score=round(best[0], 3), lang="ko",
                            locl=S.KO_LOCL, x=x + w / 2 - W / 2 - s * off[0], y=y + h / 2 - s * arr.shape[0] / 2 - s * off[1], ring=True))
            if at is None:
                at, out = np.zeros(flat.shape[:2], bool), flat.copy()
            x0, y0, x1, y1 = max(0, x - 2), max(0, y - 2), min(flat.shape[1], x + w + 2), min(flat.shape[0], y + h + 2)
            edge = np.concatenate([out[y0, x0:x1], out[y1 - 1, x0:x1], out[y0:y1, x0], out[y0:y1, x1 - 1]])
            out[y0:y1, x0:x1] = np.median(edge, 0)
            at[y0:y1, x0:x1] = True
    return els, out, at


def disks(flat, u, faces_of, S):
    """속을 칠한 동그라미 속의 흰 숫자(제목 앞의 ❷): 글자 줄에 섞이면 '② 계절에…'로 읽혀 동그라미가 사라지고 제목이 그 자리까지 벌어졌다(1064).
    → (원 도형들, 흰 숫자 글들, 비운 그림, 비운 자리)"""
    H, W = flat.shape[:2]
    lo = flat.min(2)
    n, cc, st, _ = cv2.connectedComponentsWithStats((lo < 190).astype(np.uint8), connectivity=8)
    c_ = []
    for i in np.flatnonzero((st[:, 2] >= 20 * u) & (st[:, 2] <= 95 * u) & (st[:, 3] >= 20 * u) & (st[:, 3] <= 95 * u)):
        x, y, w, h, area = (int(v) for v in st[i])
        if i == 0 or abs(w - h) > 0.14 * max(w, h) + 1 or area < 0.45 * w * h:
            continue
        m = (cc[y:y + h, x:x + w] == i).astype(np.uint8)
        out = max(cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea)
        full = cv2.drawContours(np.zeros((h, w), np.uint8), [out], -1, 1, -1) > 0
        yy, xx = np.mgrid[:h, :w]
        d = np.hypot((xx - (w - 1) / 2) / (w / 2), (yy - (h - 1) / 2) / (h / 2))
        if (full & (d <= 1)).sum() < 0.94 * (full | (d <= 1)).sum():
            continue
        p = flat[y:y + h, x:x + w].astype(np.int16)
        rim = (d > 0.72) & (d < 0.9)
        col = np.median(p[rim], 0)
        if (np.abs(p[rim] - col).max(1) < 45).mean() < 0.9 or col.min() > 170:      # 테두리 안쪽이 한 색으로 꽉 차 있다(고리가 아니다)
            continue
        g = p.min(2).astype(np.float32)
        ink = np.where(d < 0.8, np.clip(g - float(col.min()), 0, None), 0).astype(np.float32)
        if float(np.percentile(ink[d < 0.7], 97)) < 0.55 * (255 - col.min()):        # 속의 숫자는 흰색에 가깝다
            continue
        c_.append((x, y, w, h, ink, col))
    if not c_:
        return [], [], flat, None
    faces = faces_of()
    T = _digits(faces, S)
    shapes, els, img, at = [], [], flat, None
    for x, y, w, h, ink, col in c_:
        q = sorted(_score(ink, T).items(), key=lambda t: -t[1])
        if not q or q[0][1] < 0.84 or len(q) > 1 and q[0][1] < q[1][1] + 0.04:
            continue
        ch, top = str(q[0][0]), float(np.percentile(ink, 99.5))
        on = ink > 0.45 * top
        ys, xs = np.nonzero(on)
        a = np.clip(ink[ys.min():ys.max() + 1, xs.min():xs.max() + 1] / top, 0, 1)
        best = None
        for fc in faces:
            if fc.italic or fc.family not in ("Noto Sans KR", "NanumGothic", "Pretendard", "Noto Serif CJK KR"):
                continue
            r = S.render_ref(fc, ch)
            if r is None or abs(r[0].shape[1] / r[0].shape[0] - a.shape[1] / a.shape[0]) > 0.2:
                continue
            z = cv2.resize(r[0], (a.shape[1], a.shape[0]), interpolation=cv2.INTER_AREA)
            v = float((a * z).sum() / max(1e-6, np.sqrt((a * a).sum() * (z * z).sum())))
            if best is None or v > best[0]:
                best = (v, fc, r)
        if best is None or best[0] < 0.8:
            continue
        v, fc, (arr, off) = best[0], best[1], best[2][:2]
        s = a.shape[0] / arr.shape[0]
        cx, cy = x + (xs.min() + xs.max() + 1) / 2, y + (ys.min() + ys.max() + 1) / 2
        r_ = (w + h) / 4
        shapes.append(dict(type="ellipse", id=f"disk-{len(shapes) + 1}", cx=x + w / 2, cy=y + h / 2, rx=r_, ry=r_, bgr=np.clip(col, 0, 255).astype(np.uint8)))
        els.append(dict(type="text", text=ch, face=fc, size=S.REF * s, wsp=0.0, bgr=np.array([255, 255, 255], np.uint8), score=round(v, 3), lang="ko", locl=S.KO_LOCL,
                        x=cx - s * arr.shape[1] / 2 - s * off[0], y=cy - s * arr.shape[0] / 2 - s * off[1], ring=True, disk=True))
        if at is None:
            at, img = np.zeros((H, W), bool), flat.copy()
        x0, y0, x1, y1 = max(0, x - 3), max(0, y - 3), min(W, x + w + 3), min(H, y + h + 3)
        edge = np.concatenate([img[y0, x0:x1], img[y1 - 1, x0:x1], img[y0:y1, x0], img[y0:y1, x1 - 1]])
        img[y0:y1, x0:x1] = np.median(edge, 0)
        at[y0:y1, x0:x1] = True
    return shapes, els, img, at
