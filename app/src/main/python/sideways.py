"""90도 돌아간 글(1066, 사용자: "그래프에서 특히 많이 등장하는데, 글씨가 90도 돌아간 경우가 있어"): 그래프의 세로축 이름처럼
아래에서 위로(또는 위에서 아래로) 쓴 글을 돌려 읽어, 글을 담은 돌린 묶음으로 바꾼다. 편집에서는 돌린 글로 고친다(edit.rotate)."""
import re

import cv2
import numpy as np

import edit
import sweep
import variables


def columns(gray, texts, maths, images, s, W, H):
    """세로로 이어진 글자 크기 잉크의 띠들 [(x0, y0, x1, y1)]"""
    cut = 168 if np.median(gray) > 200 else 0.72 * float(np.median(gray))
    n, lab, st, mid = cv2.connectedComponentsWithStats((gray < cut).astype(np.uint8), connectivity=8)
    long_ = [edit.bbox(e, W, H) for e in texts if len(e["text"].replace(" ", "")) > 3] + [edit.bbox(e, W, H) for e in maths]
    pics = [(e["x"], e["y"], e["x"] + e["bgr"].shape[1], e["y"] + e["bgr"].shape[0]) for e in images]
    pics = [b for b in pics if b[2] - b[0] > 2.2 * s]                # 좁은 사진 조각은 읽지 못해 넣은 세로 글일 수 있다
    st, mid = st[1:], mid[1:]
    keep = (st[:, 2] < 1.5 * s) & (st[:, 3] < 1.5 * s) & (st[:, 4] > 0.004 * s * s) & (np.maximum(st[:, 2], st[:, 3]) > 0.08 * s)
    for b in long_ + pics:
        keep &= ~((mid[:, 0] > b[0] - 2) & (mid[:, 0] < b[2] + 2) & (mid[:, 1] > b[1] - 2) & (mid[:, 1] < b[3] + 2))
    P = sorted((int(x), int(y), int(x + w), int(y + h)) for x, y, w, h, _ in st[keep])
    if not 2 <= len(P) < 6000:
        return []
    up = list(range(len(P)))

    def root(i):
        while up[i] != i:
            up[i] = up[up[i]]
            i = up[i]
        return i
    for i, a in enumerate(P):
        for j in range(i + 1, len(P)):
            b = P[j]
            if b[0] > a[2] + 0.22 * s:
                break
            over = min(a[2], b[2]) - max(a[0], b[0])
            gap = max(a[1], b[1]) - min(a[3], b[3])
            if gap < 0.62 * s and over > -0.22 * s and (over > 0 or gap < 0.1 * s):
                up[root(j)] = root(i)
    G = {}
    for i, b in enumerate(P):
        G.setdefault(root(i), []).append(b)
    out = []
    for g in G.values():
        b = (min(q[0] for q in g), min(q[1] for q in g), max(q[2] for q in g), max(q[3] for q in g))
        w, h = b[2] - b[0], b[3] - b[1]
        if len(g) > 2 and 0.35 * s < w < 1.7 * s and h > max(1.7 * w, 1.5 * s):
            out.append(b)
    return out


def _say(gray, b, turn, read):
    """띠를 돌려 읽은 (글, 확신)"""
    m = 12
    z = np.full((b[3] - b[1] + 2 * m, b[2] - b[0] + 2 * m), float(np.percentile(gray[b[1]:b[3], b[0]:b[2]], 95)), np.float32)
    z[m:-m, m:-m] = gray[b[1]:b[3], b[0]:b[2]]
    z = np.ascontiguousarray(np.rot90(z, turn)).astype(np.uint8)
    t, conf, low = sweep._read3(z, (m, m, z.shape[1] - m, z.shape[0] - m), read)
    return t.strip(), conf, low


def run(texts, maths, images, pools, gray, W, H, read, faces=()):
    """돌아간 글을 찾아 pools[0]에 돌린 묶음으로 넣는다. 찾은 글 목록"""
    L = [e for e in texts if len(e["text"]) > 3]
    if not L:
        return []
    s = float(np.median([e["size"] for e in L]))
    face = max({id(e["face"]): e["face"] for e in L}.values(), key=lambda f: sum(len(e["text"]) for e in L if e["face"] is f))
    done = []
    for b in columns(gray, texts, maths, images, s, W, H):
        inside = [e for e in texts if b[0] - 3 <= (edit.bbox(e, W, H)[0] + edit.bbox(e, W, H)[2]) / 2 <= b[2] + 3 and b[1] <= e["y"] - 0.35 * e["size"] <= b[3]]
        if sum(1 for e in inside if e.get("score", 0) > 0.86 and re.fullmatch("[가-힣]{1,3}|[0-9.,]{2,}", e["text"])) >= 2:
            continue                                                # 바로 선 글자를 세로로 쌓은 것(눈금 숫자, 세로쓰기)
        got = [_say(gray, b, k, read) + (k,) for k in (3, 1)]       # 3: 시계 방향으로 세워 읽음(아래→위로 쓴 글), 1: 반대
        got.sort(key=lambda v: -v[1])
        t, conf, low, k = got[0]
        c = re.sub(r"[^가-힣A-Za-z0-9]", "", t)
        if len(c) < 2 or not (re.search("[가-힣]{2}", t) or re.search("[A-Za-z]{3}", t)) or conf < 90 or conf - got[1][1] < 8 and len(got[1][0]) >= 0.6 * len(t):
            continue
        if re.search("[A-Za-z]{3}", t) and not re.search("[가-힣]", t) and conf < 95:
            continue
        has = lambda f: all(f.supports(q) for q in t if q != " ")
        f = face if has(face) else next((f for f in faces if has(f)), None)
        q = f and variables.tight(f, t)
        if not q:
            continue
        w, h = b[2] - b[0], b[3] - b[1]
        size = w * 200.0 / (q[3] - q[1])
        wide = (q[2] - q[0]) * size / 200.0
        if not 0.72 < wide / h < 1.4:
            continue
        n, wsp = t.count(" "), 0.0
        if 0.93 < h / wide < 1.07 or not n:                         # 잉크 높이는 한두 픽셀만 달라도 크기가 몇 %씩 다르다 → 긴 쪽(길이)에 맞춘다
            size *= min(1.08, max(0.9, h / wide))
        elif abs(h - wide) / n < 0.45 * size:
            wsp = (h - wide) / n
        cx, cy = (b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0
        ink = gray[b[1]:b[3], b[0]:b[2]]
        tone = float(np.median(ink[ink <= np.percentile(ink, 8)]))
        z = size / 200.0
        e = dict(type="text", text=t, face=f, size=float(size), wsp=float(wsp), score=conf / 100.0, lang="ko" if re.search("[가-힣]", t) else None, locl=True, fallback=False,
                 bgr=np.array([0 if tone < 70 else tone] * 3, np.uint8), x=float(cx - ((q[0] + q[2]) * z + n * wsp) / 2), y=float(cy - (q[1] + q[3]) / 2 * z), ctx=[], alts=[])
        deg = 270.0 if k == 3 else 90.0
        c_, s_ = 0.0, -1.0 if k == 3 else 1.0
        sweep._drop(pools, (b[0] - 1, b[1] - 1, b[2] + 1, b[3] + 1), W, H)
        for im in list(images):
            if im["x"] >= b[0] - 0.4 * s and im["y"] >= b[1] - 0.4 * s and im["x"] + im["bgr"].shape[1] <= b[2] + 0.4 * s and im["y"] + im["bgr"].shape[0] <= b[3] + 0.4 * s:
                images[:] = [v for v in images if v is not im]
        for o in inside:
            texts[:] = [v for v in texts if v is not o]
        pools[0].append(dict(type="group", items=[e], deg=deg, float=True, turned=True, xf=(c_, s_, -s_, c_, cx - c_ * cx + s_ * cy, cy - s_ * cx - c_ * cy)))
        done.append(t)
    return done
