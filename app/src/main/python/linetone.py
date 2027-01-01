"""선의 진하기를 스캔에서 다시 잰다(1060).

색 나누기는 가는 선을 '흐려진 진한 잉크'로 보고 가까운 진한 색에 묶는다. 글자에는 맞지만, 회색으로 인쇄한 선(성도의 별자리 선)까지
검정이 됐다. 선의 굵기와 스캔의 흐림을 알면 검은 선의 한가운데가 얼마나 진해야 하는지 나온다 — 그보다 훨씬 옅으면 회색 선이다."""
import math
import re

import cv2
import edit
import numpy as np


DBG = None


def _measure(el, g, S, W, H, u=1.0, dash=False):
    """(한가운데 밝기, 굵기, 길이) 또는 None(가늘고 길지 않다)"""
    x0, y0, x1, y1 = [int(v) for v in S.el_bbox(el, W, H)]
    x0, y0, x1, y1 = max(0, x0 - 1), max(0, y0 - 1), min(W, x1 + 1), min(H, y1 + 1)
    if x1 - x0 < 3 or y1 - y0 < 3:
        return None
    m = (S.shape_mask(el, (y1 - y0, x1 - x0), x0, y0) > 110).astype(np.uint8)
    a = int(m.sum())
    if a < 12:
        return None
    d = cv2.distanceTransform(cv2.copyMakeBorder(m, 1, 1, 1, 1, cv2.BORDER_CONSTANT), cv2.DIST_L2, 5)[1:-1, 1:-1]
    top = (m > 0) & (d >= cv2.dilate(d, np.ones((3, 3), np.uint8)) - 1e-3)
    if top.sum() < 4:
        return None
    w = 2 * float(np.median(d[top])) - 0.5
    n = a / max(w, 1.0)
    if dash:        # 점선의 토막: 짧고 곧은 막대
        if not 6 * u <= n <= 40 * u or n < 2.2 * w or w > 7 * u:
            return None
        q = np.argwhere(m)[:, ::-1].astype(np.float32)
        (_, _), (a1, a2), _ = cv2.minAreaRect(q)
        if a < 0.6 * (a1 + 1) * (a2 + 1) or max(a1, a2) + 1 < 2 * (min(a1, a2) + 1):
            return None
    elif n < max(4 * w, 34 * u) or float(np.percentile(d[top], 95)) > 1.2 * w:      # 덩어리나 굵기가 들쭉날쭉한 것은 선이 아니다
        return None
    return float(np.median(cv2.erode(g[y0:y1, x0:x1], np.ones((3, 3), np.uint8))[top])), w, n


def fix(lists, texts, flat, sigma, u, S):
    """고친 선의 수. lists의 요소 색(bgr)을 제자리에서 바꾼다"""
    H, W = flat.shape[:2]
    g0 = cv2.cvtColor(flat, cv2.COLOR_BGR2GRAY)
    g = cv2.GaussianBlur(g0, (0, 0), 1.0)      # 회색 선은 검은 점을 성기게 찍은 것이다: 점 하나가 아니라 고르게 본 밝기로 잰다
    refs = []
    for t in texts:
        f = t.get("fit")
        if f is None or f.bg != 0 or t.get("_rev") or np.asarray(t["bgr"]).max() > 90:
            continue
        p = g0[max(0, int(f.y0)):int(f.y0 + f.H) + 1, max(0, int(f.x0)):int(f.x0 + f.W) + 1]
        if p.size:
            refs.append(float(np.percentile(p, 4)))
    ink = 255 - (float(np.percentile(refs, 40)) if refs else 60.0)      # 이 쪽의 검은 잉크가 종이보다 얼마나 진한가
    s = math.hypot(float(np.clip(sigma or 1.0, 0.7, 2.5)), 1.0)
    todo, rest = [], []

    def tone(q):
        core, w, n = q
        k = math.erf(w / (2 * math.sqrt(2) * s))
        return None if k < 0.4 else (255 - core) / max(k, 0.55)

    def walk(els):
        ds = []
        for el in els:
            if el["type"] == "group":
                walk(el["items"])
                continue
            if el["type"] in ("path", "line", "rect") and el.get("bgr") is not None and np.ptp(np.asarray(el["bgr"], int)) <= 28 and not el.get("dash"):
                q = _measure(el, g, S, W, H, u, dash=True)
                if q is not None and tone(q) is not None:
                    ds.append((el, tone(q), q[2]))
        # 길이가 고른 토막이 여덟은 모여야 점선이다(글자의 획이 아니다). 한 점선은 한 색
        if len(ds) >= 8:
            L = np.array([d[2] for d in ds])
            if (np.abs(L - np.median(L)) < 0.3 * np.median(L)).mean() >= 0.6:
                t = float(np.median([d[1] for d in ds]))
                if t < 0.8 * ink:
                    todo.extend((el, 255 - t, n) for el, _, n in ds)
        for el in els:
            if el["type"] == "group":
                continue
            if el.get("bgr") is None or el["type"] in ("image", "text", "math"):
                continue
            c = np.asarray(el["bgr"], np.uint8)
            if int(c.max()) - int(c.min()) > 28:      # 색 선은 그대로 둔다
                continue
            q = _measure(el, g, S, W, H, u)
            if q is None:
                continue
            core, w, n = q
            true = tone(q)
            if true is None:                          # 너무 가늘어 흐림과 옅음을 가를 수 없다
                continue
            now = 255 - float(c.mean())
            if DBG is not None:
                DBG.append((core, round(w, 1), round(n), round(true), round(now), round(ink)))
            if true < 0.72 * ink and now - true > 24:
                todo.append((el, 255 - true, n))
            elif now - true > 12:
                rest.append((el, 255 - true, n))
    for L in lists:
        walk(L)
    if not todo:
        return 0
    # 회색 선이 여럿인 쪽에서 그 밝기에 가까운 선은 함께 회색이다(기준에 조금 못 미쳐 몇 개만 검게 남지 않게)
    G = [t[1] for t in todo if t[2] > 34 * u and t[1] < 190]
    if len(G) >= 4:
        c0 = float(np.median(G))
        todo += [t for t in rest if abs(t[1] - c0) < 34 and 255 - t[1] < 0.86 * ink]
    # 같은 잉크로 그은 선들은 색도 같다: 밝기가 이어지는 것끼리 묶어 길이로 가중한 가운데 값
    todo.sort(key=lambda t: t[1])
    i = 0
    while i < len(todo):
        j = i + 1
        while j < len(todo) and todo[j][1] - todo[j - 1][1] < 6 and todo[j][1] - todo[i][1] < 36:
            j += 1
        v = np.array([t[1] for t in todo[i:j]])
        c = np.cumsum([t[2] for t in todo[i:j]])
        t = int(round(float(np.clip(v[int(np.searchsorted(c, c[-1] / 2))], 0, 245))))
        for el, _, _ in todo[i:j]:
            b = np.asarray(el["bgr"], np.float32)
            to = np.full(3, t, np.float32) + (b - b.mean()) * 0.5
            el["bgr"] = np.clip(np.round(to), 0, 255).astype(np.uint8)
        i = j
    return len(todo)


def underlines(texts, others, flat, u, S):
    """글자 아래쪽에 붙어 찍힌 밑줄(옳지 '않은' 것은?): 글자의 일부로 보여 글로 바뀔 때 사라졌다(1060). 글줄 밑을 따라 끊김 없이 이어진
    잉크가 있는데 우리가 그린 글자에는 없으면 밑줄이다. 새 선 요소들을 돌려준다"""
    H, W = flat.shape[:2]
    gray, out, seen = cv2.cvtColor(flat, cv2.COLOR_BGR2GRAY), [], None
    for el in texts:
        z = float(el.get("size", 0))
        if z < 12 * u or len(el.get("text", "").replace(" ", "")) < 2 or np.mean(el["bgr"]) > 200:
            continue
        f = el.get("fit")
        if f is not None:
            x0, x1 = f.x0, f.x0 + f.W
        else:
            m = S.render([el], W, H).min(2) < 160
            xs = np.flatnonzero(m.any(0))
            if not len(xs):
                continue
            x0, x1 = xs[0], xs[-1] + 1
        x0, x1 = max(0, int(x0) - 3), min(W, int(x1) + 4)
        y0, y1 = max(0, int(el["y"] - 0.06 * z)), min(H, int(el["y"] + 0.32 * z) + 1)
        if x1 - x0 < 1.3 * z or y1 - y0 < 3:
            continue
        g = gray[y0:y1, x0:x1]
        ink = float(np.percentile(gray[max(0, int(el["y"] - 0.8 * z)):y1, x0:x1], 4))
        D = g < ink + 0.5 * (250 - ink)
        best = None
        for i in range(D.shape[0]):
            d = np.flatnonzero(np.diff(np.r_[0, D[i].astype(np.int8), 0]))
            for a, b in zip(d[::2], d[1::2]):
                if b - a >= 1.35 * z and (best is None or b - a > best[1] - best[0]):
                    best = (a, b, i)
        if best is None:
            continue
        a, b, i = best
        rows = [j for j in range(D.shape[0]) if D[j, a:b].mean() > 0.9]
        lo = hi = i
        while lo - 1 in rows:
            lo -= 1
        while hi + 1 in rows:
            hi += 1
        t = hi - lo + 1
        if t > max(4 * u, 0.14 * z):                      # 칠한 면·굵은 띠
            continue
        # 줄 바로 아래는 비어 있어야 한다
        if gray[min(H - 1, y0 + hi + 3):min(H, y0 + hi + 5), x0 + a:x0 + b].min(0).mean() < 200:
            continue
        # 글 폭보다 더 길게 이어지면 표·상자의 선이다
        L_, R_ = max(0, x0 + a - 12), min(W, x0 + b + 12)
        if (gray[y0 + i, L_:x0 + a - 2] < 150).mean() > 0.6 and a <= 3 or (gray[y0 + i, x0 + b + 2:R_] < 150).mean() > 0.6 and b >= x1 - x0 - 3:
            continue
        if seen is None:
            seen = S.render(list(others) + list(texts), W, H).min(2)
        if (seen[y0 + max(0, lo - 3):y0 + hi + 4, x0 + a:x0 + b].min(0) < 170).mean() > 0.8:      # 이미 그려져 있다(괘선, ㅡ로 끝나는 글자)
            continue
        # 굵기는 이웃한 칸의 옅기까지 넣어 잰다
        p = 255.0 - np.median(gray[y0 + max(0, lo - 2):y0 + hi + 3, x0 + a:x0 + b], 1)
        sw = float(np.clip(p.sum() / max(1.0, 255.0 - ink), 1.0, 5 * u))
        y = y0 + max(0, lo - 2) + float((p * np.arange(len(p))).sum() / max(1.0, p.sum())) + 0.5
        out.append(dict(type="line", x1=float(x0 + a), y1=round(y, 2), x2=float(x0 + b), y2=round(y, 2), sw=round(sw, 2), stroke=1, bgr=el["bgr"]))
    return out


def amount(e, g, S, W, H):
    """글줄에 든 잉크의 양: 스캔에서 센 것 ÷ 같은 글을 검은색으로 그린 것. 흐려지면 색은 옅어 보여도 양은 그대로다. 못 재면 None"""
    x0, y0, x1, y1 = [int(v) for v in edit.bbox(e, W, H)]
    a, b, c, d = max(0, x0 - 6), max(0, y0 - 4), min(W, x1 + 6), min(H, y1 + 4)
    if c - a < 8 or d - b < 8:
        return None
    p = 255 - S.render([S.shift_el(dict(e, bgr=np.zeros(3, np.uint8)), -a, -b)], c - a, d - b)[..., :3].min(2).astype(np.float32)
    m = cv2.dilate((p > 60).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    if p[m].sum() < 2000 or (~m).sum() < 50:
        return None
    z = g[b:d, a:c]
    return float(np.clip(z - np.median(z[~m]), 0, None)[m].sum() / p[m].sum())


def black_text(texts, flat, S):
    """초점이 나간 가는 글이 회색으로 잡힌 것(그림 설명)을 검은색으로. 둘레의 검은 글과 잉크의 양을 견준다:
    정말 회색으로 찍은 글은 0.5~0.75배, 흐릴 뿐인 검은 글은 1배 안팎이었다. 고친 수"""
    H, W = flat.shape[:2]
    g = 255 - flat.min(2).astype(np.float32)
    n_ = lambda e: len(e["text"].replace(" ", ""))
    ok = [e for e in texts if not e.get("rot") and not e.get("rise") and "_rev" not in e and n_(e) >= 4]
    ref = [e for e in ok if np.max(e["bgr"]) < 40 and n_(e) >= 6]
    memo, n = {}, 0

    def of(e):
        if id(e) not in memo:
            memo[id(e)] = amount(e, g, S, W, H)
        return memo[id(e)]
    for e in ok:
        c = np.asarray(e["bgr"], int)
        if np.ptp(c) > 26 or not 60 < c.mean() < 170 or n_(e) < 8:
            continue
        x, y = (e["x"] + edit._right(e)) / 2, e["y"]
        near = sorted(ref, key=lambda q: abs(q["y"] - y) + 0.4 * max(0, q["x"] - x, x - edit._right(q)))[:6]
        v = [k for k in map(of, near) if k]
        a = of(e)
        if a and len(v) >= 4 and a > 0.98 * float(np.median(v)):
            e["bgr"] = np.zeros(3, np.uint8)
            n += 1
    return n


def gray_marks(texts, flat, S):
    """회색으로 찍힌 짧은 번호('____(1)____'의 (1))가 검게 놓인 것을 회색으로. 같은 글꼴·크기의 검은 글과 잉크의 양을 견준다
    (실측: 검은 글 0.85~0.87, 회색 번호 0.58~0.63). 혼자면 얼룩일 수 있어 둘 이상일 때만. 고친 수"""
    H, W = flat.shape[:2]
    g = 255 - flat.min(2).astype(np.float32)
    ok = [e for e in texts if not e.get("rot") and not e.get("rise") and "_rev" not in e and np.ptp(np.asarray(e["bgr"], int)) < 20 and np.max(e["bgr"]) < 170]
    T = [e for e in ok if np.max(e["bgr"]) < 40]
    C = [e for e in ok if re.fullmatch(r"\(\s*(?:\d{1,2}|[가-힣ㄱ-ㅎA-Za-z])\s*\)", e["text"].strip())]
    if len(C) < 2:
        return 0
    memo, hit, near = {}, [], []

    def of(e):
        if id(e) not in memo:
            memo[id(e)] = amount(e, g, S, W, H)
        return memo[id(e)]
    for e in C:
        if np.max(e["bgr"]) >= 60:                             # 이미 회색으로 잡힌 것
            hit.append((e, 1 - (float(np.max(e["bgr"])) - 25) / 255))
            continue
        ref = sorted((q for q in T if q is not e and q["face"] is e["face"] and abs(math.log(q["size"] / e["size"])) < 0.25), key=lambda q: abs(len(q["text"]) - len(e["text"])) * 20 + abs(q["y"] - e["y"]))[:12]
        v = sorted(k for k in map(of, ref) if k)
        a = of(e)
        if a and len(v) >= 4 and a < 0.77 * v[int(0.7 * len(v))]:      # 회색 번호끼리는 기준이 되지 못하게 위쪽 값으로
            hit.append((e, a / v[int(0.7 * len(v))]))
        elif a and len(v) >= 4 and a < 0.88 * v[int(0.7 * len(v))]:
            near.append((e, a / v[int(0.7 * len(v))]))
    if len(hit) < 2:
        return 0
    c = int(np.clip(255 * (1 - float(np.median([r for _, r in hit]))) + 25, 70, 140))
    # 회색으로 정한 번호와 같은 글 안(가까운 줄)의 같은 크기 번호는 조금 진하게 재어져도 한 벌이다
    hit += [(e, r) for e, r in near if any(abs(q["y"] - e["y"]) < 2.6 * e["size"] and abs(q["size"] / e["size"] - 1) < 0.16 for q, _ in hit)]
    main = next((e for e, _ in near + hit if any(q["face"] is e["face"] for q in T if not any(q is k for k in C))), None)
    for e, _ in hit:
        if main is not None and e["face"] is not main["face"] and abs(e["size"] / main["size"] - 1) < 0.15 and abs(e["y"] - main["y"]) < 2.6 * e["size"]:
            m = edit._right(e) + e["x"]                        # 옅어서 가는 글꼴로 본 것: 한 벌의 글꼴로, 가운데는 그대로
            e["face"], e["size"] = main["face"], main["size"]
            e["x"] += (m - edit._right(e) - e["x"]) / 2
        e["bgr"], e["_pale"] = np.array([c] * 3, np.uint8), True       # _pale: 뒤에서 '옅게 인쇄된 본문'으로 보고 검게 하지 않게(ranked.inks)
    return len(hit)
