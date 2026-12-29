"""선의 진하기를 스캔에서 다시 잰다(1060).

색 나누기는 가는 선을 '흐려진 진한 잉크'로 보고 가까운 진한 색에 묶는다. 글자에는 맞지만, 회색으로 인쇄한 선(성도의 별자리 선)까지
검정이 됐다. 선의 굵기와 스캔의 흐림을 알면 검은 선의 한가운데가 얼마나 진해야 하는지 나온다 — 그보다 훨씬 옅으면 회색 선이다."""
import math

import cv2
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
