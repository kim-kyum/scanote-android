"""선의 진하기를 스캔에서 다시 잰다(1060).

색 나누기는 가는 선을 '흐려진 진한 잉크'로 보고 가까운 진한 색에 묶는다. 글자에는 맞지만, 회색으로 인쇄한 선(성도의 별자리 선)까지
검정이 됐다. 선의 굵기와 스캔의 흐림을 알면 검은 선의 한가운데가 얼마나 진해야 하는지 나온다 — 그보다 훨씬 옅으면 회색 선이다."""
import math

import cv2
import numpy as np


DBG = None


def _measure(el, g, S, W, H):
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
    if n < 4 * w or float(np.percentile(d[top], 95)) > 1.2 * w:      # 덩어리나 굵기가 들쭉날쭉한 것은 선이 아니다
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
    todo = []

    def walk(els):
        for el in els:
            if el["type"] == "group":
                walk(el["items"])
                continue
            if el.get("bgr") is None or el["type"] in ("image", "text", "math"):
                continue
            c = np.asarray(el["bgr"], np.uint8)
            if int(c.max()) - int(c.min()) > 28:      # 색 선은 그대로 둔다
                continue
            q = _measure(el, g, S, W, H)
            if q is None:
                continue
            core, w, n = q
            k = math.erf(w / (2 * math.sqrt(2) * s))
            if k < 0.4:                              # 너무 가늘어 흐림과 옅음을 가를 수 없다
                continue
            true = (255 - core) / max(k, 0.55)
            now = 255 - float(c.mean())
            if DBG is not None:
                DBG.append((core, round(w, 1), round(n), round(true), round(now), round(ink)))
            if true < 0.72 * ink and now - true > 24:
                todo.append((el, 255 - true, n))
    for L in lists:
        walk(L)
    if not todo:
        return 0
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
