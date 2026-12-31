"""닮은 네모·원의 자리(1062, 사용자: "네모 상자나 원 유사하면 동일하게 하도록 한 것 … 위치가 일정한 규칙을 만족하면 x, y 좌표의
등차수열 관계를 만족시키도록 그룹화하고, 만약 x나 y가 변화가 매우 작으면 그거는 그냥 수직이나 수평인 것으로 인식하도록").

크기는 fills.alike·fills.ovals가 이미 하나로 맞춰 둔다. 여기서는 크기가 같은 것끼리 자리를 본다.
1) 가운데의 y(x)가 거의 같은 것들 → 똑같은 y(x): 가로줄·세로줄
2) 셋 이상이 거의 같은 간격 → 똑같은 간격(등차수열). 한 줄이 아니어도 x와 y가 저마다 등차수열이면(계단) 맞춘다
어긋남이 스캔에서 생길 만큼 작을 때만 옮긴다. 상자·원 안에 든 글과 도형은 함께 옮긴다.
막대그래프의 막대처럼 자리나 크기가 곧 값인 것은 크기가 달라 여기에 걸리지 않고, 작은 점(별·자료점)은 보지 않는다."""
import math

import numpy as np

import edit

SMALL = 14        # 이보다 작은 것(쪽 너비 1700 기준)은 점이다


class Spot:
    """같은 자리에 겹친 도형들(칠과 테두리) 하나"""

    def __init__(self, box, els):
        self.box, self.els = box, els
        self.x, self.y = 0.5 * (box[0] + box[2]), 0.5 * (box[1] + box[3])
        self.w, self.h = box[2] - box[0], box[3] - box[1]
        self.tx, self.ty = self.x, self.y


def _shift(e, dx, dy):
    import scan2svg as S
    if e["type"] == "math":
        e["tx"] += dx
        e["ty"] += dy
    elif e["type"] == "group":
        for q in e["items"]:
            _shift(q, dx, dy)
        if e.get("box") is not None:
            b = e["box"]
            e["box"] = type(b)((b[0] + dx, b[1] + dy, b[2] + dx, b[3] + dy))
    else:
        n = S.shift_el(e, dx, dy)
        e.update({k: n[k] for k in ("x", "y", "cx", "cy", "x1", "y1", "x2", "y2", "subpaths") if k in n})
        e.pop("_bb", None)


def _parts(page):
    """(요소, 상자, 네모나 원인가)들. 표와 옮긴 적 있는 묶음(xf)은 뺀다"""
    W, H = page["W"], page["H"]
    out = []

    def walk(L):
        for e in L:
            if e.get("deleted") or e.get("table") or e.get("xf") or e.get("_table"):
                continue
            if e["type"] == "group" and e.get("items") and e.get("ocr") is None:
                walk(e["items"])
                continue
            try:
                out.append((e, edit.bbox(e, W, H), e["type"] in ("rect", "ellipse") and not e.get("rot")))
            except Exception:
                pass
    for lid, _, L in page["layers"]:
        if lid in ("shapes", "illustrations", "text", "math", "unread"):
            walk(L)
    return out


def _runs(v, tol):
    """값들 → 가운데값에서 tol 안에 모인 것끼리 [번호들]"""
    o, out = list(np.argsort(v)), []
    while o:
        g = [o[0]]
        for i in o[1:]:
            if v[i] - v[g[0]] <= 2 * tol:
                g.append(i)
        m = float(np.median([v[i] for i in g]))
        g = [i for i in g if abs(v[i] - m) <= tol] or [o[0]]
        out.append(g)
        o = [i for i in o if i not in g]
    return out


def _even(v, tol):
    """늘어선 값들이 거의 등차수열이면 맞춘 값들, 아니면 None. 사이에 빠진 자리(간격의 두세 배)는 건너뛴 것으로 본다"""
    v = np.asarray(v, float)
    d = np.diff(v)
    if len(v) < 3 or d.min() <= 0:
        return None
    k = np.concatenate([[0], np.cumsum(np.round(d / d.min()))])
    if k[-1] > 2 * (len(v) - 1) or k[-1] > len(v) - 1 and len(v) < 4:      # 빠진 자리가 많으면 규칙이라고 볼 수 없다
        return None
    A = np.stack([np.ones_like(k), k], 1)
    c, *_ = np.linalg.lstsq(A, v, rcond=None)
    fit = A @ c
    return fit if np.abs(fit - v).max() <= tol else None


def settle(page):
    """닮은 네모·원의 줄과 간격을 맞춘다. (묶음 수, 옮긴 도형 수)"""
    u = page["W"] / 1700.0
    P = _parts(page)
    spots = []
    for e, b, ok in P:
        w, h = b[2] - b[0], b[3] - b[1]
        if not ok or min(w, h) < SMALL * u or max(w, h) > 0.32 * page["W"] or max(w, h) > 12 * min(w, h):
            continue
        for s in spots:                             # 칠과 테두리가 겹친 것은 한 도형
            if s.els[0]["type"] == e["type"] and max(abs(p - q) for p, q in zip(s.box, b)) < 0.06 * min(w, h) + 2 * u:
                s.els.append(e)
                break
        else:
            spots.append(Spot(b, [e]))
    left, groups = list(spots), 0
    while left:
        a = left[0]
        kin = [s for s in left if s.els[0]["type"] == a.els[0]["type"] and abs(s.w - a.w) < 0.03 * a.w + 1.2 * u and abs(s.h - a.h) < 0.03 * a.h + 1.2 * u]
        left = [s for s in left if s not in kin]
        if len(kin) < 2:
            continue
        size = min(a.w, a.h)
        near = min(0.10 * size + 1.0 * u, 7.0 * u)
        hit = False
        # 자리는 가로줄(y)과 세로줄(x)로 나누어 잡는다: 바둑판처럼 놓인 것은 줄끼리 같은 값을 함께 쓴다
        lane = []                                   # [(줄마다의 값, 도형 → 줄 번호)], 0: x, 1: y
        for ax in (0, 1):
            v = [(s.x, s.y)[ax] for s in kin]
            along = [(s.y, s.x)[ax] for s in kin]
            step = (a.h, a.w)[ax]
            val, no = [], {}
            for g in _runs(v, near):
                g.sort(key=lambda i: along[i])
                gaps = [along[j] - along[i] for i, j in zip(g, g[1:])]
                if len(g) < 2 or min(gaps) < 0.9 * step or len(g) == 2 and gaps[0] > 9 * max(a.w, a.h):      # 겹친 것, 멀리 떨어진 둘
                    for i in g:
                        no[i] = len(val)
                        val.append(v[i])
                    continue
                hit = True
                for i in g:
                    no[i] = len(val)
                val.append(float(np.median([v[i] for i in g])))
            lane.append((val, no))
        for ax in (0, 1):                           # 한 줄에 셋 이상이면 그 줄을 따라가는 간격도 고르게
            (val, no), (_, other) = lane[ax], lane[1 - ax]
            for k in set(other.values()):
                g = sorted({no[i] for i in other if other[i] == k}, key=lambda j: val[j])
                fit = _even([val[j] for j in g], near)
                if fit is not None:
                    hit = True
                    for j, q in zip(g, fit):
                        val[j] = float(q)
        for i, s in enumerate(kin):
            s.tx, s.ty = lane[0][0][lane[0][1][i]], lane[1][0][lane[1][1][i]]
        rest = sorted((s for s in kin if s.tx == s.x and s.ty == s.y), key=lambda s: (s.x, s.y))
        if len(rest) >= 3 and len(rest) == len(kin):                     # 계단처럼 비스듬히 늘어선 것
            fx, fy = _even([s.x for s in rest], near), None
            ys = [s.y for s in rest]
            if fx is not None:
                fy = _even(ys, near)
                if fy is None:
                    fy = _even([-y for y in ys], near)
                    fy = None if fy is None else -fy
            if fx is not None and fy is not None:
                for s, x, y in zip(rest, fx, fy):
                    s.tx, s.ty = float(x), float(y)
                hit = True
        groups += hit
    todo = [s for s in spots if math.hypot(s.tx - s.x, s.ty - s.y) > 0.04]
    mine = {id(e) for s in spots for e in s.els}
    inner = {}
    for e, b, _ in P:
        if id(e) in mine and any(e is q for s in todo for q in s.els):
            continue
        c = (0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3]))
        pad = 1.5 * u
        hold = [s for s in todo if b[0] > s.box[0] - pad and b[1] > s.box[1] - pad and b[2] < s.box[2] + pad and b[3] < s.box[3] + pad and
                (id(e) not in mine or (b[2] - b[0]) * (b[3] - b[1]) < 0.8 * s.w * s.h) and s.box[0] < c[0] < s.box[2]]
        if hold:
            inner[id(e)] = (e, min(hold, key=lambda s: s.w * s.h))
    for s in todo:
        for e in s.els:
            _shift(e, s.tx - s.x, s.ty - s.y)
    for e, s in inner.values():
        _shift(e, s.tx - s.x, s.ty - s.y)
    return groups, len(todo)
