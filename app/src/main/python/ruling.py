"""표의 선 다듬기(1061): 스캔 가장자리는 흐려서 표의 오른쪽 바깥선이 선으로 잡히지 않고(→ 마지막 단이 표에서 빠졌다),
머리줄의 망점이 가짜 가로선이 되고, 가는 선의 색이 번진 값(연회색)으로 잡혔다."""
import cv2
import numpy as np

import edit

luma = lambda c: 0.114 * float(c[0]) + 0.587 * float(c[1]) + 0.299 * float(c[2])


def _edges(rules, hor):
    """[(시작, 끝, 자리, 원래 요소)] — 상자의 변도 선으로"""
    out = []
    for e in rules:
        if e["type"] == "line":
            a, b, c, d = (e["x1"], e["x2"], e["y1"], e["y2"]) if hor else (e["y1"], e["y2"], e["x1"], e["x2"])
            if abs(c - d) < 2.5 and abs(a - b) > 4:
                out.append((min(a, b), max(a, b), 0.5 * (c + d), e))
        elif e["type"] == "rect" and e.get("stroke") is not None:
            p, q, r, s = (e["x"], e["w"], e["y"], e["h"]) if hor else (e["y"], e["h"], e["x"], e["w"])
            out += [(p, p + q, r, e), (p, p + q, r + s, e)]
    return out


def ghosts(rules, u):
    """긴 선에 바짝 붙은 짧고 옅은 가짜 선(망점 머리줄의 가장자리)을 뺀다"""
    H, bad = _edges(rules, True), []
    for e in rules:
        if e["type"] == "rect" and e.get("stroke") is not None and e["h"] < 12 * u:
            a, b, y0, y1 = e["x"], e["x"] + e["w"], e["y"], e["y"] + e["h"]
        elif e["type"] == "line" and abs(e["y1"] - e["y2"]) < 2.5 and not e.get("dash"):
            a, b = sorted((e["x1"], e["x2"]))
            y0 = y1 = 0.5 * (e["y1"] + e["y2"])
        else:
            continue
        for p, q, y, k in H:
            if k is not e and not any(k is z for z in bad) and p - 4 * u < a and q + 4 * u > b and q - p > 1.6 * (b - a) and luma(e["bgr"]) > luma(k["bgr"]) + 25 \
                    and max(abs(y - y0), abs(y - y1)) < 14 * u:
                bad.append(e)
                break
    rules[:] = [e for e in rules if not any(e is k for k in bad)]
    return len(bad)


def rim(rules, gray, u):
    """가로선 셋 이상이 같은 자리에서 끝나는데 세로 바깥선이 없으면, 스캔에 정말 어두운 띠가 있는지 보고 넣는다. 넣은 수"""
    H, V, n = _edges(rules, True), _edges(rules, False), 0
    for side in (1, 0):
        used = set()
        for i, h in enumerate(H):
            x = h[side]
            if i in used or h[1] - h[0] < 180 * u:
                continue
            g = [j for j, k in enumerate(H) if abs(k[side] - x) < 6 * u and k[1] - k[0] > 180 * u]
            used |= set(g)
            ys = sorted(H[j][2] for j in g)
            ys = [y for k, y in enumerate(ys) if not k or y - ys[k - 1] > 14 * u]
            if len(ys) < 3 or max(np.diff(ys)) > 260 * u:
                continue
            x = float(np.median([H[j][side] for j in g]))
            top, bot = ys[0], ys[-1]
            if any(abs(v[2] - x) < 9 * u and min(v[1], bot) - max(v[0], top) > 0.6 * (bot - top) for v in V):
                continue
            inner = [v for v in V if min(v[1], bot) - max(v[0], top) > 0.8 * (bot - top) and min(H[j][0] for j in g) - 4 < v[2] < max(H[j][1] for j in g) + 4 and v[3]["type"] == "line"]
            if len(inner) < 2:                             # 안에 세로선이 있는 표만
                continue
            r, at, tone = int(9 * u) + 2, [], []
            x0 = int(x) - r
            if x0 < 0 or x0 + 2 * r + 1 > gray.shape[1]:
                continue
            for a, b in zip(ys, ys[1:]):
                p = gray[int(a + 5 * u):max(int(a + 5 * u) + 3, int(b - 5 * u)), x0:x0 + 2 * r + 1].astype(np.float32)
                if min(p.shape) < 3:
                    continue
                q = np.median(p, 0)
                k = int(q.argmin())
                if q[k] < 232 and q[[0, 1]].mean() - q[k] > 14 and q[[-1, -2]].mean() - q[k] > 14 and (p[:, max(0, k - 1):k + 2].min(1) < q[k] + 25).mean() > 0.85:
                    w = q < 0.5 * (q[k] + 250)
                    at.append(x0 + float(np.average(np.arange(len(q))[w], weights=(255 - q)[w])) + 0.5)
                    tone.append(q[k])
            if len(at) < 0.75 * (len(ys) - 1) or np.ptp(at) > 6 * u:
                continue
            like = min(inner, key=lambda v: abs(v[2] - x))[3]
            xx = float(np.median(at))
            e = {k: v for k, v in like.items() if k not in ("id",)}
            e.update(x1=xx, x2=xx, y1=float(top), y2=float(bot))
            rules.append(e)
            for j in g:                                     # 가로선 끝을 새 선에 맞춘다
                k = H[j][3]
                if k["type"] == "line":
                    k["x2" if (k["x2"] > k["x1"]) == bool(side) else "x1"] = xx
            n += 1
            V = _edges(rules, False)
    return n


def ink(rules, gray, u):
    """가는 검은 선의 색이 번진 값으로 잡힌 것 → 선 한가운데의 값으로. 고친 수"""
    n = 0
    H, W = gray.shape
    for e in rules:
        if e.get("stroke") is None or e.get("dash") or float(e.get("sw") or 2) > 3.6 or np.ptp(np.asarray(e["bgr"], np.int32)) > 22:
            continue
        v = []
        for hor in (True, False):
            for a, b, c, _ in _edges([e], hor):
                a, b, c = int(a) + 3, int(b) - 3, int(round(c))
                lim = (W, H) if hor else (H, W)
                if b - a < 12 or c < 4 or c + 5 > lim[1] or a < 0 or b > lim[0]:
                    continue
                q = gray[c - 3:c + 4, a:b] if hor else gray[a:b, c - 3:c + 4].T
                v.append(float(np.median(q.min(0))))
        if v and luma(e["bgr"]) > np.median(v) + 40:
            e["bgr"] = np.array([int(np.median(v))] * 3, np.uint8)
            n += 1
    return n


def crumbs(tables, pools, W, H, u):
    """표의 선 위에 한 번 더 남은 가는 토막(왼쪽 변의 그림자, 끊긴 바깥선)을 지운다. 지운 수"""
    n = 0
    for z in pools:
        keep = []
        for e in z:
            if "table" in e or e.get("_cells") or e.get("type") == "image" or e.get("type") == "text":
                keep.append(e)
                continue
            b, hit = edit.bbox(e, W, H), False
            for t in tables:
                R, C = t["rows"], t["cols"]
                if not (b[0] > C[0] - 9 * u and b[2] < C[-1] + 9 * u and b[1] > R[0] - 9 * u and b[3] < R[-1] + 9 * u):
                    continue
                if b[3] - b[1] < 8 * u and any(abs((b[1] + b[3]) / 2 - y) < 5 * u for y in R) or b[2] - b[0] < 9 * u and any(abs((b[0] + b[2]) / 2 - x) < 5 * u for x in C):
                    hit = True
                    break
            n += hit
            if not hit:
                keep.append(e)
        z[:] = keep
    return n


def tidy(rules, flat, u):
    g = cv2.cvtColor(flat, cv2.COLOR_BGR2GRAY)
    return ink(rules, g, u), ghosts(rules, u), rim(rules, g, u)
