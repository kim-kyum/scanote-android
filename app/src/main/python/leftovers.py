"""도형·글이 되지 못하고 조각으로 남은 것을 한 개체로 되살린다(사용자, 1061: "... 이런 것도 잘 안되네", "서답형 1 상자는 왜 저러지?").
 dots: 점 셋 → '⋯' 한 글자 / frames: 어긋난 네모를 스캔의 선 위로, 글 덩어리에 딸려 간 변은 떼기 / dashed: 조각난 점선 상자 → 네모 하나
 again: 못 읽어 획으로 남은 글을 다시 읽어 쪽에서 쓰는 글꼴로"""
import re

import cv2
import numpy as np

import edit
import formula
import ranked
import variables


def _small(e, W, H, lim):
    b = edit.bbox(e, W, H)
    return b if max(b[2] - b[0], b[3] - b[1]) < lim else None


def _blobs(gray, x0, y0, x1, y1, cut=40):
    x0, y0, x1, y1 = max(0, int(x0)), max(0, int(y0)), min(gray.shape[1], int(x1)), min(gray.shape[0], int(y1))
    z = gray[y0:y1, x0:x1].astype(np.float32)
    if min(z.shape) < 3:
        return []
    paper = float(np.percentile(z, 85))
    n, cc, st, ct = cv2.connectedComponentsWithStats((z < paper - cut).astype(np.uint8), connectivity=8)
    return [(x0 + st[i][0], y0 + st[i][1], x0 + st[i][0] + st[i][2], y0 + st[i][1] + st[i][3], x0 + ct[i][0], y0 + ct[i][1]) for i in range(1, n)]


def dots(maths, texts, pools, gray, u, W, H, font, S):
    """가운데 점 셋(⋯)은 한 글자다. 스캔에서 같은 크기 점이 같은 틈으로 꼭 셋일 때만(넷부터는 점선·빈칸). 되살린 수"""
    P = [(e, b, z) for z in pools for e in z if e.get("type") != "image" and "table" not in e for b in [_small(e, W, H, 9 * u)] if b]
    done = 0
    for e, b, _ in list(P):
        if not any(k is e for _, _, z in P for k in z):
            continue
        c = [q for q in _blobs(gray, b[0] - 45 * u, b[1] - 8 * u, b[2] + 45 * u, b[3] + 8 * u) if max(q[2] - q[0], q[3] - q[1]) < 9 * u and abs(q[5] - (b[1] + b[3]) / 2) < 3 * u]
        c.sort()
        k = next((i for i, q in enumerate(c) if q[0] - 2 <= (b[0] + b[2]) / 2 <= q[2] + 2), None)
        if k is None:
            continue
        run = [k]
        for step in (-1, 1):                               # 양쪽으로 같은 틈의 점들을 잇는다
            while 0 <= run[0 if step < 0 else -1] + step < len(c):
                j = run[0 if step < 0 else -1] + step
                d = abs(c[j][4] - c[j - step][4])
                if not 4 * u < d < 16 * u or len(run) > 1 and abs(d - abs(c[run[1]][4] - c[run[0]][4])) > 0.3 * d:
                    break
                run = [j] + run if step < 0 else run + [j]
        if len(run) != 3:
            continue
        a = [c[i] for i in run]
        x0, x1, y = a[0][4], a[2][4], float(np.mean([q[5] for q in a]))
        near = min((t for t in texts), key=lambda t: abs(t["y"] - y) + 0.3 * abs(t["x"] - x0), default=None)
        r = formula.make(r"\cdots", 0.0, 0.0, 100, font, np.zeros(3, np.uint8) if near is None else near["bgr"], S)
        if r is None:
            return done
        m = r[0]
        pts = np.vstack(m["polys"])
        lo, hi = pts.min(0), pts.max(0)
        dot = hi[1] - lo[1]
        s = (x1 - x0) / max(1e-3, hi[0] - lo[0] - dot)
        m.update(s=s, tx=float((x0 + x1) / 2 - (lo[0] + hi[0]) / 2 * s), ty=float(y - (lo[1] + hi[1]) / 2 * s))
        maths.append(m)
        done += 1
        for z in pools:
            z[:] = [q for q in z if not ((lambda v: v and v[0] > x0 - 6 * u and v[2] < x1 + 6 * u and abs((v[1] + v[3]) / 2 - y) < 5 * u)(_small(q, W, H, 32 * u)) and "table" not in q)]
        P = [p for p in P if any(k is p[0] for k in p[2])]
    return done


def _side(gray, x0, x1, y, horizontal, r):
    """변 하나의 진짜 자리: 가운데 80%를 따라 선의 중심(소수점까지)과 굵기. 선이 아니면 None"""
    a, b = int(x0 + 0.1 * (x1 - x0)), int(x1 - 0.1 * (x1 - x0))
    g = gray if horizontal else gray.T
    lo, hi = int(round(y - r)), int(round(y + r)) + 1
    if lo < 0 or hi > g.shape[0] or b - a < 8:
        return None
    z = g[lo:hi, a:b].astype(np.float32)
    ink = np.clip(np.percentile(z, 90) - 8 - z, 0, None)
    n = 5
    at, wd, am = [], [], []
    for part in np.array_split(ink, n, 1):
        p = np.median(part, 1)
        if p.max() < 45:
            return None
        k = int(p.argmax())
        w = p[max(0, k - 2):k + 3]
        at.append(lo + max(0, k - 2) + float((w * np.arange(len(w))).sum() / w.sum()) + 0.5)
        wd.append(float(w.sum() / p.max()))
        am.append(float((w + 8 * (w > 0)).sum()))
    if max(at) - min(at) > 3.5:
        return None
    return float(np.median(at)), float(np.median(wd)), float(np.median(am))


def frames(shapes, unread, gray, u, W, H, texts=()):
    """(자리나 색을 고친 네모, 떼어 낸 변 조각)"""
    n = k = 0
    ink = [int(np.asarray(t["bgr"], int).max()) for t in texts]      # 본문이 검정이면 같은 잉크로 그은 테두리도 검정이다
    black = len(ink) > 3 and float(np.median(ink)) < 60
    dark = [255 - float(np.percentile(gray[max(0, int(t["y"] - 0.8 * t["size"])):int(t["y"]) + 1, max(0, int(t["x"])):int(t["x"]) + int(3 * t["size"])], 3)) for t in texts if len(t["text"]) > 7]
    dark = float(np.median(dark)) if dark else 200.0
    for e in shapes:
        if e.get("type") != "rect" or not e.get("stroke") or e.get("dash") or min(e["w"], e["h"]) < 24 * u:
            continue
        x, y, w, h = (float(e[c]) for c in "xywh")
        S4 = [_side(gray, x, x + w, y, True, 6 * u), _side(gray, x, x + w, y + h, True, 6 * u), _side(gray, y, y + h, x, False, 6 * u), _side(gray, y, y + h, x + w, False, 6 * u)]
        if sum(v is not None for v in S4) >= 3:            # 이름(<보 기>)이 앉아 끊긴 변 하나는 봐준다
            t, b, l, r = (v[0] if v else o for v, o in zip(S4, (y, y + h, x, x + w)))
            m = [v[2] for v in S4 if v]                    # 선에 묻은 잉크의 양(굵기 × 진하기). 번져도 변하지 않는다
            tone = np.median(m) / max(1.0, float(e.get("sw") or 2.0))
            now = 255 - float(np.mean(e["bgr"]))
            if np.ptp(np.asarray(e["bgr"], int)) <= 28 and tone > 0.7 * dark and black and now < 0.93 * 255:      # 연하게 잡힌 검은 테두리(사용자: "색 잘못 고른 것 같고")
                e["bgr"] = np.zeros(3, np.uint8)
                e["sw"] = float(np.clip(np.median(m) / dark, 1.2, 1.25 * float(e.get("sw") or 2.0)))
                n += 1
            if abs(t - y) + abs(b - y - h) + abs(l - x) + abs(r - x - w) < 24 * u and max(abs(t - y), abs(b - y - h), abs(l - x), abs(r - x - w)) > 1.0:
                e.update(x=l, y=t, w=r - l, h=b - t)
                n += 1
            x, y, w, h = l, t, r - l, b - t
        for g in unread:                                   # 글 덩어리에 딸려 간 변
            if g.get("type") != "group":
                continue
            q = edit.bbox(g, W, H)
            if not (abs(q[0] - x) < 6 * u and abs(q[2] - x - w) < 6 * u or abs(q[1] - y) < 6 * u and abs(q[3] - y - h) < 6 * u) or q[0] < x - 6 * u or q[2] > x + w + 6 * u or q[1] < y - 6 * u or q[3] > y + h + 6 * u:
                continue

            def edge(it):
                v = edit.bbox(it, W, H)
                m = 6 * u
                return v[2] < x + m or v[0] > x + w - m or v[3] < y + m or v[1] > y + h - m or (v[2] - v[0] > 0.9 * w and v[3] - v[1] > 0.9 * h)
            keep = []
            for it in g["items"]:
                if it.get("type") == "path" and len(it["subpaths"]) > 1:       # 변과 글자가 한 경로로 묶였다
                    subs = [s for s in it["subpaths"] if not edge(dict(type="path", subpaths=[s]))]
                    k += len(it["subpaths"]) - len(subs)
                    if subs:
                        keep.append(dict(it, subpaths=subs))
                elif edge(it):
                    k += 1
                else:
                    keep.append(it)
            if len(keep) != len(g["items"]) or any(a is not b for a, b in zip(keep, g["items"])):
                g["items"] = keep
                if keep:
                    v = np.array([edit.bbox(i, W, H) for i in keep])
                    g["box"] = [int(v[:, 0].min()), int(v[:, 1].min()), int(np.ceil(v[:, 2].max())), int(np.ceil(v[:, 3].max()))]
    unread[:] = [g for g in unread if g.get("type") != "group" or g.get("items")]
    return n, k


def dashed(pools, gray, u, W, H):
    """조각난 점선 상자 → 점선 네모 하나. 마주 보는 세로 점선 둘에서 시작해 위·아래를 스캔에서 찾는다. 만든 수"""
    shapes = pools[0]
    V = [e for e in shapes if e.get("type") == "line" and e.get("dash") and abs(float(e["x1"]) - float(e["x2"])) < 4 and abs(float(e["y2"]) - float(e["y1"])) > 60 * u]
    n = 0

    def row(y, x0, x1):
        """가로 y에 점선이 있나: 잉크가 찬 비율과 토막 수"""
        z = gray[int(y) - 1:int(y) + 2, int(x0):int(x1)]
        if z.shape[0] < 3:
            return 0.0, 0
        on = z.min(0) < np.percentile(z, 90) - 35
        return float(on.mean()), int((np.diff(on.astype(int)) == 1).sum())
    for i, a in enumerate(V):
        for b in V[i + 1:]:
            l, r = sorted((a, b), key=lambda e: float(e["x1"]))
            x0, x1 = float(l["x1"]), float(r["x1"])
            ya, yb = min(float(e[c]) for e in (l, r) for c in ("y1", "y2")), max(float(e[c]) for e in (l, r) for c in ("y1", "y2"))
            if x1 - x0 < 80 * u or l.get("_gone") or r.get("_gone") or min(float(l["y2"]), float(r["y2"])) - max(float(l["y1"]), float(r["y1"])) < 0.7 * (yb - ya):
                continue

            def find(ys):
                best = None
                for y in ys:
                    f, t = row(y, x0 + 4, x1 - 4)
                    if 0.3 < f < 0.85 and t > (x1 - x0) / (30 * u) and (best is None or f > best[1]):
                        best = (y, f)
                return best and best[0]
            top = find(range(int(ya - 45 * u), int(ya + 8 * u)))
            bot = find(range(int(yb - 8 * u), int(yb + 45 * u)))
            if top is None or bot is None:
                continue
            m = 7 * u
            sw = float(np.median([float(e.get("sw") or 2) for e in (l, r)]))
            tone = min((e["bgr"] for e in shapes if e.get("dash")), key=lambda c: int(np.sum(c)))

            def on_edge(e):
                if "table" in e or e.get("type") == "image" or e.get("type") == "rect" and e.get("stroke") and e["w"] > 40 * u:
                    return False
                v = edit.bbox(e, W, H)
                in_ = v[0] > x0 - m and v[2] < x1 + m and v[1] > top - m and v[3] < bot + m
                return in_ and (v[2] < x0 + m or v[0] > x1 - m or v[3] < top + m or v[1] > bot - m)
            l["_gone"] = r["_gone"] = True
            for z in pools:
                z[:] = [e for e in z if not on_edge(e)]
            shapes.append(dict(type="rect", x=x0, y=float(top), w=x1 - x0, h=float(bot - top), rx=0.0, sw=sw, stroke=1, dash=tuple(float(v) for v in l["dash"]), bgr=np.asarray(tone, np.uint8)))
            n += 1
    return n


def again(texts, unread, faces, gray, u, W, H, read):
    """못 읽어 획으로 남은 글을 다시 읽는다. 확신이 높고, 쪽에서 쓰는 글꼴 가운데 스캔과 잘 겹치는 것이 있을 때만. 읽은 글 목록"""
    used = {}
    for e in texts:
        if not e["face"].italic:
            used.setdefault(id(e["face"]), [e["face"], 0])[1] += len(e["text"])
    F = [f for f, _ in sorted(used.values(), key=lambda v: -v[1])[:8]]
    said = []
    for g in list(unread):
        if g.get("type") != "group" or g.get("photo"):
            continue
        b = edit.bbox(g, W, H)
        h = b[3] - b[1]
        if not 8 * u < h < 70 * u or b[2] - b[0] > 40 * h:
            continue
        ink, _ = ranked.gray_line(gray, (int(b[0]) - 3, int(b[1]) - 3, int(b[2]) + 4, int(b[3]) + 4))
        v = read(ink) if ink is not None else None
        t = " ".join(v["words"]) if v else ""
        c = t.replace(" ", "")
        ko = len(re.findall("[가-힣]", c))
        if not c or v["conf"] < 93 or min(v["probs"][:] or [0]) < 0.85 or not (ko >= 2 and re.fullmatch(r"[가-힣A-Za-z0-9.,?!:()<>\[\]~ -]+", t) or re.fullmatch(r"[ㄱ-ㅎ]\.", c)):
            continue
        z = gray[int(b[1]):int(np.ceil(b[3])) + 1, int(b[0]):int(np.ceil(b[2])) + 1].astype(np.float32)
        paper, dark = float(np.percentile(z, 92)), float(np.percentile(z, 3))
        s_ = np.clip((paper - 8 - z) / max(20.0, paper - 8 - dark), 0, 1)
        ys, xs = np.nonzero(s_ > 0.45)
        s_ = s_[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        x0, y1 = int(b[0]) + xs.min(), int(b[1]) + ys.max() + 1
        best = None
        for f in F:
            if not all(f.supports(k) for k in c):
                continue
            q = variables.tight(f, t)
            size = s_.shape[0] / ((q[3] - q[1]) / 200)
            wide = (q[2] - q[0]) / 200 * size
            room = 0.35 * size * t.count(" ")
            if not wide - room - 0.08 * wide < s_.shape[1] < wide + room + 0.08 * wide:
                continue
            m = variables._match(s_, f, t)
            if best is None or m > best[0]:
                best = (m, f, size, q, wide)
        if best is None or best[0] < 0.62:
            continue
        m, f, size, q, wide = best
        near = min((e for e in texts if e["face"] is f), key=lambda e: abs(np.log(e["size"] / size)) + 0.001 * abs(e["y"] - y1), default=None)
        if near is not None and abs(near["size"] / size - 1) < 0.05:
            size = near["size"]
        e = dict(near, text=t, size=float(size), face=f, fit=None, score=float(m), wsp=0.0, x=float(x0 - q[0] / 200 * size), y=float(y1 - q[3] / 200 * size))
        for k in ("id", "blk", "role", "ul", "st", "hl"):
            e.pop(k, None)
        if t.count(" "):
            e["wsp"] = float((s_.shape[1] - (q[2] - q[0]) / 200 * size) / t.count(" "))
        texts.append(e)
        unread[:] = [k for k in unread if k is not g]
        said.append(t)
    return said


def letters(maths, texts, unread, faces, gray, u, W, H, font, S):
    """획으로 남은 낱글자 변수(표 머리의 x, 축의 y): 기운 글꼴의 소문자들과 견주어 뚜렷이 하나일 때만. 수식이 있는 쪽에서만 부른다. 넣은 글자들"""
    it = variables._find(faces, ("stixtwotext-italic",))
    said, body = [], [e["size"] for e in texts if len(e["text"]) > 7]
    if it is None or not body:
        return said
    size = float(np.median(body)) * formula.scale(maths, texts, font)
    for g in list(unread):
        b = edit.bbox(g, W, H)
        w, h = b[2] - b[0], b[3] - b[1]
        if g.get("type") != "group" or len(g.get("items", ())) > 2 or not 0.3 * size < h < 1.05 * size or not 0.25 * size < w < 0.95 * size:
            continue
        if any(abs((q[1] + q[3]) / 2 - (b[1] + b[3]) / 2) < 0.4 * size and (-0.25 * size < b[0] - q[2] < 0.25 * size or -0.25 * size < q[0] - b[2] < 0.25 * size) for q in (edit.bbox(e, W, H) for e in texts + unread + maths if e is not g)):
            continue                                       # 낱말의 한 조각이다
        r = variables._scan(gray, b[0], b[2], b[1] - 4, b[3] + 5, 3)
        if r is None:
            continue
        v = []
        for c in "abcdefghkmnpqrstuvxyz":
            q = variables.tight(it, c)
            hs = (q[3] - q[1]) / 200 * size
            off = float(np.log(hs / r[0].shape[0]))
            v.append((variables._match(r[0], it, c) + (0.02 if c in "xy" else 0) - 0.6 * (off if off > 0 else max(0.0, -off - 0.22)), c, q))      # 흐린 글자는 둘레가 번져 조금 커 보인다(축의 x, 1065)
        v.sort(key=lambda k: -k[0])
        if v[0][0] < (0.8 if v[0][1] in "xyt" else 0.86) or v[0][0] - v[1][0] < 0.04:
            continue
        near = min(texts, key=lambda t: abs(t["y"] - b[3]) + 0.3 * abs(t["x"] - b[0]))
        k = formula.make(v[0][1], r[1][0], r[1][3] - v[0][2][3] / 200 * size, size, font, near["bgr"], S)
        if k:
            maths.append(k[0])
            unread[:] = [e for e in unread if e is not g]
            said.append(v[0][1])
    return said


def origin(maths, texts, shapes, groups, gray, faces, u, W, H, font, S):
    """그래프의 원점 O가 동그라미 도형이나 곧은 글자로 남은 것. 바꾼 수"""
    it, e0, n = variables._find(faces, ("stixtwotext-italic",)), _body(texts), 0
    if it is None or e0 is None:
        return 0
    s = e0["size"]
    G = [edit.bbox(g, W, H) for g in groups if g.get("type") == "group" and len(g["items"]) >= 4]
    for z in (shapes, texts):
        for e in list(z):
            if not (e.get("type") == "ellipse" or z is texts and e["text"].strip() in ("O", "0", "o", "ㅇ")):
                continue
            b = edit.bbox(e, W, H)
            if z is shapes and not (0.5 * s < b[3] - b[1] < 1.05 * s and 0.45 * s < b[2] - b[0] < 1.05 * s):
                continue
            if not any(g[0] - s < b[0] and b[2] < g[2] and g[1] < b[1] and b[3] < g[3] + s for g in G):
                continue
            r = variables._scan(gray, b[0], b[2], b[1] - 4 if z is shapes else e["y"] - 0.95 * s, b[3] + 5 if z is shapes else e["y"] + 0.3 * s, 0.25 * s)
            if r is None or variables._match(r[0], it, "O") < 0.8 or variables._match(r[0], it, "O") < variables._match(r[0], e0["face"], "O") - 0.02:
                continue
            q = variables.tight(it, "O")
            size = float(np.clip((r[1][3] - r[1][1]) / ((q[3] - q[1]) / 200), 0.85 * s, 1.15 * s))
            k = formula.make("O", r[1][0], r[1][3] - q[3] / 200 * size, size, font, e0["bgr"], S)
            if k:
                maths.append(k[0])
                z[:] = [v for v in z if v is not e]
                n += 1
    return n


ARROWS = {"↗": r"\nearrow", "↘": r"\searrow", "↖": r"\nwarrow", "↙": r"\swarrow"}


def _heading(z):
    """작은 비스듬한 화살표의 방향. z: 진하기 그림(0~1). 화살표가 아니면 None"""
    h, w = z.shape
    if not 0.6 < w / h < 1.65:
        return None
    ys, xs = np.nonzero(z > 0.25)
    if len(xs) < 12:
        return None
    X, Y, k = (xs - (w - 1) / 2) / (w / 2), (ys - (h - 1) / 2) / (h / 2), z[ys, xs]
    c = float((k * X * Y).sum() / np.sqrt((k * X * X).sum() * (k * Y * Y).sum() + 1e-9))
    if abs(c) < 0.6:                                       # 대각선으로 길어야 한다
        return None
    t = (X - Y) / 2 if c < 0 else (X + Y) / 2              # 대각선을 따라간 자리(-1~1): ↗의 +가 오른쪽 위, ↘의 +가 오른쪽 아래
    off = np.abs(X + Y) / 2 if c < 0 else np.abs(X - Y) / 2
    a, b = (float((k * off)[m].max()) if m.any() else 0.0 for m in (t > 0.25, t < -0.25))      # 촉이 있는 쪽이 옆으로 넓다
    if max(a, b) < 0.08 or min(a, b) > 0.6 * max(a, b):
        return None
    head = a > b
    return ("↗" if head else "↙") if c < 0 else ("↘" if head else "↖")


def arrows(maths, texts, pools, gray, u, W, H, font, S):
    """표의 증가·감소 화살표(↗ ↘)를 획이 아니라 기호로. 넣은 것들"""
    said = []
    for z in pools:
        for e in list(z):
            if e.get("type") == "image" or "table" in e or not any(k is e for k in z):
                continue
            b = _small(e, W, H, 36 * u)
            if b is None or e.get("type") == "group" and len(e.get("items", ())) > 4:
                continue
            m = 26 * u
            c = [q for q in _blobs(gray, b[0] - m, b[1] - m, b[2] + m, b[3] + m, 26) if q[0] < b[2] and q[2] > b[0] and q[1] < b[3] and q[3] > b[1] and max(q[2] - q[0], q[3] - q[1]) < 34 * u]
            if not c:
                continue
            q = max(c, key=lambda q: (q[2] - q[0]) * (q[3] - q[1]))
            if not 11 * u < max(q[2] - q[0], q[3] - q[1]) < 34 * u or min(q[2] - q[0], q[3] - q[1]) < 8 * u:
                continue
            r = gray[q[1]:q[3], q[0]:q[2]].astype(np.float32)
            around = gray[max(0, q[1] - 6):q[3] + 6, max(0, q[0] - 6):q[2] + 6]
            paper = float(np.percentile(around, 85))
            way = _heading(np.clip((paper - 10 - r) / max(30.0, paper - 10 - float(r.min())), 0, 1))
            if way is None:
                continue
            near = min(texts, key=lambda t: abs(t["y"] - q[3]) + 0.3 * abs(t["x"] - q[0]), default=None)
            k = formula.make(ARROWS[way], 0.0, 0.0, 100, font, np.zeros(3, np.uint8) if near is None else near["bgr"], S)
            if k is None:
                return said
            k, p = k[0], None
            p = np.vstack(k["polys"])
            lo, hi = p.min(0), p.max(0)
            s = float(np.sqrt((q[2] - q[0]) * (q[3] - q[1]) / ((hi[0] - lo[0]) * (hi[1] - lo[1]))))
            k.update(s=s, tx=float((q[0] + q[2]) / 2 - (lo[0] + hi[0]) / 2 * s), ty=float((q[1] + q[3]) / 2 - (lo[1] + hi[1]) / 2 * s))
            maths.append(k)
            said.append(way)
            for y in pools:
                y[:] = [v for v in y if not ((lambda n: n and n[0] > q[0] - 4 and n[1] > q[1] - 4 and n[2] < q[2] + 4 and n[3] < q[3] + 4)(_small(v, W, H, 36 * u)) and "table" not in v)]
    if len(said) > 1:                                      # 한 표의 화살표는 크기가 같다
        A = maths[-len(said):]
        s = float(np.median([k["s"] for k in A]))
        for k in A:
            p = np.vstack(k["polys"])
            c = (p.min(0) + p.max(0)) / 2
            k.update(tx=k["tx"] + float(c[0]) * (k["s"] - s), ty=k["ty"] + float(c[1]) * (k["s"] - s), s=s)
    return said


def minus(maths, texts, shapes, u, W, H, font, S):
    """표 칸에 홀로 선 −가 선으로 남은 것: 같은 행에 +나 0 같은 수가 있을 때만. 바꾼 수"""
    row = [e for e in texts if re.fullmatch(r"[+−±]|[−-]?\d{1,3}", e["text"].strip())]
    n = 0
    for e in list(shapes):
        if e.get("type") != "line" or e.get("dash") or "table" in e:
            continue
        b = edit.bbox(e, W, H)
        y, w = (b[1] + b[3]) / 2, b[2] - b[0]
        near = [t for t in row if abs(t["y"] - 0.33 * t["size"] - y) < 0.35 * t["size"] and abs(t["x"] - b[0]) < 250 * u]
        if not near or not 0.4 * near[0]["size"] < w < 1.1 * near[0]["size"] or b[3] - b[1] > 6 * u:
            continue
        if any(abs(t["y"] - 0.33 * t["size"] - y) < 0.6 * t["size"] and t["x"] - 0.6 * t["size"] < b[2] and edit._right(t) + 0.6 * t["size"] > b[0] for t in texts):
            continue
        k = formula.make("-", 0.0, 0.0, 100, font, near[0]["bgr"], S)
        if not k:
            return n
        k = k[0]
        p = np.vstack(k["polys"])
        lo, hi = p.min(0), p.max(0)
        s = float(w / (hi[0] - lo[0]))
        k.update(s=s, tx=float((b[0] + b[2]) / 2 - (lo[0] + hi[0]) / 2 * s), ty=float(y - (lo[1] + hi[1]) / 2 * s))
        maths.append(k)
        shapes[:] = [q for q in shapes if q is not e]
        n += 1
    return n


def _body(texts):
    L = [e for e in texts if len(e["text"]) > 7 and re.search("[가-힣]", e["text"]) and not e.get("rot")]
    if len(L) < 3:
        return None
    use = {}
    for e in L:
        k = (id(e["face"]), round(e["size"], 1))
        use.setdefault(k, [0, e])[0] += len(e["text"])
    return max(use.values(), key=lambda v: v[0])[1]


def _purge(pools, box, W, H, pad=2.0):
    x0, y0, x1, y1 = box
    for z in pools:
        z[:] = [q for q in z if "table" in q or q.get("type") == "image" and q["bgr"].shape[0] > 1.5 * (y1 - y0) or not (
            lambda b: b[0] >= x0 - pad and b[1] >= y0 - pad and b[2] <= x1 + pad and b[3] <= y1 + pad)(edit.bbox(q, W, H))]


def labels(maths, texts, unread, pools, gray, u, W, H, read, S):
    """보기 상자의 'ㄱ.', 'ㄴ.'이 획으로 남은 것(사용자: "ㄱ ㄴ ㄷ 이런 것까지 깨지네"): 짧아서 글꼴 맞추기에 떨어지거나, 점을 뒤의 수식이 가져갔다.
    그 자리만 다시 읽어 본문 글꼴로 놓는다. 놓은 글 목록"""
    e0 = _body(texts)
    said = []
    if e0 is None:
        return said
    s, f = e0["size"], e0["face"]
    for g in list(unread):
        if g.get("type") != "group" or not any(k is g for k in unread):
            continue
        b = edit.bbox(g, W, H)
        if not 0.3 * s < b[3] - b[1] < 1.1 * s or not 0.3 * s < b[2] - b[0] < 1.6 * s:
            continue
        # 점은 덩어리 밖에 있기도 하다: 뒤로 반 글자까지, 다음 빈틈에서 멈춘다
        c = [q for q in _blobs(gray, b[0] - 4, b[1] - 6, b[2] + 0.55 * s, b[3] + 8) if q[0] < b[2] + 0.4 * s and q[2] < b[2] + 0.5 * s]
        if not c:
            continue
        x0, y0, x1, y1 = min(q[0] for q in c), min(q[1] for q in c), max(q[2] for q in c), max(q[3] for q in c)
        v, t = None, ""
        for m in (3, 5, 9):                                # 두 글자뿐이라 둘레의 여백에 따라 확신이 흔들린다
            ink, _ = ranked.gray_line(gray, (x0 - m, y0 - m - 1, x1 + m + 1, y1 + m + 1))
            r = read(ink) if ink is not None else None
            if r and (v is None or r["conf"] > v["conf"]):
                v, t = r, "".join(r["words"])
        if not re.fullmatch(r"[ㄱ-ㅎ]\.", t) or v["conf"] < 85 or min(v["probs"][:]) < 0.72 or not all(f.supports(k) for k in t):
            continue
        q = variables.tight(f, t[0])
        row = [e["y"] for e in texts if e["face"].family == f.family and abs(e["y"] - 0.4 * s - (y0 + y1) / 2) < 0.45 * s and 0 < e["x"] - x1 < 14 * s and abs(e["size"] / s - 1) < 0.1]
        y = float(np.median(row)) if row else y1 - max(0.0, q[3] / 200 * s)
        e = dict(e0, text=t, x=float(x0 - q[0] / 200 * s), y=y, wsp=0.0, fit=None, score=0.9)
        for k in ("id", "blk", "role", "ul", "st", "hl", "ctx", "alts"):
            e.pop(k, None)
        texts.append(e)
        unread[:] = [k for k in unread if k is not g]
        _purge(pools, (x0, y0, x1, y1), W, H)
        said.append(t)
    for m in list(maths):                                  # '. f(0)f(1)': 앞의 점은 'ㄴ.'의 것이다
        t = re.sub(r"^\s*[.,]\s*(\\[,;:!]\s*)*", "", m["latex"])
        if t == m["latex"] or not t:
            continue
        b = edit.bbox(m, W, H)
        k = formula.make(t, 0.0, m["ty"], 100 * m["s"], m["font"], m["bgr"], S)
        if k:
            k[0].update(tx=k[0]["tx"] + b[2] - k[1], ty=m["ty"], s=m["s"], score=m.get("score", 0.9))
            m.update({a: v for a, v in k[0].items()})
    return said


def limits(maths, texts, unread, pools, gray, u, W, H, font, read, S):
    """획으로 남은 'lim' 덩어리(아래에 x→1): 두 줄로 나눠 읽는다. 넣은 식 목록"""
    e0 = _body(texts)
    said = []
    if e0 is None:
        return said
    s = e0["size"] * formula.scale(maths, texts, font)
    for g in list(unread):
        b = edit.bbox(g, W, H)
        if g.get("type") != "group" or not 0.9 * s < b[3] - b[1] < 2.1 * s or not 0.9 * s < b[2] - b[0] < 3.2 * s:
            continue
        x0, y0, x1, y1 = int(b[0]) - 2, int(b[1]) - 2, int(b[2]) + 3, int(b[3]) + 3
        z = gray[y0:y1, x0:x1].astype(np.float32)
        d = (np.percentile(z, 90) - z).clip(0).sum(1)
        a, c = int(0.35 * len(d)), int(0.8 * len(d))
        k = a + int(d[a:c].argmin())                       # 두 줄 사이의 가장 옅은 곳
        out = []
        for ya, yb in ((y0, y0 + k + 1), (y0 + k, y1)):
            ink, _ = ranked.gray_line(gray, (x0 - 3, ya - 3 if ya == y0 else ya, x1 + 3, yb if ya == y0 else yb + 3))
            v = read(ink) if ink is not None else None
            out.append("".join(v["words"]) if v else "")
        out = [out[0].strip(".,'′"), out[1].strip(".,'′’`").replace("χ", "x")]
        m = re.fullmatch(r"([a-zα-ωX×])(?:→|->|-|−|—)([−-]?(?:\d{1,2}|∞|[a-zα-ω]))([+−-]?)", out[1])
        if not re.fullmatch(r"[l1I|]?[i1lI!]?m", out[0]) or len(out[0]) < 2 or not m:
            continue
        v = {"X": "x", "×": "x"}.get(m[1], m[1])
        tex = r"\lim_{%s \to %s%s}" % (formula.latex(v), formula.latex(m[2]).replace("∞", r"\infty"), "^{%s}" % m[3].replace("−", "-") if m[3] else "")
        r = formula.make(tex, 0.0, 0.0, 100, font, e0["bgr"], S)
        if not r:
            return said
        r = r[0]
        p = np.vstack(r["polys"])
        lo, hi = p.min(0), p.max(0)
        q = float(np.sqrt((x1 - x0 - 5) * (y1 - y0 - 5) / ((hi[0] - lo[0]) * (hi[1] - lo[1]))))
        q = float(np.clip(q, 0.88 * s / 100, 1.12 * s / 100))
        r.update(s=q, tx=float((x0 + x1 - 1) / 2 - (lo[0] + hi[0]) / 2 * q), ty=float((y0 + y1 - 1) / 2 - (lo[1] + hi[1]) / 2 * q))
        maths.append(r)
        unread[:] = [e for e in unread if e is not g]
        _purge(pools, (x0, y0, x1, y1), W, H)
        said.append(tex)
    return said


def equals(maths, texts, images, pools, gray, u, W, H, font, S):
    """홀로 남은 '='(조각이나 작은 사진): 폭이 같은 짧은 가로 획 둘이 위아래로. 왼쪽이나 오른쪽에 식이 있을 때만. 되살린 수"""
    e0, n = _body(texts), 0
    if e0 is None:
        return 0
    s = e0["size"] * formula.scale(maths, texts, font)
    for z in (*pools, images):
        for e in list(z):
            if "table" in e or not any(k is e for k in z):
                continue
            b = _small(e, W, H, 1.1 * s)
            if b is None:
                continue
            c = [q for q in _blobs(gray, b[0] - 0.5 * s, b[1] - 0.5 * s, b[2] + 0.5 * s, b[3] + 0.5 * s) if 0.4 * s < q[2] - q[0] < 0.95 * s and q[3] - q[1] < 0.24 * s and q[0] < b[2] and q[2] > b[0]]
            if len(c) != 2:
                continue
            p, q = sorted(c, key=lambda q: q[1])
            if abs(p[0] - q[0]) > 0.12 * s or abs(p[2] - q[2]) > 0.12 * s or not 0.12 * s < q[5] - p[5] < 0.42 * s:
                continue
            box = (min(p[0], q[0]), p[1], max(p[2], q[2]), q[3])
            y = (box[1] + box[3]) / 2
            if not any(abs((v[1] + v[3]) / 2 - y) < 0.5 * s and (-0.3 * s < box[0] - v[2] < 1.2 * s or -0.3 * s < v[0] - box[2] < 1.2 * s) for v in (edit.bbox(k, W, H) for k in maths + texts)):
                continue
            r = formula.make("=", 0.0, 0.0, s, font, e0["bgr"], S)
            if not r:
                return n
            r = r[0]
            t = np.vstack(r["polys"])
            lo, hi = t.min(0), t.max(0)
            r.update(tx=float((box[0] + box[2]) / 2 - (lo[0] + hi[0]) / 2 * r["s"]), ty=float(y - (lo[1] + hi[1]) / 2 * r["s"]))
            maths.append(r)
            _purge((*pools, images), box, W, H, 0.2 * s)
            n += 1
    return n


def bogi(texts):
    """'<보'와 '기>'로 갈라진 상자 이름은 한 글이다: 한 크기, 가운데만 넓게"""
    n = 0
    e0 = _body(texts)
    for a in list(texts):
        if a["text"].strip() not in ("<보", "< 보", "〈보"):
            continue
        b = next((q for q in texts if q["text"].strip() in ("기>", "기 >", "기〉") and abs(q["y"] - a["y"]) < 0.4 * a["size"] and 0 < q["x"] - a["x"] < 6 * a["size"]), None)
        if b is None:
            continue
        right = edit._right(b)
        size = e0["size"] if e0 is not None and abs(a["size"] / e0["size"] - 1) < 0.2 else max(a["size"], b["size"])
        q = dict(a, text="<보 기>", size=size, wsp=0.0, y=(a["y"] + b["y"]) / 2)
        q["wsp"] = float(right - edit._right(q))
        a.update(q)
        texts[:] = [t for t in texts if t is not b]
        n += 1
    return n


RING = "①②③④⑤⑥⑦⑧⑨⑩㉠㉡㉢㉣㉤㉥ⓐⓑⓒⓓⓔ"


def rings(texts, gray):
    """동그라미 속 글자는 읽는 모델이 서로 헷갈린다(㉠을 ⑦로): 모양을 겹쳐 보아 뚜렷이 다른 것이 맞으면 바꾼다. 바꾼 글 목록"""
    said = []
    for e in texts:
        if e.get("rot") or not any(c in RING for c in e["text"]):
            continue
        X = edit.char_layout(e)[0]
        for i, c in enumerate(e["text"]):
            if c not in RING:
                continue
            r = variables._scan(gray, X[i][0], X[i][1], e["y"] - 0.98 * e["size"], e["y"] + 0.3 * e["size"], 3)
            if r is None:
                continue
            P = sorted(((variables._match(r[0], e["face"], k), k) for k in RING if e["face"].supports(k)), reverse=True)
            own = next((m for m, k in P if k == c), 0)
            if P and P[0][1] != c and P[0][0] > 0.9 and P[0][0] > own + 0.08:
                e["text"] = e["text"][:i] + P[0][1] + e["text"][i + 1:]
                said.append(c + "→" + P[0][1])
    return said


CHEM = re.compile(r"(?:\d*(?:[A-Z][a-z]?(?:_\{?\d+\}?)?|\((?:[A-Z][a-z]?(?:_\{?\d+\}?)?)+\)(?:_\{?\d+\}?)?)+(?:\^\{?\d*[+-]\}?)?)")
SUB = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")


def chemistry(maths, texts, gray, W, H, faces=()):
    """곧은 글꼴로 찍힌 화학식(HCl + NaOH → H₂O + NaCl)이 기운 수식이 된 것을 그 글꼴의 글로. 바꾼 글 목록"""
    said = []
    use = {}
    for e in texts:
        if not e["face"].italic:
            use.setdefault(id(e["face"]), [e["face"], 0])[1] += len(e["text"])
    F = [f for f, _ in sorted(use.values(), key=lambda v: -v[1])[:8]]
    # 아래첨자 ₂가 없는 글꼴(Noto Sans KR·Noto Serif KR)의 로마자는 이 글꼴들과 같다
    F += [f for f in faces if f.label in ("Source Sans 3 Regular", "Source Serif 4 Regular", "Pretendard Regular") and not any(f is k for k in F)]
    for m in list(maths):
        t = re.sub(r"\\(?:mathrm|text|mathbf|mathit|operatorname\*?)\s*\{([^{}]*)\}", r"\1", m.get("latex") or "")
        t = re.sub(r"\\(?:to|rightarrow|longrightarrow)(?![a-z])", "→", re.sub(r"\\[,;:! ]|~", "", t)).replace(" ", "")
        P = re.split(r"[+→]", t)
        if len(P) < 2 or "→" not in t and len(P) < 3 or not all(CHEM.fullmatch(p) for p in P) or "^" in t:
            continue
        s = re.sub(r"_\{?(\d+)\}?", lambda k: k[1].translate(SUB), t)
        s = re.sub(r"([+→])", r" \1 ", s)
        b = [int(v) for v in edit.bbox(m, W, H)]
        z = gray[b[1] - 4:b[3] + 5, b[0] - 5:b[2] + 6].astype(np.float32)
        pa, dk = np.percentile(z, 92), np.percentile(z, 2)
        ink = np.clip((pa - 8 - z) / max(30, pa - 8 - dk), 0, 1)
        ys, xs = np.nonzero(ink > 0.4)
        if len(xs) < 20:
            continue
        ink = ink[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        X0, Y0, best, ws = b[0] - 5 + xs.min(), b[1] - 4 + ys.min(), None, s.split(" ")
        # 낱말의 자리는 스캔의 가장 넓은 틈들에서 나눈다(글꼴의 폭으로 짐작하면 어긋나 명조가 이기곤 했다)
        on = np.r_[0, (ink > 0.35).any(0).astype(np.int8), 0]
        st, en = np.flatnonzero(np.diff(on) == 1), np.flatnonzero(np.diff(on) == -1)
        if len(st) < len(ws):
            continue
        cut = sorted(np.argsort(-(st[1:] - en[:-1]), kind="stable")[:len(ws) - 1])
        sp = list(zip([st[0]] + [st[i + 1] for i in cut], [en[i] for i in cut] + [en[-1]]))
        parts = []
        for (p, q), w in zip(sp, ws):
            r = np.flatnonzero((ink[:, p:q] > 0.35).any(1))
            parts.append((ink[r[0]:r[-1] + 1, p:q], p, q, r[0], r[-1] + 1, w))
        big = [k for k in parts if re.fullmatch(r"[A-Za-z]+", k[5])]
        if not big:
            continue
        for f in F:
            if not all(f.supports(c) for c in s if c != " "):
                continue
            T = {k[5]: variables.tight(f, k[5]) for k in parts}
            size = float(np.median([200 * (k[4] - k[3]) / (T[k[5]][3] - T[k[5]][1]) for k in big]))
            wide = [(k[2] - k[1]) / ((T[k[5]][2] - T[k[5]][0]) / 200 * size) for k in big]
            sc = [variables._match(k[0], f, k[5]) for k in big]
            v = float(np.mean(sc)) - 0.8 * abs(float(np.median(wide)) - 1) - 0.05 * (f.weight >= 600)      # 흐린 스캔은 굵어 보인다
            if best is None or v > best[0] + 0.01:           # 비기면 쪽에서 더 많이 쓰는 글꼴
                q = variables.tight(f, s)
                gap = (parts[-1][2] - parts[0][1] - (q[2] - q[0]) / 200 * size) / s.count(" ")
                low = Y0 + float(np.median([k[4] - T[k[5]][3] / 200 * size for k in big]))
                best = (v, f, size, gap, q, low)
        if best is None or best[0] < 0.62 or abs(best[3]) > 0.3 * best[2]:
            continue
        v, f, size, gap, q, low = best
        near = min((e for e in texts if e["face"] is f), key=lambda e: abs(np.log(e["size"] / size)), default=None) or dict(max(texts, key=lambda e: len(e["text"])), face=f, size=float(size))
        if abs(near["size"] / size - 1) < 0.06:
            size = near["size"]
        e = dict(near, text=s, size=float(size), fit=None, score=v, wsp=float(gap), x=float(X0 - q[0] / 200 * size), y=low)
        for k in ("id", "blk", "role", "ul", "st", "hl", "alts", "ctx"):
            e.pop(k, None)
        texts.append(e)
        maths[:] = [k for k in maths if k is not m]
        said.append(s)
    return said
