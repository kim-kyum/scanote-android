"""그래프의 축 알아보기(1064, 사용자: "선으로 인식된 이후에, 그래프 축이구나 하고 인식을 하면 좋겠다. 다만 종류가 다양하니까 따로 알아두고").
선은 이미 선으로 읽혔다. 여기서는 그 선들이 어떻게 만나고, 끝에 화살촉·이름표가 있고, 눈금과 수가 늘어섰는지를 보고 축이라고 이름 붙인다.
그림은 바꾸지 않는다 → elements.json을 다시 만들 때마다 돌아가므로 예전에 변환한 문서에도 붙는다."""
import math
import re

import numpy as np

KINDS = {
    "cross": "십자 좌표축",            # 두 축이 가운데서 만난다(x, y가 음수까지)
    "corner": "ㄴ자 좌표축",           # 왼쪽 아래 귀에서 만난다(실험 그래프·1사분면)
    "down": "아래로 뻗는 좌표축",       # 가로축이 위에 있고 세로축이 아래로(지구과학의 깊이·수심 그래프)
    "double": "세로축이 둘인 좌표축",   # 왼쪽과 오른쪽에 세로축(기온과 강수량)
    "box": "네모 틀 좌표축",           # 네 변을 두르고 왼쪽·아래에 눈금의 수
    "space": "입체 좌표축",            # 비스듬한 축이 하나 더(x, y, z)
    "number": "수직선",               # 가로축 하나에 눈금
    "bars": "막대그래프의 밑선",        # 막대들이 선 위에 섰다
}
_DEEP = re.compile(r"깊이|수심|지하|depth|\(k?m\)$")
_NUM = re.compile(r"[-−–+]?\s*(\d+([.,]\d+)?|\d*\s*π|\\?pi|[a-e])\s*(%|°|℃|배)?$")


def _plain(e):
    s = e.get("latex") if e["type"] == "math" else e.get("text") if e["type"] == "text" else e.get("ocr")
    return re.sub(r"\\(?:mathrm|mathit|mathbf|text|operatorname)|\\[,;:! ]|[{}\s$]", "", s or "")


def _seg(e, b, W):
    """곧은 선이면 (양 끝, 굵기). 베껴 그린 가는 길도 곧으면 선이다"""
    if e["type"] == "line" and not e.get("xf"):
        return np.array([[e["x1"], e["y1"]], [e["x2"], e["y2"]]], float), float(e.get("sw") or 2)
    w, h = b[2] - b[0], b[3] - b[1]
    if e["type"] in ("line", "rect", "path") and max(w, h) > 8 * max(1.0, min(w, h)) and min(w, h) < 0.006 * W:      # 가로·세로로 길고 가는 것
        return (np.array([[b[0], (b[1] + b[3]) / 2], [b[2], (b[1] + b[3]) / 2]]) if w > h else np.array([[(b[0] + b[2]) / 2, b[1]], [(b[0] + b[2]) / 2, b[3]]])), max(1.0, min(w, h))
    return None


def find(page, items, boxes=()):
    """page의 선에서 축을 찾아 items에 axis(x·y·y2·z)와 ax를 붙이고 목록을 돌려준다.
    dir은 값이 커지는 쪽이다(세로축은 up·down, 가로축은 right·left): 화살촉이 있으면 그쪽, 없으면 눈금의 수가 커지는 쪽.
    목록: [{id, kind, name, origin, bbox, dir: {x: right, …}, parts: {x: [선·화살촉·눈금], …}, labels: [이름표·수]}]. boxes: 선으로 두른 글 상자(축이 아니다)"""
    W, H = page["W"], page["H"]
    u = W / 1654
    by = {it["id"]: it for it in items}
    segs, blobs, rects, words = [], [], [], []
    for lid, _, els in page["layers"]:
        for top in els:
            if top.get("deleted") or top["id"] not in by:
                continue
            if lid in ("text", "math", "unread"):
                t = _plain(top)
                if t and len(t) <= 14:
                    words.append((top["id"], by[top["id"]]["bbox"], t))
                continue
            if lid not in ("shapes", "illustrations", "rules") or isinstance(top.get("table"), dict) or top.get("_table") is not None:
                continue
            for e in top["items"] if top["type"] == "group" else [top]:
                if e.get("deleted") or e["id"] not in by or e["type"] in ("image", "text", "math"):
                    continue
                b = by[e["id"]]["bbox"]
                s = _seg(e, b, W)
                if s is not None:
                    segs.append(dict(id=e["id"], P=s[0], sw=s[1], dash=bool(e.get("dash")), b=b))
                    continue
                w, h = b[2] - b[0], b[3] - b[1]
                if e["type"] == "rect" and min(w, h) > 90 * u:
                    rects.append((e["id"], b))
                blobs.append((e["id"], b, e["type"]))
    for s in segs:
        d = s["P"][1] - s["P"][0]
        s["len"] = float(np.hypot(*d))
        s["hz"], s["vt"] = abs(d[1]) < 0.03 * abs(d[0]) + 1, abs(d[0]) < 0.03 * abs(d[1]) + 1
        k = 0 if s["hz"] else 1
        s["P"] = s["P"][np.argsort(s["P"][:, k])]           # 가로는 왼→오, 그 밖은 위→아래
    for s in segs:                                           # 곡선과 만나 끊긴 축의 토막: 같은 줄 위에 이어 붙는다
        s["more"] = []
    for s in sorted(segs, key=lambda s: -s["len"]):
        if s["dash"] or s.get("off") or not (s["hz"] or s["vt"]) or s["len"] < 55 * u:
            continue
        a, c = (0, 1) if s["hz"] else (1, 0)
        for q in segs:
            if q is s or q.get("off") or q["dash"] or q["hz"] != s["hz"] or q["vt"] != s["vt"] or q["len"] < 12 * u or q["more"]:
                continue
            gap = max(q["P"][0, a] - s["P"][1, a], s["P"][0, a] - q["P"][1, a])
            if -4 * u < gap < 9 * u and abs(q["P"][:, c].mean() - s["P"][:, c].mean()) < 2.5 * u and abs(q["sw"] - s["sw"]) < 1.5 * u + 0.4 * s["sw"]:
                lo, hi = min(q["P"][0, a], s["P"][0, a]), max(q["P"][1, a], s["P"][1, a])
                s["P"][0, a], s["P"][1, a], s["len"], q["off"] = lo, hi, float(hi - lo), True
                s["b"] = [min(s["b"][0], q["b"][0]), min(s["b"][1], q["b"][1]), max(s["b"][2], q["b"][2]), max(s["b"][3], q["b"][3])]
                s["more"].append(q["id"])
    segs = [s for s in segs if not s.get("off")]
    framed = lambda b: any(abs(b[0] - q[0]) < 6 * u and abs(b[2] - q[2]) < 6 * u or abs(b[1] - q[1]) < 6 * u and abs(b[3] - q[3]) < 6 * u
                           for q in boxes if q[0] - 6 * u < b[0] and b[2] < q[2] + 6 * u and q[1] - 6 * u < b[1] and b[3] < q[3] + 6 * u)
    long_ = [s for s in segs if not s["dash"] and 55 * u < s["len"] < 0.75 * W and not framed(s["b"])]
    Hs, Vs = [s for s in long_ if s["hz"]], [s for s in long_ if s["vt"]]

    def tip(s, k):
        """선 끝의 화살촉: 그 끝에 붙은 작은 덩이 또는 끝에서 갈라진 짧은 빗금"""
        p, r = s["P"][k], 15 * u + s["sw"]
        out = [i for i, b, _ in blobs if max(b[2] - b[0], b[3] - b[1]) < 34 * u and min(b[2] - b[0], b[3] - b[1]) > 1.3 * s["sw"]
               and b[0] - 5 * u < p[0] < b[2] + 5 * u and b[1] - 5 * u < p[1] < b[3] + 5 * u]
        sl = [q["id"] for q in segs if q is not s and q["len"] < 30 * u and not q["hz"] and not q["vt"] and min(np.hypot(*(q["P"] - p).T)) < 0.5 * r]
        return out + (sl if len(sl) == 2 else [])

    def ticks(s):
        """축을 가로지르거나 축에 붙은 짧은 선들"""
        a, c = (0, 1) if s["hz"] else (1, 0)
        y = s["P"][:, c].mean()
        out = []
        for q in segs:
            if q is s or q["len"] > 34 * u or not (q["vt"] if s["hz"] else q["hz"]):
                continue
            if s["P"][0, a] - 3 * u < q["P"][:, a].mean() < s["P"][1, a] + 3 * u and q["P"][:, c].min() - 4 * u <= y <= q["P"][:, c].max() + 4 * u:
                out.append((q["P"][:, a].mean(), q["id"]))
        if len(out) < 3:                                    # 한둘뿐이면 수와 나란한 것만 눈금이다(막대의 옆변이 눈금이 됐다)
            at = [(b[0] + b[2]) / 2 if s["hz"] else (b[1] + b[3]) / 2 for _, b, t in words if _NUM.fullmatch(t)
                  and abs(((b[1] + b[3]) / 2 if s["hz"] else (b[0] + b[2]) / 2) - y) < 60 * u]
            out = [o for o in out if any(abs(o[0] - v) < 7 * u for v in at)]
        return [i for _, i in out]

    def scale(s, side):
        """축을 따라 늘어선 수(가로축은 아래, 세로축은 왼쪽. side=-1이면 반대쪽)"""
        a, c = (0, 1) if s["hz"] else (1, 0)
        y = s["P"][:, c].mean()
        got = []
        for i, b, t in words:
            m = ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
            off = ((b[1] - y) if side > 0 else (y - b[3])) if s["hz"] else ((y - b[2]) if side > 0 else (b[0] - y))
            if _NUM.fullmatch(t) and s["P"][0, a] - 14 * u < m[a] < s["P"][1, a] + 14 * u and -8 * u < off < 42 * u:
                got.append((m[a], i))
        return [i for _, i in sorted(got)]

    def label(s, k):
        """축 끝의 이름표(x, y, t, 시간(초)…)"""
        p = s["P"][k]
        best = None
        for i, b, t in words:
            d = math.hypot(max(b[0] - p[0], 0, p[0] - b[2]), max(b[1] - p[1], 0, p[1] - b[3]))
            if d < 42 * u and not re.fullmatch(r"[\d.,]+", t) and (best is None or d < best[0]):
                best = (d, i, t)
        return best

    def value(t):
        m = re.match(r"([-−–]?)\s*(\d+(?:[.,]\d+)?)", t)
        return None if not m else float(m[2].replace(",", "")) * (-1 if m[1] else 1)
    said = {i: t for i, _, t in words}

    def way(name, q):
        """값이 커지는 쪽"""
        plus, minus = ("right", "left") if q["seg"]["hz"] else ("down", "up")
        if bool(q["head"]) != bool(q["tail"]) and name != "z":
            far = q["head"] or q["tail"]
            c = 0 if q["seg"]["hz"] else 1
            m = by[far[0]]["bbox"]
            return plus if (m[c] + m[c + 2]) / 2 > q["seg"]["P"][:, c].mean() else minus
        v = [value(said[i]) for i in q["nums"]]              # 수는 왼→오, 위→아래 차례다
        v = [k for k in v if k is not None]
        d = np.sign(np.diff(v)) if len(v) > 1 else np.zeros(0)
        if len(d) and abs(d.sum()) >= 0.6 * len(d):
            return plus if d.sum() > 0 else minus
        return "right" if q["seg"]["hz"] else "up"

    def origin(x, y):
        for i, b, t in words:
            if t in ("O", "0", "o", "원점") and abs((b[0] + b[2]) / 2 - x) < 48 * u and abs((b[1] + b[3]) / 2 - y) < 48 * u:
                return i
        return None

    def axis(s, side=1):
        r = dict(seg=s, head=tip(s, 1 if s["hz"] else 0), tail=tip(s, 0 if s["hz"] else 1), ticks=ticks(s), nums=scale(s, side), name=label(s, 1 if s["hz"] else 0))
        t = r["name"][2] if r["name"] else ""
        r["score"] = 2 * bool(r["head"]) + (2 if len(r["ticks"]) >= 3 else 0) + (2 if len(r["nums"]) >= 3 else 1 if r["nums"] else 0) \
            + (2 if re.fullmatch(r"[xyztvsrθIVPTEFU](\(.{1,8}\))?", t) else 1 if re.search(r"\(.{1,8}\)$", t) else 0)
        return r
    ax = {id(s): axis(s) for s in Hs + Vs}
    found, used = [], set()

    def put(kind, x0, y0, parts, extra=()):
        ids = {}
        for name, r in parts.items():
            ids[name] = [i for i in [r["seg"]["id"]] + r["seg"].get("more", []) + r["head"] + r["tail"] + r["ticks"] if i not in used]
            used.update(ids[name])
        lab = [i for r in parts.values() for i in r["nums"] + ([r["name"][1]] if r["name"] else [])] + [i for i in extra if i]
        bs = [by[i]["bbox"] for v in ids.values() for i in v]
        found.append(dict(id=f"ax{len(found) + 1}", kind=kind, name=KINDS[kind], origin=[round(float(x0), 1), round(float(y0), 1)],
                          bbox=[round(float(f(b[k] for b in bs)), 1) for k, f in ((0, min), (1, min), (2, max), (3, max))], parts=ids, dir={k: ("down" if kind == "down" and k == "y" else way(k, q)) for k, q in parts.items() if k != "z"}, labels=list(dict.fromkeys(lab))))

    def topped_by(h, v, closed_):
        """틀의 아래 변에 수가 늘어섰으면 그것이 가로축이다"""
        if not closed_:
            return False
        lo = [q for q in Hs if q is not h and abs(q["P"][:, 1].mean() - v["P"][1, 1]) < 7 * u and q["len"] > 0.9 * h["len"]]
        return any(len(scale(q, 1)) >= max(2, len(scale(h, -1))) for q in lo)

    # ① 만나는 가로선과 세로선
    pairs = []
    for h in Hs:
        for v in Vs:
            x, y = v["P"][:, 0].mean(), h["P"][:, 1].mean()
            g = 7 * u
            if not (h["P"][0, 0] - g < x < h["P"][1, 0] + g and v["P"][0, 1] - g < y < v["P"][1, 1] + g) or not 0.2 < h["len"] / v["len"] < 6:
                continue
            left, right = x - h["P"][0, 0], h["P"][1, 0] - x
            up, down = y - v["P"][0, 1], v["P"][1, 1] - y
            a, b = ax[id(h)], ax[id(v)]
            deep = up < 0.12 * v["len"] + 4 * u and right >= 0.35 * h["len"]
            if deep:                                         # 가로축이 위에, 세로축은 아래로. 힘의 화살표·ㄱ자 선과 모양이 같으므로 눈금의 수나 단위가 있을 때만
                a, b = [max((dict(q, nums=scale(s, k)) for k in (1, -1)), key=lambda q: len(q["nums"])) for q, s in ((a, h), (b, v))]
                b["head"], b["tail"] = tip(v, 1), []
                b["name"] = label(v, 1) or label(v, 0)
                n_ = b["name"][2] if b["name"] else ""
                sure = 2 * (len(b["nums"]) >= 2) + 2 * (len(b["ticks"]) >= 3) + 2 * bool(_DEEP.search(n_)) + (len(a["nums"]) >= 2) + (len(a["ticks"]) >= 3) \
                    + bool(re.search(r"\(.{1,8}\)$", a["name"][2] if a["name"] else "")) + bool(b["head"])
                top_ = any(abs(q["P"][:, 1].mean() - v["P"][1, 1]) < 7 * u and q["len"] > 0.9 * h["len"] for q in Hs if q is not h)
                if sure >= 3 and not topped_by(h, v, top_):
                    pairs.append((2 + sure + 1e-3 * (h["len"] + v["len"]) / W, None, h, v, x, y, origin(x, y), a, b))
                continue
            if up < 0.35 * v["len"] or right < 0.35 * h["len"]:      # 축은 오른쪽·위로 뻗는다
                continue
            o = origin(x, y)
            box = (x, v["P"][0, 1], h["P"][1, 0], y)
            held = sum(1 for i, q, _ in blobs if q[0] > box[0] - left - g and q[2] < box[2] + g and q[1] > box[1] - g and q[3] < box[3] + down + g
                       and max(q[2] - q[0], q[3] - q[1]) > 34 * u) + sum(1 for s in segs if not s["hz"] and not s["vt"] and s["len"] > 40 * u
                       and box[0] - left - g < s["P"][:, 0].min() and s["P"][:, 0].max() < box[2] + g and box[1] - g < s["P"][:, 1].min() and s["P"][:, 1].max() < box[3] + down + g)
            sc = a["score"] + b["score"] + 2 * bool(o) + min(1, held)
            if sc >= 4 and min(a["score"], b["score"]) + bool(o) + min(1, held) >= 1:
                far = min(left, right) > 0.06 * h["len"] + 4 * u or min(up, down) > 0.06 * v["len"] + 4 * u
                pairs.append((sc + 1e-3 * (h["len"] + v["len"]) / W, far, h, v, x, y, o, a, b))
    for sc, far, h, v, x, y, o, a, b in sorted(pairs, key=lambda p: -p[0]):
        if h["id"] in used or v["id"] in used:
            continue
        parts = dict(x=a, y=b)
        if far is None:
            put("down", x, y, parts, [o])
            continue
        kind = "cross" if far else "corner"
        y2 = next((q for q in Vs if q is not v and q["id"] not in used and abs(q["P"][0, 0] - h["P"][1, 0]) < 7 * u and abs(q["P"][1, 1] - y) < 7 * u), None)
        if kind == "corner" and y2 is not None:
            r = axis(y2, -1)
            topped = any(abs(q["P"][:, 1].mean() - v["P"][0, 1]) < 7 * u and q["len"] > 0.9 * h["len"] for q in Hs if q is not h)
            if topped:
                kind = "box"
            elif r["ticks"] or r["nums"] or r["head"]:
                kind, parts["y2"] = "double", r
        if kind != "box":
            for q in segs:                                   # 비스듬한 셋째 축: 원점에서 나와 화살촉이나 이름이 있다
                if q["hz"] or q["vt"] or q["id"] in used or q["len"] < 40 * u:
                    continue
                d = np.hypot(*(q["P"] - (x, y)).T)
                k = int(d.argmax())
                if d.min() < 9 * u and tip(q, k) and (label(q, k) or (None,) * 3)[2] in ("x", "y", "z"):
                    kind, parts["z"] = "space", dict(seg=q, head=tip(q, k), tail=[], ticks=[], nums=[], name=label(q, k))
                    break
        put(kind, x, y, parts, [o])
    # ② 네모 하나로 읽힌 틀: 왼쪽과 아래에 수가 늘어섰을 때만
    for i, b in rects:
        if i in used or any(q in used for q in (i,)):
            continue
        h, v = dict(id=i, P=np.array([[b[0], b[3]], [b[2], b[3]]]), hz=True, vt=False, sw=2), dict(id=i, P=np.array([[b[0], b[1]], [b[0], b[3]]]), hz=False, vt=True, sw=2)
        n, m = scale(h, 1), scale(v, 1)
        if len(n) >= 3 and len(m) >= 3:
            r = lambda s, q: dict(seg=s, head=[], tail=[], ticks=ticks(s), nums=q, name=None)
            put("box", b[0], b[3], dict(x=r(h, n), y=r(v, m)))
    # ③ 혼자 있는 가로선: 수직선, 막대그래프의 밑선
    for h in sorted(Hs, key=lambda s: -s["len"]):
        a = ax[id(h)]
        if h["id"] in used:
            continue
        y = h["P"][:, 1].mean()
        bars = [b for _, b, t in blobs if t == "rect" and abs(b[3] - y) < 6 * u and h["P"][0, 0] - 3 * u < b[0] and b[2] < h["P"][1, 0] + 3 * u and b[2] - b[0] > 8 * u]
        both = len(a["ticks"]) >= 3 and (len(a["nums"]) >= 2 or a["head"])
        if both or a["head"] and len(a["nums"]) >= 3:
            put("number", h["P"][0, 0], y, dict(x=a))
        elif len(bars) >= 3 and max(b[2] - b[0] for b in bars) < 1.3 * min(b[2] - b[0] for b in bars):
            put("bars", h["P"][0, 0], y, dict(x=a))
    for f in found:
        for name, ids in f["parts"].items():
            for i in ids:
                by[i]["axis"], by[i]["ax"] = name, f["id"]
        for i in f["labels"]:
            by[i]["ax"] = f["id"]
    return found


def heads(page):
    """한 그래프의 두 축은 화살촉이 같다: 한쪽은 또렷한 세모인데 다른 쪽 끝이 점으로 뭉개졌으면 그 세모를 돌려서 그린다(1064).
    끝에 정말 덩이가 있을 때만 바꾼다(화살촉이 없는 축에 지어내지 않는다). 바꾼 개수"""
    import edit
    W, H = page["W"], page["H"]
    u = W / 1654
    items, home = [], {}
    for lid, _, els in page["layers"]:
        for e in els:
            if e.get("deleted"):
                continue
            items.append(dict(id=e["id"], bbox=edit.bbox(e, W, H)))
            if e["type"] == "group":
                for q in e["items"]:
                    items.append(dict(id=q["id"], bbox=edit.bbox(q, W, H)))
                    home[q["id"]] = (q, e["items"])
            else:
                home[e["id"]] = (e, els)
    by = {i["id"]: i["bbox"] for i in items}
    solid = {e["id"] for lid, _, els in page["layers"] if lid in ("shapes", "illustrations") for t in els for e in (t["items"] if t["type"] == "group" else [t]) if "id" in e}
    n = 0
    for f in find(page, items):
        way = dict(right=(1, 0), left=(-1, 0), up=(0, -1), down=(0, 1))
        tri, bare = None, []
        for name in ("x", "y"):
            ids = f["parts"].get(name) or []
            L = [home[i][0] for i in ids if home[i][0]["type"] == "line"]
            if not L or name not in f["dir"]:
                continue
            L = max(L, key=lambda e: abs(e["x2"] - e["x1"]) + abs(e["y2"] - e["y1"]))
            T = [home[i][0] for i in ids if home[i][0]["type"] == "path" and len(home[i][0]["subpaths"]) == 1 and len(home[i][0]["subpaths"][0]) == 3]
            if T:
                P = np.array([T[0]["subpaths"][0][0]] + [s[1] for s in T[0]["subpaths"][0][1:]], float)
                c = P.mean(0)
                tip_ = P[np.argmax(np.hypot(*(P - c).T))]
                base = P[[k for k in range(3) if not np.allclose(P[k], tip_)]]
                if len(base) == 2:
                    tri = (float(np.hypot(*(tip_ - base.mean(0)))), float(np.hypot(*(base[0] - base[1]))), float(L.get("sw") or 2), T[0])
            else:
                bare.append((name, L))
        if tri is None or not bare:
            continue
        name, L = bare[0]
        d = np.array(way["right" if name == "x" else "down" if f["kind"] == "down" else "up"], float)
        E = np.array([[L["x1"], L["y1"]], [L["x2"], L["y2"]]], float)
        k = int(np.argmax(E @ d))
        end, side = E[k], np.array([-d[1], d[0]])
        ln, wd = tri[0] * max(1.0, float(L.get("sw") or 2) / tri[2]), tri[1] * max(1.0, float(L.get("sw") or 2) / tri[2])
        blobs = []
        for i, b in by.items():
            if i not in solid or i not in home or home[i][0] is L or home[i][0]["type"] in ("line", "text", "math", "image"):
                continue
            m = np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2]) - end
            w, h = b[2] - b[0], b[3] - b[1]
            if -1.6 * ln < m @ d < ln and abs(m @ side) < 0.35 * wd and 1.5 * (L.get("sw") or 2) < min(w, h) and max(w, h) < 1.5 * max(ln, wd):
                blobs.append((i, b))
        if not blobs:
            continue
        tip_ = end + d * max([0.0] + [max((np.array([b[j], b[q]]) - end) @ d for j in (0, 2) for q in (1, 3)) for _, b in blobs])
        base = tip_ - d * ln
        P = [tuple(map(float, q)) for q in (base - side * wd / 2, tip_, base + side * wd / 2)]
        for i, _ in blobs:
            q, L_ = home[i]
            L_[:] = [e for e in L_ if e is not q]
        pool = home[L["id"]][1]
        pool.append(dict(type="path", subpaths=[[P[0], ("L", P[1]), ("L", P[2])]], bgr=np.asarray(L["bgr"], np.uint8)))
        q = base + 0.1 * (tip_ - base)
        L["x1" if k == 0 else "x2"], L["y1" if k == 0 else "y2"] = float(q[0]), float(q[1])
        n += 1
    return n
