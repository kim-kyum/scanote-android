"""한 도형으로 다룰 것 묶기: 채우기와 테두리는 따로 만들어진 요소라, 하나만 잡아 옮기면 색이 제자리에 남았다(1057).
elements.json의 요소마다 붙인다
  role  채우기(fill)·선(line)·글자(text)·사진(image)
  mates 같은 모양의 채우기와 테두리(조각으로 골라도 함께 다닌다)
  obj   한 그림을 이루는 도형들과 그 안의 글자(구글 문서의 그림처럼 통째로 옮기고 키운다). 목록은 elements.json의 "objs" """
import numpy as np

import edit


def _area(b):
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def _cross(a, b):
    return _area((max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])))


def _iou(a, b):
    i = _cross(a, b)
    return i / max(1.0, _area(a) + _area(b) - i)


def role(e):
    t = e["type"]
    if t in ("text", "image"):
        return t
    if t == "math":
        return "text"
    return "line" if e.get("stroke") or e.get("sw") or t in ("line", "polyline") else "fill"


def _thin(e, W):
    """베껴 그린 가는 선(곡선·화살대): 칠한 길이지만 사람 눈에는 선이다. 넓이를 둘레로 나눈 굵기로 가른다"""
    if e["type"] != "path" or role(e) != "fill" or not e.get("subpaths"):
        return False
    A = P = 0.0
    for sp in e["subpaths"]:
        q = np.asarray(edit._flat_fast(sp), float)
        n = np.roll(q, -1, 0)
        A += float((q[:, 0] * n[:, 1] - n[:, 0] * q[:, 1]).sum()) / 2
        P += float(np.hypot(*(n - q).T).sum())
    return P > 0.02 * W and 2 * abs(A) / P < 0.0055 * W


def _near_color(a, b):
    p, q = a.get("bgr"), b.get("bgr")
    return p is not None and q is not None and float(np.abs(np.asarray(p, float) - np.asarray(q, float)).max()) < 60


def closed(e):
    """안을 칠할 수 있는 모양인가"""
    if e["type"] in ("rect", "ellipse", "circle", "polygon"):
        return True
    return e["type"] == "path" and role(e) == "fill"


class _Sets:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, i):
        while self.p[i] != i:
            self.p[i] = self.p[self.p[i]]
            i = self.p[i]
        return i

    def join(self, i, j):
        self.p[self.find(i)] = self.find(j)

    def groups(self):
        g = {}
        for i in range(len(self.p)):
            g.setdefault(self.find(i), []).append(i)
        return [v for v in g.values()]


def annotate(page, items):
    """items(elements.json의 요소 목록)에 role·mates·obj를 붙이고 묶음 목록을 돌려준다"""
    W, H = page["W"], page["H"]
    by = {it["id"]: it for it in items}
    top, leaf, words = [], [], []               # (id, 상자, 요소)
    for lid, _, els in page["layers"]:
        for e in els:
            if e.get("deleted") or e["id"] not in by:
                continue
            it = by[e["id"]]
            if lid in ("shapes", "illustrations", "images"):
                table = e.get("table") is not None or e.get("_table") is not None
                if not table:
                    top.append((e["id"], it["bbox"], e))
                if e["type"] == "group":
                    leaf += [(q["id"], by[q["id"]]["bbox"], q) for q in e["items"] if q["id"] in by and not table]
                else:
                    leaf.append((e["id"], it["bbox"], e))
            elif lid in ("text", "math", "unread"):
                it["role"] = "text"
                words.append((e["id"], it["bbox"], e))
    for i, _, e in leaf:
        by[i]["role"] = role(e)
        if by[i]["role"] == "line" and closed(e):
            by[i]["closed"] = True
        elif _thin(e, W):
            by[i]["role"] = "line"
    lines = [(b, e) for i, b, e in leaf if by[i]["role"] == "line"]
    for i, b, e in leaf:                         # 화살촉: 같은 색 선에 붙은 작은 덩이는 선과 같이 칠한다
        if by[i]["role"] == "fill" and max(b[2] - b[0], b[3] - b[1]) < 0.022 * W:
            if any(_cross((b[0] - 5, b[1] - 5, b[2] + 5, b[3] + 5), (l[0] - 1, l[1] - 1, l[2] + 1, l[3] + 1)) > 0 and _near_color(e, q) for l, q in lines):
                by[i]["role"] = "line"

    # 같은 모양의 채우기와 테두리
    S = _Sets(len(leaf))
    B = [np.asarray(b, float) for _, b, _ in leaf]
    R = [by[i]["role"] for i, _, _ in leaf]
    for a in range(len(leaf)):
        if R[a] != "fill" or _area(B[a]) < 60:
            continue
        near = [(_iou(B[a], B[b]), b) for b in range(len(leaf)) if b != a and R[b] != "image" and leaf[a][2].get("own") == leaf[b][2].get("own")]
        near = [q for q in near if q[0] > 0.8]
        if near:
            S.join(a, max(near)[1])
    for g in S.groups():
        if len(g) > 1:
            ids = [leaf[k][0] for k in g]
            for i in ids:
                by[i]["mates"] = ids

    # 한 그림: 겹쳐 놓인 도형·그림 묶음. 글을 두른 큰 상자는 그림이 아니다
    n = len(top)
    T = _Sets(n)
    frame = [bool(by[i].get("frame_of")) or _area(b) > 0.25 * W * H for i, b, _ in top]
    where = {}
    for k, (i, _, e) in enumerate(top):
        for q in ([i] + [x["id"] for x in e["items"]] if e["type"] == "group" else [i]):
            where[q] = k
    for g in S.groups():
        ks = {where[leaf[k][0]] for k in g if leaf[k][0] in where}
        for k in ks:
            T.join(k, min(ks))
    for a in range(n):
        for b in range(a + 1, n):
            if frame[a] or frame[b] or top[a][2].get("own") != top[b][2].get("own"):      # 새로 넣은 것은 겹쳐 놓아도 따로
                continue
            x = _cross(top[a][1], top[b][1])
            small = min(_area(top[a][1]), _area(top[b][1]))
            if small > 0 and x > 0.6 * small:
                T.join(a, b)
    ruled = {}
    for ks, b in _boxes(top, W):
        for k in ks:
            T.join(k, ks[0])
            ruled[k] = b
    out, used = [], set()
    for g in T.groups():
        ids = [top[k][0] for k in g]
        box = [min(top[k][1][0] for k in g), min(top[k][1][1] for k in g), max(top[k][1][2] for k in g), max(top[k][1][3] for k in g)]
        # 안에 든 이름표(원 안의 글자, 그래프의 눈금)는 그림을 따라간다
        inside, w0 = [], box[2] - box[0]
        rb = next((ruled[k] for k in g if k in ruled), None)
        if rb is not None:                       # 선으로 두른 상자: 안의 글과, 끊긴 자리의 이름까지 함께 다닌다
            inside = [i for i, b, _ in words if i not in used and _cross(b, (rb[0], rb[1] - 0.02 * W, rb[2], rb[3])) > 0.9 * max(1.0, _area(b))]
        if not any(frame[k] for k in g) and any(e["type"] == "group" or role(e) == "image" or closed(e) for e in (top[k][2] for k in g)):
            for i, b, e in words:
                if i in used or by[i].get("block") and _wide(by[i], by, page, box):
                    continue
                # 그래프 곡선이 문제 글을 지나가도 긴 글줄은 그림의 이름표가 아니다(칠한 도형 안의 글은 길어도 된다)
                if b[2] - b[0] > 0.45 * w0 and not any(role(top[k][2]) != "line" and _cross(b, top[k][1]) > 0.95 * _area(b) for k in g):
                    continue
                if _cross(b, box) > 0.7 * max(1.0, _area(b)):
                    inside.append(i)
                    box = [min(box[0], b[0]), min(box[1], b[1]), max(box[2], b[2]), max(box[3], b[3])]
            # 바로 바깥에 붙은 짧은 이름표(축 끝의 x·y). 옆에 다른 글이 이어지면 본문이다
            near, core = 0.014 * W, list(box)
            for i, b, e in words:
                if i in used or i in inside or b[2] - b[0] > 0.04 * W or b[3] - b[1] > 0.04 * W or not any(top[k][2]["type"] == "group" for k in g):
                    continue
                if max(core[0] - b[2], b[0] - core[2]) > near or max(core[1] - b[3], b[1] - core[3]) > 0.6 * near:
                    continue
                if any(j != i and j not in inside and min(q[3], b[3]) - max(q[1], b[1]) > 0.4 * (b[3] - b[1]) and max(q[0] - b[2], b[0] - q[2]) < 0.05 * W for j, q, _ in words):
                    continue
                inside.append(i)
                box = [min(box[0], b[0]), min(box[1], b[1]), max(box[2], b[2]), max(box[3], b[3])]
        used |= set(inside)
        if len(ids) + len(inside) < 2:
            continue
        o = "o." + edit._base(ids[0])                          # 고친 뒤에도 같은 이름
        for i in ids:
            by[i]["obj"] = o
            for q in items:
                if q.get("parent") == i:
                    q["obj"] = o
        for i in inside:
            by[i]["in_obj"] = o
        out.append(dict(id=o, members=ids + inside, bbox=[round(float(v), 1) for v in box]))
    return out


def _wide(it, by, page, box):
    """글상자가 그림 밖까지 이어지는 본문이면 그림의 글이 아니다"""
    B = next((b for b in page.get("blocks") or [] if b["id"] == it["block"]), None)
    if B is None:
        return False
    bs = [by[m]["bbox"] for m in B["members"] if m in by]
    if not bs:
        return False
    u = (min(b[0] for b in bs), min(b[1] for b in bs), max(b[2] for b in bs), max(b[3] for b in bs))
    return _cross(u, box) < 0.8 * _area(u)


def _boxes(top, W):
    """선 몇 개로 그려진 테두리 상자(위쪽 가운데에 <보 기> 같은 이름이 끼어 끊긴 것도). 돌려주는 값: [(선들의 번호, 상자)]"""
    u = W / 1654
    bars = []
    for k, (_, b, e) in enumerate(top):
        w, h = b[2] - b[0], b[3] - b[1]
        if e["type"] not in ("group", "image") and min(w, h) < 9 * u and max(w, h) > 24 * u and max(w, h) > 6 * min(w, h):
            bars.append((k, b, w > h))
    t, S = 9 * u, _Sets(len(bars))
    for a, (_, p, ph) in enumerate(bars):
        for c, (_, q, qh) in enumerate(bars):
            if ph and not qh and min(abs(p[0] - q[0]), abs(p[2] - q[2])) < t and min(abs((p[1] + p[3]) / 2 - q[1]), abs((p[1] + p[3]) / 2 - q[3])) < t:
                S.join(a, c)                     # 가로 선의 끝과 세로 선의 끝이 만나는 귀
    out = []
    for g in S.groups():
        if len(g) < 4:
            continue
        m = [bars[i] for i in g]
        x0, y0, x1, y1 = min(b[0] for _, b, _ in m), min(b[1] for _, b, _ in m), max(b[2] for _, b, _ in m), max(b[3] for _, b, _ in m)
        side = lambda v, lo, near: sum((b[2] - b[0] if v else b[3] - b[1]) for _, b, h in m if h == v and near(b)) / max(1.0, lo)
        sides = (side(True, x1 - x0, lambda b: b[1] - y0 < t), side(True, x1 - x0, lambda b: y1 - b[3] < t),
                 side(False, y1 - y0, lambda b: b[0] - x0 < t), side(False, y1 - y0, lambda b: x1 - b[2] < t))
        # 네 변이 다 있어야 상자다: 세로 변과 가로 변 하나는 온전하고, 나머지 한 변은 이름 자리만큼 끊겨도 된다
        if min(sides[2:]) > 0.85 and max(sides[:2]) > 0.85 and min(sides[:2]) > 0.4:
            out.append(([k for k, _, _ in m], [x0, y0, x1, y1]))
    return out


def solder(rules, u, busy=()):
    """선 네댓 개로 읽힌 테두리를 네모 하나로(1061, 사용자: "<보기> 상자는 상자가 아닌 것 같은데? 테두리 선이 떠있기까지").
    위나 아래 변에 이름이 끼어 끊긴 자리는 gap=(변 t·b, 시작, 끝)으로 남긴다(왼쪽 위 귀에서 잰 거리). 바꾼 개수를 돌려준다.
    표가 rules의 번호를 기억하므로 자리는 그대로 두고, 남는 선에는 _in_cell(나중에 뺄 것)을 적는다. busy: 표가 쓰는 번호"""
    W = 1654 * u
    top = []
    for k, r in enumerate(rules):
        if r["type"] == "line" and k not in busy and not r.get("dash") and not r.get("_in_cell") and "_arrow" not in r:
            top.append((k, [min(r["x1"], r["x2"]), min(r["y1"], r["y2"]), max(r["x1"], r["x2"]), max(r["y1"], r["y2"])], r))
    n = 0
    for ks, _ in _boxes(top, W):
        m = [top[k] for k in ks]
        hz, vt = [q for q in m if q[1][2] - q[1][0] > q[1][3] - q[1][1]], [q for q in m if q[1][2] - q[1][0] <= q[1][3] - q[1][1]]
        ym = np.mean([min(q[1][1] for q in hz), max(q[1][1] for q in hz)])
        xm = np.mean([min(q[1][0] for q in vt), max(q[1][0] for q in vt)])
        up, dn = [q for q in hz if q[1][1] < ym], [q for q in hz if q[1][1] >= ym]
        lf, rt = [q for q in vt if q[1][0] < xm], [q for q in vt if q[1][0] >= xm]
        if not (up and dn and lf and rt):
            continue
        long = lambda L, a, b: float(np.average([(q[1][a] + q[1][b]) / 2 for q in L], weights=[max(q[1][2] - q[1][0], q[1][3] - q[1][1]) for q in L]))
        x0, x1, y0, y1 = long(lf, 0, 2), long(rt, 0, 2), long(up, 1, 3), long(dn, 1, 3)
        # 안쪽을 가르는 선이 있거나 어느 변이 다른 것(제각각의 높이)이면 그냥 상자가 아니다
        if any(min(abs(q[1][1] - y0), abs(q[1][3] - y1)) > 6 * u for q in hz) or any(min(abs(q[1][0] - x0), abs(q[1][2] - x1)) > 6 * u for q in vt):
            continue
        gap = None
        for s, L in (("t", up), ("b", dn)):
            L = sorted(q[1] for q in L)
            cuts = [(a[2], b[0]) for a, b in zip(L, L[1:]) if b[0] - a[2] > 8 * u]
            if len(cuts) > 1 or cuts and gap:
                gap = 0
                break
            if cuts:
                gap = (s, round(cuts[0][0] - x0, 1), round(cuts[0][1] - x0, 1))
        if gap == 0:
            continue
        best = max(m, key=lambda q: max(q[1][2] - q[1][0], q[1][3] - q[1][1]))[2]
        el = {k: v for k, v in best.items() if k not in ("x1", "y1", "x2", "y2")}
        el.update(type="rect", x=round(x0, 2), y=round(y0, 2), w=round(x1 - x0, 2), h=round(y1 - y0, 2), rx=0.0, stroke=True, shape=best.get("shape") or True,
                  sw=round(float(np.median([q[2]["sw"] for q in m])), 2), bgr=np.median([np.asarray(q[2]["bgr"], float) for q in m], 0).round().astype(np.uint8))
        if gap:
            el["gap"] = gap
        for q in m[1:]:
            q[2]["_in_cell"] = True
        rules[m[0][0]] = el
        n += 1
    return n


def fill_of(e, bgr):
    """테두리만 있는 모양 e의 안을 칠할 새 요소"""
    q = {k: v for k, v in e.items() if k not in ("stroke", "sw", "gap", "_fk", "_bb", "dash", "deleted")}
    q["bgr"] = bgr
    q["id"] = edit._base(e["id"]) + ":f"
    return q
