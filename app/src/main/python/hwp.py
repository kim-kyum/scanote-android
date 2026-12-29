"""한글(워드프로세서)처럼 고치는 큰 작업들: 표 짜기(줄·칸 넣고 지우기, 합치기·나누기, 칸 색, 테두리, 크기), 새로 넣기(표·도형·그림·수식),
글자처럼 취급. edit.py의 _Page가 부른다(op_table, op_new, op_inline, op_float, grow).

표는 쪽에서 묶음(group)이고 선·칠한 네모가 낱개로 들어 있다. 고칠 때는 격자(경계선 xs·ys, 칸이 차지한 범위, 경계 토막마다의 선 모양, 칸마다의 색)로
바꿔 고친 다음 선을 다시 그린다. 칸 번호(cells의 자리)는 바뀌지 않는다: 지운 칸은 None, 새 칸은 맨 뒤."""
import copy

import cv2
import numpy as np

import edit

BLACK = np.uint8([40, 40, 40])
LINE = dict(sw=2.0, bgr=BLACK, dash=None)


# ───────────── 격자
def _at(v, L):
    return int(np.argmin([abs(v - q) for q in L]))


def to_table(pg, id_):
    """id의 표 묶음. 글이 든 네모(1×1 표)면 같은 id의 진짜 표로 바꾼다"""
    e = pg.get(id_) if id_ in pg.index else None
    if e is None:
        return None
    if e["type"] == "group" and isinstance(e.get("table"), dict):
        return e
    if e["type"] != "rect":
        return None
    W, H = pg.p["W"], pg.p["H"]
    x0, y0, x1, y1 = [float(v) for v in edit.bbox(e, W, H)]
    line = e.get("stroke") is not None
    if line:
        d = 0.5 * float(e.get("sw") or 2)
        x0, y0, x1, y1 = x0 + d, y0 + d, x1 - d, y1 - d
    st = dict(sw=float(e.get("sw") or 2), bgr=e["bgr"], dash=e.get("dash")) if line else None
    fill = None if line else e["bgr"]
    li, k, j = pg.index[id_]
    els = pg.p["layers"][li][2]
    g = dict(type="group", id=id_, items=[], table=dict(rows=[y0, y1], cols=[x0, x1], cells=[(x0, y0, x1, y1)], fmt={"0": e["fmt"]} if e.get("fmt") else {}))
    for m in els:                       # 따로 칠해 둔 짝(채우기)은 칸 색으로
        if line and m is not e and not m.get("deleted") and m["type"] == "rect" and m.get("stroke") is None:
            b = edit.bbox(m, W, H)
            if max(abs(b[0] - x0), abs(b[1] - y0), abs(b[2] - x1), abs(b[3] - y1)) < 8:
                fill, m["deleted"] = m["bgr"], True
    T = dict(xs=[x0, x1], ys=[y0, y1], cells=[(0, 1, 0, 1)], h={(0, 0): st, (1, 0): st} if st else {}, v={(0, 0): st, (0, 1): st} if st else {}, fill={0: fill} if fill is not None else {}, rest=[])
    if j is None:
        els[k] = g
    else:
        els[k]["items"][j]["deleted"] = True
        els.insert(k + 1, g)
    _build(pg, g, T)
    return g


def _bake(g):
    """표 묶음에 걸린 변환을 좌표에 넣는다(옮기고 키운 것만. 기울인 것은 안 된다)"""
    M = g.get("xf")
    if not M:
        return True
    a, b, c, d, e, f = M
    if abs(b) + abs(c) > 1e-6:
        return False
    T = g["table"]
    T["cells"] = [q and (q[0] * a + e, q[1] * d + f, q[2] * a + e, q[3] * d + f) for q in T["cells"]]
    T["cols"], T["rows"] = [v * a + e for v in T["cols"]], [v * d + f for v in T["rows"]]
    for it in g["items"]:
        it.pop("_bb", None)
        if it["type"] == "line" and not it.get("xf"):
            it.update(x1=it["x1"] * a + e, x2=it["x2"] * a + e, y1=it["y1"] * d + f, y2=it["y2"] * d + f)
        elif it["type"] == "rect" and not it.get("xf"):
            it.update(x=it["x"] * a + e, y=it["y"] * d + f, w=it["w"] * a, h=it["h"] * d)
        else:
            it["xf"] = edit._mul(M, it.get("xf") or (1, 0, 0, 1, 0, 0))
    g.pop("xf")
    return True


def _parse(pg, g):
    if not _bake(g):
        return None
    W, H = pg.p["W"], pg.p["H"]
    B = [q for q in g["table"]["cells"] if q]
    if not B:
        return None

    def axis(vals):
        out = []
        for v in sorted(vals):
            if not out or v - out[-1][-1] > 4:
                out.append([v])
            else:
                out[-1].append(v)
        return [float(np.mean(q)) for q in out]
    xs, ys = axis([v for q in B for v in (q[0], q[2])]), axis([v for q in B for v in (q[1], q[3])])
    if len(xs) < 2 or len(ys) < 2:
        return None
    cells = []
    for q in g["table"]["cells"]:
        if not q:
            cells.append(None)
            continue
        c0, c1, r0, r1 = _at(q[0], xs), _at(q[2], xs), _at(q[1], ys), _at(q[3], ys)
        cells.append((r0, max(r1, r0 + 1), c0, max(c1, c0 + 1)))
    T = dict(xs=xs, ys=ys, cells=cells, h={}, v={}, fill={}, rest=[])
    for it in g["items"]:
        if it.get("deleted"):
            continue
        used = False
        if not it.get("xf"):
            if it["type"] == "line":
                dx, dy = abs(it["x2"] - it["x1"]), abs(it["y2"] - it["y1"])
                st = dict(sw=float(it.get("sw") or 2), bgr=it["bgr"], dash=it.get("dash"))
                if dy < 0.04 * dx + 3:
                    y, a, b = 0.5 * (it["y1"] + it["y2"]), min(it["x1"], it["x2"]), max(it["x1"], it["x2"])
                    i = _at(y, ys)
                    if abs(ys[i] - y) < 6:
                        for c in range(len(xs) - 1):
                            if a - 4 < 0.5 * (xs[c] + xs[c + 1]) < b + 4 and min(b, xs[c + 1]) - max(a, xs[c]) > 0.5 * (xs[c + 1] - xs[c]):
                                T["h"][i, c] = st
                                used = True
                elif dx < 0.04 * dy + 3:
                    x, a, b = 0.5 * (it["x1"] + it["x2"]), min(it["y1"], it["y2"]), max(it["y1"], it["y2"])
                    j = _at(x, xs)
                    if abs(xs[j] - x) < 6:
                        for r in range(len(ys) - 1):
                            if min(b, ys[r + 1]) - max(a, ys[r]) > 0.5 * (ys[r + 1] - ys[r]):
                                T["v"][r, j] = st
                                used = True
            elif it["type"] in ("rect", "path") and it.get("stroke") is None:
                b = edit.bbox(it, W, H)
                for k, q in enumerate(cells):
                    if q and b[0] < 0.5 * (xs[q[2]] + xs[q[3]]) < b[2] and b[1] < 0.5 * (ys[q[0]] + ys[q[1]]) < b[3] and \
                            (min(b[2], xs[q[3]]) - max(b[0], xs[q[2]])) * (min(b[3], ys[q[1]]) - max(b[1], ys[q[0]])) > 0.6 * (xs[q[3]] - xs[q[2]]) * (ys[q[1]] - ys[q[0]]):
                        T["fill"][k] = it["bgr"]
                        used = True
            elif it["type"] == "rect":
                st = dict(sw=float(it.get("sw") or 2), bgr=it["bgr"], dash=it.get("dash"))
                r0, r1, c0, c1 = _at(it["y"], ys), _at(it["y"] + it["h"], ys), _at(it["x"], xs), _at(it["x"] + it["w"], xs)
                if max(abs(ys[r0] - it["y"]), abs(ys[r1] - it["y"] - it["h"]), abs(xs[c0] - it["x"]), abs(xs[c1] - it["x"] - it["w"])) < 6 and it.get("rx", 0) < 6:
                    for c in range(c0, c1):
                        T["h"][r0, c] = T["h"][r1, c] = st
                    for r in range(r0, r1):
                        T["v"][r, c0] = T["v"][r, c1] = st
                    used = True
        if not used:
            T["rest"].append(it)
    return T


def _same(a, b):
    return a is not None and b is not None and abs(a["sw"] - b["sw"]) < 0.6 and a["dash"] == b["dash"] and int(np.abs(np.int32(a["bgr"]) - np.int32(b["bgr"])).max()) < 30


def _build(pg, g, T):
    """격자 → 칠한 네모와 선(이어지는 같은 선은 하나로)"""
    pg.gen = getattr(pg, "gen", 0) + 1
    xs, ys, items = T["xs"], T["ys"], []
    for k, q in enumerate(T["cells"]):
        if q and T["fill"].get(k) is not None:
            items.append(dict(type="rect", x=xs[q[2]], y=ys[q[0]], w=xs[q[3]] - xs[q[2]], h=ys[q[1]] - ys[q[0]], rx=0, bgr=np.uint8(T["fill"][k])))
    items += [it for it in T["rest"]]

    def runs(D, n, m, key, make):
        for i in range(n):
            j = 0
            while j < m:
                st = D.get(key(i, j))
                if st is None:
                    j += 1
                    continue
                a = j
                while j + 1 < m and _same(st, D.get(key(i, j + 1))):
                    j += 1
                items.append(dict(type="line", stroke=1, sw=st["sw"], bgr=np.uint8(st["bgr"]), **({"dash": st["dash"]} if st["dash"] else {}), **make(i, a, j + 1, 0.5 * st["sw"])))
                j += 1
    runs(T["h"], len(ys), len(xs) - 1, lambda i, j: (i, j), lambda i, a, b, d: dict(x1=xs[a] - d, x2=xs[b] + d, y1=ys[i], y2=ys[i]))
    runs(T["v"], len(xs), len(ys) - 1, lambda i, j: (j, i), lambda i, a, b, d: dict(x1=xs[i], x2=xs[i], y1=ys[a], y2=ys[b]))
    for n, it in enumerate(items):
        it["id"] = f"{g['id']}.t{pg.gen}_{n + 1}"
    g["items"] = items
    g["table"].update(rows=list(ys), cols=list(xs), cells=[q and (xs[q[2]], ys[q[0]], xs[q[3]], ys[q[1]]) for q in T["cells"]])
    pg._reindex()


# ───────────── 칸의 내용 따라 옮기기
def _contents(pg, g):
    out = {c["k"]: c for c in edit._cells(pg.p) if c["table"] == g["id"]}
    W, H = pg.p["W"], pg.p["H"]
    held = {id(r) for c in out.values() for e in c["els"] if e["type"] == "obj" for r in e["refs"]}
    for c in out.values():
        c["deco"] = []
        c["_old"] = edit._cell_lines(c) if c["els"] else None       # 칸 너비가 바뀌기 전에 어디가 일부러 바꾼 줄인지 읽어 둔다
    for lid, _, L in pg.p["layers"]:            # 칸 안의 그림 조각도 칸을 따라다닌다
        if lid in ("shapes", "illustrations", "images", "rules"):
            for e in L:
                if e is g or e.get("deleted") or id(e) in held or e.get("table"):
                    continue
                b = edit.bbox(e, W, H)
                for c in out.values():
                    q = c["box"]
                    if b[0] > q[0] - 3 and b[1] > q[1] - 3 and b[2] < q[2] + 3 and b[3] < q[3] + 3:
                        c["deco"].append(e)
                        break
    return out


def _things(c):
    """칸에 든 모든 것(글 속 개체는 그 진짜 요소들)"""
    return [r for e in c["els"] + c["more"] + c.get("deco", []) for r in (e["refs"] if e["type"] == "obj" else [e])]


def _shift(pg, e, dx, dy):
    if e["type"] == "obj":
        for r in e["refs"]:
            _shift(pg, r, dx, dy)
    elif e["type"] == "text":
        e["x"] += dx
        e["y"] += dy
        if e.get("px"):
            e["px"] = [v + dx for v in e["px"]]
    elif e["type"] == "math":
        e["tx"] += dx
        e["ty"] += dy
    else:
        e["xf"] = edit._mul((1, 0, 0, 1, dx, dy), e.get("xf") or (1, 0, 0, 1, 0, 0))


def _follow(pg, g, was):
    """표를 고친 뒤: 칸의 글을 새 칸 자리로(칸이 옮겨지기만 했으면 그대로 옮기고, 크기가 바뀌었으면 다시 앉힌다)"""
    now = g["table"]["cells"]
    again = []
    for k, c in was.items():
        q = now[k] if k < len(now) else None
        if q is None:
            pg.drop(c["els"])
            for e in c["more"] + c["deco"]:
                e["deleted"] = True
            continue
        a, b = c["box"], q
        dw, dh = (b[2] - b[0]) - (a[2] - a[0]), (b[3] - b[1]) - (a[3] - a[1])
        dx, dy = 0.5 * (a[0] + a[2] - b[0] - b[2]) * -1, 0.5 * (a[1] + a[3] - b[1] - b[3]) * -1
        for e in c["els"] + c["more"] + c["deco"]:
            _shift(pg, e, dx, dy)
        for B in pg.p.get("blocks") or []:
            if B.get("cell") and max(abs(u - v) for u, v in zip(B["cell"], a)) < 5:
                B["cell"] = [float(v) for v in b]
        if c["els"] and (abs(dw) > 1 or abs(dh) > 1):
            again.append(k)
    for k in again:
        pg.cell(dict(op="cell", table=g["id"], cell=k, _old=was[k]["_old"]))


def push_below(pg, y, x0, x1, dy, skip=()):
    """(x0..x1)과 겹치는 것 가운데 y보다 아래에 있는 것을 dy만큼 옮긴다"""
    W, H = pg.p["W"], pg.p["H"]
    gone = {id(e) for e in skip}
    x0, x1, stay = edit.column(pg.p, y - 3, x0, x1, gone)
    gone |= stay
    for lid, _, L in pg.p["layers"]:
        for e in L:
            if id(e) in gone or e.get("deleted"):
                continue
            b = edit.bbox(e, W, H)
            if b[1] >= y - 3 and min(b[2], x1) - max(b[0], x0) > 0.3 * min(b[2] - b[0] + 1, x1 - x0):
                _shift(pg, e, 0.0, dy)


def _finish(pg, g, T, was, bottom=None):
    old = bottom if bottom is not None else g["table"]["rows"][-1]
    x0, x1 = T["xs"][0], T["xs"][-1]
    dy = T["ys"][-1] - old
    if abs(dy) > 0.5:
        skip = [g] + [r for c in was.values() for r in _things(c)]
        push_below(pg, old, x0, x1, dy, skip)
    _build(pg, g, T)
    _follow(pg, g, was)
    pg._reindex()
    return True


def grow(pg, c, dh):
    """칸 c의 행을 dh만큼 늘이고 그 아래를 민다(칸 안의 글을 새로 앉히는 중에 불린다)"""
    if dh < 1:
        return False
    if c["kind"] == "box" and c["g"]["type"] == "rect" and not c["g"].get("xf"):
        e, y1 = c["g"], c["box"][3]
        W, H = pg.p["W"], pg.p["H"]
        a = edit.bbox(e, W, H)
        skip = [e] + [r for q in c["els"] + c["more"] for r in (q["refs"] if q["type"] == "obj" else [q])]
        for lid, _, L in pg.p["layers"]:                  # 같은 모양의 채우기도
            for m in L:
                if m is not e and m["type"] == "rect" and not m.get("xf") and not m.get("deleted"):
                    b = edit.bbox(m, W, H)
                    if max(abs(u - v) for u, v in zip(a, b)) < 8:
                        m["h"] += dh
                        m.pop("_bb", None)
                        skip.append(m)
        push_below(pg, y1, a[0], a[2], dh, skip)
        e["h"] += dh
        e.pop("_bb", None)
        return True
    g = c["g"]
    if g["type"] != "group":
        return False
    T = _parse(pg, g)
    if T is None:
        return False
    was = _contents(pg, g)
    mine = was.pop(c["k"])
    r1 = T["cells"][c["k"]][1]
    old = T["ys"][-1]
    x0, x1 = T["xs"][0], T["xs"][-1]
    T["ys"] = [v + dh if i >= r1 else v for i, v in enumerate(T["ys"])]
    skip = [g] + [r for q in list(was.values()) + [c, mine] for r in _things(q)]
    push_below(pg, old, x0, x1, dh, skip)
    _build(pg, g, T)
    now = g["table"]["cells"]
    for k, q in was.items():                    # 같은 행의 다른 칸은 가운데(위 맞춤이면 위)를 지키며 옮긴다
        b, a = now[k], q["box"]
        look = edit._cell_look(q, list(was.values())) if q["els"] else None
        dy = b[1] - a[1] if look and look[2] == "top" else 0.5 * (b[1] + b[3] - a[1] - a[3])
        for e in q["els"] + q["more"] + q["deco"]:
            _shift(pg, e, 0.0, dy)
    pg._reindex()
    return True


# ───────────── 표 고치기
def op_table(pg, op):
    """{"op":"table","id":표,"do":…,"cells":[칸 번호…]}
    do: row(where above/below, n) col(where left/right, n) delrow delcol merge split(rows, cols) fill(color|null)
        border(which all/outer/inner/none/top/bottom/left/right, color, sw, dash) size(axis row/col, i, d) even(axis) align(h, v) delete"""
    g = to_table(pg, op.get("id"))
    if g is None:
        return False
    do, K = op.get("do"), [int(k) for k in op.get("cells") or []]
    if do == "delete":
        for c in _contents(pg, g).values():
            pg.drop(c["els"])
            for e in c["more"] + c["deco"]:
                e["deleted"] = True
        g["deleted"] = True
        return True
    if do == "align":
        ok = False
        for k in K:
            ok = pg.cell(dict(op="cell", table=g["id"], cell=k, fmt={a: op[b] for a, b in (("align", "h"), ("valign", "v")) if op.get(b)})) or ok
        return ok
    was = _contents(pg, g)
    T = _parse(pg, g)
    if T is None:
        return False
    xs, ys, C = T["xs"], T["ys"], T["cells"]
    K = [k for k in K if 0 <= k < len(C) and C[k]]
    if not K and do != "size":
        return False
    R0, R1 = min([C[k][0] for k in K] or [0]), max([C[k][1] for k in K] or [0])
    C0, C1 = min([C[k][2] for k in K] or [0]), max([C[k][3] for k in K] or [0])
    old = ys[-1]
    if do in ("row", "col"):
        for _ in range(max(1, int(op.get("n", 1)))):
            _insert(T, do == "row", op.get("where") in ("above", "left"), R0 if do == "row" else C0, R1 if do == "row" else C1)
        return _finish(pg, g, T, was, old)
    if do in ("delrow", "delcol"):
        row = do == "delrow"
        a, b = (R0, R1) if row else (C0, C1)
        if b - a >= (len(ys) if row else len(xs)) - 1:
            return op_table(pg, dict(op="table", id=g["id"], do="delete"))
        for i in range(b - 1, a - 1, -1):
            _remove(T, row, i)
        return _finish(pg, g, T, was, old)
    if do == "merge":
        while True:                             # 네모가 되게 넓힌다
            P = [q for q in C if q and q[0] < R1 and q[1] > R0 and q[2] < C1 and q[3] > C0]
            n = (min(q[0] for q in P), max(q[1] for q in P), min(q[2] for q in P), max(q[3] for q in P))
            if n == (R0, R1, C0, C1):
                break
            R0, R1, C0, C1 = n
        M = sorted([k for k, q in enumerate(C) if q and q[0] >= R0 and q[1] <= R1 and q[2] >= C0 and q[3] <= C1], key=lambda k: (C[k][0], C[k][2]))
        if len(M) < 2:
            return False
        k0 = M[0]
        els = [e for k in M if k in was for e in was[k]["els"]]
        text, src = "", []
        for k in M:
            if k in was and was[k]["els"]:
                _, t, s = edit._cell_lines(was[k])
                if text:
                    text += "\n"
                    src.append(src[-1])
                text, src = text + t, src + s
        C[k0] = (R0, R1, C0, C1)
        for k in M[1:]:
            C[k] = None
            T["fill"].pop(k, None)
        for i in range(R0, R1):
            for j in range(C0 + 1, C1):
                T["v"].pop((i, j), None)
        for i in range(R0 + 1, R1):
            for j in range(C0, C1):
                T["h"].pop((i, j), None)
        _build(pg, g, T)
        if len(els) and sum(1 for k in M if k in was and was[k]["els"]) > 1:
            pg._reindex()
            c = _contents(pg, g).get(k0)
            if c is not None and c["els"]:
                _merge_text(pg, g, k0, c, text, src)
        elif els:
            pg.cell(dict(op="cell", table=g["id"], cell=k0, _old=next(was[k]["_old"] for k in M if k in was and was[k]["els"])))
        pg._reindex()
        return True
    if do == "split":
        for k in K:
            _split(T, k, max(1, int(op.get("rows", 1))), max(1, int(op.get("cols", 1))))
        return _finish(pg, g, T, was, old)
    if do == "fill":
        for k in K:
            if op.get("color"):
                T["fill"][k] = edit._bgr(op["color"])
            else:
                T["fill"].pop(k, None)
        _build(pg, g, T)
        return True
    if do == "border":
        ref = next(iter(T["h"].values()), None) or next(iter(T["v"].values()), None) or LINE
        st = dict(sw=float(op.get("sw") or ref["sw"]), bgr=edit._bgr(op["color"]) if op.get("color") else ref["bgr"], dash=op.get("dash"))
        w = op.get("which", "all")
        S_ = {k for k in K}
        own = {}
        for k, q in enumerate(C):
            if q:
                for r in range(q[0], q[1]):
                    for c in range(q[2], q[3]):
                        own[r, c] = k
        for k in K:
            r0, r1, c0, c1 = C[k]
            sides = [("top", "h", [(r0, c) for c in range(c0, c1)], lambda s: own.get((s[0] - 1, s[1]))),
                     ("bottom", "h", [(r1, c) for c in range(c0, c1)], lambda s: own.get((s[0], s[1]))),
                     ("left", "v", [(r, c0) for r in range(r0, r1)], lambda s: own.get((s[0], s[1] - 1))),
                     ("right", "v", [(r, c1) for r in range(r0, r1)], lambda s: own.get((s[0], s[1])))]
            for name, d, segs, other in sides:
                for s in segs:
                    inner = other(s) in S_
                    if w in ("all", "none") or w == "outer" and not inner or w == "inner" and inner or w == name and not inner:
                        if w == "none":
                            T[d].pop(s, None)
                        else:
                            T[d][s] = st
        _build(pg, g, T)
        return True
    if do == "size":
        L, i, d = (ys if op.get("axis") == "row" else xs), int(op.get("i", -1)), float(op.get("d", 0))
        if not 0 <= i < len(L):
            return False
        gap = 0.012 * pg.p["W"]
        if op.get("axis") == "row":             # 행의 아래 선을 끌면 그 아래가 모두 따라온다
            if i == 0:
                return False
            d = max(d, L[i - 1] + gap - L[i])
            T["ys"] = [v + d if n >= i else v for n, v in enumerate(L)]
        else:                                   # 칸 사이 선은 두 칸의 너비를 나눠 갖는다
            lo = L[i - 1] + gap if i > 0 else 4.0
            hi = L[i + 1] - gap if i + 1 < len(L) else pg.p["W"] - 4.0
            T["xs"] = [min(max(v + d, lo), hi) if n == i else v for n, v in enumerate(L)]
        return _finish(pg, g, T, was, old)
    if do == "even":
        row = op.get("axis") == "row"
        a, b, L = (R0, R1, ys) if row else (C0, C1, xs)
        if b - a < 2:
            a, b = 0, len(L) - 1
        for n in range(a + 1, b):
            L[n] = L[a] + (L[b] - L[a]) * (n - a) / (b - a)
        return _finish(pg, g, T, was, old)
    return False


def _merge_text(pg, g, k0, c, text, src):
    """합친 칸: 칸마다의 글을 한 줄씩(모양은 그대로)"""
    pg.gen = getattr(pg, "gen", 0) + 1
    ids = {id(e) for e in c["els"]}
    if any(id(e) not in ids and e["type"] != "obj" for e in src):
        return pg.cell(dict(op="cell", table=g["id"], cell=k0, text=text))
    return pg.cell(dict(op="cell", table=g["id"], cell=k0, _old=(None, text, src)))


def _insert(T, row, before, a, b):
    """행(row)이나 열을 하나 넣는다. a..b: 고른 칸들의 범위"""
    L = T["ys"] if row else T["xs"]
    i = a if before else b                      # 새 줄이 놓일 경계
    ref = a if before else b - 1                # 본뜰 줄
    h = L[ref + 1] - L[ref]
    total = L[-1] - L[0]
    L2 = L[:i + 1] + [v + h for v in L[i:]]
    if not row:                                 # 열을 더하면 표의 너비는 그대로 두고 고루 좁힌다
        L2 = [L[0] + (v - L[0]) * total / (total + h) for v in L2]
    C, fill = T["cells"], T["fill"]
    g = (lambda q: (q[0], q[1], q[2], q[3])) if row else (lambda q: (q[2], q[3], q[0], q[1]))
    back = (lambda s, e, u, v: (s, e, u, v)) if row else (lambda s, e, u, v: (u, v, s, e))
    span, add = [], []
    for k, q in enumerate(C):
        if not q:
            continue
        s, e, u, v = g(q)
        if s < i < e:
            C[k] = back(s, e + 1, u, v)
            span.append((u, v))
        else:
            if s <= ref < e:
                add.append((k, u, v))
            C[k] = back(s + (s >= i), e + (e > i or (s >= i)), u, v)
    for k, u, v in add:
        C.append(back(i, i + 1, u, v))
        if k in fill:
            fill[len(C) - 1] = fill[k]
    along, cross = ("h", "v") if row else ("v", "h")
    key = (lambda x, y: (x, y)) if row else (lambda x, y: (y, x))
    A, X = T[along], T[cross]
    m = (len(T["xs"]) if row else len(T["ys"])) - 1
    n = len(L) - 1
    A2, X2 = {}, {}
    for x in range(n + 1):                      # 줄과 나란한 선
        for y in range(m):
            st = A.get(key(x, y))
            if st is not None:
                A2[key(x + (x > i), y)] = st
    for y in range(m):
        inner = A.get(key(i, y))
        if any(u <= y < v for u, v in span):
            A2.pop(key(i, y), None)
            continue
        near = inner if inner is not None else A.get(key(ref, y)) or A.get(key(ref + 1, y))
        thin = A.get(key(min(max(1, ref), n - 1), y)) if n > 1 else near
        if near is not None:                    # 끝 줄 밖에 넣으면 바깥 선은 바깥에 남고 안쪽 선은 안쪽 모양으로
            if i == n:
                A2[key(i, y)], A2[key(i + 1, y)] = thin or near, near
            elif i == 0:
                A2[key(0, y)], A2[key(1, y)] = near, thin or near
            else:
                A2[key(i, y)] = A2[key(i + 1, y)] = near
    for x in range(n):                          # 가로지르는 선
        for y in range(m + 1):
            st = X.get(key(x, y))
            if st is not None:
                X2[key(x + (x >= i), y)] = st
    for y in range(m + 1):
        st = X.get(key(ref, y))
        if st is not None:
            X2[key(i, y)] = st
    T[along], T[cross] = A2, X2
    if row:
        T["ys"] = L2
    else:
        T["xs"] = L2


def _remove(T, row, i):
    L = T["ys"] if row else T["xs"]
    h, total = L[i + 1] - L[i], L[-1] - L[0]
    L2 = L[:i + 1] + [v - h for v in L[i + 2:]]
    if not row and total - h > 1:
        L2 = [L[0] + (v - L[0]) * total / (total - h) for v in L2]
    C = T["cells"]
    for k, q in enumerate(C):
        if not q:
            continue
        s, e, u, v = q if row else (q[2], q[3], q[0], q[1])
        s2, e2 = s - (s > i), e - (e > i)
        C[k] = None if e2 <= s2 else (s2, e2, u, v) if row else (u, v, s2, e2)
        if C[k] is None:
            T["fill"].pop(k, None)
    along, cross = ("h", "v") if row else ("v", "h")
    key = (lambda x, y: (x, y)) if row else (lambda x, y: (y, x))
    pos = (lambda t: t) if row else (lambda t: (t[1], t[0]))
    n = len(L) - 1
    A2, X2 = {}, {}
    for t, st in T[along].items():
        x, y = pos(t)
        if x == (i if i + 1 == n and i > 0 else i + 1) and n > 1:      # 지운 줄과 다음 줄 사이의 선은 없어진다(끝 줄이면 바깥 선이 남는다)
            continue
        A2[key(x - (x > i), y)] = st
    for t, st in T[cross].items():
        x, y = pos(t)
        if x != i:
            X2[key(x - (x > i), y)] = st
    T[along], T[cross] = A2, X2
    if row:
        T["ys"] = L2
    else:
        T["xs"] = L2


def _split(T, k, nr, nc):
    """칸 하나를 nr행 nc열로"""
    for row, n in ((True, nr), (False, nc)):
        parts = [k] if row else [j for j, q in enumerate(T["cells"]) if q and (j == k or T.get("_new") and j in T["_new"])]
        if n < 2:
            continue
        for p in parts:
            q = T["cells"][p]
            s, e = (q[0], q[1]) if row else (q[2], q[3])
            L = T["ys"] if row else T["xs"]
            cuts = [L[s] + (L[e] - L[s]) * m / n for m in range(1, n)]
            for v in cuts:
                if min(abs(v - w) for w in L) > 3:
                    _line_at(T, row, v)
                    L = T["ys"] if row else T["xs"]
            q = T["cells"][p]
            s, e = (q[0], q[1]) if row else (q[2], q[3])
            at = [s] + [_at(v, L) for v in cuts] + [e]
            u, v_ = (q[2], q[3]) if row else (q[0], q[1])
            D, D2 = (T["h"], T["v"]) if row else (T["v"], T["h"])
            st = next((x for x in list(D.values()) + list(D2.values())), None) or LINE
            for m in range(n):
                box = (at[m], at[m + 1], u, v_) if row else (u, v_, at[m], at[m + 1])
                if m == 0:
                    T["cells"][p] = box
                else:
                    T["cells"].append(box)
                    if row:
                        T.setdefault("_new", set()).add(len(T["cells"]) - 1)
                    if p in T["fill"]:
                        T["fill"][len(T["cells"]) - 1] = T["fill"][p]
                    for w in range(u, v_):
                        D[(at[m], w) if row else (w, at[m])] = st
    T.pop("_new", None)


def _line_at(T, row, v):
    """격자에 경계 하나를 더 긋는다(칸은 그대로, 걸친 칸의 범위만 늘어난다)"""
    L = T["ys"] if row else T["xs"]
    i = next(n for n, w in enumerate(L) if w > v)       # 새 경계의 번호
    L2 = L[:i] + [v] + L[i:]
    for k, q in enumerate(T["cells"]):
        if q:
            s, e, u, w = q if row else (q[2], q[3], q[0], q[1])
            s, e = s + (s >= i), e + (e >= i)
            T["cells"][k] = (s, e, u, w) if row else (u, w, s, e)
    along, cross = ("h", "v") if row else ("v", "h")
    key = (lambda x, y: (x, y)) if row else (lambda x, y: (y, x))
    pos = (lambda t: t) if row else (lambda t: (t[1], t[0]))
    T[along] = {key(pos(t)[0] + (pos(t)[0] >= i), pos(t)[1]): st for t, st in T[along].items()}
    X2 = {}
    for t, st in T[cross].items():
        x, y = pos(t)
        X2[key(x + (x >= i), y)] = st
        if x == i - 1:
            X2[key(i, y)] = st
    T[cross] = X2
    if row:
        T["ys"] = L2
    else:
        T["xs"] = L2


# ───────────── 새로 넣기
def op_new(pg, op):
    """{"op":"new","kind":table|image|rect|round|ellipse|line|arrow|textbox|math, "x","y","w","h", …}. x·y는 왼쪽 위(px)"""
    import scan2svg as S
    kind = op.get("kind")
    W, H = pg.p["W"], pg.p["H"]
    x, y = float(op.get("x", 0.3 * W)), float(op.get("y", 0.3 * H))
    w, h = float(op.get("w") or 0.3 * W), float(op.get("h") or 0.12 * W)
    pg.gen = getattr(pg, "gen", 0) + 1
    id_ = op.get("id") or f"m{pg.gen}"
    col, sw = edit._bgr(op["color"]) if op.get("color") else BLACK, float(op.get("sw") or 0.0016 * W)
    fill = edit._bgr(op["fill"]) if op.get("fill") else None
    base = dict(id=id_, own=pg.gen, bgr=col)
    if kind == "table":
        nr, nc = max(1, int(op.get("rows", 2))), max(1, int(op.get("cols", 2)))
        rh = float(op.get("rowh") or 0.03 * W)
        w = min(w, W - x - 4)
        st = dict(sw=sw, bgr=col, dash=None)
        T = dict(xs=[x + w * c / nc for c in range(nc + 1)], ys=[y + rh * r for r in range(nr + 1)],
                 cells=[(r, r + 1, c, c + 1) for r in range(nr) for c in range(nc)],
                 h={(r, c): st for r in range(nr + 1) for c in range(nc)}, v={(r, c): st for r in range(nr) for c in range(nc + 1)}, fill={}, rest=[])
        g = dict(type="group", id=id_, own=pg.gen, items=[], table=dict(rows=[], cols=[], cells=[], fmt={}))
        if op.get("push"):
            push_below(pg, y, x, x + w, rh * nr + 0.012 * W)
        pg._layer("shapes").append(g)
        _build(pg, g, T)
        return True
    if kind in ("rect", "round", "textbox"):
        e = dict(base, type="rect", x=x, y=y, w=w, h=h, rx=0.16 * min(w, h) if kind == "round" else 0, stroke=1, sw=sw)
        L = pg._layer("shapes")
        if fill is not None:
            L.append(dict(type="rect", id=id_ + ":f", own=pg.gen, x=x, y=y, w=w, h=h, rx=e["rx"], bgr=fill))
        L.append(e)
    elif kind == "ellipse":
        e = dict(base, type="ellipse", cx=x + w / 2, cy=y + h / 2, rx=w / 2, ry=h / 2, angle=0, stroke=1, sw=sw)
        L = pg._layer("shapes")
        if fill is not None:
            L.append(dict(type="ellipse", id=id_ + ":f", own=pg.gen, cx=e["cx"], cy=e["cy"], rx=w / 2, ry=h / 2, angle=0, bgr=fill))
        L.append(e)
    elif kind == "line":
        pg._layer("shapes").append(dict(base, type="line", x1=x, y1=y, x2=x + w, y2=y + (float(op["h"]) if op.get("h") is not None else 0.0), stroke=1, sw=sw))
    elif kind == "arrow":
        dy = float(op["h"]) if op.get("h") is not None else 0.0
        n = max(1.0, float(np.hypot(w, dy)))
        ux, uy, a = w / n, dy / n, max(9.0, 5.5 * sw)
        tx, ty = x + w, y + dy
        P = [(tx, ty), (tx - a * ux + 0.42 * a * uy, ty - a * uy - 0.42 * a * ux), (tx - a * ux - 0.42 * a * uy, ty - a * uy + 0.42 * a * ux)]
        pg._layer("shapes").append(dict(type="group", id=id_, own=pg.gen, items=[
            dict(type="line", id=id_ + ".1", x1=x, y1=y, x2=tx - 0.8 * a * ux, y2=ty - 0.8 * a * uy, stroke=1, sw=sw, bgr=col),
            dict(type="path", id=id_ + ".2", subpaths=[[P[0], ("L", P[1]), ("L", P[2])]], bgr=col)]))
    elif kind == "image":
        import os
        im = cv2.imdecode(np.fromfile(os.path.join(pg.dir or ".", os.path.basename(op["file"])), np.uint8), cv2.IMREAD_UNCHANGED)
        if im is None:
            return False
        if im.ndim == 2:
            im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
        k = w / im.shape[1]
        nw, nh = max(2, int(round(w))), max(2, int(round(im.shape[0] * k)))
        im = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)
        al = im[..., 3] if im.shape[2] == 4 else np.full(im.shape[:2], 255, np.uint8)
        pg._layer("images").append(dict(type="image", id=id_, own=pg.gen, x=int(round(x)), y=int(round(y)), bgr=im[..., :3].copy(), alpha=al.copy()))
    elif kind == "math":
        import re
        import math_ocr
        T_ = [e["size"] for lid, _, L in pg.p["layers"] if lid == "text" for e in L if not e.get("deleted")]
        size = float(op.get("size") or (np.median(T_) if T_ else 0.016 * H))
        r = math_ocr.latex_svg(op["latex"], 100, None)
        if not r:
            return False
        inner = re.sub(r"^.*?<svg[^>]*>|</svg>\s*$", "", r[0], flags=re.S).replace(' fill="black"', "")
        polys = S._math_shapes(inner)
        if not polys:
            return False
        P = np.vstack(polys)
        s = size / 100.0
        pg._layer("math").append(dict(type="math", id=id_, own=pg.gen, latex=op["latex"], inner=inner, polys=polys, s=s, tx=x - P[:, 0].min() * s, ty=y - P[:, 1].min() * s,
                                      bgr=col, score=1.0, float=True))
    else:
        return False
    pg._reindex()
    if op.get("text") and kind in ("rect", "round", "ellipse", "textbox"):
        pg.cell(dict(op="cell", table=id_, cell=0, text=op["text"]))
    at = op.get("at")
    if at:                                      # 넣으면서 글 속에(글자처럼)
        op_inline(pg, dict(op="inline", ids=[id_], at=at))
    return True


# ───────────── 글자처럼 취급
BIG = 4.0       # 글자 크기의 이 배수보다 높은 그림은 글줄에 끼우지 않는다. 앱의 Editor.canInline과 같은 값


def op_align(pg, op):
    """{"op":"align","ids":[…],"to":"left"|"center"|"right"}  제 줄에 따로 놓인 그림·표를 단의 왼쪽·가운데·오른쪽에 맞춘다"""
    W, H = pg.p["W"], pg.p["H"]
    refs = [e for e in (pg.get(i) for i in op.get("ids", []) if i in pg.index and pg.parent(i) is None) if not e.get("deleted")]
    if not refs:
        return False
    bs = [edit.bbox(e, W, H) for e in refs]
    b = (min(q[0] for q in bs), min(q[1] for q in bs), max(q[2] for q in bs), max(q[3] for q in bs))
    x0, x1, _ = edit.column(pg.p, b[1] - 0.12 * H, b[0], b[2], {id(e) for e in refs})
    dx = {"left": x0 - b[0], "right": x1 - b[2]}.get(op.get("to"), 0.5 * (x0 + x1 - b[0] - b[2]))
    for e in refs:
        _shift(pg, e, dx, 0.0)
    pg._reindex()
    return True


def op_inline(pg, op):
    """{"op":"inline","ids":[…],"at":{"ids":[줄의 조각 id…],"pos":n}?}  그림·도형·수식을 글자 하나처럼 글 속에 넣는다. at이 없으면 가장 가까운 줄에"""
    W, H = pg.p["W"], pg.p["H"]
    refs = [pg.get(i) for i in op.get("ids", []) if i in pg.index and pg.parent(i) is None]
    refs = [e for e in refs if not e.get("deleted")]
    if not refs:
        return False
    bs = [edit.bbox(e, W, H) for e in refs]
    b = (min(q[0] for q in bs), min(q[1] for q in bs), max(q[2] for q in bs), max(q[3] for q in bs))
    key = refs[0]["id"]
    mine = {id(e) for e in refs}
    for e in refs:
        e.pop("inl", None)
        e["float"] = True
    at = op.get("at") or {}
    line = pg.pick(at.get("ids"))
    T = [e for lid, _, L in pg.p["layers"] if lid == "text" for e in L if e["type"] == "text" and not e.get("deleted") and id(e) not in mine and not e.get("inl")]
    if not line:
        cy = 0.5 * (b[1] + b[3])
        a = min(T, key=lambda e: abs(e["y"] - 0.35 * e["size"] - cy) + 0.25 * max(0.0, e["x"] - b[2], b[0] - edit._right(e)), default=None)
        if a is None or abs(a["y"] - 0.35 * a["size"] - cy) > 0.5 * (b[3] - b[1]) + 2.5 * a["size"] or b[3] - b[1] > BIG * a["size"]:
            return False                        # 곁에 글줄이 없거나 글줄에 넣기에는 큰 그림(op_align으로 자리를 맞춘다)
        line = [e for L in edit._line_groups([e for e in T if abs(e["y"] - a["y"]) < 0.35 * a["size"] and abs(e["x"] - a["x"]) < 0.5 * W]) for e in L]
        bid = edit._block_of(pg.p, a["id"])
        if bid:
            line = [e for e in line if edit._block_of(pg.p, e["id"]) == bid]
        else:
            line = [a]
    line = sorted(line, key=lambda e: e["x"])
    a = edit._word(line)
    t, src = edit._seq([line])
    pos = at.get("pos")
    if pos is None:                             # 그림의 가운데 왼쪽에 있는 글자 뒤에
        mid, pos = 0.5 * (b[0] + b[2]), 0
        for e in line:
            n = len(e["text"])
            i0 = next((i for i, s in enumerate(src) if s is e), 0)
            for i, (u, v) in enumerate(edit.char_layout(e)[0][:n]):
                if 0.5 * (u + v) < mid:
                    pos = i0 + i + 1
    pos = max(0, min(len(t), int(pos)))
    h = b[3] - b[1]
    up = h if h > 1.3 * a["size"] else 0.5 * h + 0.34 * a["size"]       # 큰 그림은 밑을 글줄에, 작은 것은 글자 가운데에
    if refs[0]["type"] == "math" and h < 2.6 * a["size"]:
        up = 0.5 * h + 0.3 * a["size"]
    o = dict(type="obj", id="@" + key, text=edit.OBJ, x=b[0], y=b[1] + up, w=b[2] - b[0], up=up, down=h - up, size=a["size"], face=a["face"], bgr=a["bgr"], refs=refs, blk=None)
    o["_from"] = dict(o)
    text = t[:pos] + edit.OBJ + t[pos:]
    s2 = src[:pos] + [o] + src[pos:]
    # 그 줄이 든 문단째 다시 앉힌다
    c = next((c for c in edit._cells(pg.p) if not c["flow"] and any(e is q for e in line for q in c["els"])), None)
    if c is not None:
        _, ct, cs = edit._cell_lines(c)
        k = next((i for i, e in enumerate(cs) if e is (src[pos] if pos < len(src) else src[-1])), len(ct))
        if pos >= len(src):
            k = len(ct) - next((i for i, e in enumerate(cs[::-1]) if e is src[-1]), 0)
        elif pos > 0:
            k += pos - next(i for i, e in enumerate(src) if e is src[pos])
        nt, ns = ct[:k] + edit.OBJ + ct[k:], cs[:k] + [o] + cs[k:]
        return pg.cell(dict(op="cell", table=c["table"], cell=c["k"], _old=(None, nt, ns)))
    bid = edit._block_of(pg.p, a["id"])
    P = [line]
    if bid:
        ids = {id(e) for e in line}
        P = next((P for P in edit._paragraphs(edit._block_text_els(pg.p, bid)) if any(id(e) in ids for L in P for e in L)), [line])
    pt, ps = edit._seq(P)
    first = next((i for i, e in enumerate(ps) if e is src[0]), 0)
    i = min(len(pt), first + pos)
    room = op.get("right")
    if not room and not bid:
        room = min(W - 0.04 * W, max(edit._right(line[-1]) + o["w"] + a["size"], edit._right(line[-1])))
    return pg.para(dict(op="para", _els=[e for L in P for e in L], text=pt[:i] + edit.OBJ + pt[i:], _src=ps[:i] + [o] + ps[i:], right=room))


def op_float(pg, op):
    """글자처럼 취급을 끈다: 그 자리에 두고 글에서 떼어 낸다"""
    ok = False
    for i in op.get("ids", []):
        if i in pg.index:
            e = pg.get(i)
            for k in ("inl", "inl_up", "pid", "al", "px", "lp"):
                e.pop(k, None)
            e["float"] = True
            ok = True
    return ok


# ───────────── 찾아 바꾸기
def op_replace(pg, op):
    """{"op":"replace","find":"…","with":"…","case":false}  쪽의 글에서 모두 바꾼다(줄 하나씩, 넘치면 문단째 다시 놓인다)"""
    import re
    a, b = op.get("find") or "", op.get("with") or ""
    if not a:
        return False
    rx = re.compile(re.escape(a), 0 if op.get("case") else re.I)
    done, n = set(), 0
    for _ in range(400):
        hit = None
        for c in edit._cells(pg.p):                 # 표의 칸·상자는 칸째
            if c["els"] and not c["flow"]:
                key = (c["table"], c["k"])
                ids = {id(e) for e in c["els"]}
                t = edit._cell_lines(c)[1]
                if key not in done and rx.search(t):
                    hit = ("cell", key, t)
                    break
        if hit is None:
            inside = {id(e) for c in edit._cells(pg.p) if not c["flow"] for e in c["els"]}
            T = [e for lid, _, L in pg.p["layers"] if lid == "text" for e in L if e["type"] == "text" and not e.get("deleted") and id(e) not in inside]
            for L in _rows(pg, T):
                key = tuple(e["id"] for e in L)
                t = edit._seq([L])[0]
                if key not in done and rx.search(t):
                    hit = ("line", key, t)
                    break
        if hit is None:
            break
        kind, key, t = hit
        new = rx.sub(lambda m: b, t)
        n += len(rx.findall(t))
        gen = getattr(pg, "gen", 0)
        if kind == "cell":
            pg.cell(dict(op="cell", table=key[0], cell=key[1], text=new))
            done.add(key)
        else:
            pg.line(dict(op="line", ids=list(key), text=new))
            done.add(key)
            for L in _rows(pg, [e for lid, _, L in pg.p["layers"] if lid == "text" for e in L if e["type"] == "text" and not e.get("deleted")]):
                if rx.search(b) and any(e["id"] in key or f":l{pg.gen}" in e["id"] or f":p{pg.gen}." in e["id"] for e in L) and getattr(pg, "gen", 0) >= gen:
                    done.add(tuple(e["id"] for e in L))     # 바꾼 글에 찾는 말이 또 들었으면 다시 바꾸지 않는다
        pg._reindex()
    return n > 0


def _rows(pg, T):
    by = {}
    for e in T:
        by.setdefault(edit._block_of(pg.p, e["id"]) or e["id"], []).append(e)
    return [L for G in by.values() for L in edit._line_groups(G)]
