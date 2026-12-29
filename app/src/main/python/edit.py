"""재구성한 쪽을 요소 단위로 고친다(글자 한 글자·낱말·줄, 도형, 그림 조각, 수식, 이미지).

- process()가 끝날 때 save_elements()가 요소 목록을 elements.pkl(원본)과 elements.json(앱이 고를 때 쓰는 상자·글자 위치)로 남긴다.
- 앱은 고친 내용을 '작업 목록'(edits)으로 모아 두고, apply_edits()가 원본에 처음부터 차례로 적용해 SVG·PDF를 다시 만든다.
  (되돌리기 = 목록에서 마지막 작업을 빼고 다시 적용)
- 글자 일부(범위)에 대한 작업은 줄을 그 범위에서 나눠 따로 다룬다. 단순 조판(글자 폭을 더해 놓기)이라 나눠도 글자 자리가 그대로다.

작업(op) 형식 — 모두 id는 elements.json의 id
  {"op":"text",   "id":…, "text":"…", "range":[a,b]?}   범위가 있으면 그 부분만 바꾼다
  {"op":"delete", "id":…, "range":[a,b]?}
  {"op":"move",   "id":…, "dx":…, "dy":…, "range":[a,b]?}
  {"op":"color",  "id":…, "color":"#rrggbb", "range":[a,b]?}
  {"op":"font",   "id":…, "family":…, "weight":…, "italic":false, "range":[a,b]?}  또는 {"default":"sans"|"serif"|"auto"}
  {"op":"scale",  "id":…, "factor":…, "range":[a,b]?}
  {"op":"latex",  "id":…, "latex":"…"}
  {"op":"fill",   "id":…, "color":"#rrggbb"}   테두리만 있는 도형의 안을 칠한다(칠한 것은 도형과 짝이 되어 함께 다닌다)
  {"op":"dup",    "ids":[…], "dx":…, "dy":…}   같은 것을 하나 더 만들어 옮겨 놓는다
  {"op":"insert", "x":…, "y":…, "text":"…", "size":…?, "color":…?}   빈 곳에 글을 넣는다(y는 글의 가운데)
  {"op":"para",   "ids":[줄 id…], "text":"문단1\n문단2"}   워드처럼: 그 줄들을 지우고 글을 같은 글꼴·크기·너비로 다시 줄바꿈해 놓는다
                                                            (\n은 문단 나눔). 줄 수가 바뀌면 같은 글상자의 아래 요소를 그만큼 올리고 내린다.
  {"op":"line",   "ids":[줄의 조각 id…], "text":"…", "right":x}   한 줄을 그 자리에서 고친다(커서로 치기). 안 바뀐 조각은 제자리,
                                                            오른쪽 조각은 늘어난 만큼 민다. right를 넘거나 줄을 바꾸면 문단째 다시 놓는다(para)
  {"op":"cell",   "table":표 id, "cell":번호, "text":"…"}   표의 칸 하나의 글을 통째로(빈 칸에도). 글꼴·크기·정렬은 그 칸, 없으면 이웃 칸을 따른다

문단: 글상자(blocks) 안의 줄을 들여쓰기·짧게 끝난 줄·문단 사이 빈 줄·글머리(1. ① 가. - •)로 나눈 것.
elements.json의 "paras"에 [{id, block, ids, text, …}]로 적어 앱이 문단째 고치는 데 쓴다.
"""
import copy
import json
import math
import os
import pickle

import cv2

import numpy as np

import scan2svg as S


# ───────────────────────── 저장 ─────────────────────────
def _strip(el):
    """pickle할 수 없는 것·필요 없는 것(줄 맞춤 자료)을 뺀다."""
    el = dict(el)
    el.pop("fit", None)
    if el.get("type") == "group":
        el["items"] = [_strip(e) for e in el["items"]]
    return el


def assign_ids(layers):
    """요소마다 고정 id를 붙인다(편집 작업이 이 id를 가리킨다)."""
    pre = {"text": "t", "math": "m", "images": "i", "rules": "r", "shapes": "s", "illustrations": "g", "unread": "u", "hand": "h"}
    for lid, _, els in layers:
        n = 0
        for el in els:
            n += 1
            p = pre.get(lid, "e") if el["type"] != "text" else "t"
            if el["type"] == "group":
                el["id"] = el.get("id") if lid == "rules" else f"{p}{n}"
                for k, it in enumerate(el["items"]):
                    it["id"] = f"{el['id']}.{k + 1}"
            else:
                el["id"] = f"{p}{n}"


def save_elements(page_dir, W, H, page_mm, layers, review=None, blocks=None):
    page = dict(W=W, H=H, page_mm=page_mm, review=review or [], blocks=blocks or [],
                layers=[(lid, label, [_strip(e) for e in els]) for lid, label, els in layers])
    with open(os.path.join(page_dir, "elements.pkl"), "wb") as f:
        pickle.dump(page, f, protocol=4)
    write_index(page_dir, page)


# ───────────────────────── 앱용 목록 ─────────────────────────
def _hex(bgr):
    return S.to_hex(bgr) if bgr is not None and np.size(bgr) == 3 else None


_LAYOUTS = {}


def char_layout(el):
    """글자 요소의 글자 하나하나 [왼쪽 x, 오른쪽 x](쪽 좌표), 위·아래 y. 고칠 때마다 쪽의 모든 줄을 다시 재므로 잰 것을 기억해 둔다."""
    fc = el["face"]
    key = (el["text"], fc.label, getattr(fc, "path", None), round(el["size"], 3), round(el.get("wsp", 0.0), 3), el.get("lang"))
    r = _LAYOUTS.get(key)
    if r is None:
        if len(_LAYOUTS) > 4000:
            _LAYOUTS.clear()
        xs, top, bot = _char_layout(dict(el, x=0.0, y=0.0))
        r = _LAYOUTS[key] = (tuple((a, b) for a, b in xs), top, bot)
    x, y = el["x"], el["y"]
    return [[a + x, b + x] for a, b in r[0]], r[1] + y, r[2] + y


def _char_layout(el):
    f = el["face"].pil(el["size"])
    lang, words = el.get("lang"), el["text"].split(" ")
    starts = S.word_starts(f, words, lang)
    wsp = el.get("wsp", 0.0)
    xs = []
    for i, (w, st) in enumerate(zip(words, starts)):
        wx = el["x"] + st + i * wsp
        for k in range(len(w)):
            xs.append([wx + S.t_len(f, w[:k], lang), wx + S.t_len(f, w[:k + 1], lang)])
        if i < len(words) - 1:
            end = wx + S.t_len(f, w, lang)
            nxt = el["x"] + starts[i + 1] + (i + 1) * wsp
            xs.append([end, nxt])
    try:
        asc, desc = f.getmetrics()
    except Exception:
        asc, desc = 0.88 * el["size"], 0.12 * el["size"]
    return xs, el["y"] - asc, el["y"] + desc


def _xf_apply(m, pts):
    a, b, c, d, e, f = m
    return [(a * x + c * y + e, b * x + d * y + f) for x, y in pts]


def _mul(A, B):
    a, b, c, d, e, f = A
    A2, B2, C2, D2, E2, F2 = B
    return (a * A2 + c * B2, b * A2 + d * B2, a * C2 + c * D2, b * C2 + d * D2, a * E2 + c * F2 + e, b * E2 + d * F2 + f)


def bbox(el, W, H):
    t = el["type"]
    if t == "text":
        xs, top, bot = char_layout(el)
        x0 = min((c[0] for c in xs), default=el["x"])
        x1 = max((c[1] for c in xs), default=el["x"])
        b = (x0, top, x1, bot)
    elif t == "math":
        P = np.vstack(el["polys"]) * el["s"] + (el["tx"], el["ty"])
        b = (*P.min(0), *P.max(0))
    elif t == "image":
        h, w = el["bgr"].shape[:2]
        b = (el["x"], el["y"], el["x"] + w, el["y"] + h)
    elif t == "group":
        bs = [bbox(e, W, H) for e in el["items"]]
        b = (min(q[0] for q in bs), min(q[1] for q in bs), max(q[2] for q in bs), max(q[3] for q in bs)) if bs else (0, 0, 0, 0)
        if el.get("xf"):
            c = _xf_apply(el["xf"], [(b[0], b[1]), (b[2], b[1]), (b[2], b[3]), (b[0], b[3])])
            b = (min(p[0] for p in c), min(p[1] for p in c), max(p[0] for p in c), max(p[1] for p in c))
        return b
    else:
        b = el.get("_bb") or S.el_bbox(dict(el, xf=None), W, H, pad=0)
    if el.get("xf") and t not in ("text", "math"):
        c = _xf_apply(el["xf"], [(b[0], b[1]), (b[2], b[1]), (b[2], b[3]), (b[0], b[3])])
        b = (min(p[0] for p in c), min(p[1] for p in c), max(p[0] for p in c), max(p[1] for p in c))
    return tuple(float(v) for v in b)


KIND = {"text": "text", "math": "math", "images": "image", "rules": "rule", "shapes": "shape",
        "illustrations": "drawing", "unread": "unread", "hand": "hand"}


def _objects(page, items):
    import objects
    return objects.annotate(page, items)


def write_index(page_dir, page):
    W, H = page["W"], page["H"]
    items = []
    for lid, _, els in page["layers"]:
        for el in els:
            if el.get("deleted"):
                continue
            it = dict(id=el["id"], kind=KIND.get(lid, lid), layer=lid, bbox=[round(v, 1) for v in bbox(el, W, H)])
            if el["type"] == "text":
                xs, top, bot = char_layout(el)
                fc = el["face"]
                it.update(text=el["text"], chars=[[round(a, 1), round(b, 1)] for a, b in xs], top=round(top, 1),
                          bottom=round(bot, 1), baseline=round(el["y"], 1), size=round(el["size"], 2),
                          family=fc.family, weight=fc.weight, italic=bool(fc.italic), font=fc.label,
                          color=_hex(el["bgr"]), fallback=bool(el.get("fallback")), score=round(float(el.get("score", 0)), 3),
                          alts=el.get("alts", []),
                          context=[dict(start=a, end=a + len(new or old), was=old, now=new, options=opts)
                                   for a, b, old, new, opts in el.get("ctx", []) if not el.get("edited")])
            elif el["type"] == "math":
                it.update(latex=el["latex"], color=_hex(el["bgr"]))
            elif el["type"] == "group":
                it.update(group=True, color=_hex(el["items"][0].get("bgr")) if el["items"] else None)
                if el.get("ocr") is not None:
                    it["ocr"] = el["ocr"]
                items.append(it)
                for e in el["items"]:
                    if e.get("deleted"):
                        continue
                    b = bbox(e, W, H)
                    if el.get("xf"):
                        c = _xf_apply(el["xf"], [(b[0], b[1]), (b[2], b[3])])
                        b = (c[0][0], c[0][1], c[1][0], c[1][1])
                    items.append(dict(id=e["id"], kind="part", parent=el["id"], layer=lid,
                                      bbox=[round(v, 1) for v in b], color=_hex(e.get("bgr"))))
                continue
            elif el["type"] != "image":
                it.update(color=_hex(el.get("bgr")), shape=el["type"])
            items.append(it)
    blocks = _blocks_index(page.get("blocks") or [], items)
    paras = _paras_index(page)
    more = {}
    for name, fn in (("objs", lambda: _objects(page, items)), ("lines", lambda: _lines_index(page, items)), ("cells", lambda: _cells_index(page)), ("fonts", lambda: _fonts_index(page))):
        try:
            more[name] = fn()
        except Exception as e:   # 줄·칸 목록이 없어도 예전처럼 문단째 고칠 수 있다
            more[name + "_error"] = f"{type(e).__name__}: {str(e)[:80]}"
    try:
        idmap = write_idmap(page_dir, page)
    except Exception:
        idmap = None
    with open(os.path.join(page_dir, "elements.json"), "w", encoding="utf-8") as f:
        f.write(json.dumps(dict(W=W, H=H, items=items, blocks=blocks, paras=paras, idmap=idmap, **more), ensure_ascii=False))   # dump보다 dumps가 몇 배 빠르다


# ───────────────────────── 요소 지도(누른 곳·끄는 그림) ─────────────────────────
IDMAP_SIDE = 1200   # 지도의 긴 변(쪽 좌표를 이만큼으로 줄여 저장)


_T4 = np.linspace(0, 1, 5)[1:]
_B4 = np.stack([(1 - _T4) ** 3, 3 * (1 - _T4) ** 2 * _T4, 3 * (1 - _T4) * _T4 ** 2, _T4 ** 3], 1)   # (4 점, 4 조절점)


def _flat_fast(sp):
    """S.flatten_subpath와 같은 모양을 한 번의 행렬 곱으로(직선은 양 끝이 같은 3차 곡선으로 본다)."""
    cur = np.asarray(sp[0], np.float64)
    ctrl = []
    for seg in sp[1:]:
        if seg[0] == "L":
            p = np.asarray(seg[1], np.float64)
            ctrl.append((cur, cur, p, p))
        else:
            ctrl.append((cur, np.asarray(seg[1], np.float64), np.asarray(seg[2], np.float64), np.asarray(seg[3], np.float64)))
        cur = np.asarray(seg[-1], np.float64)
    if not ctrl:
        return np.asarray([sp[0]], np.float64)
    C = np.asarray(ctrl)                       # (k, 4, 2)
    pts = np.einsum("tj,kjd->ktd", _B4, C).reshape(-1, 2)
    return np.vstack([np.asarray(sp[0], np.float64)[None], pts])


def _el_alpha(el, W, H, M=None):
    """요소 하나가 그려지는 자리: (x0, y0, 0..1 알파 배열) — 쪽 좌표. M: 위에 덧붙는 변환(묶음의 xf)."""
    t = el["type"]
    if t == "text":
        b = bbox(el, W, H)
        x0, y0 = max(0, int(b[0]) - 2), max(0, int(b[1]) - 2)
        x1, y1 = min(W, int(math.ceil(b[2])) + 2), min(H, int(math.ceil(b[3])) + 2)
        if x1 <= x0 or y1 <= y0:
            return None
        return x0, y0, S.text_alpha(el, x0, y0, x1, y1)
    if t == "math":
        P = np.vstack(el["polys"]) * el["s"] + (el["tx"], el["ty"])
        x0, y0 = max(0, int(P[:, 0].min()) - 1), max(0, int(P[:, 1].min()) - 1)
        x1, y1 = min(W, int(P[:, 0].max()) + 2), min(H, int(P[:, 1].max()) + 2)
        if x1 <= x0 or y1 <= y0:
            return None
        return x0, y0, S._math_raster(el["polys"], el["s"], el["tx"] - x0, el["ty"] - y0, x1 - x0, y1 - y0)
    if t == "image":
        x0, y0 = int(el["x"]), int(el["y"])
        a = el["alpha"].astype(np.float32) / 255.0
    elif t == "path":
        # 윤곽 조각이 많으므로 곡선을 한꺼번에 펴서 빨리 칠한다(지도에는 부드러운 가장자리가 필요 없다)
        polys = [_flat_fast(sp) for sp in el["subpaths"]]
        polys = [q for q in polys if len(q) >= 3]
        if not polys:
            return None
        P = np.vstack(polys)
        x0, y0 = max(0, int(P[:, 0].min()) - 1), max(0, int(P[:, 1].min()) - 1)
        x1, y1 = min(W, int(P[:, 0].max()) + 2), min(H, int(P[:, 1].max()) + 2)
        if x1 <= x0 or y1 <= y0:
            return None
        m8 = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.fillPoly(m8, [np.round((q - (x0, y0)) * 4).astype(np.int32) for q in polys], 255, lineType=cv2.LINE_8, shift=2)
        a = m8.astype(np.float32) / 255.0
    else:
        x0, y0, x1, y1 = S.el_bbox(dict(el, xf=None), W, H)
        if x1 <= x0 or y1 <= y0:
            return None
        a = S.shape_mask(el, (y1 - y0, x1 - x0), x0, y0).astype(np.float32) / 255.0
    m = el.get("xf")
    if M is not None:
        m = _mul(M, m) if m else M
    if m and any(abs(v - w) > 1e-6 for v, w in zip(m, (1, 0, 0, 1, 0, 0))):
        h, w = a.shape[:2]
        c = _xf_apply(m, [(x0, y0), (x0 + w, y0), (x0 + w, y0 + h), (x0, y0 + h)])
        X0, Y0 = max(0, int(min(p[0] for p in c)) - 1), max(0, int(min(p[1] for p in c)) - 1)
        X1, Y1 = min(W, int(max(p[0] for p in c)) + 2), min(H, int(max(p[1] for p in c)) + 2)
        if X1 <= X0 or Y1 <= Y0:
            return None
        a0, b0, c0, d0, e0, f0 = m
        # 조각 좌표(u,v) → 쪽: x = a(u+x0) + c(v+y0) + e - X0
        A = np.float32([[a0, c0, a0 * x0 + c0 * y0 + e0 - X0], [b0, d0, b0 * x0 + d0 * y0 + f0 - Y0]])
        a = cv2.warpAffine(a, A, (X1 - X0, Y1 - Y0), flags=cv2.INTER_LINEAR)
        return X0, Y0, a
    return x0, y0, a


_IDMAP_CACHE = {}


def _sig(el, M, s):
    """요소의 모양을 바꾸는 값들(편집이 바꾸는 것만) — 같으면 지도 조각을 다시 그리지 않는다."""
    fc = el.get("face")
    return (el["id"], el["type"], s, M and tuple(M), el.get("xf") and tuple(el["xf"]),
            tuple(round(float(el[k]), 3) for k in ("x", "y", "cx", "cy", "tx", "ty", "s", "size", "wsp", "w", "h", "rx", "ry")
                  if isinstance(el.get(k), (int, float))),
            el.get("text"), fc.label if fc is not None and hasattr(fc, "label") else None,
            len(el.get("subpaths") or ()), id(el.get("polys")) if el["type"] == "math" else None)


def _small_mask(el, W, H, M, s, w2, h2):
    """요소의 자리를 지도 크기로 줄인 (X0, Y0, bool 배열) 또는 False(그려지는 것이 없음)."""
    r = _el_alpha(el, W, H, M)
    if r is None:
        return False
    x0, y0, a = r
    h, w = a.shape[:2]
    if h == 0 or w == 0:
        return False
    X0, Y0 = int(x0 * s), int(y0 * s)
    X1, Y1 = min(w2, int(math.ceil((x0 + w) * s))), min(h2, int(math.ceil((y0 + h) * s)))
    if X1 <= X0 or Y1 <= Y0:
        return False
    # 줄일 때 가는 선이 사라지지 않게: 칸 안의 최댓값
    small = cv2.resize(cv2.dilate(a, np.ones((3, 3), np.uint8)) if s < 0.75 else a, (X1 - X0, Y1 - Y0),
                       interpolation=cv2.INTER_AREA)
    on = small > 0.25
    if not on.any():
        return False
    return X0, Y0, on


def write_idmap(page_dir, page):
    """쪽의 픽셀마다 '맨 위에 그려진 요소'의 번호를 적은 지도(idmap.bin = zlib(uint16 LE), 줄인 크기).
    앱은 이것으로 ① 누른 곳에 실제로 그려진 요소를 고르고(큰 상자가 작은 요소를 가리지 않게)
    ② 끌 때 고른 요소의 픽셀만 떠서 옮긴다(파란 상자 안의 다른 요소는 그대로)."""
    import zlib
    W, H = page["W"], page["H"]
    s = min(1.0, IDMAP_SIDE / float(max(W, H)))
    w2, h2 = max(1, int(round(W * s))), max(1, int(round(H * s)))
    out = np.zeros((h2, w2), np.uint16)
    ids = []
    cache = _IDMAP_CACHE.setdefault(str(page_dir), {})
    if len(cache) > 6000:
        cache.clear()

    def put(el, M=None):
        if len(ids) >= 65534:
            return
        key = _sig(el, M, s)
        r = cache.get(key)
        if r is None:   # 고친 요소만 새로 그린다(앱의 파이썬은 계속 살아 있으므로 고치기마다 대부분 기억에서)
            r = _small_mask(el, W, H, M, s, w2, h2)
            cache[key] = r
        if r is False:
            return
        X0, Y0, on = r
        ids.append(el["id"])
        out[Y0:Y0 + on.shape[0], X0:X0 + on.shape[1]][on] = len(ids)

    for lid, _, els in page["layers"]:
        for el in els:
            if el.get("deleted"):
                continue
            if el["type"] == "group":
                alive = [it for it in el["items"] if not it.get("deleted")]
                if lid == "unread" and alive and all(it["type"] == "path" and not it.get("xf") for it in alive):
                    # 읽지 못한 글자 윤곽(조각 수백 개)은 묶음 하나로 한 번에 그린다(빠르게). 앱도 묶음째 고른다
                    put(dict(alive[0], id=el["id"], subpaths=[sp for it in alive for sp in it["subpaths"]]), el.get("xf"))
                    continue
                for it in alive:
                    put(it, el.get("xf"))
            else:
                put(el)
    with open(os.path.join(page_dir, "idmap.bin"), "wb") as f:
        f.write(zlib.compress(out.astype("<u2").tobytes(), 6))
    return dict(w=w2, h=h2, s=round(s, 6), ids=ids)


# ───────────────────────── 문단(워드처럼 고치기) ─────────────────────────
import re as _re

_BULLET = _re.compile(r"^\s*(\(?\d{1,3}[.)]|[①-⑳]|[가-하][.)]|[-•·▪◦*]|\(?[a-zA-Z][.)]|[ⅰ-ⅹⅠ-Ⅹ][.)]?)\s")


def _base(id_):
    return str(id_).split(":")[0]


def page_right(page):
    return 0.97 * page["W"]


def _right(el):
    xs, _, _ = char_layout(el)
    return xs[-1][1] if xs else el["x"]


def _line_groups(els):
    """글자 요소 → 줄(같은 기준선의 조각들) 목록, 위에서 아래로, 줄 안은 왼쪽부터."""
    lines = []
    for e in sorted(els, key=lambda e: (e["y"], e["x"])):
        if lines and abs(lines[-1][0]["y"] - e["y"]) < 0.35 * max(e["size"], lines[-1][0]["size"]):
            lines[-1].append(e)
        else:
            lines.append([e])
    for L in lines:
        L.sort(key=lambda e: e["x"])
    return lines


def _seq(lines, hard=None):
    """줄(조각 목록)들 → (이은 글, 글자마다 어느 조각에서 왔나). 굵은 낱말 뒤의 조사처럼 틈 없이 붙은 조각은 띄지 않는다.
    hard(앞 줄, 줄)이 참이면 줄 사이를 빈칸 대신 \\n으로 잇는다."""
    out, src, prev = "", [], None
    for L in lines:
        t, s = "", []
        for a, b in zip([None] + L[:-1], L):
            if a is not None and b["x"] - _right(a) > 0.13 * min(a["size"], b["size"]):
                t += " "
                s.append(a)
            t += b["text"]
            s += [b] * len(b["text"])
        k = len(t) - len(t.lstrip())
        t, s = t.strip(), s[k:]
        s = s[:len(t)]
        if out and t:
            if out.endswith("-") and t[:1].islower():   # 영어 낱말이 줄 끝에서 나뉜 것
                out, src = out[:-1], src[:-1]
            else:
                out += "\n" if hard is not None and hard(prev, L) else " "
                src.append(src[-1])
        out += t
        src += s
        prev = L
    return out, src


def _join_lines(lines):
    return _seq(lines)[0]


def _runs(src):
    """글자마다의 조각 → [[시작, 끝, 조각 id]…](앱이 글 칸 안에서 굵은 낱말·색 글씨를 그대로 보이는 데 쓴다)"""
    out = []
    for k, e in enumerate(src):
        if out and out[-1][2] == e["id"]:
            out[-1][1] = k + 1
        else:
            out.append([k, k + 1, e["id"]])
    return out


def _restyle(old, src, new):
    """고친 글의 글자마다 어느 조각의 모양(글꼴·크기·색)을 쓸지: 남은 글자는 제 것, 새로 친 글자는 바로 앞 글자의 것."""
    if old == new or not src:
        return list(src)
    a = 0
    while a < min(len(old), len(new)) and old[a] == new[a]:
        a += 1
    b = 0
    while b < min(len(old), len(new)) - a and old[len(old) - 1 - b] == new[len(new) - 1 - b]:
        b += 1
    mid, o0, o1 = [], a, len(old) - b
    import difflib
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, old[o0:o1], new[a:len(new) - b], autojunk=False).get_opcodes():
        i1, i2 = i1 + o0, i2 + o0
        if tag == "equal":
            mid += src[i1:i2]
        elif tag == "replace":
            mid += [src[min(i1 + k, i2 - 1)] for k in range(j2 - j1)]
        elif tag == "insert":
            mid += [src[max(0, i1 - 1)]] * (j2 - j1)
    return src[:a] + mid + src[len(old) - b:]


def _wid(t, e, k=1.0):
    return S.t_len(e["face"].pil(e["size"] * k), t, e.get("lang")) if t else 0.0


def _split_runs(text, src):
    """[(글, 조각)…]: 같은 조각의 글자끼리"""
    out = []
    for c, e in zip(text, src):
        if out and out[-1][1] is e:
            out[-1][0] += c
        else:
            out.append([c, e])
    return out


def _width(text, src, k=1.0):
    return sum(_wid(t, e, k) for t, e in _split_runs(text, src))


def _put_row(text, src, x, y, k=1.0):
    """한 줄을 (x, 기준선 y)부터 놓은 글자 요소들(id 없음). 조각이 바뀌는 곳에서 나눈다."""
    out = []
    for t, e in _split_runs(text, src):
        lead = len(t) - len(t.lstrip(" "))
        if t.strip():
            q = dict(e)
            q.update(text=t.strip(), x=float(x + _wid(t[:lead], e, k)), y=float(y), size=e["size"] * k, wsp=0.0, edited=True, ctx=[], alts=[], deleted=False)
            out.append(q)
        x += _wid(t, e, k)
    return out


def _wrap(text, src, first, rest, k=1.0):
    """한 문단을 줄로: 낱말(띄어쓰기) 단위, 한 낱말이 줄보다 길면 글자 단위로 끊는다. first/rest: 첫 줄·나머지 줄의 너비.
    돌려주는 값: [(글, 글자마다의 조각)…]"""
    words, i = [], 0
    for w in text.split(" "):
        words.append((i, i + len(w)))
        i += len(w) + 1
    out, cur = [], None
    for a, b in words:
        while True:
            lim = rest if out else first
            if cur is not None:
                if _width(text[cur[0]:b], src[cur[0]:b], k) <= lim:
                    cur = (cur[0], b)
                    break
                out.append(cur)
                cur = None
                continue
            if b - a <= 1 or _width(text[a:b], src[a:b], k) <= lim:
                cur = (a, b)
                break
            n = b
            while n > a + 1 and _width(text[a:n], src[a:n], k) > lim:   # 너무 긴 낱말
                n -= 1
            out.append((a, n))
            a = n
    if cur is not None or not out:
        out.append(cur or (0, 0))
    rows = []
    for a, b in out:
        t = text[a:b]
        l = len(t) - len(t.lstrip())
        t2 = t.strip()
        rows.append((t2, src[a + l:a + l + len(t2)]))
    return rows


def _ended_short(prev, L, right):
    """앞 줄 끝에 다음 줄의 첫 낱말이 들어갈 자리가 남았으면 앞 줄은 문단 끝(워드프로세서가 줄을 바꾸는 규칙의 반대)."""
    e = L[0]
    word = e["text"].split(" ")[0]
    if not word:
        return False
    f = e["face"].pil(e["size"])
    need = S.t_len(f, " " + word, e.get("lang"))
    return right - _right(prev[-1]) > need + 0.3 * e["size"]


def _paragraphs(els, left=None, right=None):
    """글자 요소들 → 문단(줄 목록)들. left/right: 글상자의 왼쪽·오른쪽 끝(없으면 이 줄들로)."""
    lines = _line_groups(els)
    if not lines:
        return []
    left = min(L[0]["x"] for L in lines) if left is None else left
    right = max(_right(L[-1]) for L in lines) if right is None else right
    gaps = [b[0]["y"] - a[0]["y"] for a, b in zip(lines, lines[1:])]
    pitch = float(np.median(gaps)) if gaps else 1.4 * lines[0][0]["size"]
    paras = [[lines[0]]]
    for prev, L in zip(lines, lines[1:]):
        sz, psz = L[0]["size"], prev[0]["size"]
        cur = paras[-1]
        new = (
            # 들여쓴 첫 줄(앞 줄이 문단의 첫 줄이면 '내어쓰기'의 둘째 줄로 본다)
            (L[0]["x"] > prev[0]["x"] + 0.9 * sz and len(cur) > 1)
            or _ended_short(prev, L, right)                      # 앞 줄이 일부러 끝났다(다음 줄 첫 낱말이 들어갈 자리가 남음)
            or L[0]["y"] - prev[0]["y"] > 1.45 * pitch          # 문단 사이 빈 줄
            or abs(sz - psz) > 0.15 * max(sz, psz)              # 글자 크기가 다르다
            or bool(_BULLET.match(" ".join(e["text"] for e in L) + " "))  # 글머리로 시작
        )
        if new:
            paras.append([L])
        else:
            cur.append(L)
    return paras


def _block_text_els(page, bid, alive_only=True):
    B = next((b for b in page.get("blocks") or [] if b["id"] == bid), None)
    if B is None:
        return []
    mem = {_base(m) for m in B["members"]}
    out = []
    for lid, _, els in page["layers"]:
        for e in els:
            if e["type"] == "text" and _base(e["id"]) in mem and not (alive_only and e.get("deleted")):
                out.append(e)
    return out


def _block_of(page, id_):
    b = _base(id_)
    for B in page.get("blocks") or []:
        if b in {_base(m) for m in B["members"]}:
            return B["id"]
    return None


def _room(it, items, W, edge):
    """한 줄짜리 글상자의 줄이 어디까지 길어져도 되나: 오른쪽 이웃이나 둘러싼 상자의 오른쪽 변 앞, 없으면 쪽 끝"""
    x0, y0, x1, y1 = it["bbox"]
    ym, lim, pad = 0.5 * (it["top"] + it["bottom"]), min(0.97 * W, edge), 0.5 * it["size"]
    for q in items:
        a = q["bbox"]
        if q is it or q["kind"] == "part" or not (a[1] < ym < a[3]):
            continue
        if a[0] >= x1 - 1:
            lim = min(lim, a[0] - pad)
        elif a[0] < x0 and a[2] > x1 and (q.get("shape") or q.get("group")):
            lim = min(lim, a[2] - pad)
    return max(lim, x1)


def _lines_index(page, items):
    """줄마다 {id, ids(왼쪽부터 조각들), text, runs, 자리} — 앱에서 줄을 누르면 그 자리에 커서를 놓고 고친다."""
    by = {it["id"]: it for it in items}
    todo = []
    for lid, _, els in page["layers"]:
        for e in els:
            if e["type"] == "text" and not e.get("deleted"):
                todo.append(e)
    maths = [it["bbox"] for it in items if it["kind"] in ("math", "unread") and it.get("layer") in ("math", "unread")]
    groups = {}
    for e in todo:
        groups.setdefault(by[e["id"]].get("block") or e["id"], []).append(e)
    out, edge = [], max((it["bbox"][2] for it in items if it["kind"] == "text"), default=0.0)   # 쪽의 글이 닿는 오른쪽 끝
    for bid, els in groups.items():
        L_ = _line_groups(els)
        alone = {id(P[0][0]) for P in _paragraphs(els) if len(P) == 1} if len(L_) > 1 else {id(L_[0][0])}   # 한 줄짜리 문단
        right = max(_right(L[-1]) for L in L_)
        for L in L_:
            parts = [[L[0]]]
            for a, b in zip(L, L[1:]):
                r, sz = _right(a), max(a["size"], b["size"])
                cut = b["x"] - r > 2.2 * sz or any(m[0] >= r - 0.3 * sz and m[2] <= b["x"] + 0.3 * sz and m[1] < a["y"] < m[3] + 0.4 * sz for m in maths)
                parts.append([b]) if cut else parts[-1].append(b)
            for k, P in enumerate(parts):
                text, src = _seq([P])
                f, x1 = P[0], _right(P[-1])
                lim = max(right, x1) if id(L[0]) not in alone and k == len(parts) - 1 else \
                    _room(dict(by[P[-1]["id"]], bbox=[f["x"], 0, x1, 0]), [q for q in items if q["id"] not in {e["id"] for e in P}], page["W"], edge)
                b0 = [by[e["id"]] for e in P]
                out.append(dict(id=f["id"], ids=[e["id"] for e in P], text=text, runs=_runs(src), x=round(f["x"], 1), x1=round(x1, 1),
                                right=round(lim + 0.25 * f["size"], 1), baseline=round(f["y"], 1),
                                top=min(q["top"] for q in b0), bottom=max(q["bottom"] for q in b0), size=round(f["size"], 2)))
    return out


def _cells(page):
    """표의 칸마다 dict(table, k, box, els(글자), more(수식·못 읽은 글자·손글씨), g(표 묶음))"""
    tabs = []
    for lid, _, els in page["layers"]:
        for e in els:
            if e["type"] == "group" and isinstance(e.get("table"), dict) and e["table"].get("cells") and not e.get("deleted"):
                cs = [tuple(float(v) for v in c[:4]) for c in e["table"]["cells"]]
                if e.get("xf"):
                    cs = [tuple(v for p in _xf_apply(e["xf"], [(c[0], c[1]), (c[2], c[3])]) for v in p) for c in cs]
                tabs.append((e, cs))
    if not tabs:
        return []
    out = [dict(table=e["id"], k=k, box=c, els=[], more=[], g=e) for e, cs in tabs for k, c in enumerate(cs)]
    B = np.array([c["box"] for c in out], np.float64)
    W, H = page["W"], page["H"]
    for lid, _, els in page["layers"]:
        if lid not in ("text", "math", "unread", "hand"):
            continue
        for e in els:
            if e.get("deleted"):
                continue
            b = bbox(e, W, H)
            cx, cy = 0.5 * (b[0] + b[2]), e["y"] - 0.33 * e["size"] if e["type"] == "text" else 0.5 * (b[1] + b[3])
            hit = np.nonzero((B[:, 0] <= cx) & (cx <= B[:, 2]) & (B[:, 1] <= cy) & (cy <= B[:, 3]))[0]
            if len(hit):
                j = min(hit, key=lambda j: (B[j, 2] - B[j, 0]) * (B[j, 3] - B[j, 1]))
                out[int(j)]["els" if e["type"] == "text" else "more"].append(e)
    return out


def _cell_lines(c):
    """칸 안의 줄들과 (글, 글자마다의 조각). 다음 낱말이 들어갈 자리가 남았는데도 바뀐 줄은 일부러 바꾼 줄(\\n)"""
    lines = _line_groups(c["els"])
    pad = max([3.0] + [0.3 * e["size"] for e in c["els"][:1]])
    wide = c["box"][2] - c["box"][0] - 2 * pad
    text, src = _seq(lines, lambda a, L: _ended_short(a, L, a[0]["x"] + wide))
    return lines, text, src


def _cell_look(c, cells):
    """칸의 글 모양: (본보기 글자 요소, 가로 정렬, 세로 정렬, 줄 간격, 왼쪽 여백). 빈 칸이면 같은 단·같은 행의 이웃 칸을 따른다."""
    x0, y0, x1, y1 = c["box"]

    def own(q):
        a0, b0, a1, b1 = q["box"]
        L = _line_groups(q["els"])
        e = max(q["els"], key=lambda e: len(e["text"]))
        l, r = min(R[0]["x"] for R in L) - a0, a1 - max(_right(R[-1]) for R in L)
        near = max(0.10 * (a1 - a0), 0.7 * e["size"])
        h = "center" if abs(l - r) < near else "left" if l < r else "right"
        if h == "center" and min(l, r) < 0.8 * e["size"] and (len(L) > 1 and max(R[0]["x"] for R in L) - min(R[0]["x"] for R in L) < 0.3 * e["size"]):
            h = "left"      # 칸을 꽉 채운 여러 줄: 왼쪽 끝이 나란하면 왼쪽 맞춤
        t, b = L[0][0]["y"] - 0.75 * e["size"] - b0, b1 - L[-1][0]["y"] - 0.1 * e["size"]
        v = "top" if b > 1.2 * e["size"] and t < 0.4 * b else "center"
        g = [q_[0]["y"] - p_[0]["y"] for p_, q_ in zip(L, L[1:])]
        return e, h, v, float(np.median(g)) / e["size"] if g else 1.35, l

    if c["els"]:
        return own(c)
    same = [q for q in cells if q["table"] == c["table"] and q["els"]]
    tol = 4.0
    top = min((q["box"][1] for q in cells if q["table"] == c["table"]), default=0.0) + tol
    # 같은 단에서 고르되 머리줄은 본문 칸의 본보기로 쓰지 않는다
    col = [q for q in same if abs(q["box"][0] - x0) < tol and abs(q["box"][2] - x1) < tol and (q["box"][1] <= top) == (y0 <= top)]
    row = [q for q in same if abs(q["box"][1] - y0) < tol and abs(q["box"][3] - y1) < tol]
    pool = sorted(col, key=lambda q: abs(q["box"][1] - y0)) or sorted(row, key=lambda q: abs(q["box"][0] - x0)) or \
        sorted(same, key=lambda q: abs(q["box"][1] - y0) + abs(q["box"][0] - x0))
    if not pool:
        return None
    looks = [own(q) for q in pool[:5]]
    e = looks[0][0]
    hs = [l[1] for l in looks]
    h = max(set(hs), key=lambda v: (hs.count(v), v == "center"))
    return e, h, looks[0][2], looks[0][3], float(np.median([l[4] for l in looks if l[1] == h]))


def _cells_index(page):
    cells = _cells(page)
    out = []
    for c in cells:
        look = _cell_look(c, cells)
        if look is None:
            f = next((e for lid, _, els in page["layers"] for e in els if e["type"] == "text" and not e.get("deleted")), None)
            if f is None:
                continue
            look = (f, "center", "center", 1.35, 0.5 * f["size"])
        _, text, src = _cell_lines(c) if c["els"] else (None, "", [])
        e = look[0]
        out.append(dict(table=c["table"], k=c["k"], box=[round(v, 1) for v in c["box"]], text=text, runs=_runs(src), ids=[q["id"] for q in c["els"]],
                        math=any(q["type"] == "math" for q in c["more"]), look=e["id"], size=round(e["size"], 2), color=_hex(e["bgr"]), font=e["face"].label,
                        align=look[1], valign=look[2], pitch=round(look[3], 3), left=round(max(0.0, look[4]), 1)))
    return out


def _fonts_index(page):
    out = {}
    for lid, _, els in page["layers"]:
        for e in els:
            if e["type"] == "text" and not e.get("deleted"):
                fc = e["face"]
                out.setdefault(fc.label, dict(font_path=getattr(fc, "path", None), font_index=int(getattr(fc, "index", 0) or 0), family=fc.family,
                                              font_var=[float(v) for v in (getattr(fc, "var", None) or [])], weight=fc.weight, italic=bool(fc.italic)))
    return out


def _paras_index(page):
    out = []
    for B in page.get("blocks") or []:
        els = _block_text_els(page, B["id"])
        if not els:
            continue
        lines = _line_groups(els)
        left = min(L[0]["x"] for L in lines)
        right = max(_right(L[-1]) for L in lines)
        if B.get("cell"):   # 표의 칸: 고치는 글 칸도 칸 너비까지
            right = max(right, B["cell"][2] - max(3.0, 0.35 * lines[0][0]["size"]))
        for k, P in enumerate(_paragraphs(els, left, right)):
            first = P[0][0]
            fc = first["face"]
            gaps = [b[0]["y"] - a[0]["y"] for a, b in zip(P, P[1:])]
            xs = [e for L in P for e in L]
            _, top, _ = char_layout(first)
            _, _, bot = char_layout(P[-1][0])
            text, src = _seq(P)
            out.append(dict(
                id=f"{B['id']}.{k + 1}", block=B["id"], ids=[e["id"] for e in xs], text=text, runs=_runs(src),
                lines=len(P), x_first=round(first["x"], 1), x_rest=round(P[1][0]["x"] if len(P) > 1 else left, 1),
                right=round(right, 1), baseline=round(first["y"], 1),
                pitch=round(float(np.median(gaps)) if gaps else 1.4 * first["size"], 1),
                bbox=[round(min(e["x"] for e in xs), 1), round(top, 1), round(right, 1), round(bot, 1)],
                size=round(first["size"], 2), family=fc.family, weight=fc.weight, italic=bool(fc.italic),
                color=_hex(first["bgr"]), font_path=getattr(fc, "path", None), font_index=int(getattr(fc, "index", 0) or 0),
                font_var=[float(v) for v in (getattr(fc, "var", None) or [])]))
    return out


def _blocks_index(blocks, items):
    """글상자(줄 묶음)와 그 테두리 상자. 줄을 범위 편집으로 나눈 조각(t5:3)·글자로 바꾼 줄(u4:t)도 원래 줄의 글상자에 든다.
    각 요소에 block(글상자 id)을, 테두리 상자에는 frame_of(글상자 id 목록)를 적고, 글상자 목록을 돌려준다."""
    base_of = {}
    for B in blocks:
        for m in B["members"]:
            base_of[m] = B["id"]
    by_id = {it["id"]: it for it in items}
    out = []
    for B in blocks:
        mem = [it for it in items if it["kind"] != "part" and base_of.get(it["id"].split(":")[0]) == B["id"]]
        if not mem:
            continue
        for it in mem:
            it["block"] = B["id"]
        bs = [it["bbox"] for it in mem]
        fr = B.get("frame") if B.get("frame") in by_id else None
        if fr:
            by_id[fr].setdefault("frame_of", []).append(B["id"])
        out.append(dict(id=B["id"], members=[it["id"] for it in mem], frame=fr,
                        bbox=[min(b[0] for b in bs), min(b[1] for b in bs), max(b[2] for b in bs), max(b[3] for b in bs)]))
    return out


# ───────────────────────── 편집 적용 ─────────────────────────
class _Page:
    def __init__(self, page, faces):
        self.p, self.faces = page, faces
        self.index = {}
        self._reindex()

    def _reindex(self):
        self.index = {}
        for li, (lid, _, els) in enumerate(self.p["layers"]):
            for k, el in enumerate(els):
                self.index[el["id"]] = (li, k, None)
                if el["type"] == "group":
                    for j, it in enumerate(el["items"]):
                        self.index[it["id"]] = (li, k, j)

    def get(self, id_):
        li, k, j = self.index[id_]
        el = self.p["layers"][li][2][k]
        return el if j is None else el["items"][j]

    def parent(self, id_):
        li, k, j = self.index[id_]
        return self.p["layers"][li][2][k] if j is not None else None

    def split(self, id_, a, b):
        """글자 줄 id_를 [a,b) 범위에서 나눈다. 돌려주는 값: 가운데 조각의 id."""
        el = self.get(id_)
        n = len(el["text"])
        a, b = max(0, min(n, a)), max(0, min(n, b))
        if a == 0 and b == n:
            return id_
        xs, _, _ = char_layout(el)
        li, k, _ = self.index[id_]
        els = self.p["layers"][li][2]
        pieces = []
        for (s_, e_, suf) in ((0, a, ""), (a, b, f":{a}"), (b, n, f":{b}")):
            txt = el["text"][s_:e_]
            lead = len(txt) - len(txt.lstrip(" "))
            core = txt.strip(" ")
            if not core:
                continue
            q = dict(el)
            q["text"] = core
            q["x"] = xs[s_ + lead][0]
            q["id"] = id_ + suf
            pieces.append(q)
        mid_id = id_ + f":{a}"
        els[k:k + 1] = pieces
        self._reindex()
        if mid_id not in self.index:  # 가운데가 공백뿐이었다
            return None
        return mid_id

    def face(self, family, weight=400, italic=False):
        c = [f for f in self.faces if f.family == family and bool(f.italic) == bool(italic)] or \
            [f for f in self.faces if f.family == family]
        return min(c, key=lambda f: abs(f.weight - int(weight))) if c else None

    def to_text(self, id_, op):
        """읽지 못한 글자 묶음(윤곽)을 기본 글꼴의 글자 줄로 바꾼다. op: text(없으면 OCR 추정), kind(sans/serif/mono)"""
        el = self.get(id_)
        if el["type"] != "group" or self.parent(id_) is not None or "box" not in el:
            return False
        txt = (op.get("text") or el.get("ocr") or "").strip()
        face = None
        if op.get("family"):  # 글상자의 다른 줄과 같은 글꼴로
            face = self.face(op["family"], op.get("weight", 400), op.get("italic", False))
        if face is None:
            face = S.default_face(self.faces, None, weight=int(op.get("weight", 400)), kind=op.get("kind", "sans"))
        if not txt or face is None:
            return False
        x0, y0, x1, y1 = el["box"]
        pf = face.pil(100)
        bb = pf.getbbox(txt)
        ink_h = max(1, bb[3] - bb[1])
        size = 100.0 * (y1 - y0) / ink_h
        if op.get("size"):  # 글상자의 다른 줄과 같은 크기로
            size = float(op["size"])
        # 글자 높이만으로 정한 크기가 상자보다 훨씬 넓게 그려지면 줄인다
        wid = S.t_len(face.pil(size), txt, None)
        if wid > 1.12 * (x1 - x0) and not op.get("size"):
            size *= 1.12 * (x1 - x0) / wid
        top = bb[1] * size / 100.0
        bgr = next((it.get("bgr") for it in el["items"] if it.get("bgr") is not None), None)
        new = dict(type="text", text=txt, face=face, size=size, x=float(x0), y=float(y0) - top + face.pil(size).getmetrics()[0],
                   wsp=0.0, bgr=bgr if bgr is not None else S.np.uint8([40, 40, 40]), score=0.0, lang=None,
                   locl=S.KO_LOCL, fallback=True, id=id_ + ":t", ctx=[], alts=[])
        el["deleted"] = True
        layers = self.p["layers"]
        tl = next((L for L in layers if L[0] == "text"), None)
        if tl is None:
            return False
        tl[2].append(new)
        self._reindex()
        return True

    def para(self, op):
        """워드처럼 문단 고치기: 줄들(ids)을 지우고 새 글을 같은 글꼴·크기로 글상자 너비에 맞춰 다시 줄바꿈해 놓는다.
        \n은 문단 나눔(문단 첫 줄 들여쓰기·문단 사이 간격은 원래 것을 따른다). 줄 수가 바뀌면 같은 글상자의 아래 요소를 옮긴다."""
        els = [self.get(i) for i in op.get("ids", []) if i in self.index]
        els = [e for e in els if e.get("type") == "text" and not e.get("deleted")]
        if not els:
            return False
        bid = _block_of(self.p, els[0]["id"])
        blk = _block_text_els(self.p, bid) if bid else list(els)
        blines = _line_groups(blk)
        left = min(L[0]["x"] for L in blines)
        right = max(_right(L[-1]) for L in blines)
        Bk = next((b for b in self.p.get("blocks") or [] if b["id"] == bid), None) if bid else None
        if Bk is not None and Bk.get("cell"):   # 표의 칸: 칸 너비(안쪽 여백만큼 뺀)까지 쓴다
            right = max(right, Bk["cell"][2] - max(3.0, 0.35 * blines[0][0]["size"]))
        elif op.get("right"):   # 한 줄짜리 문단: 앱이 알려 준 빈자리까지
            right = max(right, float(op["right"]))
        paras = _paragraphs(els, left, right)
        lines = [L for P in paras for L in P]
        first = lines[0][0]
        x_first = first["x"]
        x_rest = paras[0][1][0]["x"] if len(paras[0]) > 1 else left
        in_gaps = [b[0]["y"] - a[0]["y"] for P in paras for a, b in zip(P, P[1:])]
        all_gaps = [b[0]["y"] - a[0]["y"] for a, b in zip(blines, blines[1:])]
        pitch = float(np.median(in_gaps or all_gaps or [1.4 * first["size"]]))
        p_gaps = [b[0][0]["y"] - a[-1][0]["y"] - pitch for a, b in zip(paras, paras[1:])]
        pgap = max(0.0, float(np.median(p_gaps))) if p_gaps else 0.0
        old_last = lines[-1][0]["y"]
        # 옛 글과 견주어 글자마다 어느 조각의 모양을 쓸지 정한다: 굵은 낱말·색 글씨가 문단을 고쳐도 남는다
        old, osrc = "", []
        for P in paras:
            t_, s_ = _seq(P)
            if old:
                old += "\n"
                osrc.append(osrc[-1])
            old += t_
            osrc += s_
        text = op.get("text", "")
        src = _restyle(old, osrc, text)
        placed = []   # (x, y, 글, 글자마다의 조각)
        y, at = first["y"], 0
        for pi, ptxt in enumerate(text.split("\n")):
            if pi > 0:
                y += pitch + pgap
            xf, xr = x_first, x_rest   # 새 문단도 첫 문단과 같은 들여쓰기·내어쓰기
            lead = len(ptxt) - len(ptxt.lstrip())
            core = ptxt.strip()
            rows = _wrap(core, src[at + lead:at + lead + len(core)], right + 0.5 - xf, right + 0.5 - xr)
            at += len(ptxt) + 1
            for ri, (row, rs) in enumerate(rows):
                if ri > 0:
                    y += pitch
                if row:
                    placed.append((xf if ri == 0 else xr, y, row, rs))
        new_last = y
        # 옛 줄 지우고 새 줄 넣기(첫 줄 자리에)
        self.gen = getattr(self, "gen", 0) + 1
        li, k0, _ = self.index[first["id"]]
        layer = self.p["layers"][li][2]
        for e in els:
            e["deleted"] = True
        news = []
        for x, yy, t, rs in placed:
            for q in _put_row(t, rs, x, yy):
                q["id"] = f"{_base(first['id'])}:p{self.gen}.{len(news) + 1}"
                news.append(q)
        layer[k0 + 1:k0 + 1] = news
        # 워드처럼: 줄 수가 바뀐 만큼 같은 단(가로로 겹치는 범위)에서 문단 아래에 있는 것을 모두 밀고 당긴다.
        # 글상자를 둘러싼 테두리 상자는 아래 변만 늘이고 줄인다.
        dy = new_last - old_last
        if abs(dy) > 0.5 and not (Bk is not None and Bk.get("cell")):   # 표의 칸이 길어져도 아래 행을 밀지 않는다
            self.shift_below(els + news, left, right, first, old_last, pitch, dy, bid)
        self._reindex()
        return True

    def line(self, op):
        """한 줄을 그 자리에서 고친다. 바뀌지 않은 조각은 한 치도 안 움직이고, 고친 곳 오른쪽의 조각만 늘어난 만큼 민다."""
        els = [self.get(i) for i in op.get("ids", []) if i in self.index]
        els = sorted((e for e in els if e.get("type") == "text" and not e.get("deleted")), key=lambda e: e["x"])
        if not els:
            return False
        new = op.get("text", "")
        old, osrc = _seq([els])
        if new == old:
            return True
        if not new.strip():
            for e in els:
                e["deleted"] = True
            return True
        flat = new.replace("\n", " ")
        runs = _split_runs(flat.rstrip(), _restyle(old, osrc, new)) if "\n" not in new else None
        if runs is not None:
            order = {id(e): k for k, e in enumerate(els)}
            x, prev, news, seen = els[0]["x"], None, [], set()
            for t, e in runs:
                core, lead = t.strip(), len(t) - len(t.lstrip(" "))
                if prev is not None and order[id(e)] == order[id(prev)] + 1 and (lead > 0 or tail) == (e["x"] - _right(prev) > 0.13 * min(e["size"], prev["size"])):
                    x += e["x"] - _right(prev)      # 이웃 조각과의 틈은 원래대로
                else:
                    x += tail_w + _wid(" " * lead, e) if prev is not None else 0.0
                tail, tail_w = t.endswith(" "), _wid(" " * (len(t) - len(t.rstrip(" "))), e)
                if core:
                    q = dict(e)
                    q.update(text=core, x=float(x), deleted=False)
                    if core != e["text"]:
                        q.update(edited=True, ctx=[], alts=[])
                    if id(e) in seen:
                        self.gen = getattr(self, "gen", 0) + 1
                        q["id"] = f"{_base(e['id'])}:l{self.gen}"
                    seen.add(id(e))
                    news.append(q)
                    x = _right(q)
                    prev = e
            lim = float(op.get("right") or 0) or page_right(self.p)
            if x <= max(lim, _right(els[-1])) + 0.5 or op.get("fit") == "keep":
                dx = x - _right(els[-1])
                li, k0, _ = self.index[els[0]["id"]]
                layer = self.p["layers"][li][2]
                bid = _block_of(self.p, els[0]["id"])
                if bid and abs(dx) > 0.5:           # 같은 줄 오른쪽에 바로 이어진 수식·조각
                    self.push_right(els, dx, bid)
                for e in els:
                    e["deleted"] = True
                keep = {q["id"] for q in news}
                layer[:] = [e for e in layer if e["id"] not in keep]
                at = min(k0, len(layer))
                layer[at:at] = news
                self._reindex()
                return True
        # 넘치거나 줄을 바꿨다 → 이 줄이 든 문단째 다시 놓는다
        bid = _block_of(self.p, els[0]["id"])
        mine = {id(e) for e in els}
        P = None
        if bid:
            P = next((P for P in _paragraphs(_block_text_els(self.p, bid)) if any(id(e) in mine for L in P for e in L)), None)
        if P is None:
            P = [els]
        t, s = _seq(P)
        k = [i for i, e in enumerate(s) if id(e) in mine]
        a, b = k[0], k[-1] + 1
        while a > 0 and t[a - 1] != " " and id(s[a - 1]) in mine:
            a -= 1
        if b < len(t) and t[b - 1] == " ":
            b -= 1
        return self.para(dict(op="para", ids=[e["id"] for L in P for e in L], text=t[:a] + new.strip(" ") + t[b:], right=op.get("right")))

    def push_right(self, els, dx, bid):
        """줄이 dx만큼 길어졌을 때, 바로 오른쪽에 이어진 같은 글상자 줄의 수식·글자를 민다(멀리 떨어진 것은 그대로)."""
        W, H = self.p["W"], self.p["H"]
        x1, y, sz = _right(els[-1]), els[-1]["y"], els[-1]["size"]
        near = []
        for lid, _, L in self.p["layers"]:
            if lid not in ("text", "math", "unread"):
                continue
            for e in L:
                if e.get("deleted") or any(e is q for q in els):
                    continue
                b = bbox(e, W, H)
                if b[0] >= x1 - 0.3 * sz and b[1] < y - 0.2 * sz < b[3]:
                    near.append((b[0], b[2], e))
        near.sort(key=lambda q: q[0])
        for a, b, e in near:
            if a - x1 > 1.2 * sz:
                break
            if e["type"] == "text":
                e["x"] += dx
            elif e["type"] == "math":
                e["tx"] += dx
            else:
                e["xf"] = _mul((1, 0, 0, 1, dx, 0), e.get("xf") or (1, 0, 0, 1, 0, 0))
            x1 = max(x1, b)

    def cell(self, op):
        """표의 칸 하나의 글을 통째로 바꾼다(빈 칸에도 넣는다). 칸 너비에 맞춰 줄을 바꾸고, 넘치면 60%까지 줄인다."""
        cells = _cells(self.p)
        c = next((c for c in cells if c["table"] == op.get("table") and c["k"] == int(op.get("cell", -1))), None)
        if c is None:
            return False
        look = _cell_look(c, cells)
        if look is None:
            f = next((e for lid, _, els in self.p["layers"] for e in els if e["type"] == "text"), None)
            if f is None:
                return False
            look = (f, "center", "center", 1.35, 0.5 * f["size"])
        e0, h, v, pitch, left = look
        text = op.get("text", "").strip("\n")
        if c["els"]:
            _, old, osrc = _cell_lines(c)
            src = _restyle(old, osrc, text)
        else:
            src = [e0] * len(text)
        x0, y0, x1, y1 = c["box"]
        pad = min(max(3.0, 0.3 * e0["size"]), 0.12 * (x1 - x0))
        lpad = min(max(pad, left), 0.3 * (x1 - x0)) if h == "left" else pad
        w = x1 - x0 - pad - lpad
        k, wish = 1.0, pitch
        while True:
            rows, at = [], 0
            for ptxt in text.split("\n"):
                lead = len(ptxt) - len(ptxt.lstrip())
                core = ptxt.strip()
                rows += _wrap(core, src[at + lead:at + lead + len(core)], w, w, k)
                at += len(ptxt) + 1
            sz = max((e["size"] for _, s in rows for e in s), default=e0["size"]) * k
            free = y1 - y0 - 1.25 * sz              # 줄이 여럿이라 빠듯하면 줄 사이부터 좁힌다
            pitch = min(wish, max(1.12, free / (len(rows) - 1) / sz)) if len(rows) > 1 else wish
            high = (len(rows) - 1) * pitch * sz
            words = [m.span() for m in _re.finditer(r"[^ \n]+", text)]
            long = max((_width(text[a:b], src[a:b], k) for a, b in words if b - a <= 12), default=0.0)   # 짧은 낱말은 쪼개지 말고 줄인다
            if (high <= max(free, 0.0) + 1 and long <= w) or k <= 0.6:
                break
            k = max(0.6, k * 0.95)
        base = 0.5 * (y0 + y1) - 0.5 * (len(rows) - 1) * pitch * sz + 0.34 * sz
        if v == "top" and c["els"]:
            base = min(e["y"] for e in c["els"])
        elif v == "top":
            base = min(base, y0 + pad + 0.8 * sz)
        elif len(rows) == 1 and k == 1.0:           # 한 줄이면 같은 행의 한 줄짜리 칸들과 밑줄을 맞춘다
            same = [q["els"] for q in cells if q is not c and q["els"] and abs(q["box"][1] - y0) < 4 and abs(q["box"][3] - y1) < 4]
            ys = [L[0]["y"] for L in same if max(e["y"] for e in L) - min(e["y"] for e in L) < 0.3 * sz and abs(L[0]["size"] - sz) < 0.15 * sz]
            if c["els"]:
                ys = [e["y"] for e in c["els"]] if len(_line_groups(c["els"])) == 1 else ys
            if ys and abs(float(np.median(ys)) - base) < 0.5 * sz:
                base = float(np.median(ys))
        self.gen = getattr(self, "gen", 0) + 1
        root, news = f"{c['table']}c{c['k']}", []
        for i, (t, s) in enumerate(rows):
            if not t:
                continue
            tw = _width(t, s, k)
            x = x0 + lpad if h == "left" else x1 - pad - tw if h == "right" else 0.5 * (x0 + x1 - tw)
            news += _put_row(t, s, x, base + i * pitch * sz, k)
        for n, q in enumerate(news):
            q["id"] = f"{root}:p{self.gen}.{n + 1}"
        for e in c["els"] + c["more"]:
            e["deleted"] = True
        tl = next((L for L in self.p["layers"] if L[0] == "text"), None)
        if tl is None:
            return False
        tl[2].extend(news)
        blocks = self.p.setdefault("blocks", [])
        mem = {_base(e["id"]) for e in c["els"]}
        B = next((b for b in blocks if root in b["members"] or mem & {_base(m) for m in b["members"]}), None)
        if B is None:       # 비어 있던 칸: 표를 고르거나 옮길 때 함께 가게 글상자를 만들어 둔다
            blocks.append(dict(id="b" + root, members=[root], frame=c["table"], cell=[float(q) for q in c["box"]]))
        elif root not in B["members"]:
            B["members"].append(root)
        self._reindex()
        return True

    def _layer(self, name):
        for L in self.p["layers"]:
            if L[0] == name:
                return L[2]
        new = (name, name, [])
        self.p["layers"].append(new)
        return new[2]

    def fill(self, op):
        import objects
        e = self.get(op["id"])
        if not objects.closed(e):
            return False
        c = op["color"].lstrip("#")
        q = objects.fill_of(e, np.array([int(c[4:6], 16), int(c[2:4], 16), int(c[0:2], 16)], np.uint8))
        if q["id"] in self.index:                   # 이미 칠한 도형: 색만 바꾼다
            old = self.get(q["id"])
            old["bgr"], old["deleted"] = q["bgr"], False
            return True
        li, k, j = self.index[op["id"]]
        els = self.p["layers"][li][2]
        if j is None:
            els.insert(k, q)
        else:
            els[k]["items"].insert(j, q)
        self._reindex()
        return True

    def dup(self, op):
        self.gen = getattr(self, "gen", 0) + 1
        dx, dy, ok = float(op.get("dx", 0)), float(op.get("dy", 0)), False
        ids = [i for i in op.get("ids", []) if i in self.index and not self.get(i).get("deleted")]
        for n, i in enumerate(ids):
            li, k, j = self.index[i]
            e = self.get(i)
            q = {a: (v if a in ("face", "bgr", "alpha") else copy.deepcopy(v)) for a, v in e.items()}
            q["id"] = f"d{self.gen}n{n + 1}"
            q["own"] = self.gen
            for m, it in enumerate(q.get("items") or []):
                it["id"] = f"{q['id']}.{m + 1}"
            par = self.parent(i)
            if par is not None and par.get("xf"):
                q["xf"] = _mul(par["xf"], q.get("xf") or (1, 0, 0, 1, 0, 0))
            els = self.p["layers"][li][2]
            els.append(q)                           # 묶음의 조각도 낱개로 나와 맨 위에 놓인다
            self._reindex()
            ok = self.apply(dict(op="move", id=q["id"], dx=dx, dy=dy)) or ok
        return ok

    def insert(self, op):
        text = (op.get("text") or "").strip("\n")
        T = [e for lid, _, L in self.p["layers"] if lid == "text" for e in L if not e.get("deleted")]
        if not text.strip():
            return False
        size = float(op.get("size") or (np.median([e["size"] for e in T]) if T else 0.016 * self.p["H"]))
        x, y = float(op["x"]), float(op["y"])
        near = min(T, key=lambda e: abs(e["y"] - y) + 0.3 * abs(e["x"] - x) + 40 * abs(e["size"] - size), default=None)
        face = near["face"] if near is not None else S.default_face(self.faces, None, weight=400, kind="sans")
        if face is None:
            return False
        c = (op.get("color") or "#000000").lstrip("#")
        self.gen = getattr(self, "gen", 0) + 1
        L = self._layer("text")
        for k, row in enumerate(text.split("\n")):
            if row.strip():
                L.append(dict(type="text", text=row.strip(), face=face, size=size, x=x, y=y + (0.35 + 1.45 * k) * size, wsp=0.0,
                              bgr=np.array([int(c[4:6], 16), int(c[2:4], 16), int(c[0:2], 16)], np.uint8), score=1.0, lang=None,
                              locl=S.KO_LOCL, edited=True, id=f"n{self.gen}.{k + 1}", ctx=[], alts=[]))
        self._reindex()
        return True

    def shift_below(self, skip, left, right, first, old_last, pitch, dy, bid):
        W, H = self.p["W"], self.p["H"]
        gone = {id(e) for e in skip}
        _, first_top, _ = char_layout(first)
        frame = None
        if bid:
            B = next((b for b in self.p.get("blocks") or [] if b["id"] == bid), None)
            frame = B.get("frame") if B else None
        line_bot = old_last + 0.35 * pitch   # 옛 마지막 줄의 아래
        # 같은 줄 왼쪽에 따로 있는 조각(내어 쓴 문항 번호 "5.")은 제 줄을 따라간다
        T = [e for lid, _, L in self.p["layers"] if lid == "text" for e in L if id(e) not in gone and not e.get("deleted")]
        moved = [e for e in T if e["y"] > old_last + 0.3 * pitch and min(_right(e), right + 20) - max(e["x"], left - 20) >= 0.3 * (_right(e) - e["x"])]
        stray = {id(e) for e in T if e["x"] < left - 20 and any(abs(e["y"] - q["y"]) < 0.3 * e["size"] and 0 < q["x"] - e["x"] < 3.5 * e["size"] for q in moved)}
        for lid, _, L in self.p["layers"]:
            for e in L:
                if id(e) in gone or e.get("deleted"):
                    continue
                if id(e) in stray:
                    e["y"] += dy
                    continue
                b = bbox(e, W, H)
                w = max(1.0, b[2] - b[0])
                ov = min(b[2], right + 20) - max(b[0], left - 20)
                if ov < 0.3 * w and not (e.get("id") == frame):
                    continue
                if e.get("id") == frame and b[1] < first_top and b[3] > old_last:
                    # 테두리 상자: 위는 그대로 두고 아래 변만 dy만큼
                    h = max(1.0, b[3] - b[1])
                    sy = max(0.2, (h + dy) / h)
                    e["xf"] = _mul((1, 0, 0, sy, 0, b[1] * (1 - sy)), e.get("xf") or (1, 0, 0, 1, 0, 0))
                    continue
                if e["type"] == "text":
                    if e["y"] > old_last + 0.3 * pitch:
                        e["y"] += dy
                elif b[1] >= line_bot - 0.2 * pitch:
                    if e["type"] == "math":
                        e["ty"] += dy
                    else:
                        e["xf"] = _mul((1, 0, 0, 1, 0, dy), e.get("xf") or (1, 0, 0, 1, 0, 0))

    def apply(self, op):
        if op.get("op") == "multi":
            # 글상자·테두리째 고치기: 여러 작업을 한 번에(되돌리기도 한 번에). 하나라도 되면 성공으로 친다
            ok = False
            for sub in op.get("ops", []):
                try:
                    ok = self.apply(sub) or ok
                except Exception:
                    pass
            return ok
        if op.get("op") == "para":
            return self.para(op)
        if op.get("op") == "line":
            return self.line(op)
        if op.get("op") == "cell":
            return self.cell(op)
        if op.get("op") in ("dup", "insert"):
            return getattr(self, op["op"])(op)
        id_ = op.get("id")
        if id_ not in self.index:
            return False
        if op["op"] == "fill":
            return self.fill(op)
        if "range" in op and self.get(id_)["type"] == "text" and op["op"] not in ("text",):
            id_ = self.split(id_, *op["range"])
            if id_ is None:
                return False
        el = self.get(id_)
        t = el["type"]
        o = op["op"]
        if o == "totext":
            return self.to_text(id_, op)
        if o == "delete":
            el["deleted"] = True
        elif o == "text":
            if t != "text":
                return False
            if "range" in op:
                a, b = op["range"]
                el["text"] = el["text"][:a] + op["text"] + el["text"][b:]
            else:
                el["text"] = op["text"]
            if not el["text"].strip():
                el["deleted"] = True
            el["edited"] = True
        elif o == "color":
            c = op["color"].lstrip("#")
            bgr = np.array([int(c[4:6], 16), int(c[2:4], 16), int(c[0:2], 16)], np.uint8)
            if t == "group":
                for it in el["items"]:
                    it["bgr"] = bgr
            elif t != "image":
                el["bgr"] = bgr
        elif o == "font":
            if t != "text":
                return False
            if op.get("default"):
                kind = op["default"] if op["default"] in ("sans", "serif", "mono") else None
                f = S.default_face(self.faces, el["face"], kind=kind)
            else:
                f = self.face(op["family"], op.get("weight", 400), op.get("italic", False))
            if f is None:
                return False
            el["face"] = f
            el["fallback"] = bool(op.get("default"))
        elif o == "move":
            dx, dy = float(op["dx"]), float(op["dy"])
            if t == "text":
                el["x"] += dx
                el["y"] += dy
            elif t == "math":
                el["tx"] += dx
                el["ty"] += dy
            else:
                el["xf"] = _mul((1, 0, 0, 1, dx, dy), el.get("xf") or (1, 0, 0, 1, 0, 0))
        elif o == "scale":
            k = float(op["factor"])
            x0, y0, x1, y1 = bbox(el, self.p["W"], self.p["H"])
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            if "cx" in op and "cy" in op:  # 여러 요소를 함께 키울 때는 묶음 전체의 가운데를 기준으로
                cx, cy = float(op["cx"]), float(op["cy"])
            if t == "text":
                el["size"] *= k
                el["wsp"] = el.get("wsp", 0.0) * k
                el["x"] = cx + (el["x"] - cx) * k
                el["y"] = cy + (el["y"] - cy) * k
            elif t == "math":
                el["s"] *= k
                el["tx"] = cx + (el["tx"] - cx) * k
                el["ty"] = cy + (el["ty"] - cy) * k
            else:
                M = (k, 0, 0, k, cx - k * cx, cy - k * cy)
                el["xf"] = _mul(M, el.get("xf") or (1, 0, 0, 1, 0, 0))
        elif o == "latex":
            if t != "math":
                return False
            import math_ocr
            r = math_ocr.latex_svg(op["latex"], 100, el.get("font"))
            if not r:
                return False
            import re
            inner = re.sub(r"^.*?<svg[^>]*>|</svg>\s*$", "", r[0], flags=re.S).replace(' fill="black"', "")
            polys = S._math_shapes(inner)
            if not polys:
                return False
            old = np.vstack(el["polys"])
            new = np.vstack(polys)
            # 왼쪽 위를 맞춘다
            el["tx"] += (old.min(0)[0] - new.min(0)[0]) * el["s"]
            el["ty"] += (old.min(0)[1] - new.min(0)[1]) * el["s"]
            el.update(latex=op["latex"], inner=inner, polys=polys)
        else:
            return False
        return True


_LOADED = {}


def _load(page_dir):
    """elements.pkl 읽기. 글을 치는 동안 같은 쪽을 거듭 읽으므로, 도형의 상자(편집은 xf만 바꾼다)를 미리 재 둔 것을 하나 기억한다."""
    path = os.path.join(page_dir, "elements.pkl")
    st = os.stat(path)
    key = (path, st.st_mtime_ns, st.st_size)
    if key not in _LOADED:
        with open(path, "rb") as f:
            page = pickle.load(f)
        for _, _, els in page["layers"]:
            for el in els:
                for e in el["items"] if el["type"] == "group" else [el]:
                    if e["type"] not in ("text", "math", "image", "group"):
                        try:
                            e["_bb"] = tuple(S.el_bbox(dict(e, xf=None), page["W"], page["H"], pad=0))
                        except Exception:
                            pass
        _LOADED.clear()
        _LOADED[key] = pickle.dumps(page, protocol=4)
    return pickle.loads(_LOADED[key])


def apply_edits(page_dir, edits, faces=None):
    """원본 요소에 작업 목록을 차례로 적용해 result.svg·page.pdf·elements.json을 다시 만든다.
    돌려주는 값: {"applied": n, "failed": [작업 번호…]}"""
    page = _load(page_dir)
    pg = _Page(page, faces or [])
    failed = []
    for i, op in enumerate(edits or []):
        try:
            if not pg.apply(op):
                failed.append(i)
        except Exception:
            failed.append(i)
    layers = [(lid, label, [e for e in els if not e.get("deleted")]) for lid, label, els in page["layers"]]
    for _, _, els in layers:
        for e in els:
            if e["type"] == "group":
                e["items"] = [x for x in e["items"] if not x.get("deleted")]
    svg = os.path.join(page_dir, "result.svg")
    S.write_svg(svg, page["W"], page["H"], page["page_mm"], layers, None, page.get("review"))
    write_index(page_dir, dict(page, layers=layers))
    import svg2pdf
    svg2pdf.svg_to_pdf(svg, os.path.join(page_dir, "page.pdf"), faces or [])
    return {"applied": len(edits or []) - len(failed), "failed": failed}


def text_of(page_dir):
    """쪽의 글자 줄을 위에서 아래로 (id, 글) 목록으로."""
    with open(os.path.join(page_dir, "elements.json"), encoding="utf-8") as f:
        d = json.load(f)
    lines = [it for it in d["items"] if it["kind"] == "text"]
    lines.sort(key=lambda it: (round(it["baseline"] / max(8.0, it["size"] * 0.6)), it["bbox"][0]))
    return [(it["id"], it["text"]) for it in lines]
