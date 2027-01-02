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


OBJ = "\uFFFC"      # 글 속에 글자처럼 놓인 개체(수식·그림) 하나
SUP = 0.62           # 위첨자·아래첨자의 크기(본문의 몫)
_LAYOUTS = {}


def _bgr(c):
    c = c.lstrip("#")
    return np.array([int(c[4:6], 16), int(c[2:4], 16), int(c[0:2], 16)], np.uint8)


def char_layout(el):
    if el["type"] == "obj":
        return [[el["x"], el["x"] + el["w"]]] * len(el["text"]), el["y"] - el["up"], el["y"] + el["down"]
    xs, top, bot = _text_layout(el)
    r = el.get("rise") or 0.0
    return (xs, top - r, bot - r) if r else (xs, top, bot)


def _text_layout(el):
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
    if t in ("text", "obj"):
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


def column(page, y, x0, x1, gone=()):
    """y 아래에서 (x0..x1)과 이어지는 단의 너비 (왼, 오른, 그대로 둘 것의 id).
    가로로 겹치는 것을 따라 넓혀, 한 줄의 선지나 그림의 일부만 밀리지 않게 한다. 옆 단까지 걸친 것(꼬리 선, 쪽 번호 줄)은 움직이지 않는다"""
    W, H = page["W"], page["H"]
    B, stay, again = [], set(), True
    for lid, _, L in page["layers"]:
        for e in L:
            if e.get("deleted") or id(e) in gone:
                continue
            b = bbox(e, W, H)
            if b[1] > 0.93 * H and b[2] - b[0] < 0.2 * W and abs(b[0] + b[2] - W) < 0.16 * W:
                stay.add(id(e))                 # 맨 아래 가운데의 쪽 번호와 그 테두리
            elif b[1] >= y and not (b[3] - b[1] > 0.3 * H and b[2] - b[0] < 0.02 * W):
                B.append((b, id(e)))
    B.sort(key=lambda q: q[0][1])
    while again:
        again = False
        for b, i in B:
            if i in stay or b[0] >= x0 and b[2] <= x1:
                continue
            if min(b[2], x1) - max(b[0], x0) < 0.3 * min(b[2] - b[0] + 1.0, x1 - x0):
                continue
            if b[2] - b[0] > 0.6 * W and any(q[1] < b[1] and (q[0] > x1 or q[2] < x0) for q, k in B if k != i):
                stay.add(i)
                continue
            x0, x1, again = min(x0, b[0]), max(x1, b[2]), True
    return x0, x1, stay


def _objects(page, items):
    import objects
    return objects.annotate(page, items)


def _axes(page, items):
    """그래프의 축(1064): 한 축의 선·화살촉·눈금은 조각으로 골라도 함께 다닌다"""
    import axes
    import objects
    W = page["W"]
    top = [(e["id"], it["bbox"], e) for lid, _, els in page["layers"] if lid in ("shapes", "illustrations", "rules") for e in els
           for it in [next((q for q in items if q["id"] == e["id"]), None)] if it is not None and not e.get("deleted")]
    found = axes.find(page, items, [b for _, b in objects._boxes(top, W)])
    by = {it["id"]: it for it in items}
    for f in found:
        for ids in f["parts"].values():
            if len(ids) > 1 and not any(by[i].get("mates") for i in ids):
                for i in ids:
                    by[i]["mates"] = ids
    return found


def _fmt_of(e):
    """굵게·기울임·밑줄… 켜져 있는 것만(앱의 단추 표시와 모양 복사에 쓴다)"""
    q = dict(bold=e["face"].weight >= 600 or bool(e.get("fb")), ital=bool(e["face"].italic) or bool(e.get("sk")), ul=e.get("ul"), st=e.get("st"),
             hl=e.get("hl"), sup=e.get("sup"), al=e.get("al"), lp=e.get("lp"))
    return {k: v for k, v in q.items() if v}


INDEX = 63      # elements.json에 적는 목록의 판. 묶는 법이 바뀌면 올린다(앱은 낮은 판이면 처음 누를 때 다시 만든다: Editor.INDEX)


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
                          alts=el.get("alts", []), **_fmt_of(el),
                          context=[dict(start=a, end=a + len(new or old), was=old, now=new, options=opts)
                                   for a, b, old, new, opts in el.get("ctx", []) if not el.get("edited")])
            elif el["type"] == "math":
                it.update(latex=el["latex"], color=_hex(el["bgr"]))
            elif el["type"] == "group":
                if el.get("deg"):
                    it["deg"] = round(el["deg"], 2)
                it.update(group=True, color=_hex(el["items"][0].get("bgr")) if el["items"] else None)
                if el.get("ocr") is not None:
                    it["ocr"] = el["ocr"]
                if any(e["type"] == "text" and not e.get("deleted") for e in el["items"]):       # 돌린 글(1066): 앱이 줄마다 고친다
                    it["turned"] = [dict(id=e["id"], text=e["text"]) for e in el["items"] if e["type"] == "text" and not e.get("deleted")]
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
            if el.get("deg") and el["type"] != "group":
                it["deg"] = round(el["deg"], 2)
            items.append(it)
    try:
        held = {r["id"]: o["blk"] for o in inline(page) if o["blk"] for r in o["refs"]}     # 글 속의 수식도 글상자와 함께 다닌다
    except Exception:
        held = {}
    blocks = _blocks_index(page.get("blocks") or [], items, held)
    paras = _paras_index(page)
    more = {}
    for name, fn in (("objs", lambda: _objects(page, items)), ("axes", lambda: _axes(page, items)), ("lines", lambda: _lines_index(page, items)), ("cells", lambda: _cells_index(page)), ("inl", lambda: _inline_index(page)), ("fonts", lambda: _fonts_index(page))):
        try:
            more[name] = fn()
        except Exception as e:   # 줄·칸 목록이 없어도 예전처럼 문단째 고칠 수 있다
            more[name + "_error"] = f"{type(e).__name__}: {str(e)[:80]}"
    try:
        idmap = write_idmap(page_dir, page)
    except Exception:
        idmap = None
    with open(os.path.join(page_dir, "elements.json"), "w", encoding="utf-8") as f:
        f.write(json.dumps(dict(ver=INDEX, W=W, H=H, items=items, blocks=blocks, paras=paras, idmap=idmap, **more), ensure_ascii=False))   # dump보다 dumps가 몇 배 빠르다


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
        if M is not None:          # 돌린 묶음 속의 글: 자르지 않고 그려 아래에서 돌린다
            x0, y0, x1, y1 = int(b[0]) - 2, int(b[1]) - 2, int(math.ceil(b[2])) + 2, int(math.ceil(b[3])) + 2
        if x1 <= x0 or y1 <= y0:
            return None
        a = S.text_alpha(dict(el, y=el["y"] - el["rise"]) if el.get("rise") else el, x0, y0, x1, y1)
        if M is None:
            return x0, y0, a
    if t == "math":
        P = np.vstack(el["polys"]) * el["s"] + (el["tx"], el["ty"])
        x0, y0 = max(0, int(P[:, 0].min()) - 1), max(0, int(P[:, 1].min()) - 1)
        x1, y1 = min(W, int(P[:, 0].max()) + 2), min(H, int(P[:, 1].max()) + 2)
        if x1 <= x0 or y1 <= y0:
            return None
        a = S._math_raster(el["polys"], el["s"], el["tx"] - x0, el["ty"] - y0, x1 - x0, y1 - y0)
        if M is None:
            return x0, y0, a
    if t in ("text", "math"):
        a = np.asarray(a, np.float32)
    elif t == "image":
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
        # 조각 좌표(u,v) → 쪽: x = a(u+x0) + c(v+y0) + e - X0. 화소의 가운데는 0.5씩 안쪽이라 돌릴 때 한 화소가 밀린다(1066)
        A = np.float32([[a0, c0, a0 * x0 + c0 * y0 + e0 - X0 + (a0 + c0 - 1) / 2], [b0, d0, b0 * x0 + d0 * y0 + f0 - Y0 + (b0 + d0 - 1) / 2]])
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
    if el["type"] == "obj":
        return el["x"] + el["w"]
    xs, _, _ = char_layout(el)
    return xs[-1][1] if xs else el["x"]


def _line_groups(els):
    """글자 요소 → 줄(같은 기준선의 조각들) 목록, 위에서 아래로, 줄 안은 왼쪽부터."""
    lines = []
    for e in sorted(els, key=lambda e: (e["y"], e["x"])):
        if lines and (abs(lines[-1][0]["y"] - e["y"]) < 0.35 * max(e["size"], lines[-1][0]["size"]) or _beside_tall(lines[-1], e)):
            lines[-1].append(e)
        else:
            lines.append([e])
    for L in lines:
        L.sort(key=lambda e: e["x"])
    return lines


def _beside_tall(L, e):
    """키 큰 수식(적분·극한) 옆에서는 '2.'와 '의 값은?'의 기준선이 서로 다르다. 그래도 가로로 겹치지 않으면 한 줄이다(1062)"""
    for o in L + [e]:
        if o["type"] != "obj" or o["up"] + o["down"] < 1.9 * o["size"]:
            continue
        rest = [q for q in L + [e] if q is not o]
        if all(o["y"] - o["up"] + 0.2 * o["size"] < q["y"] < o["y"] + o["down"] + 0.35 * q["size"] for q in rest) and \
                all(e["x"] > _right(q) - q["size"] or _right(e) < q["x"] + q["size"] for q in L):
            return True
    return False


def _seq(lines, hard=None):
    """줄(조각 목록)들 → (이은 글, 글자마다 어느 조각에서 왔나). 굵은 낱말 뒤의 조사처럼 틈 없이 붙은 조각은 띄지 않는다.
    hard(앞 줄, 줄)이 참이면 줄 사이를 빈칸 대신 \\n으로 잇는다."""
    out, src, prev = "", [], None
    for L in lines:
        t, s = "", []
        for a, b in zip([None] + L[:-1], L):
            if a is not None and b["x"] - _right(a) > 0.13 * min(a["size"], b["size"]):
                t += " "
                s.append(b if a["type"] == "obj" and b["type"] != "obj" else a)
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


def _gaps(text, src):
    """띄어쓰기마다 [글자 번호, 쪽에서의 너비]: 앱의 글 칸이 쪽에 찍힌 빈칸 너비를 그대로 쓴다(1062, 사용자: "칸 공백도 변하는거 하지 말고")"""
    at, used, box = {}, {}, []
    for c, e in zip(text, src):
        if c == " " or c == "\n":
            box.append(None)
        elif e["type"] == "obj":
            box.append((e["x"], e["x"] + e["w"]))
        else:
            if id(e) not in at:
                at[id(e)] = [q for q, t in zip(char_layout(e)[0], e["text"]) if t != " "]
            k = used.get(id(e), 0)
            used[id(e)] = k + 1
            box.append(at[id(e)][k] if k < len(at[id(e)]) else None)
    out, i, n = [], 0, len(text)
    while i < n:
        if text[i] != " ":
            i += 1
            continue
        j = i
        while j < n and text[j] == " ":
            j += 1
        a, b = box[i - 1] if i else None, box[j] if j < n else None
        if a and b and b[0] >= a[1] - 0.5:                  # 줄이 바뀌는 자리의 빈칸은 그대로 둔다
            out += [[k, round(max(0.0, b[0] - a[1]) / (j - i), 2)] for k in range(i, j)]
        i = j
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
    if e["type"] == "obj":
        n = t.count(OBJ)
        return (n * e["w"] + (len(t) - n) * 0.27 * e["size"]) * k
    return S.t_len(e["face"].pil(e["size"] * k), t, e.get("lang")) if t else 0.0


def _even_sizes(src):
    """줄마다 조금씩 다르게 잰 글자 크기(8% 안)를 한 문단에서는 하나로: 다시 줄바꿈하면 한 줄에 섞여 티가 난다"""
    n = {}
    for e in src:
        if e["type"] != "obj" and not e.get("sup"):
            k = (e["face"].label, round(e["size"], 2))
            n[k] = n.get(k, 0) + 1
    made, out = {}, []
    for e in src:
        if e["type"] != "obj" and not e.get("sup"):
            near = [(c, s) for (f, s), c in n.items() if f == e["face"].label and abs(s / e["size"] - 1) < 0.08]
            s = max(near)[1] if near else e["size"]
            if abs(s - e["size"]) > 0.02:
                if id(e) not in made:
                    made[id(e)] = dict(e, size=s, _of=e.get("_of") or e)
                e = made[id(e)]
        out.append(e)
    return out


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


def _put_row(text, src, x, y, k=1.0, sp=0.0):
    """한 줄을 (x, 기준선 y)부터 놓은 글자 요소들(id 없음). 조각이 바뀌는 곳에서 나눈다. sp: 띄어쓰기마다 더 벌릴 너비(양쪽 맞춤)"""
    out = []
    for t, e in _split_runs(text, src):
        lead = len(t) - len(t.lstrip(" "))
        if t.strip():
            q = dict(e)
            q.update(text=t.strip(), x=float(x + _wid(t[:lead], e, k) + lead * sp), y=float(y), size=e["size"] * k,
                     wsp=float(sp) if " " in t.strip() else 0.0, edited=True, ctx=[], alts=[], deleted=False, _k=k)
            if e.get("rise"):
                q["rise"] = e["rise"] * k
            q.pop("_of", None)
            out.append(q)
        x += _wid(t, e, k) + t.count(" ") * sp
    return out


def _as_text(e):
    """개체 e 옆에 치는 글자의 모양"""
    return dict(type="text", text="", face=e["face"], size=e["size"], x=e["x"], y=e["y"], wsp=0.0, bgr=e["bgr"], score=1.0, lang=None,
                locl=S.KO_LOCL, id=e["id"], ctx=[], alts=[])


def _clean(text, src):
    """개체 자리(OBJ)에는 개체가, 글자에는 글자 모양이 오게 한다. 겹쳐 붙인 개체는 하나만 남긴다."""
    if OBJ not in text and not any(e["type"] == "obj" for e in src):
        return text, list(src)
    base = next((e for e in src if e["type"] != "obj"), None)
    out, s2, seen, last = "", [], set(), None
    for c, e in zip(text, src):
        if c == OBJ:
            if e["type"] != "obj" or e["id"] in seen:
                continue
            seen.add(e["id"])
        elif e["type"] == "obj" and c != "\n":
            if last is None and base is None:
                base = _as_text(e)
            e = last or base
        if e["type"] != "obj":
            last = e
        out += c
        s2.append(e)
    return out, s2


def _extra(L, k=1.0):
    """줄에 든 키 큰 개체 때문에 더 드는 자리(위, 아래)"""
    up = dn = 0.0
    for e in L:
        if e["type"] == "obj":
            up, dn = max(up, e["up"] * k - 1.0 * e["size"]), max(dn, e["down"] * k - 0.32 * e["size"])
    return up, dn


def _word(L):
    """줄에서 글자인 첫 조각(없으면 첫 조각)"""
    return next((e for e in L if e["type"] != "obj"), L[0])


def inline(page):
    """글 속에 글자처럼 놓인 개체들 → 글자 요소처럼 다룰 수 있는 dict(type="obj")들.
    수식은 같은 줄의 글자 옆에 붙어 있으면 저절로, 그림·도형은 '글자처럼 취급'(inl)을 켠 것만. float면 뺀다."""
    W, H = page["W"], page["H"]
    T, units = [], {}
    for lid, _, els in page["layers"]:
        for e in els:
            if e.get("deleted"):
                continue
            if e["type"] == "text":
                T.append(e)
            elif e.get("inl"):
                units.setdefault(e["inl"], []).append(e)
            elif lid == "math" and not e.get("float"):
                units[e["id"]] = [e]
    for lid, _, els in page["layers"]:      # 글자가 딸린 그림: 이름표도 함께 다닌다
        for e in els:
            if e["type"] == "text" and e.get("inl") and not e.get("deleted"):
                units.setdefault(e["inl"], []).append(e)
    if not units:
        return []
    T = [e for e in T if not e.get("inl")]
    ends = [(e["x"], _right(e)) for e in T]
    blk = {}
    for B in page.get("blocks") or []:
        for m in B["members"]:
            blk[_base(m)] = B["id"]
    out, wait = [], []

    def make(key, refs, b, y, a, bid):
        return dict(type="obj", id="@" + key, text=OBJ, x=b[0], y=y, w=b[2] - b[0], up=y - b[1], down=b[3] - y, size=a["size"], face=a["face"], bgr=a["bgr"],
                    refs=refs, blk=bid, pid=refs[0].get("pid"), al=refs[0].get("al"), px=refs[0].get("px"), lp=refs[0].get("lp"))

    for key, refs in units.items():
        bs = [bbox(e, W, H) for e in refs]
        b = (min(q[0] for q in bs), min(q[1] for q in bs), max(q[2] for q in bs), max(q[3] for q in bs))
        forced = refs[0].get("inl")
        y0 = b[1] + refs[0].get("inl_up", 0.0) if forced else None
        best = None
        for e, (l, r) in zip(T, ends):
            if forced:
                if abs(e["y"] - y0) > 0.3 * e["size"]:
                    continue
            elif not (b[1] + 0.25 * (b[3] - b[1]) < e["y"] < b[3] + 0.35 * e["size"]):
                continue
            g = max(l - b[2], b[0] - r)
            if not forced and _re.match(r"\s*\d{1,2}[.)]\s*$", e["text"]):
                g += 0.8 * e["size"]            # 문제 번호보다 뒤에 이어지는 글의 기준선을 따른다
            if -(0.6 if forced else 1.0) * e["size"] < g < 1.6 * e["size"] and (best is None or g < best[0]):
                best = (g, e)
        if best is not None:
            e = best[1]
            out.append(make(key, refs, b, y0 if forced else e["y"], e, blk.get(_base(e["id"]))))
        elif forced:
            near = min(T, key=lambda e: abs(e["y"] - y0) + 0.2 * abs(e["x"] - b[0]), default=None)
            if near is not None:
                out.append(make(key, refs, b, y0, near, blk.get(_base("@" + key)) or blk.get(_base(near["id"]))))
        else:
            wait.append((key, refs, b))
    more = True
    while more and wait:                    # 수식 옆의 수식
        more = False
        for q in list(wait):
            key, refs, b = q
            a = next((o for o in out if b[1] + 0.25 * (b[3] - b[1]) < o["y"] < b[3] + 0.35 * o["size"]
                      and -0.6 * o["size"] < max(o["x"] - b[2], b[0] - _right(o)) < 1.6 * o["size"]), None)
            if a is not None:
                out.append(make(key, refs, b, a["y"], a, a["blk"]))
                wait.remove(q)
                more = True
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
    if e["type"] == "obj":
        return right - _right(prev[-1]) > e["w"] + 0.6 * e["size"]
    word = e["text"].split(" ")[0]
    if not word:
        return False
    f = e["face"].pil(e["size"])
    need = S.t_len(f, " " + word, e.get("lang"))
    return right - _right(prev[-1]) > need + 0.3 * e["size"]


def _paragraphs(els, left=None, right=None):
    """글자 요소들 → 문단(줄 목록)들. left/right: 글상자의 왼쪽·오른쪽 끝(없으면 이 줄들로). right는 줄을 받아 그 줄의 끝을 주는 함수여도 된다."""
    lines = _line_groups(els)
    if not lines:
        return []
    left = min(L[0]["x"] for L in lines) if left is None else left
    right = max(_right(L[-1]) for L in lines) if right is None else right
    gaps = [b[0]["y"] - a[0]["y"] for a, b in zip(lines, lines[1:])]
    pitch = float(np.median(gaps)) if gaps else 1.4 * lines[0][0]["size"]
    paras = [[lines[0]]]
    for prev, L in zip(lines, lines[1:]):
        sz, psz = _word(L)["size"], _word(prev)["size"]
        cur = paras[-1]
        pa, pb = (next((e["pid"] for e in q if e.get("pid")), None) for q in (prev, L))
        gap = L[0]["y"] - prev[0]["y"] - _extra(prev)[1] - _extra(L)[0]
        new = pa != pb if pa and pb else (       # 앱에서 놓은 문단은 표가 있다
            # 들여쓴 첫 줄(앞 줄이 문단의 첫 줄이면 '내어쓰기'의 둘째 줄로 본다)
            (L[0]["x"] > prev[0]["x"] + 0.9 * sz and len(cur) > 1)
            or _ended_short(prev, L, right(prev) if callable(right) else right)                      # 앞 줄이 일부러 끝났다(다음 줄 첫 낱말이 들어갈 자리가 남음)
            or gap > 1.45 * pitch                               # 문단 사이 빈 줄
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
    return out + [o for o in inline(page) if o["blk"] == bid]


def _block_of(page, id_):
    b = _base(id_)
    for B in page.get("blocks") or []:
        if b in {_base(m) for m in B["members"]}:
            return B["id"]
    return None


def _choice_block(page, id_):
    """한 줄에 여럿 놓인 선지 묶음이면 그 글상자. 한 줄에 하나씩인 긴 선지는 보통 문단처럼 줄을 바꾼다"""
    b = _base(id_)
    return next((B for B in page.get("blocks") or [] if (B.get("choices") or 0) > 1 and any(_base(m) == b for m in B["members"])), None)


def _column_end(page, B):
    """글상자 B가 든 단의 오른쪽 끝: 오른쪽의 세로선이나 옆 단 글 앞, 둘러싼 상자의 안쪽"""
    W, H = page["W"], page["H"]
    T = _block_text_els(page, B["id"])
    if not T:
        return page_right(page)
    x0, x1 = min(e["x"] for e in T), max(_right(e) for e in T)
    y0, y1, sz = min(e["y"] - e["size"] for e in T), max(e["y"] for e in T), T[0]["size"]
    lim, mine = page_right(page), {id(e) for e in T}
    for lid, _, L in page["layers"]:
        for e in L:
            if e.get("deleted") or id(e) in mine or lid == "math":
                continue
            b = bbox(e, W, H)
            if b[1] < y1 and b[3] > y0:
                if b[0] >= x1 - 1:
                    lim = min(lim, b[0] - 0.5 * sz)
                elif b[0] < x0 and b[2] > x1 and lid in ("shapes", "rules"):
                    lim = min(lim, b[2] - 0.5 * sz)
    return max(lim, x1)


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
    # 같은 단의 긴 줄 여럿이 나란히 끝나는 자리가 있으면 거기가 글상자의 끝이다(1062, 사용자: "글상자의 끝이 정해져 있는 것으로 보이면 …")
    ends = sorted(q["bbox"][2] for q in items if q["kind"] == "text" and q is not it and x0 - 6 * it["size"] < q["bbox"][0] < lim and q["bbox"][2] <= lim + 1 and
                  q["bbox"][2] - x0 > 0.6 * (lim - x0))
    if len(ends) >= 3 and ends[-1] - ends[-3] < 1.5 * it["size"]:
        lim = min(lim, ends[-1])
    return max(lim, x1)


def _guess(page, u):
    """윤곽으로 남은 줄 u를 글자로 바꾼다면 쓸 (글꼴 얼굴, 크기): 크기가 비슷한 가장 가까운 글자 줄의 것. 없으면 (None, 상자 높이로 잰 크기)"""
    x0, y0, x1, y1 = u["box"]
    t = (u.get("ocr") or "").strip()
    big = bool(_re.search(r"[가-힣\[\](){}A-Zbdfhkl0-9]", t))
    size = (y1 - y0) / (0.92 if _re.search(r"[가-힣]", t) else 0.75 if big else 0.55)
    best = None
    for lid, _, els in page["layers"]:
        if lid == "text":
            for e in els:
                if e["type"] == "text" and not e.get("deleted") and abs(e["size"] / size - 1) < 0.3:
                    d = abs(e["y"] - y1) + 0.3 * max(0.0, e["x"] - x1, x0 - _right(e)) + 40 * abs(e["size"] / size - 1)
                    if best is None or d < best[0]:
                        best = (d, e)
    return (best[1]["face"], best[1]["size"]) if best else (None, size)


def _outline_lines(page):
    """윤곽으로 남았지만 무슨 글인지는 읽은 줄: 눌러서 바로 고칠 수 있게 줄 목록에 넣는다(고치는 순간 글자가 된다)"""
    out = []
    for lid, _, els in page["layers"]:
        if lid != "unread":
            continue
        for u in els:
            t = (u.get("ocr") or "").strip()
            if u.get("deleted") or u["type"] != "group" or "box" not in u or not t or u.get("xf"):
                continue
            face, size = _guess(page, u)
            x0, y0, x1, y1 = u["box"]
            bgr = next((it["bgr"] for it in u["items"] if it.get("bgr") is not None), None)
            out.append(dict(id=u["id"], ids=[u["id"]], text=t, runs=[], outline=True, x=round(x0, 1), x1=round(x1, 1), right=round(x1 + 2 * size, 1),
                            baseline=round(y1 - 0.1 * size, 1), top=round(y0 - 0.1 * size, 1), bottom=round(y1 + 0.1 * size, 1), size=round(size, 2),
                            font=face.label if face is not None else "", color=_hex(bgr) if bgr is not None else "#282828"))
    return out


def _lines_index(page, items):
    """줄마다 {id, ids(왼쪽부터 조각들), text, runs, 자리} — 앱에서 줄을 누르면 그 자리에 커서를 놓고 고친다."""
    by = {it["id"]: it for it in items}
    todo = []
    for lid, _, els in page["layers"]:
        for e in els:
            if e["type"] == "text" and not e.get("deleted"):
                todo.append(e)
    objs = inline(page)
    held = {r["id"] for o in objs for r in o["refs"]}
    todo = [e for e in todo if e["id"] not in held]      # 그림에 딸린 이름표는 그림과 함께 다룬다
    maths = [it["bbox"] for it in items if it["kind"] in ("math", "unread") and it.get("layer") in ("math", "unread") and it["id"] not in held]
    groups = {}
    for e in todo:
        groups.setdefault(by[e["id"]].get("block") or e["id"], []).append(e)
    for o in objs:
        near = min((e for e in todo if abs(e["y"] - o["y"]) < 0.35 * e["size"]), key=lambda e: max(e["x"] - _right(o), o["x"] - _right(e)), default=None)
        k = o["blk"] or near and near["id"]
        if k in groups:
            groups[k].append(o)
    out, edge = [], max((it["bbox"][2] for it in items if it["kind"] == "text"), default=0.0)   # 쪽의 글이 닿는 오른쪽 끝
    opts = {B["id"] for B in page.get("blocks") or [] if B.get("choices")}
    for bid, els in groups.items():
        L_ = _line_groups(els)
        alone = {id(P[0][0]) for P in _paragraphs(els) if len(P) == 1} if len(L_) > 1 else {id(L_[0][0])}   # 한 줄짜리 문단
        right = max(_right(L[-1]) for L in L_)
        for L in L_:
            parts = [[L[0]]]
            for a, b in zip(L, L[1:]):
                r, sz = _right(a), max(a["size"], b["size"])
                cut = b["x"] - r > 2.2 * sz or any(m[0] >= r - 0.3 * sz and m[2] <= b["x"] + 0.3 * sz and m[1] < a["y"] < m[3] + 0.4 * sz for m in maths)
                cut = cut or bid in opts and b["type"] == "text" and _re.match(r"\s*[①-⑳]", b["text"])      # 선지는 하나씩 고친다
                parts.append([b]) if cut else parts[-1].append(b)
            for k, P in enumerate(parts):
                if all(e["type"] == "obj" for e in P):
                    continue
                text, src = _seq([P])
                f, x1 = _word(P), _right(P[-1])
                lay = [char_layout(e) for e in P]
                top, bot = min(q[1] for q in lay), max(q[2] for q in lay)
                mine = {e["id"] for e in P} | {r["id"] for e in P if e["type"] == "obj" for r in e["refs"]}
                lim = max(right, x1) if id(L[0]) not in alone and k == len(parts) - 1 else \
                    _room(dict(top=f["y"] - f["size"], bottom=f["y"], size=f["size"], bbox=[P[0]["x"], 0, x1, 0]), [q for q in items if q["id"] not in mine], page["W"], edge)
                out.append(dict(id=f["id"], ids=[e["id"] for e in P], text=text, runs=_runs(src), gaps=_gaps(text, src), x=round(P[0]["x"], 1), x1=round(x1, 1),
                                right=round(lim + 0.25 * f["size"], 1), baseline=round(f["y"], 1), top=round(top, 1), bottom=round(bot, 1), size=round(f["size"], 2)))
    return out + _outline_lines(page)


def _holders(page):
    """글을 담는 도형 [(요소, 안쪽 상자, 종류)]: 모서리가 뾰족한 네모는 1×1 표(box), 둥근 네모·원·칠한 모양은 도형(shape).
    둘 다 안의 글이 그 도형의 것이다(사용자: "1×1 표로 인식하는게 좋을듯. 도형 자체에도 글 쓴 형태로")"""
    import objects
    W, H = page["W"], page["H"]
    tabs, flat = [], []
    for lid, _, els in page["layers"]:
        if lid not in ("shapes", "illustrations"):
            continue
        for e in els:
            if e.get("deleted"):
                continue
            if e["type"] == "group":
                if isinstance(e.get("table"), dict):
                    tabs.append(bbox(e, W, H))
                    continue
                for it in e["items"]:
                    if not it.get("deleted") and it["type"] in ("rect", "ellipse", "path"):
                        flat.append((it, e.get("xf")))
            elif e["type"] in ("rect", "ellipse", "path"):
                flat.append((e, None))
    out = []
    for e, M in flat:
        if e.get("float_text"):
            continue
        line = objects.role(e) == "line"
        b = bbox(e, W, H)
        if M:
            c = _xf_apply(M, [(b[0], b[1]), (b[2], b[3])])
            b = (min(c[0][0], c[1][0]), min(c[0][1], c[1][1]), max(c[0][0], c[1][0]), max(c[0][1], c[1][1]))
        w, h = b[2] - b[0], b[3] - b[1]
        if w < 0.012 * W or h < 0.009 * W or w * h > 0.6 * W * H:
            continue
        kind = "shape"
        if e["type"] == "rect":
            if e.get("rx", 0) <= 0.06 * min(w, h) and e.get("rx", 0) < 6 and M is None:
                kind = "box"
        elif e["type"] == "ellipse":
            if e.get("angle") and abs(e["angle"]) % 90 > 5:
                continue
            b = (b[0] + 0.12 * w, b[1] + 0.12 * h, b[2] - 0.12 * w, b[3] - 0.12 * h)
        else:
            if line or len(e["subpaths"]) != 1 or objects._thin(e, W):
                continue
            q = _flat_fast(e["subpaths"][0])
            n = np.roll(q, -1, 0)
            area = abs(float((q[:, 0] * n[:, 1] - n[:, 0] * q[:, 1]).sum())) / 2
            bw, bh = np.ptp(q[:, 0]), np.ptp(q[:, 1])
            if area < 0.7 * bw * bh:
                continue
            if area < 0.9 * bw * bh:
                b = (b[0] + 0.1 * w, b[1] + 0.1 * h, b[2] - 0.1 * w, b[3] - 0.1 * h)
        over = next((t for t in tabs if b[0] > t[0] - 6 and b[1] > t[1] - 6 and b[2] < t[2] + 6 and b[3] < t[3] + 6), None)
        if over is not None and not line:       # 표의 칸을 칠한 색
            continue
        out.append((e, tuple(float(v) for v in b), kind, line))
    keep = []
    for q in out:                               # 채우기와 테두리 짝은 테두리 쪽 하나만
        if not q[3] and any(r[3] and r is not q and max(abs(u - v) for u, v in zip(q[1], r[1])) < 8 for r in out):
            continue
        keep.append(q[:3])
    return keep


def _cells(page):
    """글이 들어가는 칸마다 dict(table, k, box, els(글자·글자처럼 놓인 수식), more(못 읽은 글자·손글씨), g(표 묶음이나 도형), kind).
    표의 칸 말고도 1×1 표(글이 든 네모)와 도형이 든다."""
    out = []
    for lid, _, els in page["layers"]:
        for e in els:
            if e["type"] == "group" and isinstance(e.get("table"), dict) and e["table"].get("cells") and not e.get("deleted"):
                for k, c in enumerate(e["table"]["cells"]):
                    if c is None:
                        continue
                    c = tuple(float(v) for v in c[:4])
                    if e.get("xf"):
                        c = tuple(v for p in _xf_apply(e["xf"], [(c[0], c[1]), (c[2], c[3])]) for v in p)
                    out.append(dict(table=e["id"], k=k, box=c, els=[], more=[], g=e, kind="cell", fmt=(e["table"].get("fmt") or {}).get(str(k)) or {}))
    try:
        out += [dict(table=e["id"], k=0, box=b, els=[], more=[], g=e, kind=kind, fmt=e.get("fmt") or {}) for e, b, kind in _holders(page)]
    except Exception:
        pass
    if not out:
        return []
    B = np.array([c["box"] for c in out], np.float64)
    W, H = page["W"], page["H"]
    objs = {r["id"]: o for o in inline(page) for r in o["refs"]}
    done = set()
    for lid, _, els in page["layers"]:
        if lid not in ("text", "math", "unread", "hand", "shapes", "illustrations", "images"):
            continue
        for e in els:
            if e.get("deleted"):
                continue
            o = objs.get(e["id"])
            if o is not None:
                if o["id"] in done:
                    continue
                done.add(o["id"])
                e = o
            elif lid not in ("text", "math", "unread", "hand"):
                continue
            b = bbox(e, W, H)
            cx, cy = 0.5 * (b[0] + b[2]), e["y"] - 0.33 * e["size"] if e["type"] in ("text", "obj") else 0.5 * (b[1] + b[3])
            hit = np.nonzero((B[:, 0] <= cx) & (cx <= B[:, 2]) & (B[:, 1] <= cy) & (cy <= B[:, 3]))[0]
            if o is not None:
                hit = [j for j in hit if out[int(j)]["table"] not in {r["id"] for r in o["refs"]}]
            if len(hit):
                j = min(hit, key=lambda j: (B[j, 2] - B[j, 0]) * (B[j, 3] - B[j, 1]))
                if e["type"] == "text" and out[int(j)]["kind"] != "cell" and _right(e) > B[j, 2] + 0.5 * e["size"]:
                    continue                    # 그림을 지나가는 본문 줄
                out[int(j)]["els" if e["type"] in ("text", "obj") else "more"].append(e)
    for c in out:
        lone = [e for e in c["more"] if e["type"] == "math"]        # 칸에 수식만 있다
        if lone and not c["els"]:
            t = next((e for lid, _, els in page["layers"] for e in els if e["type"] == "text" and not e.get("deleted")), None)
            if t is not None:
                size = min(t["size"], 0.6 * (c["box"][3] - c["box"][1]))
                bs = [bbox(e, W, H) for e in lone]
                y = float(np.median([0.5 * (b[1] + b[3]) for b in bs])) + 0.34 * size
                for e, b in zip(lone, bs):
                    c["els"].append(dict(type="obj", id="@" + e["id"], text=OBJ, x=b[0], y=y, w=b[2] - b[0], up=y - b[1], down=b[3] - y,
                                         size=size, face=t["face"], bgr=t["bgr"], refs=[e], blk=None))
                    c["more"].remove(e)
        c["flow"] = c["kind"] != "cell" and _flow(c)
    return out


def _flow(c):
    """글이 길고 여러 갈래인 상자(<보기>, 지문)는 칸 하나로 고치지 않고 줄·문단으로 고친다"""
    L = _line_groups(c["els"])
    if any(e["type"] in ("math", "unread") for e in c["more"]):
        return True
    if not L or any((e.get("pid") or "").startswith("c") for q in L for e in q):
        return False
    if len(L) > 4 or len(L) > 1 and sum(bool(_BULLET.match(_word(q)["text"] + " ")) for q in L) > 1:
        return True
    return any(b["x"] - _right(a) > 2.5 * max(a["size"], b["size"]) for q in L for a, b in zip(q, q[1:]))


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
        e = max(q["els"], key=lambda e: len(e["text"]) if e["type"] != "obj" else 0)
        if e["type"] == "obj":
            e = _as_text(e)
        l, r = min(R[0]["x"] for R in L) - a0, a1 - max(_right(R[-1]) for R in L)
        near = max(0.10 * (a1 - a0), 0.7 * e["size"])
        h = "center" if abs(l - r) < near else "left" if l < r else "right"
        if h == "center" and min(l, r) < 0.8 * e["size"] and (len(L) > 1 and max(R[0]["x"] for R in L) - min(R[0]["x"] for R in L) < 0.3 * e["size"]):
            h = "left"      # 칸을 꽉 채운 여러 줄: 왼쪽 끝이 나란하면 왼쪽 맞춤
        wide = [_right(R[-1]) - R[0]["x"] for R in L]
        if h == "center" and len(L) > 1 and max(wide) - min(wide) > 1.2 * e["size"] and max(R[0]["x"] for R in L) - min(R[0]["x"] for R in L) < 0.35 * e["size"]:
            h = "left"      # 길이가 다른데 왼쪽 끝이 나란하다
        t, b = L[0][0]["y"] - 0.75 * e["size"] - b0, b1 - L[-1][0]["y"] - 0.1 * e["size"]
        v = "top" if b > 1.2 * e["size"] and t < 0.4 * b else "center"
        g = [q_[0]["y"] - p_[0]["y"] for p_, q_ in zip(L, L[1:])]
        return e, h, v, float(np.median(g)) / e["size"] if g else 1.35, l

    F = c.get("fmt") or {}

    def fix(look):
        e, h, v, pitch, left = look
        if F.get("h") and F["h"] != h:
            h, left = F["h"], 0.5 * e["size"]
        return e, h, F.get("v") or v, F.get("lp") or pitch, left

    if c["els"]:
        return fix(own(c))
    if c["kind"] != "cell":
        return None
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
    h = max(set(hs), key=lambda v: (hs.count(v), v == "center", v == "left"))      # 동점이면 늘 같은 쪽으로(1064)
    return fix((e, h, looks[0][2], looks[0][3], float(np.median([l[4] for l in looks if l[1] == h]))))


def _plain_look(c, page):
    """본보기가 없는 빈 칸·도형: 가장 가까운 글의 모양으로 가운데에"""
    x0, y0, x1, y1 = c["box"]
    T = [e for lid, _, els in page["layers"] if lid == "text" for e in els if e["type"] == "text" and not e.get("deleted")]
    if not T:
        return None
    mid = float(np.median([e["size"] for e in T]))
    e = min(T, key=lambda e: abs(e["y"] - 0.5 * (y0 + y1)) + 0.3 * abs(e["x"] - x0) + 60 * abs(e["size"] - mid))
    e = dict(e, rise=0.0, ul=False, st=False, hl=None)
    if e["size"] > 0.62 * (y1 - y0):
        e["size"] = max(6.0, 0.62 * (y1 - y0))
    F = c.get("fmt") or {}
    return e, F.get("h") or "center", F.get("v") or "center", F.get("lp") or 1.35, 0.5 * e["size"]


def _cells_index(page):
    cells = _cells(page)
    out = []
    for c in cells:
        look = _cell_look(c, cells) or _plain_look(c, page)
        if look is None:
            continue
        _, text, src = _cell_lines(c) if c["els"] else (None, "", [])
        e = look[0]
        out.append(dict(table=c["table"], k=c["k"], box=[round(v, 1) for v in c["box"]], text=text, runs=_runs(src), ids=[q["id"] for q in c["els"]],
                        kind=c["kind"], flow=bool(c.get("flow")), more=[q["id"] for q in c["more"]],
                        math=any(q["type"] in ("math", "unread") for q in c["more"]), look=e["id"], size=round(e["size"], 2), color=_hex(e["bgr"]), font=e["face"].label,
                        align=look[1], valign=look[2], pitch=round(look[3], 3), left=round(max(0.0, look[4]), 1)))
    return out


def _inline_index(page):
    W, H = page["W"], page["H"]
    return {o["id"]: dict(bbox=[round(o["x"], 1), round(o["y"] - o["up"], 1), round(_right(o), 1), round(o["y"] + o["down"], 1)],
                          up=round(o["up"], 1), w=round(o["w"], 1), ids=[r["id"] for r in o["refs"]]) for o in inline(page)}


def _fonts_index(page):
    out = {}
    for lid, _, els in page["layers"]:
        for e in els:
            if e["type"] == "text" and not e.get("deleted"):
                fc = e["face"]
                out.setdefault(fc.label, dict(font_path=getattr(fc, "path", None), font_index=int(getattr(fc, "index", 0) or 0), family=fc.family,
                                              font_var=[float(v) for v in (getattr(fc, "var", None) or [])], weight=fc.weight, italic=bool(fc.italic)))
    return out


def _rest_x(P, left):
    """이어지는 줄의 왼쪽 끝. 줄의 앞머리가 그림이거나 따로 떨어져 있으면 그다음 글자가 줄머리로 보인다.
    그 자리를 따르면 새로 바뀐 줄이 옆으로 밀리므로, 내어쓰기로 보기에 너무 먼 자리는 버린다(1062)"""
    if len(P) < 2:
        return left
    xf, size = P[0][0]["x"], _word(P[0])["size"]
    xs = [L[0]["x"] for L in P[1:]]
    ok = [x for x in xs if x - min(xs + [xf]) < 3.0 * size]
    x = float(np.median(ok)) if ok else xf
    return min(ok, key=lambda v: abs(v - x)) if ok else xf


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
            first = _word(P[0])
            if first["type"] == "obj":
                first = next((e for L in P for e in L if e["type"] != "obj"), first)      # 수식만 놓인 줄도 한 문단이다(1062)
            fc = first["face"]
            gaps = [b[0]["y"] - a[0]["y"] for a, b in zip(P, P[1:])]
            xs = [e for L in P for e in L]
            top = min(char_layout(e)[1] for e in P[0])
            bot = max(char_layout(e)[2] for e in P[-1])
            text, src = _seq(P)
            px = first.get("px")
            out.append(dict(
                id=f"{B['id']}.{k + 1}", block=B["id"], ids=[e["id"] for e in xs], text=text, runs=_runs(src), gaps=_gaps(text, src),
                lines=len(P), x_first=round(px[0] if px else P[0][0]["x"], 1), x_rest=round(px[1] if px else _rest_x(P, left), 1),
                right=round(px[2] if px else right, 1), baseline=round(first["y"], 1), align=first.get("al") or "left",
                pitch=round(float(np.median(gaps)) if gaps else (first.get("lp") or 1.4) * first["size"], 1),
                bbox=[round(min(e["x"] for e in xs), 1), round(top, 1), round(px[2] if px else right, 1), round(bot, 1)],
                size=round(first["size"], 2), family=fc.family, weight=fc.weight, italic=bool(fc.italic),
                color=_hex(first["bgr"]), font_path=getattr(fc, "path", None), font_index=int(getattr(fc, "index", 0) or 0),
                font_var=[float(v) for v in (getattr(fc, "var", None) or [])]))
    return out


def _blocks_index(blocks, items, held={}):
    """글상자(줄 묶음)와 그 테두리 상자. 줄을 범위 편집으로 나눈 조각(t5:3)·글자로 바꾼 줄(u4:t)도 원래 줄의 글상자에 든다.
    각 요소에 block(글상자 id)을, 테두리 상자에는 frame_of(글상자 id 목록)를 적고, 글상자 목록을 돌려준다."""
    base_of = {}
    for B in blocks:
        for m in B["members"]:
            base_of[m] = B["id"]
    by_id = {it["id"]: it for it in items}
    out = []
    for B in blocks:
        mem = [it for it in items if it["kind"] != "part" and (base_of.get(it["id"].split(":")[0]) == B["id"] or held.get(it["id"]) == B["id"])]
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
    def __init__(self, page, faces, page_dir=None):
        self.p, self.faces, self.dir = page, faces, page_dir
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

    def wake(self, id_):
        """윤곽으로 남은 줄이면 글자로 바꾸고 새 id를, 아니면 그대로"""
        if id_ in self.index:
            u = self.get(id_)
            if u["type"] == "group" and "box" in u and "ocr" in u and not u.get("deleted") and self.parent(id_) is None:
                face, size = _guess(self.p, u)
                op = dict(op="totext", size=size)
                if face is not None:
                    op.update(family=face.family, weight=face.weight, italic=face.italic)
                if self.to_text(id_, op):
                    e = self.get(id_ + ":t")
                    e["y"] = u["box"][3] - 0.12 * size
                    wide = S.t_len(e["face"].pil(size), e["text"], None)
                    n = e["text"].count(" ")
                    if n and wide < u["box"][2] - u["box"][0]:      # 원래 너비를 띄어쓰기로 맞춘다
                        e["wsp"] = min(0.5 * size, (u["box"][2] - u["box"][0] - wide) / n)
                    return id_ + ":t"
        return id_

    # ── 글자 모양과 글 속 개체
    def pick(self, ids):
        """글자 요소와 글 속 개체를 id로(지운 것은 뺀다)"""
        want, out = set(ids or []), []
        for i in ids or []:
            if i in self.index:
                e = self.get(i)
                if e.get("type") == "text" and not e.get("deleted") and not any(e is q for q in out):
                    out.append(e)
        if any(str(i).startswith("@") for i in want):
            out += [o for o in inline(self.p) if o["id"] in want]
        return out

    def restyled(self, src, styles, text):
        """글자마다의 조각 src에 [[a, b, {bold, ital, ul, st, hl, color, size, sizek, font, weight, sup}]…]를 입힌 것.
        고른 글꼴에 없는 글자(영문 글꼴의 한글 등)는 원래 글꼴로, 그것도 없으면 옆 글꼴이나 기본 글꼴로 둔다"""
        was, src, made = src, list(src), {}
        for a, b, st in styles or []:
            for i in range(max(0, int(a)), min(len(src), int(b))):
                e = src[i]
                if e["type"] == "obj":
                    continue
                k = (id(e), json.dumps(st, sort_keys=True))
                if k not in made:
                    made[k] = (self.look(e, st), e)     # e를 붙들어 두어야 id가 되쓰이지 않는다
                src[i] = made[k][0]
        near, swap = [], {}
        for i, ch in enumerate(text[:len(src)] if not getattr(self, "legacy", False) else ""):
            e = src[i]
            if e["type"] == "obj" or ch.isspace() or ch == OBJ or not ch.isprintable():
                continue
            if e["face"].supports(ch):
                if not any(e["face"] is f for f in near):
                    near.append(e["face"])
                continue
            d = S.default_face(self.faces, e["face"])
            f = next((f for f in [was[i].get("face")] + near + [d] if f is not None and f.supports(ch)), None)
            if f is not None:
                k = (id(e), id(f))
                if k not in swap:
                    swap[k] = dict(e, face=f, _of=e.get("_of") or e)
                src[i] = swap[k]
        return src

    def look(self, e, st):
        q = dict(e, _of=e.get("_of") or e)
        f = q["face"]
        if st.get("font") or "weight" in st:
            n = self.face(st.get("font") or f.family, st.get("weight", f.weight), f.italic)
            if n is not None:
                q["face"] = f = n
                q["fallback"] = False
        if "bold" in st:
            q["fb"] = False
            if bool(st["bold"]) != (f.weight >= 600):
                n = self.face(f.family, 700 if st["bold"] else 400, f.italic)
                if n is not None and n.family == f.family and (n.weight >= 600) == bool(st["bold"]):
                    q["face"] = f = n
                else:
                    q["fb"] = bool(st["bold"])          # 굵은 글꼴이 없으면 테두리를 덧그려 굵게
        if "ital" in st:
            q["sk"] = False
            if bool(st["ital"]) != bool(f.italic):
                n = self.face(f.family, f.weight, bool(st["ital"]))
                if n is not None and n.family == f.family and bool(n.italic) == bool(st["ital"]):
                    q["face"] = n
                else:
                    q["sk"] = bool(st["ital"])          # 기울인 글꼴이 없으면(한글) 비스듬히 그린다
        for k in ("ul", "st"):
            if k in st:
                q[k] = bool(st[k])
        if "hl" in st:
            q["hl"] = st["hl"] or None
        if st.get("color"):
            q["bgr"] = _bgr(st["color"])
        big = q["size"] / SUP if q.get("sup") else q["size"]
        if st.get("size"):
            big = float(st["size"])
        if st.get("sizek"):
            big *= float(st["sizek"])
        if "sup" in st:
            q["sup"] = int(st["sup"] or 0)
        q["size"] = big * SUP if q.get("sup") else big
        q["rise"] = {1: 0.36, -1: -0.14}.get(q.get("sup") or 0, 0.0) * big
        return q

    def seat(self, q, e, scale=1.0):
        """글 속 개체 q(새 자리)의 진짜 요소들을 옮기고, 거기 놓였다고 적는다. e: 옮기기 전의 개체"""
        for r in q["refs"]:
            if abs(scale - 1) > 1e-3:
                self.apply(dict(op="scale", id=r["id"], factor=scale, cx=e["x"], cy=e["y"]))
            self.apply(dict(op="move", id=r["id"], dx=q["x"] - e["x"], dy=q["y"] - e["y"]))
            r["inl"] = q["id"][1:]
            r["inl_up"] = q["up"] * scale
            r.pop("float", None)
            for k in ("pid", "al", "px", "lp"):
                r[k] = q.get(k)

    def drop(self, els):
        for e in els:
            if e["type"] == "obj":
                for r in e["refs"]:
                    r["deleted"] = True
            else:
                e["deleted"] = True

    def settle(self, news, els, root):
        """새로 놓은 줄(news)을 쪽에 넣고 옛것(els)을 지운다. 글 속 개체는 새로 만들지 않고 자리만 옮긴다"""
        kept = {q["id"] for q in news if q["type"] == "obj"}
        old = {e["id"]: e for e in els if e["type"] == "obj"}
        self.drop([e for e in els if e["id"] not in kept])
        out = []
        for q in news:
            if q["type"] == "obj":
                src = old.get(q["id"]) or q.get("_from") or q
                self.seat(q, src, q.get("_k", 1.0))
            else:
                q["id"] = f"{root}:p{self.gen}.{len(out) + 1}"
                out.append(q)
        return out

    def para(self, op):
        """워드처럼 문단 고치기: 줄들(ids)을 지우고 새 글을 같은 글꼴·크기로 글상자 너비에 맞춰 다시 줄바꿈해 놓는다.
        \n은 문단 나눔(문단 첫 줄 들여쓰기·문단 사이 간격은 원래 것을 따른다). 줄 수가 바뀌면 같은 글상자의 아래 요소를 옮긴다.
        styles: 새 글의 글자 범위마다의 모양, fmt: 문단 모양 {align, pitch(글자 크기의 배수), indent(첫 줄), left(통째로 민 만큼)}"""
        els = op.get("_els") or self.pick(op.get("ids"))
        words = [e for e in els if e["type"] != "obj"]
        if not words:
            return False
        if _choice_block(self.p, words[0]["id"]) and not op.get("fmt"):
            done = self.options(op, els)
            if done is not None:
                return done
        bid = _block_of(self.p, words[0]["id"])
        blk = _block_text_els(self.p, bid) if bid else list(els)
        blines = _line_groups(blk)
        left = min(L[0]["x"] for L in blines)
        right = max(_right(L[-1]) for L in blines)
        Bk = next((b for b in self.p.get("blocks") or [] if b["id"] == bid), None) if bid else None
        if Bk is not None and Bk.get("cell"):   # 표의 칸: 칸 너비(안쪽 여백만큼 뺀)까지 쓴다
            right = max(right, Bk["cell"][2] - max(3.0, 0.35 * _word(blines[0])["size"]))
        elif op.get("right"):   # 한 줄짜리 문단: 앱이 알려 준 빈자리까지
            right = max(right, float(op["right"]))
        paras = _paragraphs(els, left, right)
        flow = op.get("_flow")
        if flow:
            paras = [_line_groups(els)]
        lines = [L for P in paras for L in P]
        first = _word(lines[0])

        def gap(a, b):
            return b[0]["y"] - a[0]["y"] - _extra(a)[1] - _extra(b)[0]
        in_gaps = [gap(a, b) for P in paras for a, b in zip(P, P[1:])]
        all_gaps = [gap(a, b) for a, b in zip(blines, blines[1:])]
        size = float(np.median([_word(L)["size"] for L in lines]))
        pitch = float(np.median(in_gaps or [g for g in all_gaps if g < 2.2 * size] or [1.4 * size]))
        p_gaps = [gap(a[-1], b[0]) - pitch for a, b in zip(paras, paras[1:])]
        pgap = max(0.0, float(np.median(p_gaps))) if p_gaps else 0.0
        F = op.get("fmt") or {}
        # 문단마다의 모양: 새 문단은 그 첫 글자가 온 문단의 것을 물려받는다
        looks, home = [], {}
        for n, P in enumerate(paras):
            e = next((e for L in P for e in L if e.get("px")), None)
            xf, xr, rr = e["px"] if e else (P[0][0]["x"], _rest_x(P, left) if len(P) > 1 else (left if len(paras) == 1 else P[0][0]["x"]), right)
            al = next((e["al"] for L in P for e in L if e.get("al")), "left")
            if al in ("center", "right") and e is None:
                xf = xr = left
            if F.get("align"):
                if al in ("center", "right") or F["align"] in ("center", "right"):
                    xf = xr = min(left, xf)
                al = F["align"]
            if "indent" in F:
                xf = xr + float(F["indent"])
            if F.get("left"):
                d = max(float(F["left"]), 4.0 - min(xf, xr))
                xf, xr = min(xf + d, rr - 3 * size), min(xr + d, rr - 3 * size)
            looks.append((xf, xr, rr, al, F.get("pitch") or next((e["lp"] for L in P for e in L if e.get("lp")), None)))
            if flow:
                looks[-1] = flow["look"]
            for L in P:
                for e in L:
                    home[id(e)] = n
        old_last = lines[-1][0]["y"] + _extra(lines[-1])[1]
        # 옛 글과 견주어 글자마다 어느 조각의 모양을 쓸지 정한다: 굵은 낱말·색 글씨가 문단을 고쳐도 남는다
        old, osrc = "", []
        for P in paras:
            t_, s_ = _seq(P)
            if old:
                old += "\n"
                osrc.append(osrc[-1])
            old += t_
            osrc += s_
        text = op.get("text", old)
        src = op.get("_src") or _restyle(old, osrc, text)
        src = self.restyled(_even_sizes(src), op.get("styles"), text)
        text, src = _clean(text, src)
        if not flow and not F and op.get("_src") is None:
            sub = self.flow(op, text, src, old, paras, looks, pitch)
            if sub is not None:
                return sub if isinstance(sub, bool) else self.para(sub)
        self.gen = getattr(self, "gen", 0) + 1
        news, y, at, prev, n = [], lines[0][0]["y"] - _extra(lines[0])[0], 0, None, 0
        for pi, ptxt in enumerate(text.split("\n")):
            if ptxt and at < len(src):
                n = home.get(id(src[at].get("_of") or src[at]), home.get(id(src[at]), n))
            xf, xr, rr, al, lp = looks[n]
            pt = lp * size if lp else pitch
            if pi > 0:
                y += pt + pgap
            lead = len(ptxt) - len(ptxt.lstrip())
            core = ptxt.strip()
            cs = src[at + lead:at + lead + len(core)]
            no = _re.match(r"\d{1,2}[.)] +", core)          # '7.  함수': 번호 뒤의 간격은 원래대로 둔다(이어지는 줄과 왼쪽 끝이 나란하다)
            wide = 0.0
            if no and n < len(paras) and al == "left" and (not flow or flow["head"]):
                A = [e for e in paras[n][0] if e["text"].strip()]
                if len(A) > 1 and A[0]["text"].strip() == no.group().strip():
                    wide = A[1]["x"] - A[0]["x"] - _width(core[:no.end()], cs[:no.end()])
                    wide = wide if 0 < wide < 2 * size else 0.0
            over = flow["over"] if flow else 0.0
            rows = _wrap(core, cs, rr + over + 0.5 - xf - wide, rr + over + 0.5 - xr)
            at += len(ptxt) + 1
            for ri, (row, rs) in enumerate(rows):
                if ri > 0:
                    y += pt
                if not row:
                    prev = None
                    continue
                up, dn = _extra(rs)
                y += up + (prev or 0.0)
                prev = dn
                x, free = (xf if ri == 0 else xr), 0.0
                room = rr - x - _width(row, rs)
                if al == "center":
                    x += max(0.0, room / 2)
                elif al == "right":
                    x += max(0.0, room)
                elif al == "both" and ri < len(rows) - 1 and row.count(" "):
                    free = max(0.0, room) / row.count(" ")
                    free = free if free < 1.6 * size else 0.0
                if flow and row.count(" "):       # 고친 줄도 이 문단의 다른 줄과 같은 띄어쓰기 너비로(양쪽을 맞춘 문단이면 끝까지)
                    k_ = row.count(" ") - (1 if ri == 0 and wide else 0)
                    room = (rr - x - _width(row, rs) - (wide if ri == 0 else 0.0)) / max(1, k_)
                    last = ri == len(rows) - 1 and flow["tail"]
                    free = room if flow["just"] and not last and room < (0.8 if flow["both"] else 0.3) * size else min(flow["sp"], room)
                if ri == 0 and wide:
                    k = no.end()
                    laid = _put_row(row[:k].rstrip(), rs[:len(row[:k].rstrip())], x, y) + _put_row(row[k:], rs[k:], x + _width(row[:k], rs[:k]) + wide, y, sp=free)
                else:
                    laid = _put_row(row, rs, x, y, sp=free)
                for q in laid:
                    q.update(pid=f"p{self.gen}.{pi}", al=al if al != "left" or F.get("align") else None, px=[xf, xr, rr], lp=lp)
                    if flow:
                        q.update(pid=flow["pid"], px=flow["px"], lp=None if flow["pid"] is None else lp)
                    news.append(q)
        new_last = y + (prev or 0.0)
        # 옛 줄 지우고 새 줄 넣기(첫 줄 자리에)
        li, k0, _ = self.index[first["id"]]
        layer = self.p["layers"][li][2]
        put = self.settle(news, els, _base(first["id"]))
        layer[k0 + 1:k0 + 1] = put
        if Bk is not None:
            Bk["members"] += [i for i in {_base(q["id"]) for q in news} if i not in Bk["members"]]
        # 워드처럼: 줄 수가 바뀐 만큼 같은 단(가로로 겹치는 범위)에서 문단 아래에 있는 것을 모두 밀고 당긴다.
        # 글상자를 둘러싼 테두리 상자는 아래 변만 늘이고 줄인다.
        dy = new_last - old_last
        if abs(dy) > 0.5 and not (Bk is not None and Bk.get("cell")):   # 표의 칸이 길어져도 아래 행을 밀지 않는다
            self.shift_below(els + news, left, right, lines[0][0], old_last, pitch, dy, bid)
        self._reindex()
        return True

    def line(self, op):
        """한 줄을 그 자리에서 고친다. 바뀌지 않은 조각은 한 치도 안 움직이고, 고친 곳 오른쪽의 조각만 늘어난 만큼 민다."""
        ids = [self.wake(i) for i in op.get("ids") or []]
        if len(ids) == 1 and ids[0] != op["ids"][0] and op.get("text") is not None:
            op = dict(op, ids=ids)
        els = sorted(self.pick(ids), key=lambda e: e["x"])
        if not els:
            return False
        new = op.get("text", "")
        old, osrc = _seq([els])
        styles, fmt = op.get("styles") or [], op.get("fmt") or {}
        if new == old and not styles and not fmt:
            return True
        if not new.strip():
            self.drop(els)
            return True
        words = [e for e in els if e["type"] != "obj"]
        runs = None
        if "\n" not in new and not fmt and words:
            src = self.restyled(_restyle(old, osrc, new), styles, new)
            n = len(new.rstrip())
            runs = _split_runs(*_clean(new[:n], src[:n]))
        if runs is not None:
            order = {id(e): k for k, e in enumerate(els)}
            x, prev, news, seen, tail, tail_w = els[0]["x"], None, [], set(), False, 0.0
            for t, e in runs:
                core, lead = t.strip(), len(t) - len(t.lstrip(" "))
                o = e.get("_of") or e
                if prev is not None and order.get(id(o), -9) == order.get(id(prev), -9) + 1 and (lead > 0 or tail) == (o["x"] - _right(prev) > 0.13 * min(o["size"], prev["size"])):
                    x += o["x"] - _right(prev)      # 이웃 조각과의 틈은 원래대로
                else:
                    x += tail_w + _wid(" " * lead, e) if prev is not None else 0.0
                tail, tail_w = t.endswith(" "), _wid(" " * (len(t) - len(t.rstrip(" "))), e)
                if core:
                    q = dict(e)
                    q.pop("_of", None)
                    q.update(text=core, x=float(x), deleted=False)
                    if core != e["text"] or e is not o:
                        q.update(edited=True, ctx=[], alts=[])
                    if q["type"] != "obj" and (id(o) in seen or id(o) not in order):
                        self.gen = getattr(self, "gen", 0) + 1
                        q["id"] = f"{_base(e['id'])}:l{self.gen}"
                    seen.add(id(o))
                    news.append(q)
                    x = _right(q)
                    prev = o
            lim = float(op.get("right") or 0) or page_right(self.p)
            opt = _choice_block(self.p, words[0]["id"])
            if x <= max(lim, _right(els[-1])) + 0.5 or op.get("fit") == "keep" or opt:
                dx = x - _right(els[-1])
                li, k0, _ = self.index[words[0]["id"]]
                layer = self.p["layers"][li][2]
                bid = _block_of(self.p, words[0]["id"])
                if bid and abs(dx) > 0.5 and not opt:           # 같은 줄 오른쪽에 바로 이어진 수식·조각
                    self.push_right(els, dx, bid)
                was = {e["id"]: e for e in els if e["type"] == "obj"}
                keep = {q["id"] for q in news}
                self.drop([e for e in els if e["type"] != "obj" or e["id"] not in keep])
                for q in news:
                    if q["type"] == "obj" and abs(q["x"] - was[q["id"]]["x"]) > 0.05:
                        self.seat(q, was[q["id"]])
                layer[:] = [e for e in layer if e["id"] not in keep]
                at = min(k0, len(layer))
                layer[at:at] = [q for q in news if q["type"] != "obj"]
                self._reindex()
                if opt and abs(dx) > 0.5:           # 선지: 가장 긴 것이 들어가게 다섯의 간격을 똑같이 다시
                    import questions
                    questions.respace(self.p, opt["id"], _column_end(self.p, opt))
                return True
        if not words:
            return False
        # 넘치거나 줄을 바꿨거나 문단 모양을 바꿨다 → 이 줄이 든 문단째 다시 놓는다
        bid = _block_of(self.p, words[0]["id"])
        mine = {e["id"] for e in els}
        P = None
        if bid:
            P = next((P for P in _paragraphs(_block_text_els(self.p, bid)) if any(e["id"] in mine for L in P for e in L)), None)
        if P is None:
            P = [els]
        t, s = _seq(P)
        k = [i for i, e in enumerate(s) if e["id"] in mine]
        a, b = k[0], k[-1] + 1
        while a > 0 and t[a - 1] != " " and s[a - 1]["id"] in mine:
            a -= 1
        if b < len(t) and t[b - 1] == " ":
            b -= 1
        lead = len(new) - len(new.lstrip(" "))
        moved = [[max(a, u - lead + a), max(a, v - lead + a), st] for u, v, st in styles]
        return self.para(dict(op="para", ids=[e["id"] for L in P for e in L], text=t[:a] + new.strip(" ") + t[b:], right=op.get("right"), styles=moved, fmt=fmt))

    def flow(self, op, text, src, old, paras, looks, pitch):
        """한 문단만 고쳤으면 고친 줄부터만 다시 흘린다: 앞줄은 그대로, 뒤는 줄이 옛 자리에서 다시 맞아떨어지면 거기서 멈춘다.
        (문단을 통째로 다시 놓으면 고치지 않은 줄의 띄어쓰기까지 바뀐다). 돌려주는 값: 줄인 작업, 할 일이 없으면 True, 맡을 수 없으면 None"""
        new, was = text.split("\n"), [_seq(P) for P in paras]
        if len(new) != len(was) or "\n".join(t for t, _ in was) != old or "".join(op.get("text", old).split()) != "".join(text.split()):
            return None
        st = op.get("styles") or []
        hit = [i for i, (a, (b, _)) in enumerate(zip(new, was)) if a != b]
        if st:
            off, at = 0, set()
            for i, t in enumerate(new):
                at |= {i for a, b, *_ in st if a < off + len(t) and b > off}
                off += len(t) + 1
            hit = sorted(set(hit) | at)
        if not hit:
            return True
        if len(hit) > 1 or text != op.get("text", old):
            return None
        i = hit[0]
        P, (To, So), t = paras[i], was[i], new[i]
        a_ = sum(len(q) + 1 for q in new[:i])
        ns = src[a_:a_ + len(t)]
        if len(P) < 2 or not t.strip() or t != t.strip() or not To:
            return None
        c = 0
        while c < min(len(To), len(t)) and To[c] == t[c]:
            c += 1
        d = 0
        while d < min(len(To), len(t)) - c and To[-1 - d] == t[-1 - d]:
            d += 1
        for a, b, *_ in st:
            if a < a_ + len(t) and b > a_:
                c, d = min(c, max(0, a - a_)), min(d, max(0, a_ + len(t) - b))
        no = {id(e): k for k, L in enumerate(P) for e in L}
        line = [no[id(e)] for e in So]
        start = [line.index(k) for k in range(len(P))]
        li = line[min(c, len(To) - 1)]
        word = To.find(" ", start[li])
        if li and (c <= (len(To) if word < 0 else word) or start[li] > c):        # 첫 낱말이 바뀌면 앞줄에 들어갈 수도 있다
            li -= 1
        xf, xr, rr, al, lp = looks[i]
        size = float(np.median([_word(L)["size"] for L in P]))
        nat = []
        for k, L in enumerate(P):
            q, qs = _seq([L])
            sp, w = q.count(" "), _right(L[-1]) - L[0]["x"]
            nat.append((_width(q, qs) - w, sp, _right(L[-1])))
        over = min(max([0.0] + [q[0] for q in nat]), 0.04 * (rr - xr))
        sp = [-q[0] / q[1] for k, q in enumerate(nat) if q[1] > 1 and not (k == 0 and _re.match(r"\d{1,2}[.)]\s", To))] or [0.0]
        sp = float(np.clip(np.median(sp), -0.1 * size, 0.4 * size))
        just = al == "both" or al == "left" and all(abs(rr - q[2]) < 0.6 * size for q in nat[:-1])
        a0 = start[li]
        rows = _wrap(t[a0:], ns[a0:], rr + over + 0.5 - (xf if li == 0 else xr), rr + over + 0.5 - xr)
        while len(rows) > 1 and li + 1 < len(P) and start[li + 1] <= c and rows[0][0] == _seq([P[li]])[0]:       # 그대로인 앞줄은 빈칸 너비까지 그대로 둔다
            li, rows = li + 1, rows[1:]
            a0 = start[li]
        pos, j, cut = a0, len(P), len(t)
        for k, (row, _) in enumerate(rows):
            s = t.index(row, pos)
            if k and s >= len(t) - d and s - (len(t) - len(To)) in start[li + 1:]:
                j, cut = start.index(s - (len(t) - len(To))), s
                break
            pos = s + len(row)
        body = t[a0:cut].rstrip()
        e0 = next((e for L in P for e in L if e.get("pid")), None)
        return dict(op="para", text=body, _src=ns[a0:a0 + len(body)], _els=[e for L in P[li:j] for e in L], right=op.get("right"),
                    _flow=dict(look=(xf if li == 0 else xr, xr, rr, al if al != "both" else "left", lp or pitch / size), head=li == 0, over=over, sp=sp, just=just, both=al == "both",
                               tail=j == len(P), pid=e0["pid"] if e0 else None, px=e0.get("px") if e0 else None))

    def options(self, op, els):
        """선지 묶음을 통째로 고친 글('① 1 ② 2 …')을 선지마다 나누어 제자리에서 고친다. 번호 수가 달라졌으면 None(보통 문단으로)"""
        import questions
        cut = lambda t: [q.strip() for q in _re.split(r"(?=[①-⑳])", t.replace("\n", " ")) if q.strip()]
        text = op.get("text")
        bid = _block_of(self.p, next(e for e in els if e["type"] != "obj")["id"])
        items = [i for rows in questions.choice_rows(self.p, bid) for r in rows for i in r]
        if text is None or op.get("styles") or not items:
            return None
        new, now = cut(text), [_seq([i.els])[0] for i in items]
        if len(new) != len(now) or any(a[:1] != b[:1] for a, b in zip(new, now)):
            return None
        ok = True
        for i, a, b in zip(items, new, now):
            if a != b:
                ok = self.line(dict(op="line", ids=[e["id"] for e in i.els], text=a)) and ok
        return ok

    def around(self, o):
        """글 속의 개체 o가 든 문단(줄 목록)과 칸. 개체의 폭을 바꾸기 전에 물어야 한다(바꾼 뒤에는 옆 글과 떨어지거나 겹쳐 못 찾는다)"""
        c = next((c for c in _cells(self.p) if not c["flow"] and any(e["id"] == o["id"] for e in c["els"])), None)
        if c is not None:
            return _line_groups(c["els"]), True
        bid = o["blk"] or _block_of(self.p, o["id"])
        P = next((P for P in _paragraphs(_block_text_els(self.p, bid)) if any(e["id"] == o["id"] for L in P for e in L)), None) if bid else None
        return P, False

    def refit(self, o, b, P, cell):
        """글 속의 수식 o가 상자 b로 바뀌었다: 같은 줄의 뒤에 오는 것을 밀고(당기고), 글상자를 넘치면 문단째 다시 앉힌다"""
        edge = o["x"] + o["w"]
        dx = b[2] - edge
        q = dict(o, x=b[0], w=b[2] - b[0], up=o["y"] - b[1], down=b[3] - o["y"])
        self.seat(q, dict(q))
        L = next((L for L in P or [] if any(e["id"] == o["id"] for e in L)), None)
        row = [e for e in L or [] if e["id"] != o["id"] and e["x"] > edge - 0.35 * o["size"]]
        if not row or abs(dx) < 0.5:
            return
        lim = max(_right(e) for R in P for e in R)
        if max(_right(e) for e in row) + dx > (lim + 0.5 if len(P) > 1 or cell else page_right(self.p)) and dx > 0 and not cell:
            fresh = [[q if e["id"] == o["id"] else e for e in R] for R in P]
            t, s = _seq(fresh)
            if self.para(dict(op="para", _els=[e for R in fresh for e in R], text=t, _src=s)):
                return
        for e in row:
            if e["type"] == "obj":
                self.seat(dict(e, x=e["x"] + dx), e)
            else:
                e["x"] += dx

    def push_right(self, els, dx, bid):
        """줄이 dx만큼 길어졌을 때, 바로 오른쪽에 이어진 같은 글상자 줄의 수식·글자를 민다(멀리 떨어진 것은 그대로)."""
        W, H = self.p["W"], self.p["H"]
        x1, y, sz = _right(els[-1]), els[-1]["y"], els[-1]["size"]
        near, held = [], {id(r) for q in els if q["type"] == "obj" for r in q["refs"]}
        for lid, _, L in self.p["layers"]:
            if lid not in ("text", "math", "unread"):
                continue
            for e in L:
                if e.get("deleted") or any(e is q for q in els) or id(e) in held:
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
        """칸(표의 칸, 1×1 표, 도형) 하나의 글을 통째로 바꾼다(빈 칸에도 넣는다). 칸 너비에 맞춰 줄을 바꾸고, 높이가 모자라면
        표의 칸은 그 행을 늘이고(아래 것을 민다) 도형은 글을 60%까지 줄인다. fmt: {align, valign, pitch}는 그 칸에 적어 둔다"""
        cells = _cells(self.p)
        c = next((c for c in cells if c["table"] == op.get("table") and c["k"] == int(op.get("cell", -1))), None)
        if c is None:
            return False
        F = {{"align": "h", "valign": "v", "pitch": "lp"}.get(k, k): v for k, v in (op.get("fmt") or {}).items()}
        if F:
            c["fmt"] = dict(c.get("fmt") or {}, **F)
            if c["kind"] == "cell":
                c["g"]["table"].setdefault("fmt", {})[str(c["k"])] = c["fmt"]
            else:
                c["g"]["fmt"] = c["fmt"]
        look = _cell_look(c, cells) or _plain_look(c, self.p)
        if look is None:
            f = S.default_face(self.faces, None, weight=400, kind="sans")
            if f is None:
                return False
            look = (_as_text(dict(face=f, size=0.0145 * self.p["H"], x=0.0, y=0.0, bgr=np.zeros(3, np.uint8), id="new")), "center", "center", 1.35, 0.0)
        e0, h, v, pitch, left = look
        x0, y0, x1, y1 = c["box"]
        old = None
        if c["els"]:
            _, old, osrc = op.get("_old") or _cell_lines(c)
        text = op["text"].strip("\n") if op.get("text") is not None else old or ""
        src = _restyle(old, osrc, text) if old else [e0] * len(text)
        src = self.restyled(src, op.get("styles"), text)
        text, src = _clean(text, src)
        pad = min(max(3.0, 0.3 * e0["size"]), 0.12 * (x1 - x0))
        lpad = min(max(pad, left), 0.3 * (x1 - x0)) if h in ("left", "both") else pad
        w = x1 - x0 - pad - lpad
        grow = c["kind"] in ("cell", "box") and op.get("fit") != "keep"
        k, wish = 1.0, pitch
        while True:
            rows, at, ends = [], 0, set()
            for ptxt in text.split("\n"):
                lead = len(ptxt) - len(ptxt.lstrip())
                core = ptxt.strip()
                rows += _wrap(core, src[at + lead:at + lead + len(core)], w, w, k)
                ends.add(len(rows) - 1)
                at += len(ptxt) + 1
            sz = max((e["size"] for _, s in rows for e in s if e["type"] != "obj"), default=e0["size"]) * k
            tall = [_extra(s, k) if s else (0.0, 0.0) for _, s in rows]
            more = sum(a + b for a, b in tall)
            free = y1 - y0 - 1.25 * sz - more       # 줄이 여럿이라 빠듯하면 줄 사이부터 좁힌다
            pitch = min(wish, max(1.12, free / (len(rows) - 1) / sz)) if len(rows) > 1 and not grow and not c["fmt"].get("lp") else wish
            high = (len(rows) - 1) * pitch * sz
            words = [m.span() for m in _re.finditer(r"[^ \n]+", text)]
            long = max((_width(text[a:b], src[a:b], k) for a, b in words if b - a <= 12), default=0.0)   # 짧은 낱말은 쪼개지 말고 줄인다
            if (high <= max(free, 0.0) + 1 and long <= w) or k <= 0.6 or (grow and long <= w):
                break
            k = max(0.6, k * 0.95)
        if grow and (high > max(free, 0.0) + 1 or y1 - y0 < 1.12 * sz):      # 한글처럼: 넘치면 행이 늘어난다
            import hwp
            need = high + more + (1.5 if c["kind"] == "cell" else 2.0) * sz
            if hwp.grow(self, c, need - (y1 - y0)):
                c2 = next((q for q in _cells(self.p) if q["table"] == c["table"] and q["k"] == c["k"]), c)
                x0, y0, x1, y1 = c["box"] = c2["box"]
        base = 0.5 * (y0 + y1) - 0.5 * (high + more) + 0.34 * sz
        if v == "top" and c["els"] and not F.get("v"):
            base = min(e["y"] for e in c["els"])
        elif v == "top":
            base = y0 + pad + 0.8 * sz if F.get("v") else min(base, y0 + pad + 0.8 * sz)
        elif v == "bottom":
            base = y1 - pad - 0.2 * sz - high - more
        elif len(rows) == 1 and k == 1.0:           # 한 줄이면 같은 행의 한 줄짜리 칸들과 밑줄을 맞춘다
            same = [q["els"] for q in cells if q is not c and q["els"] and abs(q["box"][1] - y0) < 4 and abs(q["box"][3] - y1) < 4]
            ys = [L[0]["y"] for L in same if max(e["y"] for e in L) - min(e["y"] for e in L) < 0.3 * sz and abs(L[0]["size"] - sz) < 0.15 * sz]
            if c["els"] and not F and not op.get("_old"):
                ys = [e["y"] for e in c["els"]] if len(_line_groups(c["els"])) == 1 else ys
            if ys and abs(float(np.median(ys)) - base) < 0.5 * sz:
                base = float(np.median(ys))
        self.gen = getattr(self, "gen", 0) + 1
        root, news, y = f"{c['table']}c{c['k']}", [], base
        for i, (t, s) in enumerate(rows):
            y += tall[i][0]
            if t:
                tw = _width(t, s, k)
                x = x0 + lpad if h in ("left", "both") else x1 - pad - tw if h == "right" else 0.5 * (x0 + x1 - tw)
                sp = (w - tw) / t.count(" ") if h == "both" and i not in ends and t.count(" ") else 0.0
                for q in _put_row(t, s, x, y, k, sp if 0 < sp < 1.6 * sz else 0.0):
                    q.update(pid=f"c{self.gen}", al=None, px=None, lp=None)
                    news.append(q)
            y += tall[i][1] + pitch * sz
        news = self.settle(news, c["els"], root)
        for e in c["more"]:
            if op.get("text") is not None and e["type"] != "math":
                e["deleted"] = True
        self._layer("text").extend(news)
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
        gone = {id(e) for e in skip} | {id(r) for e in skip if e["type"] == "obj" for r in e["refs"]}
        _, first_top, _ = char_layout(first)
        frame = None
        if bid:
            B = next((b for b in self.p.get("blocks") or [] if b["id"] == bid), None)
            frame = B.get("frame") if B else None
        line_bot = old_last + 0.35 * pitch   # 옛 마지막 줄의 아래
        if not getattr(self, "legacy", False):
            left, right, stay = column(self.p, old_last + 0.1 * pitch, left, right, gone)
            gone |= stay
        # 같은 줄 왼쪽에 따로 있는 조각(내어 쓴 문항 번호 "5.")은 제 줄을 따라간다
        T = [e for lid, _, L in self.p["layers"] if lid == "text" for e in L if id(e) not in gone and not e.get("deleted")]
        moved = [e for e in T if e["y"] > old_last + 0.3 * pitch and min(_right(e), right + 20) - max(e["x"], left - 20) >= 0.3 * (_right(e) - e["x"])]
        stray = {id(e) for e in T if e["x"] < left - 20 and any(abs(e["y"] - q["y"]) < 0.3 * e["size"] and 0 < q["x"] - e["x"] < 3.5 * e["size"] for q in moved)}
        rest, boxes = [], []

        def go(e):
            if e["type"] == "text":
                e["y"] += dy
            elif e["type"] == "math":
                e["ty"] += dy
            else:
                e["xf"] = _mul((1, 0, 0, 1, 0, dy), e.get("xf") or (1, 0, 0, 1, 0, 0))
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
                    rest.append((e, b))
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
                    go(e)
                    if e["type"] != "math":
                        boxes.append(b)
        # 밀린 상자·표의 안이나 아래에 있는 것은 이 글의 단 밖에 있어도 따라간다(왼쪽의 표찰·번호·소제목이 제자리에 남았다, 1064)
        for e, b in rest:
            x, y = 0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3])
            if any(q[0] - 4 <= x <= q[2] + 4 and q[1] - 4 <= y and q[2] - q[0] > b[2] - b[0] for q in boxes):
                go(e)

    def rotate(self, op):
        """요소를 (cx, cy) 둘레로 deg도(시계 방향) 돌린다(1066). 도형·그림·묶음 하나면 그 요소의 xf를,
        글·수식이거나 여럿이면 새 묶음 하나(첫 요소의 id + "@r")로 싸서 그 묶음을 돌린다. 글은 묶음 속에서도 그대로 글이라 줄마다 고칠 수 있다"""
        ids = [i for i in (op.get("ids") or [op.get("id")]) if i in self.index and not self.get(i).get("deleted")]
        if not ids:
            return False
        W, H = self.p["W"], self.p["H"]
        els = [self.get(i) for i in ids]
        bs = [bbox(e, W, H) for e in els]
        cx = float(op.get("cx", 0.5 * (min(b[0] for b in bs) + max(b[2] for b in bs))))
        cy = float(op.get("cy", 0.5 * (min(b[1] for b in bs) + max(b[3] for b in bs))))
        deg = float(op["deg"])
        a = math.radians(deg)
        c, s = (round(v) if abs(v - round(v)) < 1e-9 else v for v in (math.cos(a), math.sin(a)))
        R = (c, s, -s, c, cx - c * cx + s * cy, cy - s * cx - c * cy)
        e = els[0]
        if len(els) == 1 and e["type"] not in ("text", "math") and self.parent(ids[0]) is None:
            e["xf"] = _mul(R, e.get("xf") or (1, 0, 0, 1, 0, 0))
            e["deg"] = (e.get("deg", 0.0) + deg) % 360
            return True
        items = []
        for e in els:
            par = self.parent(e["id"])
            up = par.get("xf") if par is not None else None
            for q in (e["items"] if e["type"] == "group" else [e]):
                if q.get("deleted"):
                    continue
                m = q.get("xf")
                for M in ([e.get("xf")] if e["type"] == "group" else []) + [up]:
                    m = _mul(M, m) if M and m else M or m
                n = dict(q, id=q["id"] + "~")
                n.pop("_bb", None)
                n.pop("inl", None)
                if m:
                    n["xf"] = m
                items.append(n)
            e["deleted"] = True
        if not items:
            return False
        layers = self.p["layers"]
        L = next((L for L in layers if L[0] == "shapes"), None) or next(L for L in reversed(layers) if L[0] != "text")
        L[2].append(dict(type="group", id=ids[0] + "@r", items=items, xf=R, deg=deg % 360, float=True))
        self._reindex()
        return True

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
        if op.get("op") == "rotate":
            return self.rotate(op)
        if op.get("op") in ("dup", "insert"):
            return getattr(self, op["op"])(op)
        if op.get("op") in ("table", "new", "inline", "float", "align", "replace"):
            import hwp
            return getattr(hwp, "op_" + op["op"])(self, op)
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
            if op.get("float"):
                el["float"] = True
                el.pop("inl", None)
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
                if el.get("rise"):
                    el["rise"] *= k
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
            W, H = self.p["W"], self.p["H"]
            at = next((o for o in inline(self.p) if len(o["refs"]) == 1 and o["refs"][0] is el), None)
            near = self.around(at) if at is not None else None
            # 왼쪽과 기준선을 맞춘다(수식은 모두 0이 기준선이다): 위를 맞추면 p를 분수로 고칠 때 글줄 아래로 처졌다(1064)
            el["tx"] += (old.min(0)[0] - new.min(0)[0]) * el["s"]
            el.update(latex=op["latex"], inner=inner, polys=polys)
            el.pop("_bb", None)
            if at is not None:
                self.refit(at, bbox(el, W, H), *near)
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


def edited(page_dir, edits, faces=None):
    """원본 요소에 작업 목록을 차례로 적용한 쪽. 돌려주는 값: (쪽, 못 한 작업 번호들)"""
    page = _load(page_dir)
    pg = _Page(page, faces or [], page_dir)
    failed = []
    for i, op in enumerate(edits or []):
        # 1059부터 앱이 작업마다 v를 단다. v가 없는 옛 작업은 그때와 똑같이 되살려야 뒤 작업이 가리키는 글 조각 번호가 맞는다
        pg.legacy = "v" not in op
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
    return dict(page, layers=layers), failed


def apply_edits(page_dir, edits, faces=None):
    """원본 요소에 작업 목록을 차례로 적용해 result.svg·page.pdf·elements.json을 다시 만든다.
    돌려주는 값: {"applied": n, "failed": [작업 번호…]}"""
    page, failed = edited(page_dir, edits, faces)
    layers = page["layers"]
    svg = os.path.join(page_dir, "result.svg")
    S.write_svg(svg, page["W"], page["H"], page["page_mm"], layers, None, page.get("review"))
    write_index(page_dir, page)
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
