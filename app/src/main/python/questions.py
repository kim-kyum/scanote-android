"""문항 묶기(1062, 사용자: "글상자가 문제번호+문제+점수로 구성되어있을 때 … 하나로 되면 좋겠음",
"단답형 오지선다는 하나로 그룹화되어 간격이 동일하도록", "7번 같은 수식은 글상자에서 서식이 바뀐 수식으로 인식").

글상자(find_blocks)는 글을 읽기 전에 줄 상자의 자리만 보고 묶는다. 수식이 낀 줄은 토막토막 다른 글상자가 되고,
문제 번호·점수·가운데 놓인 수식은 따로 남는다. 여기서는 다 읽고 난 요소로 다시 묶는다. 모양은 그대로 두고
글상자 목록만 고친다(선지의 자리만 고르게 옮긴다).
- 수식을 사이에 두고 이어지는 줄, '8.' 바로 오른쪽 글, 줄 끝의 '[4점]' → 한 글상자. 글꼴·크기·굵기는 저마다 그대로다
- 문제 글 사이에 따로 놓인 수식(f(x) = { …) → 글처럼 놓인 수식(inl)으로 그 글상자에
- ①~⑤ → 한 글상자(choices). 거의 같은 간격이면 똑같은 간격으로
신문처럼 단 사이가 좁은 쪽에서 옆 단을 잇지 않도록, 글과 글만 이어진 자리는 건드리지 않는다."""
import itertools
import re

import numpy as np

import edit

NUM = re.compile(r"^\s*(?:\d{1,2}[.)]|\[?서답형\s?\d+\]?\.?)(?=\s|$)")
ONLY_NUM = re.compile(r"^\s*\d{1,2}[.)]\s*$")
ONLY_ITEM = re.compile(r"^\s*[ㄱ-ㅎ][.)]\s*$")
POINTS = re.compile(r"^\s*[\[(]\s?\d{1,2}(?:\.\d)?\s?점\s?[\])]\s*[.,]?$")
CIRC = "①②③④⑤⑥⑦⑧⑨⑩"
ITEM = re.compile(r"^\s*([ㄱ-ㅎ][.)]|[①-⑳]|[-•·▪◦*]\s|\(?[가-하][.)])")


def _live(page, name):
    return [e for lid, _, L in page["layers"] if lid == name for e in L if not e.get("deleted")]


def _plain(e):
    return e["type"] == "text" and not e.get("rot") and not e.get("rise") and e["text"].strip()


class _Join:
    """글상자 번호 묶기(합집합 찾기)"""

    def __init__(self):
        self.up = {}

    def root(self, a):
        while self.up.get(a, a) != a:
            a = self.up[a]
        return a

    def join(self, a, b):
        a, b = self.root(a), self.root(b)
        if a[:1] == "+" and b[:1] != "+":       # 되살린 글자('ㄱ.')의 임시 번호가 대표가 되면 어느 상자 속인지를 잃어 ㄱ과 ㄴ·ㄷ이 갈라졌다
            a, b = b, a
        if a != b:
            self.up[b] = a


def _figures(page, em):
    """그림 자리(그 안의 이름표는 문항 글이 아니다)"""
    W, H = page["W"], page["H"]
    out = []
    for e in _live(page, "illustrations"):
        b = edit.bbox(e, W, H)
        if b[2] - b[0] > 4 * em and b[3] - b[1] > 4 * em:
            out.append(b)
    return out


def _inside(b, boxes, pad=0.0):
    cx, cy = 0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3])
    return any(q[0] - pad < cx < q[2] + pad and q[1] - pad < cy < q[3] + pad for q in boxes)


def _row_box(e):
    if e["type"] == "obj":
        return (e["x"], e["y"] - e["up"], edit._right(e), e["y"] + e["down"])
    return (e["x"], e["y"] - 0.88 * e["size"], edit._right(e), e["y"] + 0.22 * e["size"])


def gather(page):
    """page의 글상자를 문항에 맞게 다시 묶는다. (이은 글상자 수, 넣은 수식 수)"""
    W, H = page["W"], page["H"]
    T = [e for e in _live(page, "text") if _plain(e)]
    if len(T) < 2:
        return 0, 0
    em = float(np.median([e["size"] for e in T]))
    fig = _figures(page, em)
    blocks = page.get("blocks") or []
    by = {B["id"]: B for B in blocks}
    home = {edit._base(m): B["id"] for B in blocks for m in B["members"]}
    frame = {B["id"]: (B.get("frame"), tuple(B["cell"]) if B.get("cell") else None) for B in blocks}
    J, new = _Join(), {}

    def of(e):
        """요소의 글상자 번호. 없으면 제 이름으로 임시 번호"""
        k = e.get("blk") if e["type"] == "obj" else home.get(edit._base(e["id"]))
        if k is None and e["type"] != "obj":
            k = "+" + e["id"]
            new[k] = e
            frame.setdefault(k, None)
        return k

    def same(a, b):
        """같은 테두리 안인가(임시 글상자는 옆 글을 따른다)"""
        fa, fb = frame.get(a), frame.get(b)
        return fa is None or fb is None or fa == fb

    objs = [o for o in edit.inline(page) if o["blk"] and not _inside(_row_box(o), fig)]
    E = [e for e in T if not _inside(_row_box(e), fig)] + objs
    if not E:
        return 0, 0
    top = np.float64([e["y"] - (e["up"] - 0.25 * (e["up"] + e["down"])) if e["type"] == "obj" else np.nan for e in E])
    low = np.float64([e["y"] + e["down"] + 0.35 * e["size"] if e["type"] == "obj" else np.nan for e in E])
    X, R, Y, S = (np.float64(v) for v in zip(*((e["x"], edit._right(e), e["y"], e["size"]) for e in E)))
    walls = [b for b in (edit.bbox(e, W, H) for n in ("shapes", "rules", "illustrations") for e in _live(page, n)) if b[2] - b[0] < 0.4 * em and b[3] - b[1] > 1.5 * em]

    # 가) 한 줄로 이어진 것
    for i, a in enumerate(E):
        gap = X - R[i]
        level = (np.abs(Y - Y[i]) < 0.35 * np.maximum(S, S[i])) | (top < Y[i]) & (Y[i] < low) | (top[i] < Y) & (Y < low[i])
        near = np.flatnonzero(level & (X > X[i]) & (gap > -S[i]) & (gap < 2.6 * S[i]))
        if not len(near):
            continue
        k = int(near[np.argmin(X[near])])
        b, g, sz = E[k], gap[k], max(S[i], S[k])
        ta, tb = ("" if q["type"] == "obj" else q["text"].strip() for q in (a, b))
        if tb[:1] and tb[0] in CIRC or ONLY_NUM.match(tb):
            continue                                        # 다음 선지·다음 문항
        lim = 2.2 if (ONLY_NUM.match(ta) or ONLY_ITEM.match(ta)) and a["x"] < b["x"] else 2.6 if POINTS.match(tb) else 1.3 if "obj" in (a["type"], b["type"]) else 0.0
        if g > lim * sz or lim == 0.0:
            continue
        if any(R[i] - 2 < 0.5 * (w[0] + w[2]) < X[k] + 2 and w[1] < Y[i] < w[3] for w in walls):
            continue
        p, q = of(a), of(b)
        if p and q and same(J.root(p), J.root(q)):
            J.join(p, q)

    def rows(ids):
        """글상자(이은 것)의 줄들"""
        return edit._line_groups([e for e in E if J.root(of(e) or "") in ids])

    # 나) 문제 글 사이에 따로 놓인 수식 → 글처럼 놓인 수식으로
    held = {id(r) for o in edit.inline(page) for r in o["refs"]}
    lone = [(edit.bbox(m, W, H), m) for m in _live(page, "math") if id(m) not in held]
    lone = [(b, m) for b, m in lone if not _inside(b, fig, 0.6 * em) and not _inside(b, [B["cell"] for B in blocks if B.get("cell")])]
    tabs = [edit.bbox(g, W, H) for g in _live(page, "shapes") if g["type"] == "group" and isinstance(g.get("table"), dict)]
    lone = [(b, m) for b, m in lone if not _inside(b, tabs)]            # 표의 칸에 든 수식은 표의 것
    lone.sort(key=lambda q: q[0][1])
    groups = {}
    for e in E:
        k = of(e)
        if k:
            groups.setdefault(J.root(k), []).append(e)

    def head(k):
        L = edit._line_groups(groups[k])
        return " ".join(e["text"] for e in L[0] if e["type"] != "obj")

    def body_left(k):
        """번호를 뺀 글의 왼쪽 끝"""
        L = edit._line_groups(groups[k])
        xs = [r[0]["x"] for r in L[1:]] + [e["x"] for e in L[0] if not (e["type"] != "obj" and ONLY_NUM.match(e["text"]))][:1]
        return min(xs) if xs else L[0][0]["x"]

    def span(k):
        q = [_row_box(e) for e in groups[k]]
        return min(b[0] for b in q), min(b[1] for b in q), max(b[2] for b in q), max(b[3] for b in q)

    def choice(k):
        return any(e["type"] != "obj" and e["text"].strip()[:1] in CIRC for e in groups[k] if e["type"] == "obj" or e["text"].strip())

    n_math = 0
    for b, m in lone:
        up = dn = None
        for k in groups:
            s = span(k)
            if choice(k) or frame.get(k) and frame[k][1]:
                continue
            if -0.4 * em < b[1] - s[3] < 1.7 * em and s[0] - em < b[0] and (up is None or s[3] > up[0]) and (NUM.match(head(k)) and b[0] < s[0] + 22 * em or b[0] < s[2]):
                up = (s[3], k)
            if -0.4 * em < s[1] - b[3] < 1.7 * em and s[0] - em < b[0] < s[2] and (dn is None or s[1] < dn[0]):
                dn = (s[1], k)
        if up is None:
            continue
        k = up[1]
        q = dn[1] if dn is not None else None
        if q is not None and (NUM.match(head(q)) or ITEM.match(head(q)) or not same(k, q) or abs(body_left(q) - body_left(k)) > 1.2 * em):
            q = None
        if not NUM.match(head(k)) and q is None:
            continue
        m["inl"] = m["id"]
        m["inl_up"] = 0.5 * (b[3] - b[1]) + 0.33 * em
        n_math += 1
        groups[k].append(dict(type="obj", id="@" + m["id"], text=edit.OBJ, x=b[0], y=b[1] + m["inl_up"], w=b[2] - b[0], up=m["inl_up"], down=b[3] - b[1] - m["inl_up"], size=em,
                              refs=[m], blk=k))
        if q is not None and q != k:
            J.join(k, q)
            r = J.root(k)
            groups[r] = groups.pop(k) + groups.pop(q)

    # 다) 문제 글이 줄 높이 때문에 위아래로 끊긴 것, <보기> 상자 속의 ㄱ. ㄴ. ㄷ.
    again = True
    while again:
        again = False
        for k in sorted(groups, key=lambda k: span(k)[1]):
            if choice(k) or frame.get(k) and frame[k][1]:
                continue
            boxed = frame.get(k) and frame[k][0] and re.match(r"^\s*[ㄱ-ㅎ][.)]", head(k))
            if not (NUM.match(head(k)) or boxed):
                continue
            s, xl = span(k), body_left(k)
            for q in sorted(groups, key=lambda q: span(q)[1]):
                if q == k or choice(q) or NUM.match(head(q)) or not same(k, q) or (ITEM.match(head(q)) and not boxed) or frame.get(q) and frame[q][1]:
                    continue
                z = span(q)
                first = edit._line_groups(groups[q])[0]
                last = edit._line_groups(groups[k])[-1]
                sz = edit._word(first)["size"]
                if not (0 < first[0]["y"] - last[0]["y"] < 2.0 * em + edit._extra(first)[0] + edit._extra(last)[1]) or abs(sz / edit._word(last)["size"] - 1) > 0.15:
                    continue
                if abs(z[0] - (s[0] if boxed else xl)) > (3.0 if boxed else 0.8) * em or any(s[3] - 2 < 0.5 * (w[1] + w[3]) < z[1] + 2 and w[0] < z[0] + em and w[2] > z[0]
                                                                                            for w in _bars(page, em)):
                    continue
                J.join(k, q)
                r = J.root(k)
                groups[r] = groups.pop(k) + groups.pop(q)
                again = True
                break
            if again:
                break

    # 목록을 새로: 맨 위 왼쪽 조각의 글상자 이름으로
    n = 0
    for r, L in groups.items():
        mem = {B["id"] for B in blocks if J.root(B["id"]) == r}
        ids = [e["id"] for e in L]
        if not mem:
            continue
        if len(mem) == 1 and all(edit._base(i) in home and home[edit._base(i)] in mem for i in ids if not i.startswith("@")) and not any(i.startswith("@") and L[k]["refs"][0].get("inl") for k, i in enumerate(ids)):
            continue
        top = min((e for e in L if e["type"] != "obj" and home.get(edit._base(e["id"])) in mem), key=lambda e: (round(e["y"] / em), e["x"]))
        B = by[home[edit._base(top["id"])]]
        old = [m for b in blocks if b["id"] in mem for m in b["members"]]
        more = [i for i, e in zip(ids, L) if i not in old and (not i.startswith("@") or e["refs"][0].get("inl"))]
        B["members"] = old + more
        n += len(mem) - 1 + len([i for i in more if not i.startswith("@")])
        for b in blocks:
            if b["id"] in mem and b is not B:
                b["members"] = []
    blocks[:] = [b for b in blocks if b["members"]]
    return n, n_math


def _bars(page, em):
    if "_bars" not in page:
        W, H = page["W"], page["H"]
        page["_bars"] = [b for b in (edit.bbox(e, W, H) for n in ("shapes", "rules") for e in _live(page, n)) if b[3] - b[1] < 0.4 * em and b[2] - b[0] > 3 * em]
    return page["_bars"]


# ───────────────────────── 선지 ─────────────────────────
def _move(e, dx, dy):
    if e["type"] == "text":
        e["x"] += dx
        e["y"] += dy
    elif e["type"] == "math":
        e["tx"] += dx
        e["ty"] += dy
    else:
        e["xf"] = edit._mul((1, 0, 0, 1, dx, dy), e.get("xf") or (1, 0, 0, 1, 0, 0))


class Item:
    """선지 하나: 번호 조각부터 다음 번호 앞까지"""

    def __init__(self, n, els):
        self.n, self.els = n, els

    x = property(lambda s: s.els[0]["x"])
    y = property(lambda s: s.els[0]["y"])
    size = property(lambda s: s.els[0]["size"])
    right = property(lambda s: max(edit._right(e) for e in s.els))

    def move(self, dx, dy=0.0):
        for e in self.els:
            for r in e["refs"] if e["type"] == "obj" else ():
                _move(r, dx, dy)
            e["x"] += dx
            e["y"] += dy


def _several(t):
    """한 조각에 선지가 여럿 든 글인가('① 1 ② 2'). 글 속에서 번호를 말한 것('⑤ … ①~④를 되풀이한다')은 선지 하나다(1063)"""
    n = [CIRC.index(c) for c in t if c in CIRC]
    return len(n) > 1 and n[1] == n[0] + 1


def choice_rows(page, only=None):
    """선지 묶음들: 묶음마다 줄 목록, 줄마다 Item들. only: 이 글상자의 것만"""
    T = [e for e in _live(page, "text") if _plain(e)]
    objs = edit.inline(page)
    held = {id(r) for o in objs for r in o["refs"]}
    E = [e for e in T if id(e) not in held] + objs
    if only is not None:
        E = [e for e in E if (e["blk"] if e["type"] == "obj" else edit._block_of(page, e["id"])) == only]
    heads = [e for e in E if e["type"] != "obj" and e["text"].strip()[:1] in CIRC and e["text"].strip()]
    heads = [e for e in heads if not _several(e["text"])]
    if len(heads) < 3:
        return []
    items = []
    for h in heads:
        row = sorted((e for e in E if abs(e["y"] - h["y"]) < 0.35 * h["size"] and e["x"] >= h["x"]), key=lambda e: e["x"])
        mine = [h]
        for e in row:
            if e is h:
                continue
            if e["type"] != "obj" and e["text"].strip()[:1] in CIRC or e["x"] - edit._right(mine[-1]) > 1.8 * h["size"]:
                break
            mine.append(e)
        items.append(Item(CIRC.index(h["text"].strip()[0]) + 1, mine))
    items.sort(key=lambda i: (i.y, i.x))
    used, out = set(), []
    for a in items:
        if a.n != 1 or id(a) in used:
            continue
        rows, last = [[a]], a
        while True:
            want = last.n + 1
            sz = a.size
            c = [i for i in items if i.n == want and id(i) not in used and (
                abs(i.y - last.y) < 0.35 * sz and i.x > last.x and (0 if only is None else -60 * sz) < i.x - last.right < 9 * sz or
                0.8 * sz < i.y - rows[-1][0].y < 3.6 * sz and abs(i.x - a.x) < 0.8 * sz)]
            if not c:
                break
            i = min(c, key=lambda i: abs(i.y - last.y))
            if abs(i.y - last.y) < 0.35 * sz:
                rows[-1].append(i)
            else:
                rows.append([i])
            last = i
        got = [i for r in rows for i in r]
        if len(got) >= 3:
            used |= {id(i) for i in got}
            out.append(rows)
    return out


JAMO = "ㄱㄴㄷㄹㅁ"
LOOK = {"ㄱ": "ㄱ71그기T7」┐", "ㄴ": "ㄴLlI1|ㅣ니느└", "ㄷ": "ㄷCcE[디드ㄸ", "ㄹ": "ㄹ2근리르", "ㅁ": "ㅁ□O0D"}      # 그 자모로도 읽히는 글자
TOK = "".join(sorted(set("".join(LOOK.values()))))


def _as(c, j):
    """글자 c가 자모 j일 값(작을수록 그럴듯)"""
    return 0.0 if c == j else 0.3 if c in LOOK[j] and c not in JAMO else 3.0


def _bogi_heads(page, rows):
    """선지 묶음 위에 있는 <보기> 항목(ㄱ. ㄴ. ㄷ.)의 머리 요소들과 제목이 있는지"""
    a, z = rows[0][0], max((i.right for r in rows for i in r), default=0)
    T = [e for e in _live(page, "text") if _plain(e)]
    other = [e["y"] for e in T if e["text"].strip()[0] in CIRC and e["y"] < a.y - 0.8 * a.size and a.x - 2 * a.size < e["x"] < z]
    top = max(max(other, default=-1e9), a.y - 40 * a.size)
    near = [e for e in T if top < e["y"] < a.y - 0.5 * a.size and a.x - 2 * a.size < e["x"] < max(z, a.x + 12 * a.size)]
    title = [e for e in near if re.fullmatch(r"\s*[<〈《\[(]?\s*보\s*기\s*[>〉》\])]?\s*", e["text"])]
    if title:
        near = [e for e in near if e["y"] > min(t["y"] for t in title)]
    H = [e for e in near if re.match(rf"\s*[{re.escape(TOK)}]\s?[.,](?!\d)", e["text"])]
    if H:
        x = float(np.median([e["x"] for e in H]))
        H = [e for e in H if abs(e["x"] - x) < 0.8 * e["size"]]
    return sorted(H, key=lambda e: e["y"]), bool(title)


def jamo(page):
    """<보기> 상자가 있으면 ㄱ. ㄴ. ㄷ.이고, 그 아래 ①~⑤는 ㄱㄴㄷ의 조합이다(1062, 사용자: "상자가 있으면 ㄱㄴㄷ일 확률이 높다").
    한 글자씩 보면 헷갈리는 '1'·'L'·'C'도 차례(ㄱ<ㄴ<ㄷ), 서로 다른 선지, 적은 것부터라는 규칙을 다섯 선지에 함께 대면 하나로 정해진다.
    고친 자리들"""
    said = []
    for rows in choice_rows(page):
        items = sorted((i for r in rows for i in r), key=lambda i: i.n)
        heads, title = _bogi_heads(page, rows)
        real = [e for e in heads if e["text"].strip()[0] in JAMO]
        if not title and len(real) < 2:
            continue
        # 상자 안: 위에서부터 ㄱ. ㄴ. ㄷ.
        if 2 <= len(heads) <= 5 and all(_as(e["text"].strip()[0], JAMO[k]) < 1 for k, e in enumerate(heads)):
            for k, e in enumerate(heads):
                c = e["text"].strip()[0]
                if c != JAMO[k] and _supports(e, JAMO[k], real):
                    said.append(f"{e['text'][:6]} → {JAMO[k]}.")
                    e["text"] = e["text"].replace(c, JAMO[k], 1)
        # 선지: 낱글자가 모두 자모이거나 자모로 읽히는 것일 때만
        P = []
        for i in items:
            if any(e["type"] == "obj" for e in i.els):
                break
            t = [(e, m.start(), m.group()) for e in i.els for m in re.finditer(r"[^\s.,·①-⑳]", e["text"])]
            if not 1 <= len(t) <= 5 or any(c not in TOK for *_, c in t):
                break
            P.append(t)
        good = sum(c in JAMO for t in P for *_, c in t)
        if len(P) != len(items) or not good or good == sum(map(len, P)) and all(
                list(c for *_, c in t) == sorted({c for *_, c in t}, key=JAMO.index) for t in P) and len({tuple(c for *_, c in t) for t in P}) == len(P):
            continue
        n = max(3, len(heads), 1 + max(JAMO.index(c) for t in P for *_, c in t if c in JAMO))
        best = []

        def go(k, cost, got):
            if len(best) > 1 and cost > best[1][0] + 1e-9:
                return
            if k == len(P):
                best.append((cost, got))
                best.sort(key=lambda b: b[0])
                del best[2:]
                return
            for w in itertools.combinations(JAMO[:n], len(P[k])):
                if w not in got:
                    late = got and (len(w), w) < (len(got[-1]), got[-1])      # 적은 것부터, 앞의 것부터
                    go(k + 1, cost + sum(_as(c, j) for (*_, c), j in zip(P[k], w)) + (0.5 if late else 0), got + [w])

        go(0, 0.0, [])
        if not best or len(best) > 1 and best[1][0] - best[0][0] < 0.2 or best[0][0] > 0.35 * sum(map(len, P)) + 3.0:
            continue
        sib = [e for t in P for e, _, c in t if c in JAMO]
        for i, t, w in zip(items, P, best[0][1]):
            for q in range(len(t) - 1, -1, -1):
                e, at, c = t[q]
                if c == w[q] or not _supports(e, w[q], sib):
                    continue
                old = e["text"]
                e["text"] = old[:at] + w[q] + old[at + 1:]
                said.append(f"{CIRC[i.n - 1]} {c} → {w[q]}")
            for e in {id(e): e for e, *_ in t}.values():                      # 'ㄴ.,ㄷ' → 'ㄴ, ㄷ'
                e["text"] = re.sub(rf"(?<=[{JAMO}])\s*[.,·][.,·\s]*(?=[{JAMO}])", ", ", e["text"])
    return said


def _supports(e, c, sib):
    """이 글꼴에 자모가 없으면(로마자로 읽혀 로마자 글꼴을 입은 것) 이웃 선지의 글꼴로"""
    s = next((q for q in sib if q is not e and q["face"].supports(c)), None)
    if not e["face"].supports(c):
        if s is None:
            return False
        e.update(face=s["face"], size=s["size"], wsp=0.0)
    e["fit"] = None
    return True


def _grid(rows):
    """줄들에 공통인 첫 자리와 간격 (a, d, 가장 큰 어긋남). 한 줄에 하나씩이면 d=0"""
    k = np.concatenate([np.arange(len(r)) for r in rows]).astype(float)
    x = np.float64([i.x for r in rows for i in r])
    if k.max() == 0:
        a = float(np.median(x))
        return a, 0.0, float(np.abs(x - a).max())
    A = np.stack([np.ones_like(k), k], 1)
    (a, d), *_ = np.linalg.lstsq(A, x, rcond=None)
    return float(a), float(d), float(np.abs(A @ (a, d) - x).max())


def _hang(page, items, sz):
    """한 줄에 하나씩인 ①~⑤: 번호와 글이 떨어져 놓인 줄이 둘 넘으면, '② 글'로 붙어 읽힌 줄도 번호를 떼어 글의 왼쪽 끝을 맞춘다(1063).
    줄의 오른쪽 끝은 그대로 두고 그만큼 낱말 사이를 좁힌다"""
    off = [i.els[1]["x"] - i.x for i in items if len(i.els) > 1 and i.els[0]["text"].strip() in CIRC and i.els[1]["type"] != "obj"]
    if len(off) < 2 or np.ptp(off) > 0.25 * sz:
        return 0
    d, n = float(np.median(off)), 0
    layer = next(L for lid, _, L in page["layers"] if lid == "text")
    for i in items:
        e = i.els[0]
        m = re.match(r"\s*([" + CIRC + r"])\s*(?=\S)", e["text"])
        if not m:
            continue
        x, r = edit.char_layout(e)[0][m.end()][0], edit._right(e)
        if abs(e["x"] + d - x) > 0.45 * sz:
            continue
        h = dict(e, id=e["id"] + ":n", text=m.group(1), wsp=0.0, fit=None)
        layer.insert(next(k for k, q in enumerate(layer) if q is e), h)
        home = next((B for B in page.get("blocks") or [] if e["id"] in B["members"]), None)
        if home is not None:
            home["members"].append(h["id"])
        e["text"], e["x"], e["fit"] = e["text"][m.end():], e["x"] + d, None
        k = e["text"].strip().count(" ")
        if k and len(i.els) == 1:
            e["wsp"] = e.get("wsp", 0.0) + (r - edit._right(e)) / k
        i.els.insert(0, h)
        n += 1
    return n


def choices(page):
    """①~⑤를 한 글상자로 묶고 간격을 똑같이. 돌려주는 값: (묶음 수, 옮긴 선지 수)"""
    sets = choice_rows(page)
    if not sets:
        return 0, 0
    blocks = page.setdefault("blocks", [])
    moved = 0
    # 같은 단에서 한 줄에 같은 수로 놓인 묶음들은 같은 자리에 선다
    sets.sort(key=lambda s: (s[0][0].x, len(s[0])))
    fam = []
    for s in sets:
        for F in fam:
            a, b = F[0], s
            if len(a[0]) == len(b[0]) > 1 and abs(a[0][0].x - b[0][0].x) < 0.5 * a[0][0].size and abs(a[0][1].x - b[0][1].x) < 0.5 * a[0][0].size:
                F.append(s)
                break
        else:
            fam.append([s])
    for F in fam:
        rows = [r for s in F for r in s]
        sz = F[0][0][0].size
        a, d, err = _grid(rows)
        if err < 0.35 * sz:
            for r in rows:
                y = float(np.median([i.y for i in r]))
                for k, i in enumerate(r):
                    dx, dy = a + k * d - i.x, y - i.y
                    dy = dy if abs(dy) < 0.12 * sz else 0.0
                    if abs(dx) > 0.05 or abs(dy) > 0.05:
                        i.move(dx, dy)
                        moved += 1
        if max(map(len, rows)) == 1:
            _hang(page, [r[0] for r in rows], sz)
        # 번호와 값 사이의 빈칸도 고르게
        near = [(i, i.els[1]["x"] - edit._right(i.els[0])) for r in rows for i in r if len(i.els) > 1 and i.els[0]["text"].strip() in CIRC]
        if len(near) > 2:
            g = float(np.median([v for _, v in near]))
            for i, v in near:
                if 0.02 * sz < abs(v - g) < 0.3 * sz:
                    Item(0, i.els[1:]).move(g - v)
        one = [i.els[0] for r in rows for i in r if len(i.els) == 1 and i.els[0]["text"].count(" ") == 1]
        if len(one) > 2:
            w = float(np.median([e.get("wsp", 0.0) for e in one]))
            for e in one:
                if abs(e.get("wsp", 0.0) - w) < 0.3 * sz:
                    e["wsp"] = w
    home = {edit._base(m): B for B in blocks for m in B["members"]}
    for s in sets:
        ids = [e["id"] for r in s for i in r for e in i.els if e["type"] != "obj"]
        old = []
        for m in ids:
            B = home.get(edit._base(m))
            if B is not None and B not in old:
                old.append(B)
        if any(B.get("cell") for B in old):
            continue
        frame = old[0].get("frame") if old else None
        for B in old:
            B["members"] = [m for m in B["members"] if m not in ids]
        blocks.append(dict(id="c" + ids[0], members=ids, frame=frame, cell=None, choices=max(len(r) for r in s)))
    blocks[:] = [b for b in blocks if b["members"]]
    return len(sets), moved


def respace(page, bid, limit):
    """앱에서 선지를 고친 뒤: 가장 긴 선지가 들어가게 간격을 똑같이 다시 잡는다. limit: 오른쪽 끝"""
    sets = choice_rows(page, bid)
    for rows in sets:
        a, d, err = _grid(rows)
        if d <= 0:
            continue
        sz = rows[0][0].size
        n = max(len(r) for r in rows)
        need = max((i.right - i.x + 0.9 * sz for r in rows for i in r[:-1]), default=d)
        base = getattr(rows[0][0], "_d", d)
        step = max(base, need)
        tail = max(i.right - i.x for r in rows if len(r) == n for i in r[-1:])
        if n > 1 and a + (n - 1) * step + tail > limit:
            step = max(min(step, (limit - tail - a) / (n - 1)), 0.0)
            if step < need - 0.6 * sz:          # 그래도 겹치면 제자리에 둔다
                continue
        for r in rows:
            for k, i in enumerate(r):
                i.move(a + k * step - i.x)


# ───────────────────────── 번호·짝 맞추기 ─────────────────────────
PAIR = re.compile(r"^\s*(\(([가나다라마바])\)|([ㄱㄴㄷㄹㅁ])\.|\[([가나다라마바])\]|([가나다라마바])\.)(?=\s|$)")
ORDER = {**{c: i for i, c in enumerate("가나다라마바")}, **{c: i for i, c in enumerate("ㄱㄴㄷㄹㅁ")}}


def _lines_of(page, B, E):
    ids = {edit._base(m) for m in B["members"]}
    return edit._line_groups([e for e in E if (e["type"] == "obj" and (e["blk"] == B["id"])) or (e["type"] != "obj" and edit._base(e["id"]) in ids)])


def _near(v, tol):
    """가까운 값끼리의 가운데값"""
    out = {}
    o = sorted(range(len(v)), key=lambda i: v[i])
    while o:
        g = [i for i in o if v[i] - v[o[0]] <= tol]
        for i in g:
            out[i] = (float(np.median([v[j] for j in g])), len(g))
        o = [i for i in o if i not in g]
    return out


def unify(page):
    """한 문항의 글은 한 글꼴이다(사용자: "하나의 글상자는 거의 동일한 글꼴"). 문항 글의 셋 중 둘이 넘는 글꼴과 크기를, 튀는 긴 토막에 입힌다.
    짧은 낱말(굵게·밑줄로 강조한 것)과 점수는 두고, '3. 그림은'처럼 번호가 붙은 토막은 번호를 떼어 다른 번호의 모양으로. 고친 수"""
    T = {edit._base(e["id"]): e for e in _live(page, "text") if _plain(e)}
    nums = {}
    for e in T.values():
        if ONLY_NUM.match(e["text"]) and "." in e["text"]:
            nums.setdefault(id(e["face"]), []).append(e)
    num = max(nums.values(), key=len)[0] if nums and max(map(len, nums.values())) > 1 else None
    layer = next(L for lid, _, L in page["layers"] if lid == "text")
    body, n = {}, 0
    for e in T.values():
        body[id(e["face"])] = body.get(id(e["face"]), 0) + len(e["text"])
    for B in page.get("blocks") or []:
        if B.get("cell") or B.get("choices"):
            continue
        E = [T[b] for b in dict.fromkeys(edit._base(m) for m in B["members"]) if b in T]
        if not E or not any(NUM.match(e["text"]) for e in E):
            continue
        W = [e for e in E if not ONLY_NUM.match(e["text"]) and not POINTS.match(e["text"])]
        use = {}
        for e in W:
            use[id(e["face"])] = use.get(id(e["face"]), 0) + len(e["text"])
        if not use:
            continue
        top = max(use, key=use.get)
        if use[top] < 0.55 * sum(use.values()) or body[top] < 0.3 * sum(body.values()):
            continue
        ref = max((e for e in W if id(e["face"]) == top), key=lambda e: len(e["text"]))
        for e in W:
            t = e["text"].strip()
            if id(e["face"]) == top or len(t) < 8 or abs(e["size"] / ref["size"] - 1) > 0.15 or not all(ref["face"].supports(c) for c in t if c != " "):
                continue
            m = re.match(r"\s*(\d{1,2}\.)\s+", e["text"])
            if m and num is not None:
                x = edit.char_layout(e)[0][m.end()][0]
                r = edit._right(e)
                h = dict(num, id=e["id"] + ":n", text=m.group(1), x=e["x"], y=e["y"], wsp=0.0, fit=None)
                layer.insert(next(i for i, q in enumerate(layer) if q is e), h)
                B["members"].append(h["id"])
                e["text"], e["x"] = e["text"][m.end():], x
            r = edit._right(e)
            e.update(face=ref["face"], size=ref["size"], bgr=ref["bgr"], wsp=0.0, fit=None)
            k = e["text"].strip().count(" ")
            if k and abs(r - edit._right(e)) / k < 0.3 * e["size"]:
                e["wsp"] = (r - edit._right(e)) / k
            n += 1
    return n


def align(page):
    """같은 단의 1. 2. 3.: 번호의 왼쪽 끝끼리, 본문의 왼쪽 끝끼리 똑같이(사용자: "번호가 확실히 나오는 글상자들끼리 위치 정렬"). 옮긴 줄 수"""
    T = [e for e in _live(page, "text") if _plain(e)]
    objs = edit.inline(page)
    held = {id(r) for o in objs for r in o["refs"]}
    E = [e for e in T if id(e) not in held] + objs
    Q = []
    for B in page.get("blocks") or []:
        if B.get("cell") or B.get("choices"):
            continue
        L = _lines_of(page, B, E)
        if not L or L[0][0]["type"] == "obj" or not re.match(r"^\s*\d{1,2}\.(\s|$)", L[0][0]["text"]):
            continue
        Q.append((B, L))
    if len(Q) < 2:
        return 0
    em = float(np.median([L[0][0]["size"] for _, L in Q]))
    n = 0

    def put(items, tol):
        """[(지금 x, 옮길 요소들)] → 가까운 것끼리 한 x로"""
        nonlocal n
        for i, (x, k) in _near([q[0] for q in items], tol).items():
            if k > 1 and 0.05 < abs(x - items[i][0]):
                Item(0, items[i][1]).move(x - items[i][0])
                n += 1
    put([(L[0][0]["x"], [L[0][0]]) for _, L in Q], 0.5 * em)
    body = []
    for _, L in Q:
        if ONLY_NUM.match(L[0][0]["text"]) and len(L[0]) > 1:
            body.append((L[0][1]["x"], L[0][1:]))
            body += [(r[0]["x"], r) for r in L[1:] if r[0]["type"] != "obj" and abs(r[0]["x"] - L[0][1]["x"]) < 0.5 * em]
    put(body, 0.5 * em)
    return n


def center(page):
    """표의 가운데 놓인 글을 칸의 정확한 가운데로, 같은 줄의 글은 같은 높이로(1063, 사용자: "저 표 보면 가운데 정렬이 완전히 된 건 아닌것 아닌가?").
    글 너비가 저마다 다른데도 가운데가 칸 가운데와 거의 같으면 가운데 정렬한 열이다. 왼쪽 끝이 나란한 열은 두고 왼쪽 끝만 맞춘다. 옮긴 수"""
    n, tabs = 0, {}
    for c in edit._cells(page):
        if c["kind"] != "cell" or not c["els"] or c["more"] or any(e["type"] != "text" or e.get("rot") or e.get("rise") for e in c["els"]):
            continue
        for L in edit._line_groups(c["els"]):
            tabs.setdefault(c["table"], []).append((c["box"], L, L[0]["x"], edit._right(L[-1]), edit._word(L)["size"]))

    def shift(L, dx, dy):
        nonlocal n
        if abs(dx) > 0.05 or abs(dy) > 0.05:
            n += 1
            for e in L:
                e["x"] += dx
                e["y"] += dy
                e["fit"] = None
    for Q in tabs.values():
        cols, rows = {}, {}
        for q in Q:
            k = next((k for k in cols if abs(k[0] - q[0][0]) < 6 and abs(k[1] - q[0][2]) < 6), (q[0][0], q[0][2]))
            cols.setdefault(k, []).append(q)
        for C in cols.values():
            sz = float(np.median([q[4] for q in C]))
            off = np.float64([0.5 * (x0 + x1) - 0.5 * (b[0] + b[2]) for b, _, x0, x1, _ in C])
            left = np.float64([x0 - b[0] for b, _, x0, _, _ in C])
            mid = np.abs(off) < 0.5 * sz
            if len(C) > 2 and np.ptp(left[1:]) < 0.25 * sz and np.abs(off[1:]).max() > 0.3 * sz:        # 제목 칸 아래로 왼쪽 끝이 나란하다
                x = float(np.median(left[1:]))
                for q, d in zip(C[1:], left[1:]):
                    shift(q[1], x - d, 0.0)
                if mid[0]:
                    shift(C[0][1], -off[0], 0.0)
                continue
            room = np.float64([(b[2] - b[0]) - (x1 - x0) for b, _, x0, x1, _ in C])
            if mid.mean() < 0.75 or mid.sum() < 2 and (abs(off[0]) > 0.3 * sz or room[0] < 1.5 * sz):
                continue
            for q, o, ok in zip(C, off, mid):
                if ok:
                    shift(q[1], -o, 0.0)
        one = [q for q in Q if sum(z[0] == q[0] for z in Q) == 1]               # 한 줄짜리 칸
        for q in one:
            k = next((k for k in rows if abs(k[0] - q[0][1]) < 6 and abs(k[1] - q[0][3]) < 6), (q[0][1], q[0][3]))
            rows.setdefault(k, []).append(q)
        for R in rows.values():
            ys = np.float64([edit._word(q[1])["y"] for q in R])
            y, sz = float(np.median(ys)), float(np.median([q[4] for q in R]))
            for q, v in zip(R, ys):
                if abs(v - y) < 0.2 * sz and abs(q[4] / sz - 1) < 0.1:
                    shift(q[1], 0.0, y - v)
    return n


def pairs(page):
    """서로 대응되는 (가)·(나), ㄱ.·ㄴ.·ㄷ.의 글꼴·굵기·크기를 하나로, 나란한 것은 줄도 맞춘다. 고친 수.
    크기가 12% 넘게 다르거나 색이 다르면 일부러 달리 찍은 것일 수 있으므로 그대로 둔다. 글 내용은 손대지 않는다"""
    T = [e for e in _live(page, "text") if _plain(e)]
    if not T:
        return 0
    use = {}
    for e in T:
        use[id(e["face"])] = use.get(id(e["face"]), 0) + len(e["text"])
    A = []
    for e in T:
        m = PAIR.match(e["text"])
        if m:
            c = next(g for g in m.groups()[1:] if g)
            A.append((ORDER[c], re.sub("[가-힣ㄱ-ㅎ]", "@", m.group(1)), len(e["text"].strip()) == len(m.group(1)), e))
    A.sort(key=lambda a: (a[3]["y"], a[3]["x"]))
    done, n = set(), 0
    for k, a in enumerate(A):
        if a[0] != 0 or id(a[3]) in done:
            continue
        g = [a]
        for b in A[k + 1:] + A[:k]:
            s = a[3]["size"]
            p = g[-1][3]
            if b[0] == len(g) and b[1:3] == a[1:3] and id(b[3]) not in done and b[3]["y"] > a[3]["y"] - 0.6 * s and \
                    (abs(b[3]["y"] - p["y"]) < 0.6 * s or abs(b[3]["x"] - p["x"]) < 1.2 * s and b[3]["y"] - p["y"] < 14 * s):
                g.append(b)
        if len(g) < 2:
            continue
        L = [q[3] for q in g]
        done |= {id(e) for e in L}
        s = float(np.median([e["size"] for e in L]))
        if max(abs(e["size"] / s - 1) for e in L) > 0.12 or max(float(np.abs(np.asarray(e["bgr"], float) - np.asarray(L[0]["bgr"], float)).max()) for e in L) > 60:
            continue
        votes = {}
        for e in L:
            votes[id(e["face"])] = votes.get(id(e["face"]), 0) + 1
        face = max((e["face"] for e in L), key=lambda f: (votes[id(f)], use[id(f)]))
        for e in L:
            if (e["face"] is face and abs(e["size"] - s) < 0.01) or not all(face.supports(c) for c in e["text"] if c != " "):
                continue
            r = edit._right(e)
            e["face"], e["size"] = face, s
            w = e["text"].strip().count(" ")
            d = (r - edit._right(e)) / w if w else 0.0
            if w and abs(d) < 0.15 * s:
                e["wsp"] = e.get("wsp", 0.0) + d
            e["fit"] = None
            n += 1
        for key, other in (("y", "x"), ("x", "y")):
            v = [e[key] for e in L]
            if np.ptp(v) < 0.4 * s and np.ptp(v) > 0.05:
                m = float(np.median(v))
                for e in L:
                    e[key] = m
                n += 1
    return n
