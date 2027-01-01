"""조각난 줄 다시 읽기(1061): 흐린 인쇄에서 한 줄이 여러 글토막과 획·사진 조각으로 갈라지면, 줄을 통째로 다시 읽어 글 하나로 놓는다.
'이레쯤 지나면 오른쪽 절반이'가 '쯤 지나면'·'른쪽 절반이'와 도형 여섯 개로 흩어져 있었다. 줄 읽기는 통짜 줄에서 거의 틀리지 않는다."""
import difflib
import re

import numpy as np

import edit
import facefix
import korean_lm
import proof
import ranked
import sweep

flat = lambda t: re.sub(r"\s", "", t).translate(proof.SAME)


def _rows(texts):
    """같은 밑줄(기준선)에 놓인 비슷한 크기의 글들. 색으로 찍힌 ①②③(ring)은 이미 따로 읽은 것이라 뺀다: 합치면 ③이 지워졌다(1064)"""
    T = [e for e in texts if not e.get("rot") and not e.get("ring") and not e.get("rise") and not e.get("_rev") and not e["face"].italic and np.mean(e["bgr"]) < 170]
    R = []
    for e in sorted(T, key=lambda e: -len(e["text"])):
        for r in R:
            a = r[0]
            if abs(a["y"] - e["y"]) < 0.24 * a["size"] and abs(np.log(e["size"] / a["size"])) < 0.24:
                r.append(e)
                break
        else:
            R.append([e])
    return R


def _spans(row, C, M, W, H):
    """한 줄에서 이어지는 자리: [(x0, x1, 글들, 획들)]. 큰 빈칸·세로선·수식에서 끊는다"""
    s, y = row[0]["size"], float(np.median([e["y"] for e in row]))
    top, bot = y - 0.95 * s, y + 0.3 * s
    I = [(min(q[0] for q in edit.char_layout(e)[0]), max(q[1] for q in edit.char_layout(e)[0]), e, None) for e in row]
    wall = [(b[0], b[2]) for b in M if min(b[3], bot) - max(b[1], top) > 0.3 * s]
    for c in C:
        h = c[3] - c[1]
        if min(c[3], bot) - max(c[1], top) < 0.5 * h:
            if h > 1.5 * s and min(c[3], bot) - max(c[1], top) > 0.6 * s:
                wall.append((c[0], c[2]))
            continue
        if h > 1.3 * s or c[2] - c[0] > 2.2 * s:
            wall.append((c[0], c[2]))
        elif h > 0.08 * s:
            I.append((c[0], c[2], None, c))
    I.sort(key=lambda i: i[0])
    out = []
    for i in I:
        g = out[-1] if out else None
        if g and i[0] - g[1] < 0.8 * s and not any(g[1] - 2 < (a + b) / 2 < i[0] + 2 for a, b in wall):
            g[1] = max(g[1], i[1])
            g[2].append(i)
        else:
            out.append([i[0], i[1], [i]])
    for x0, x1, g in out:
        while g and g[0][2] is None and any(-1.2 * s < g[0][0] - b_ < 1.2 * s for _, b_ in wall):       # 수식 옆의 획은 수식의 것이다
            g = g[1:]
        while g and g[-1][2] is None and any(-1.2 * s < a_ - g[-1][1] < 1.2 * s for a_, _ in wall):
            g = g[:-1]
        if not g:
            continue
        x0, x1 = g[0][0], max(i[1] for i in g)
        E, K = [i[2] for i in g if i[2] is not None], [i[3] for i in g if i[3] is not None]
        X = sorted((i[0], i[1]) for i in g if i[2] is not None)
        if E and (any(c[3] - c[1] > 0.4 * s for c in K) or any(b[0] < a[1] - 0.4 * s for a, b in zip(X, X[1:]))):       # 흩어진 획이 있거나 글이 겹쳐 놓였다
            yield x0, x1, E, K, s, y


def strange(t):
    """낯선 말의 셈: 사전에 없는 말 2, 말은 되지만 쓰인 적도 뒷받침도 없는 말('식문하는', '노함수를') 1"""
    L, n = korean_lm.lexicon(), 0
    for w in t.split():
        k = "".join(re.findall("[가-힣]", w))
        if len(k) > 1 and not L.backed(k):
            n += 2 if not L.known(k) else not L.count(k)
    return n


def _tilted(E, texts, y, s):
    """휘어 찍힌 줄은 한쪽 끝이 밑줄에서 벗어난다: 처음 읽을 때의 잉크 상자까지 (위, 아래)로 넓힌다. 이웃 줄은 넘지 않는다.
    평평한 상자로 자르니 왼쪽 글자의 머리가 잘려 '함수의 도함수를'이 '암구의 노함수를'이 되었다"""
    F = [f for f in (e.get("fit") for e in E) if f is not None and getattr(f, "H", None) is not None]
    top, bot = y - 0.95 * s, y + 0.3 * s
    if not F:
        return top, bot
    x0, x1 = min(e["x"] for e in E), max(edit._right(e) for e in E)
    O = [e for e in texts if not any(e is q for q in E) and e["x"] < x1 and edit._right(e) > x0]
    up = max([e["y"] + 0.25 * e["size"] for e in O if e["y"] < y - 0.5 * s], default=0)
    down = min([e["y"] - 0.95 * e["size"] for e in O if e["y"] > y + 0.5 * s], default=1e9)
    a, b = min(f.y0 for f in F) - 1, max(f.y0 + f.H for f in F) + 1
    return min(top, max(a, up, top - 0.8 * s)), max(bot, min(b, down, bot + 0.8 * s))


def run(texts, maths, images, pools, gray, u, W, H, read, S):
    """다시 놓은 줄 목록"""
    said = []
    C = sweep._residue(texts, maths, [], gray, u, W, H, S)
    M = [edit.bbox(m, W, H) for m in maths]
    for row in _rows(texts):
        for x0, x1, E, K, s, y in list(_spans(row, C, M, W, H)):
            E = [e for e in E if any(e is t for t in texts)]
            if not E or any(re.search("[₀-₉⁰¹²³⁴-⁹→⇌]", e["text"]) for e in E):       # 화학식·첨자는 전용 단계가 맞춘 것이다('H₂O'가 'Hz0'으로 되돌아갔다)
                continue
            old = max(E, key=lambda e: len(e["text"]))
            if any((e["face"].weight >= 600) != (old["face"].weight >= 600) and len(flat(e["text"])) > 1 for e in E):
                continue                                   # 굵은 낱말이 섞인 줄은 일부러 나눈 것이다
            near = [m[2] for m in M if min(m[3], y) - max(m[1], y - 0.7 * s) > 0.3 * s and x0 - 0.6 * s < m[2] < x0 + 0.5 * s]       # 앞 식의 끝 글자가 잘려 들어오지 않게
            left = max([x0 - 0.12 * s] + [q + 1 for q in near])
            top, bot = _tilted(E, texts, y, s)
            b = (max(0, int(left)), max(0, int(top)), min(W, int(x1 + 0.12 * s) + 1), min(H, int(bot) + 1))
            ink, _ = ranked.gray_line(gray, b)
            v = read(ink) if ink is not None else None
            if not v or v["conf"] < 82:
                continue
            t = re.sub(r"\s+", " ", " ".join(v["words"])).strip()
            head = min(E, key=lambda e: e["x"])["text"].lstrip()[:1]
            if head and head in ranked.CIRC and t[0] not in ranked.CIRC:      # 선지 번호는 줄 읽기가 자주 빠뜨린다('⑤ ㄱ, ㄴ, ㄷ')
                if E[0]["face"].supports(head) and old["face"].supports(head):
                    t = head + " " + re.sub(r"^[0-9@©®OQ(]{1,2}\)? (?=\S)", "", t)
                else:
                    continue
            if t[:1] in ranked.CIRC and head not in ranked.CIRC and min([np.percentile(gray[int(q[1]):int(q[3]) + 1, int(q[0]):int(q[2]) + 1], 10) for q in K if q[2] <= min(e["x"] for e in E) + 2], default=0) > 120:
                continue                                   # 글 앞의 노란 꽃무늬 글머리를 ①로 읽은 것
            a, n = [flat(e["text"]) for e in sorted(E, key=lambda e: e["x"])], flat(t)
            if len(n) < 2 or not sweep.GOOD.fullmatch(t) or not all(old["face"].supports(c) for c in t if c != " "):
                continue
            if any(len(w) == 1 and w in "O0oㅇQDC·.,-−—|lI1" and not any(q.startswith(w) or q.endswith(w) for q in a) for w in (t.split(" ")[0], t.split(" ")[-1])):
                continue                                   # 이름표 옆의 별·점을 글자로 읽은 것
            hit = sum(m.size for q in a for m in difflib.SequenceMatcher(None, q, n, autojunk=False).get_matching_blocks())
            if hit < 0.72 * sum(map(len, a)) or len(n) < max(map(len, a)) - 1:
                continue
            if t.count("(") != t.count(")") and "".join(a).count("(") == "".join(a).count(")"):
                continue                                   # 옆 수식의 괄호 반쪽이 끼었다
            if len(E) == 1:                                # 문장 부호는 가까이서 읽은 것이 낫다(', '를 '. '로)
                at, w = [i for i, c in enumerate(t) if c != " "], list(t)
                for op, i0, i1, j0, j1 in difflib.SequenceMatcher(None, a[0], n, autojunk=False).get_opcodes():
                    if op == "replace" and i1 - i0 == j1 - j0:
                        for p, q in zip(range(i0, i1), range(j0, j1)):
                            if a[0][p] in ".,:;'" and n[q] in ".,:;'":
                                w[at[q]] = a[0][p]
                t = "".join(w)
                n = flat(t)
            if len(E) == 1 and n == a[0]:
                continue
            if len(E) == 1 and strange(t) > strange(old["text"]):      # 어두운 바탕에서 '삼각함수는'을 '점식암구는'으로 바꿔 놓았다: 아는 말을 모르는 말로 바꾸지 않는다
                continue
            e = dict(old, text=t, x=float(x0), y=y)
            z = gray[b[1]:b[3], b[0]:b[2]].astype(np.float32)
            hi, lo = float(np.percentile(z, 90)), float(np.percentile(z, 1.5))
            if hi - lo < 40:
                continue
            k = np.clip((hi - 6 - z) / max(30.0, hi - 6 - lo), 0, 1)
            ys, xs = np.nonzero(k > 0.3)
            if len(xs) < 12:
                continue
            p, q, c, d = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
            f = S.LineFit(t, t.split(" "), k[p:q, c:d], b[0] + c, b[1] + p)
            f.amp_free = False
            r = f.fine(old["face"])
            if r is None or abs(r["size"] / old["size"] - 1) > 0.12 or r["score"] < 0.42:
                continue
            e.update(size=r["size"], x=r["x"], y=r["y"], wsp=r["wsp"], score=r["score"], fit=None)
            for w in ("alts", "ctx"):
                e.pop(w, None)
            i = next(i for i, w in enumerate(texts) if w is old)
            texts[i] = e
            texts[:] = [w for w in texts if not any(w is o for o in E)]
            box = (min([b[0]] + [q[0] for q in K]), min([b[1]] + [q[1] for q in K]), max([b[2]] + [q[2] for q in K]), max([b[3]] + [q[3] for q in K]))
            sweep._drop(pools, box, W, H)
            images[:] = [m for m in images if not (lambda g: g[0] >= box[0] - 3 and g[1] >= box[1] - 3 and g[2] <= box[2] + 3 and g[3] <= box[3] + 3)(edit.bbox(m, W, H))]
            said.append(f"{'|'.join(a)[:40]} → {t[:40]}")
    return said
