"""마지막 대조(1061): 다 정해진 글줄을 스캔에서 통째로 다시 읽어, 다르게 읽힌 글자만 두 가지로 그려 본다.
줄을 통째로 읽히면 거의 틀리지 않는데(우리 프린트의 긴 줄 100%), 낱말로 나누고 잇고 고치는 사이에 깨지는 글자가 있었다.
다시 읽은 글자가 스캔에 더 잘 겹칠 때만 바꾼다."""
import difflib
import re

import edit
import facefix
import ranked

SAME = str.maketrans({"-": "−", "–": "−", "—": "−", "‘": "'", "’": "'", "“": '"', "”": '"', "·": "·", "ㆍ": "·", "∙": "·", "•": "·", "…": "⋯", "×": "x", "✕": "x", "〈": "<", "〉": ">", "ℓ": "l", **dict(zip("₀₁₂₃₄₅₆₇₈₉⁰¹²³⁴⁵⁶⁷⁸⁹", "0123456789" * 2))})


def _box(e, others):
    X, s = edit.char_layout(e)[0], e["size"]
    x0, x1 = min(q[0] for q in X), max(q[1] for q in X)
    a, b, y0, y1 = x0 - 0.12 * s, x1 + 0.12 * s, e["y"] - 0.93 * s, e["y"] + 0.27 * s
    for o in others:                                       # 옆 토막의 글자가 끼지 않게
        if min(y1, o[3]) - max(y0, o[1]) > 0.3 * s:
            if x1 - 0.2 * s < o[0] < b:
                b = max(x1, o[0] - 1)
            if a < o[2] < x0 + 0.2 * s:
                a = min(x0, o[2] + 1)
    return int(a), int(y0), int(b) + 1, int(y1) + 1


def _left(gray, x0, x1, y, s):
    """글의 새 끝(x0)과 옛 끝(x1) 사이에 글자 키의 잉크가 서 있나"""
    z = gray[max(0, int(y - 0.8 * s)):int(y), max(0, int(x0 + 0.05 * s)):int(x1 + 0.1 * s)]
    if z.shape[0] < 5 or z.shape[1] < 2:
        return False
    return bool(((z < 170).any(1)).mean() > 0.5)


def run(texts, maths, gray, W, H, read, S):
    """고친 곳 목록 '앞→뒤'"""
    B = [(id(e), edit.bbox(e, W, H)) for e in list(texts) + list(maths)]
    said = []
    for e in texts:
        t = e["text"]
        if e.get("rot") or e.get("rise") or e.get("_rev") or len(re.sub(r"\s", "", t)) < 2:
            continue
        b = _box(e, [q for i, q in B if i != id(e)])
        if b[0] < 0 or b[1] < 0 or b[2] > W or b[3] > H:
            continue
        ink, _ = ranked.gray_line(gray, b)
        if ink is None:
            continue
        v = read(ink)
        if not v or v["conf"] < 80:
            continue
        at = [i for i, c in enumerate(t) if not c.isspace()]
        a, n, p = [t[i].translate(SAME) for i in at], [c[0].translate(SAME) for c in v["chars"]], v["probs"]
        if len(n) != len(p) or not 0.6 < len(n) / len(a) < 1.6:
            continue
        ops = [o for o in difflib.SequenceMatcher(None, a, n, autojunk=False).get_opcodes() if o[0] != "equal"]
        if not ops or sum(max(o[2] - o[1], o[4] - o[3]) for o in ops) > max(2, 0.4 * len(a)):
            continue
        f = facefix._fit(e, gray, S)
        if f is None:
            continue
        old = f.fine(e["face"])
        if old is None:
            continue
        for op, i0, i1, j0, j1 in reversed(ops):
            new, sure = "".join(c[0] for c in v["chars"][j0:j1]), min(p[j0:j1], default=min(p[max(0, j0 - 1):j0 + 1], default=0))
            if op == "replace" and i1 - i0 == j1 - j0 == 1 and a[i0] in ".,:;'" and new in ".,:;'":
                continue                                   # ','와 '.'은 가까이서 읽은 앞의 판정이 낫다
            speck = op == "delete" and i0 == 0 and i1 == 1 and a[0] in "·.,'−`:;"      # 줄 앞의 점: 옆 선의 끝토막을 읽은 것
            if sure < 0.8 or not speck and op != "replace" and (i0 == 0 or i1 == len(a)) and not re.fullmatch(r"[0-9A-Za-z가-힣]*", new + "".join(a[i0:i1])):
                continue                                   # 줄 끝의 점·따옴표는 얼룩일 때가 많다
            if not all(e["face"].supports(c) for c in new):
                continue
            t = e["text"]
            lo = at[i0] if i0 < len(at) else len(t)
            hi = at[i1 - 1] + 1 if i1 > i0 else lo
            w = t[:lo] + new + t[hi:]
            if speck:                                      # 앞의 점을 떼고 나머지는 그 자리 그대로
                w = w.lstrip()
                e.update(x=edit.char_layout(e)[0][len(t) - len(w)][0], text=w)
                said.append(f"{a[0]}→∅")
                break
            g = S.LineFit(w, w.split(" "), f.mat, f.x0, f.y0)
            g.amp_free = False
            r = g.fine(e["face"])
            if r is None or r["score"] < old["score"] + (0.0 if sure > 0.97 and op == "replace" else 0.006):
                continue
            end = edit._right(dict(e, text=w, size=r["size"], x=r["x"], wsp=r["wsp"]))
            wall = min((q[0] for i, q in B if i != id(e) and q[0] > end - 2 and q[1] < e["y"] and q[3] > e["y"] - 0.7 * e["size"]), default=W)
            if op == "delete" and i1 == len(a) and _left(gray, end, min(wall - 0.12 * e["size"], end + 0.5 * e["size"]), e["y"], e["size"]):
                continue                                   # 지우려는 끝 글자의 잉크가 그 자리에 있다(NaCl의 l: 읽은 칸이 좁아 l이 반쯤 잘렸다)
            said.append(f"{t[lo:hi] or '∅'}→{new or '∅'}")
            e.update(text=w, size=r["size"], x=r["x"], y=r["y"], wsp=r["wsp"], score=r["score"])
            old, d = r, len(new) - (hi - lo)
            at = [i for i, c in enumerate(w) if not c.isspace()]
    return said
