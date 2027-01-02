"""흔한 잘못 읽기(1062): 멀리서 찍은 시험지에서 되풀이된 것들. 앞뒤 글만 보고 하나로 정해지는 것만 고친다.

'/(x)' → 'f(x)', 'C 음은' → '다음은', '(단.' → '(단,', 'ㄴ. · f(0)' → 'ㄴ. f(0)', '상수 α' → '상수 a'(쪽에 다른 α가 없을 때), '++50°' → '+50°'"""
import re

import numpy as np

import edit

FIX = [
    (re.compile(r"(?<![\w)\]′'])[/∫ſ](?=[′']{0,2} ?\((?:[a-z]|[−-]?\d{1,2})\))"), "f"),
    (re.compile(r"(?<![A-Za-z])j(?=f[′']{0,2} ?\()"), ""),      # 기운 f의 긴 꼬리를 한 번 더 읽은 것: 'jf(x)' (1065)
    (re.compile(r"(^|\d\. ?)[A-Za-z0-9] ?음(?=(?:은|과|의|을)? ?(?:그림|글|함수|표|중|물음|빈칸|설명|대화|조건|자료|식|곡선|수|두|어느|실험))"), r"\1다음"),
    (re.compile(r"\(단[.·]\s*(?=$|\S)"), "(단, "),
    (re.compile(r"(?<![A-Za-z])([a-z]) (?=[′']{1,2} ?\((?:[a-z]|[−-]?\d{1,2})\))"), r"\1"),      # 'f ′(x)'는 식으로 안 보여 본문 글꼴로 남았다
    (re.compile(r"\b([A-X])[−–-]([C-Z])(?=(?:는|은|에 대한|의|가|를)? ?(?:각각|자료|원소|물질|중|에 대한))"), lambda m: m[1] + "~" + m[2] if ord(m[2]) - ord(m[1]) > 1 else m[0]),
    (re.compile(r"^[+][+−-](?=\d+°)"), "+"),
    (re.compile(r"^([−-])[+−-](?=\d+°)"), r"\1"),
]
FUN = r"[a-z][′']{0,2}\((?:[a-z]|[−-]?\d{1,2})\)"


def _same_line(a, b):
    return abs(a["y"] - b["y"]) < 0.35 * max(a["size"], b["size"])


def run(texts, maths, font=None, S=None):
    """고친 자리들"""
    said = []
    for e in texts:
        t = e["text"]
        for r, to in FIX:
            t = r.sub(to, t)
        t = t.rstrip() if not e["text"].endswith(" ") else t
        if t != e["text"] and all(e["face"].supports(c) for c in t if c != " "):
            said.append(f"{e['text'][:12]} → {t[:12]}")
            e["text"] = t
    T = [e for e in texts if not e.get("rot")]
    # 보기 번호 뒤에 한 번 더 읽힌 점: 'ㄴ.' '· f(0)f(1) <'
    for e in T:
        if not re.match(r"[·.•] ?\S", e["text"]):
            continue
        a = max((q for q in T if q is not e and q["x"] < e["x"] + 0.6 * e["size"] and _same_line(q, e)), key=lambda q: q["x"], default=None)
        if a is not None and re.fullmatch(r"\s*[ㄱ-ㅎ]\.?\s*", a["text"]) and e["x"] - edit._right(a) < 1.2 * e["size"]:
            k = len(e["text"]) - len(e["text"][1:].lstrip())
            e["x"] = edit.char_layout(e)[0][k][0]
            e["text"] = e["text"][k:]
            if not a["text"].strip().endswith("."):
                a["text"] = a["text"].strip() + "."
            said.append(f"{a['text']} {e['text'][:10]}")
    # 표식(동그라미·점)을 이름 앞의 글자로 읽은 것: '·M56', '° 알비레오'
    for e in T:
        m = re.match(r"[·°•○∘] ?(?=[A-Z]\d)|[°○∘] ?(?=[가-힣]{2,6}$)", e["text"])
        if m and len(e["text"]) < 12 and e.get("rest") is None:
            e["x"] = edit.char_layout(e)[0][m.end()][0]
            e["text"] = e["text"][m.end():]
            said.append("표식 " + e["text"][:10])
    said += picks(texts, maths) + heads(texts, maths, font, S) + points(texts, maths, font, S)
    # 부등호 뒤에서 갈라진 수: 'f(0)f(1) <' | '0이면 …'
    for e in T:
        if re.search("(?:" + FUN + r" ?[<>≤≥=]|(?<![A-Za-z])[a-z] ?=)$", e["text"].strip()):      # '일 때, t =' | '0에서 …'도
            b = min((q for q in T if q["x"] > e["x"] and _same_line(q, e)), key=lambda q: q["x"], default=None)
            m = b is not None and re.match(r"([−-]?\d{1,2})(?=[가-힣])", b["text"])
            if m and b["x"] - edit._right(e) < 1.2 * e["size"]:
                e["text"] = e["text"].rstrip() + " " + m.group(1)
                b["x"] = edit.char_layout(b)[0][m.end()][0]
                b["text"] = b["text"][m.end():]
                said.append(e["text"][-14:])
    # α: 쪽의 다른 곳(식 포함)에는 α가 없고 a가 쓰였으면 a다
    n = sum(e["text"].count("α") for e in texts)
    tex = " ".join(str(m.get("latex", "")) for m in maths)
    # 여러 번이면 '상수 α'·'두 상수 α, b'처럼 문자를 소개하는 자리의 것만(두 문항에서 똑같이 잘못 읽었다)
    if n and (n == 1 or n == sum(len(re.findall(r"(?:상수|실수|정수|자연수|미지수) ?α", e["text"])) for e in texts)) and not re.search(r"\\alpha|β|\\beta|θ", tex + " ".join(e["text"] for e in texts)):
        if re.search(r"(?<![A-Za-z\\])a(?![A-Za-z])", tex) or any(re.search(r"(?<![A-Za-z])a(?![A-Za-z])", e["text"]) for e in texts):
            for e in texts:
                if "α" in e["text"] and e["face"].supports("a"):
                    e["text"] = e["text"].replace("α", "a")
                    said.append("α → a")
    lone = [m for m in maths if str(m.get("latex", "")).strip() == "\\alpha"]
    if n + len(lone) == 1 and lone and S is not None:
        rest = " ".join(str(m.get("latex", "")) for m in maths if m is not lone[0]) + " ".join(e["text"] for e in texts)
        if not re.search(r"\\(alpha|beta|theta|gamma)|[αβθγ]", rest) and len(re.findall(r"(?<![A-Za-z\\])a(?![A-Za-z])", rest)) >= 1:
            import formula
            m, p = lone[0], np.vstack(lone[0]["polys"])
            q = formula.make("a", m["tx"] + float(p[:, 0].min()) * m["s"], m["ty"], m["s"] * 100, font or m.get("font"), m["bgr"], S)
            if q:
                m.update(q[0])
                said.append("α → a")
    return said


DIGIT = {"t": "1", "l": "1", "I": "1", "i": "1", "|": "1", "z": "2", "Z": "2", "o": "0", "O": "0", "s": "5", "S": "5", "b": "6", "q": "9", "g": "9", "B": "8"}
CIRC = "①②③④⑤"


def picks(texts, maths=()):
    """수만 있는 다섯 선지에 홀로 낀 글자는 수다: '③ 0 ④ t ⑤ 2' → '④ 1'(흐린 1을 t로, 2를 z로 읽는다). 수가 겹치면 두고 본다. 고친 자리들"""
    said, T = [], [e for e in texts if not e.get("rot")]
    box = lambda m: (m["tx"] + min(float(p[:, 0].min()) for p in m["polys"]) * m["s"], m["tx"] + max(float(p[:, 0].max()) for p in m["polys"]) * m["s"])
    M = [m for m in maths if m.get("polys") and m.get("s") and str(m.get("latex", "")).strip() in DIGIT]
    for a in T:
        if a["text"].strip()[:1] != "①":
            continue
        row = sorted((q for q in T if _same_line(q, a) and a["x"] - 1 <= q["x"] < a["x"] + 45 * a["size"]), key=lambda q: q["x"])
        got, n, at_ = {}, 0, {}                           # 번호 → [(글상자, 자리, 글)], 번호 → 동그라미의 x
        for q in row:
            for m in re.finditer(r"[①-⑳]|[^\s①-⑳]+", q["text"]):
                c = m.group()
                if c in CIRC:
                    if CIRC.index(c) != n:                # 다음 단의 선지거나 차례가 어긋났다
                        n = 9
                        break
                    n += 1
                    got[n] = []
                    at_[n] = edit.char_layout(q)[0][m.start()][0]
                elif n:
                    got[n].append((q, m.start(), c))
            if n == 9:
                break
        if n < 5 or sorted(k for k in got if k < 6) != [1, 2, 3, 4, 5]:
            continue
        num = {k: "".join(c for *_, c in v) for k, v in got.items()}
        # 수식으로 되살린 글자('④'만 있고 뒤의 1이 수식 t)
        void = [k for k, v in num.items() if not v]
        if len(void) == 1 and all(re.fullmatch(r"[−-]?\d{1,3}", v) for v in num.values() if v):
            k = void[0]
            hit = [m for m in M if abs(m["ty"] - a["y"]) < 0.5 * a["size"] and at_[k] + 0.7 * a["size"] < box(m)[0] < min(at_.get(k + 1, 1e9), at_[k] + 4 * a["size"])]
            d = DIGIT[hit[0]["latex"].strip()] if len(hit) == 1 else ""
            if d and d not in num.values():
                mate = min((v[-1][0] for v in got.values() if v), key=lambda q: abs(len(q["text"]) - 1))
                e = {key: v for key, v in mate.items() if key not in ("fit", "rest", "bid", "refs", "id")}
                e.update(text=d, y=a["y"], wsp=0.0, fit=None)
                e["x"] += (sum(box(hit[0])) - e["x"] - edit._right(e)) / 2
                texts.append(e)
                maths[:] = [m for m in maths if m is not hit[0]]
                said.append(f"{CIRC[k - 1]} {hit[0]['latex'].strip()} → {d}")
            continue
        odd = [k for k, v in num.items() if not re.fullmatch(r"[−-]?\d{1,3}", v)]
        if len(odd) != 1 or num[odd[0]].lstrip("−-") not in DIGIT:
            continue
        q, at, c = got[odd[0]][-1]
        d = DIGIT[c[-1]]
        if num[odd[0]][:-1] + d in num.values():
            continue
        mate = next(v[-1][0] for k, v in got.items() if k != odd[0] and v)
        if not q["face"].supports(d) or q["text"].strip() == c:
            q.update(face=mate["face"], size=mate["size"], wsp=0.0)
        q.update(text=q["text"][:at] + c[:-1] + d + q["text"][at + len(c):], fit=None)
        said.append(f"{CIRC[odd[0] - 1]} {c} → {d}")
    return said


def points(texts, maths, font=None, S=None):
    """식이 있는 쪽에 따로 놓인 순서쌍 '(0, 1)'은 수식으로: 본문 글꼴로 그리면 폭이 남아 뒤의 말과 겹친다. 고친 자리들"""
    if S is None or len(maths) < 3:
        return []
    import formula
    said, k = [], formula.scale(maths, texts, font)
    body = [e["size"] for e in texts if len(e["text"]) > 7]
    for e in list(texts):
        t = e["text"].strip()
        if e.get("rot") or e.get("rise") or not body or not formula.PAIR.fullmatch(t):
            continue
        x0, x1 = e["x"], edit._right(e)
        r = formula.make(formula.latex(t), x0 + 0.06 * e["size"], e["y"], float(np.median(body)) * k, font, e["bgr"], S)
        if r and 0.7 < (r[1] - x0) / (x1 - x0) < 1.25:
            maths.append(r[0])
            texts[:] = [q for q in texts if q is not e]
            said.append(t)
    return said


_SP = r"(?:\s|\\[!,;:]|~)*"
_DOT = "(" + _SP + r"(?:\\cdot(?![a-z])|\.|,))"
_UP = lambda c: r"(?:\\(?:mathrm|text|mathbf|operatorname)\s*\{%s%s%s\}|%s)" % (_SP, c, _SP, c)
HEADS = [("ㄱ", re.compile(r"\\(?:lnot|neg)(?![a-z])" + _DOT + "?" + _SP), "", "ㄴㄷ"),       # 보기 기호, 그것으로 읽힌 것, 위에 있을 기호, 아래에 있을 기호
         ("ㄴ", re.compile("(?:" + _UP("L") + r"|\\(?:lfloor|llcorner|sqcup)(?![a-z]))" + _DOT + _SP), "ㄱ", "ㄷㄹ"),
         ("ㄷ", re.compile("(?:" + _UP("C") + r"|\\(?:subset|sqsubset)(?![a-z]))" + _DOT + _SP), "ㄴㄱ", "ㄹ")]


def heads(texts, maths, font=None, S=None):
    """<보기>의 'ㄱ. lim f(x)'를 통째로 수식으로 읽어 '¬·lim'이 된 것: 아래에 'ㄴ.'이나 'ㄷ.'이 나란하면 앞의 두 획을 'ㄱ.'으로 돌려놓는다. 고친 자리들"""
    said = []
    if S is None:
        return said
    import formula
    T = [e for e in texts if not e.get("rot")]
    for m in maths:
        mark, h, above, below = next(((k, r.match(str(m.get("latex", "")).strip()), a, b) for k, r, a, b in HEADS if r.match(str(m.get("latex", "")).strip())), ("", None, "", ""))
        if not h or not m.get("polys"):
            continue
        tex = m["latex"].strip()[h.end():]
        P = sorted(m["polys"], key=lambda p: float(p[:, 0].min()))
        k = 2 if h.group(1) else 1
        if not tex or len(P) <= k:
            continue
        s, left = m["s"], m["tx"] + float(P[0][:, 0].min()) * m["s"]
        # 앞의 두 획과 나머지 사이가 비어 있어야 한다
        if max(float(p[:, 0].max()) for p in P[:k]) > min(float(p[:, 0].min()) for p in P[k:]):
            continue
        mate = [q for q in T if re.match(r"[ㄱ-ㄹ] ?\.", q["text"].strip()) and abs(q["x"] - left) < 0.7 * q["size"]
                and (q["text"].strip()[0] in below and 0 < q["y"] - m["ty"] < 9 * q["size"] or q["text"].strip()[0] in above and 0 < m["ty"] - q["y"] < 9 * q["size"])]
        if not mate:
            continue
        b = min(mate, key=lambda q: abs(q["y"] - m["ty"]))
        if not b["face"].supports(mark):
            continue
        new = {key: v for key, v in b.items() if key not in ("fit", "rest", "bid", "refs", "id")}
        new.update(text=mark + ".", x=b["x"], y=float(m["ty"]), wsp=0.0, fit=None)
        x = m["tx"] + min(float(p[:, 0].min()) for p in P[k:]) * s
        r = formula.make(tex, x, m["ty"], s * 100, font or m.get("font"), m["bgr"], S)
        if not r:
            continue
        m.update(r[0])
        texts.append(new)
        said.append("식 앞의 " + mark + ".")
    return said


def numbers(texts):
    """문항 번호('5.')의 글꼴·굵기·크기는 한 쪽에서 하나다: 셋 가운데 둘 넘게 같으면 나머지도 그것으로. 고친 수"""
    N = [e for e in texts if re.fullmatch(r"\d{1,2}\.", e["text"].strip()) and not e.get("rot")]
    use = {}
    for e in N:
        use.setdefault(id(e["face"]), []).append(e)
    if len(N) < 3:
        return 0
    G = max(use.values(), key=len)
    if len(G) < 2 or len(G) < 0.6 * len(N):
        return 0
    s, col, n = float(np.median([e["size"] for e in G])), {round(e["x"] / G[0]["size"]) for e in G}, 0
    for e in N:
        if e["face"] is not G[0]["face"] and any(abs(round(e["x"] / G[0]["size"]) - c) <= 1 for c in col) and abs(np.log(e["size"] / s)) < 0.25:
            x0, x1 = e["x"], edit._right(e)
            e.update(face=G[0]["face"], size=s, bgr=G[0]["bgr"], wsp=0.0, fit=None)
            e["x"] = x1 - (edit._right(e) - x0) if abs(edit._right(e) - x1) < 0.4 * s else x0
            n += 1
    return n


def level(texts):
    """한 줄, 한 글꼴의 글은 크기도 하나다: 본문의 으뜸 크기와 6% 안에서 다른 것은 으뜸 크기로, 줄의 폭은 띄어쓰기로 지킨다. 고친 수"""
    use = {}
    for e in texts:
        if not e.get("rot") and not e.get("rise") and re.search("[가-힣]", e["text"]):
            d = use.setdefault((id(e["face"]), tuple(np.round(e["bgr"]))), {})
            d[round(e["size"], 1)] = d.get(round(e["size"], 1), 0) + len(e["text"])
    n = 0
    for e in texts:
        d = use.get((id(e["face"]), tuple(np.round(e["bgr"]))))
        if not d or e.get("rot") or e.get("rise"):
            continue
        top = max(d, key=d.get)
        if d[top] < 0.4 * sum(d.values()) or d[top] < 60 or e["size"] == top or abs(e["size"] / top - 1) > 0.06:
            continue
        x1, k = edit._right(e), e["text"].strip().count(" ")
        e["size"] = top
        if k:
            w = (x1 - edit._right(e)) / k
            if abs(w) < 0.15 * top:
                e["wsp"] = e.get("wsp", 0.0) + w
        e["fit"] = None
        n += 1
    return n
