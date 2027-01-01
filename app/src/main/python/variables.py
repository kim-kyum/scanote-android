"""한글 글 속의 변수('상수 a의', '함수 f(x)의')를 LaTeX 수식으로(사용자, 1061).
한글 글꼴의 곧은 a로 그려져 스캔과 달랐다. 글자마다 스캔의 획에 두 글꼴을 겹쳐 보아 기운 쪽이 맞을 때만 바꾼다
(보기의 'A는', 'X와 Y', 단위 'cm'처럼 곧게 찍힌 것은 그대로)."""
import functools
import math
import re

import cv2
import numpy as np
from PIL import Image, ImageDraw

import edit
import formula

FORMULA = re.compile(r"(?:[a-z][′']{0,2}\((?:[a-z]|[−-]?\d{1,2})\)){1,3}\s*[<>=≤≥]\s*[−-]?\s*\d{1,2}|[a-z][²³]|[a-z]\s*=\s*[a-z][′']{0,2}\([a-z]\)|[a-z]{1,2}|[a-z][′']{0,2}\((?:[a-z]|\d{1,2})\)|[a-z]\s*=\s*[−-]?\s*\d*[a-z]?[²³]?(?:\s*[+−-]\s*\d*[a-z]?[²³]?){0,3}|[A-Z]")      # 한글 없는 짧은 식: ab, f′(x), x = 1, 원점 O
TWO = re.compile(r"[A-Za-zα-ω]")
ONE = re.compile(r"(?<![A-Za-z.'’/·])[A-Za-zα-ω](?![A-Za-z'’/])|(?<![A-Za-z.'’/·0-9])[a-z](?=[a-z](?![A-Za-z'’/]))|(?<=[a-z])(?<![A-Za-z.'’/·0-9][a-z])[a-z](?![A-Za-z'’/])")      # 홀로 선 글자와 두 글자 곱(ab)


@functools.lru_cache(8192)
def tight(face, text, px=200):
    """그 글을 px 크기로 그렸을 때 잉크만의 상자(기준선 왼쪽 끝이 0, 0). PIL의 getbbox는 빈칸(글자 폭·기준선까지)도 넣어
    ㄷ·−·+처럼 떠 있거나 좁은 글자의 크기가 어긋났다(1061)"""
    f = face.pil(px)
    b = f.getbbox(text, anchor="ls")
    if not b or b[2] <= b[0]:
        return None
    m = px // 4
    im = Image.new("L", (int(b[2] - b[0]) + 2 * m, int(b[3] - b[1]) + 2 * m), 0)
    ImageDraw.Draw(im).text((m - b[0], m - b[1]), text, fill=255, font=f, anchor="ls")
    k = im.point(lambda v: 255 if v > 90 else 0).getbbox()
    return None if not k else (k[0] - m + b[0], k[1] - m + b[1], k[2] - m + b[0], k[3] - m + b[1])


@functools.lru_cache(4096)
def _shape(face, ch, h):
    """글 하나를 잉크 높이 h로 그린 진하기(0~1)"""
    px = 8 * h
    b = tight(face, ch, px)
    if not b or b[3] <= b[1]:
        return None
    if b[3] - b[1] < 0.75 * px:                            # 낮은 글자는 더 크게 그려 같은 선명도로
        px = min(1600, int(px * px / max(1, b[3] - b[1])))
        b = tight(face, ch, px)
    im = Image.new("L", (b[2] - b[0], b[3] - b[1]), 0)
    ImageDraw.Draw(im).text((-b[0], -b[1]), ch, fill=255, font=face.pil(px), anchor="ls")
    k = h / im.size[1]
    return np.asarray(im.resize((max(2, round(im.size[0] * k)), h), Image.BOX), np.float32) / 255


def _each(gray, x0, x1, top, bot, tol):
    """그 자리의 잉크 덩어리를 하나씩(옆 괄호나 표의 선과 한데 묶지 않고): [(진하기 그림, 상자)]"""
    X0, Y0, X1, Y1 = max(0, int(x0 - tol)) - 6, max(0, int(top)), min(gray.shape[1], int(x1 + tol) + 6), min(gray.shape[0], int(bot))
    X0 = max(0, X0)
    z = gray[Y0:Y1, X0:X1].astype(np.float32)
    if min(z.shape) < 6:
        return []
    paper, dark = float(np.percentile(z, 90)), float(np.percentile(z, 2))
    if paper - dark < 50:
        return []
    s = np.clip((paper - 8 - z) / (paper - 8 - dark), 0, 1)
    n, cc, st, ct = cv2.connectedComponentsWithStats((s > 0.4).astype(np.uint8), connectivity=8)
    out = []
    for i in range(1, n):
        a, b, w, h, k = st[i]
        if k > 8 and h >= 6 and w >= 3 and a > 0 and a + w < s.shape[1] and b > 0 and b + h < s.shape[0] and x0 - tol <= X0 + ct[i][0] <= x1 + tol:
            out.append((s[b:b + h, a:a + w] * (cc[b:b + h, a:a + w] == i), (X0 + a, Y0 + b, X0 + a + w, Y0 + b + h)))
    return out


def _match(ink, face, ch):
    """스캔의 글자(높이를 맞춘 진하기 그림)와 그 글꼴의 글자가 닮은 정도: 왼쪽·오른쪽으로 조금씩 밀며 가장 큰 값"""
    g = _shape(face, ch, ink.shape[0])
    if g is None:
        return 0.0
    w = max(ink.shape[1], g.shape[1]) + 4
    pad = lambda z, x: cv2.GaussianBlur(np.pad(z, ((3, 3), (x + 3, w - z.shape[1] - x + 3))), (0, 0), max(0.8, 0.045 * ink.shape[0]))
    a, best = pad(ink, (w - ink.shape[1]) // 2), 0.0
    for d in range(-3, 4):
        x = (w - g.shape[1]) // 2 + d
        if 0 <= x <= w - g.shape[1]:
            b = pad(g, x)
            best = max(best, float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-9)))
    return best


def _scan(gray, x0, x1, top, bot, tol=None):
    """줄의 x0~x1 자리에 있는 글자 하나의 잉크: (진하기 그림, 쪽 좌표의 상자) 또는 None"""
    m = int(0.35 * (bot - top))
    X0, Y0, X1, Y1 = max(0, int(x0) - m), max(0, int(top)), min(gray.shape[1], int(x1) + m), min(gray.shape[0], int(bot))
    if X1 - X0 < 4 or Y1 - Y0 < 6:
        return None
    z = gray[Y0:Y1, X0:X1].astype(np.float32)
    paper, dark = float(np.percentile(z, 90)), float(np.percentile(z, 2))
    if paper - dark < 50:
        return None
    s = np.clip((paper - 8 - z) / (paper - 8 - dark), 0, 1)
    n, cc, st, ct = cv2.connectedComponentsWithStats((s > 0.4).astype(np.uint8), connectivity=8)
    tol = 0.12 * (x1 - x0) + 1 if tol is None else tol
    on = [i for i in range(1, n) if x0 - tol <= X0 + ct[i][0] <= x1 + tol and st[i][4] > 4]
    if not on:
        return None
    a, b = min(st[i][0] for i in on), max(st[i][0] + st[i][2] for i in on)
    c, d = min(st[i][1] for i in on), max(st[i][1] + st[i][3] for i in on)
    if a <= 0 or b >= s.shape[1] or d - c < 6 or b - a > 1.9 * (x1 - x0) + 2:      # 옆 글자와 붙었다
        return None
    return s[c:d, a:b] * np.isin(cc[c:d, a:b], [0] + on), (X0 + a, Y0 + c, X0 + b, Y0 + d)


def _start(gray, x, y, s):
    """x 오른쪽에서 처음 만나는 잉크의 자리(1em 안)"""
    z = gray[max(0, int(y - 0.85 * s)):int(y + 0.12 * s), int(x) + 1:int(x + 1.1 * s)].astype(np.float32)
    if z.size == 0 or np.percentile(z, 95) - z.min() < 50:
        return None
    on, k = (z < 0.5 * (np.percentile(z, 95) + z.min())).any(0), 0
    while k < len(on) and on[k]:                           # x에 걸린 앞 글자의 꼬리는 지나간다
        k += 1
    on = np.nonzero(on[k:])[0]
    return int(x) + 1 + k + int(on[0]) if len(on) else None


def _slice(gray, x0, x1, y, s, face, c):
    """뒷글자와 붙은 글자(a의): 앞쪽 빈틈에서 그 글자의 폭만큼만 잘라 본다"""
    q = tight(face, c)
    w, h = (q[2] - q[0]) / 200 * s, (q[3] - q[1]) / 200 * s
    a, top, bot = max(0, int(x0 - 0.2 * s)), max(0, int(y + q[1] / 200 * s - 0.1 * s)), int(y + q[3] / 200 * s + 0.08 * s)
    z = gray[top:bot, a:int(x1 + 0.6 * s)].astype(np.float32)
    if z.size == 0 or np.percentile(z, 95) - z.min() < 50:
        return None
    lo, hi = float(z.min()), float(np.percentile(z, 95))
    on = (z < (lo + hi) / 2).any(0)
    best = None
    for k in range(1, len(on)):
        if on[k] and not on[k - 1] and abs(a + k - x0) < 0.25 * s:
            for d in (0.94, 1.0, 1.06):
                p = np.clip((hi - z[:, k:k + int(round(w * d))]) / (hi - lo), 0, 1)
                ys = np.nonzero((p > 0.3).any(1))[0]
                if len(ys) < 0.7 * h:
                    continue
                p = p[ys[0]:ys[-1] + 1]
                m = _match(p, face, c)
                if best is None or m > best[0]:
                    best = (m, p, (a + k, top + int(ys[0]), a + k + p.shape[1], top + int(ys[-1]) + 1))
    return (best[1], best[2]) if best and best[0] > 0.72 else None


def _find(faces, names):
    name = lambda f: re.split(r"[\\/]", str(f.path))[-1].lower()
    return next((f for k in names for f in faces if name(f).startswith(k)), None)


def rounded(texts, faces, gray):
    """식을 하나도 못 찾은 쪽의 수식 글꼴: 글 속의 홀로 선 변수들이 곧은 꼴(STIX)과 뚜렷이 더 닮았으면 False, 아니면 흔히 쓰이는 둥근 꼴(True)"""
    st, lm, d = _find(faces, ("stixtwotext-italic",)), _find(faces, ("lmroman10-italic",)), []
    if st is None or lm is None:
        return lm is not None
    for e in texts:
        if e.get("rot") or e.get("rise") or len(d) >= 40:
            continue
        for m in ONE.finditer(e["text"]):
            if m.group() in "xyabcfgkntvzpqr":
                r = _scan(gray, *edit.char_layout(e)[0][m.start()], e["y"] - 0.95 * e["size"], e["y"] + 0.35 * e["size"])
                a, b = (_match(r[0], st, m.group()), _match(r[0], lm, m.group())) if r else (0, 0)
                if max(a, b) > 0.75:                       # 바로 선 글자나 잘못 읽은 것은 세지 않는다
                    d.append(b - a)
    return not d or float(np.median(d)) > -0.08


def numbers(texts, faces, gray, light=False):
    """보기의 수('② −1')와 표 칸의 수: 스캔의 숫자가 수식 글꼴(STIX)에 더 닮았으면 그 글꼴로. 바꾼 수"""
    up = _find(faces, ("lmroman10-regular", "stixtwotext-regular") if light else ("stixtwotext-regular", "lmroman10-regular"))
    if up is None:
        return 0
    seen = []
    for e in texts:
        m = re.fullmatch(r"([①-⑳]?)\s*([−-]?)\s*(\d{1,4}(?:\.\d+)?)\s*", e["text"])
        if not m or e.get("rot") or e.get("rise") or e["face"] is up :
            continue
        xs = edit.char_layout(e)[0]
        r = _scan(gray, xs[m.start(3)][0], xs[m.end(3) - 1][1], e["y"] - 0.95 * e["size"], e["y"] + 0.35 * e["size"], 0.3 * e["size"])
        if r:
            seen.append((e, m, r[1], _match(r[0], up, m[3]) - _match(r[0], e["face"], m[3])))
    sure = [s for s in seen if s[1][1]]                    # 보기에 붙은 수로 쪽의 글꼴을 정하고, 따로 선 수(표 칸의 0)는 저마다도 닮아야 한다
    if len(sure) < 4 or np.median([s[3] for s in sure]) < 0.015:
        return 0
    seen = sure + [s for s in seen if not s[1][1] and s[3] > -0.03]
    g = tight(up, "0")
    size = float(np.median([(b[3] - b[1]) / ((g[3] - g[1]) / 200) for _, _, b, _ in seen]))
    for e in texts:                                        # 표 칸에 홀로 선 +, −도 그 글꼴로
        t = e["text"].strip()
        if t in ("+", "−", "-", "±") and not e.get("rot") and e["face"] is not up:
            x = (e["x"] + edit._right(e)) / 2
            r = max(_each(gray, e["x"], edit._right(e), e["y"] - 0.95 * e["size"], e["y"] + 0.35 * e["size"], 0.3 * e["size"]), key=lambda k: k[0].sum(), default=None)
            t = t.replace("-", "−")
            q = tight(up, t)
            if r:
                x, y = (r[1][0] + r[1][2]) / 2, (r[1][1] + r[1][3]) / 2
                e["y"] = y - (q[1] + q[3]) / 400 * size
            e.update(text=t, face=up, size=size, wsp=0.0, x=x - (q[0] + q[2]) / 400 * size)
    for e, m, b, _ in seen:
        t = ("−" if m[2] else "") + m[3]
        s = size if abs(size / e["size"] - 1) < 0.25 else e["size"]
        f = up.pil(200)
        q = dict(e, text=t, face=up, size=s, wsp=0.0, x=b[2] - tight(up, t)[2] / 200 * s)
        if m[1]:
            e.update(text=m[1], wsp=0.0)
            q["fit"] = None
            q.pop("id", None)
            texts.insert(next(n for n, v in enumerate(texts) if v is e) + 1, q)
        else:
            e.update(q)
    return len(seen)


def funcs(t, maths):
    """글 속의 sin 2α, cos²x + 1 …. 로마자 변수만 붙은 것(sin x)은 식이 있는 쪽이거나 한글 글일 때만(영어 낱말 tan·sin과 헷갈리지 않게)"""
    return [m for m in formula.FUNC.finditer(t) if maths or re.search("[가-힣]", t) or re.search("[0-9α-ω]", m.group()) or not re.sub("%s|[^A-Za-z]" % formula.NAMES, "", t)]


def _stands(gray, e, t, spans, it, up):
    """프라임이 붙은 대문자(점 P′)가 곧게 찍혔나: 스캔의 획을 기운 꼴·곧은 꼴과 견준다. 모르겠으면 곧은 것(교과서의 점 이름)"""
    xs, d = edit.char_layout(e)[0], []
    for a, b in spans:
        for i in range(a, b):
            if t[i].isupper() and up is not None:
                r = max(_each(gray, *xs[i], e["y"] - 0.95 * e["size"], e["y"] + 0.3 * e["size"], 0.3 * e["size"]), key=lambda k: max(_match(k[0], up, t[i]), _match(k[0], it, t[i])), default=None)
                if r:
                    d.append(_match(r[0], up, t[i]) - _match(r[0], it, t[i]))
    return not d or float(np.median(d)) > -0.02


def alpha(t):
    """β와 나란한 Ω는 둥근 α를 잘못 읽은 것이다('두 각 Ω, β를')"""
    return re.sub(r"(?<![0-9kMm])Ω(?=\s*[,+−–-]\s*β)|(?<=β[,+−–-])Ω|(?<=β[,+−–-] )Ω", "α", t)


def slant(texts, maths, faces, gray, font, S, light=False):
    """수식 요소로 바꾼 짧은 식들. light: 이 쪽의 수식이 가는 TeX 글꼴이다"""
    it = _find(faces, ("lmroman10-italic", "stixtwotext-italic") if light else ("stixtwotext-italic", "lmroman10-italic"))
    if it is None:
        return []
    for e in texts:
        if "β" in e["text"] and "Ω" in e["text"] and e["face"].supports("α"):
            e["text"] = alpha(e["text"])
    seen, named = [], {}                                   # named: 이름 있는 함수(sin 2α)가 든 글
    for e in texts:
        fc = e["face"]
        if e.get("rot") or e.get("rise") or fc.italic or e.get("sk") or not (re.search("[가-힣]", e["text"]) or FORMULA.fullmatch(e["text"].strip()) or formula.FUNC.search(e["text"]) or formula.primes(e["text"])):
            continue
        xs, top, bot = edit.char_layout(e)
        own = {m.start(): None for m in funcs(e["text"], maths)}
        own.update({a: None for a, _ in formula.primes(e["text"])})
        if own:
            named[id(e)] = (e, own)
        for m in list((TWO if FORMULA.fullmatch(e["text"].strip()) else ONE).finditer(e["text"])):
            i, c = m.start(), m.group()
            r = _scan(gray, *xs[i], e["y"] - 0.95 * e["size"], e["y"] + 0.35 * e["size"])
            if r is None and c.islower():
                r = max((k for k in _each(gray, *xs[i], e["y"] - 0.95 * e["size"], e["y"] + 0.35 * e["size"], 0.32 * e["size"])), key=lambda k: _match(k[0], it, c), default=None)
                r = r if r and _match(r[0], it, c) > 0.8 else None
            if r is None and maths and c in "abckmnptxyzα":
                r = _slice(gray, *xs[i], e["y"], e["size"], it, "a" if c == "α" else c)
            if r and c == "α" and it.supports("α") and "β" not in e["text"] and _match(r[0], it, "a") > _match(r[0], it, c):     # 기운 a를 α로 읽은 것
                c = "a"
                e["text"] = e["text"][:i] + c + e["text"][i + 1:]
            if r:
                seen.append((e, i, c, _match(r[0], it, c) - _match(r[0], fc, c), r[1]))
    if not seen and not named:
        return []
    need = {}                                              # 쪽의 소문자가 대체로 기울었으면 한 글자의 흔들림은 봐준다. 대문자(점 P, 물질 X)는 따로 본다
    lone = 0.02 if maths else 0.1                          # 식이 있는 쪽의 홀로 선 소문자는 대개 변수다
    for up in (False, True):
        D = [d for _, _, c, d, _ in seen if c.isupper() == up]
        need[up] = -0.07 if len(D) >= 3 and np.median(D) > 0.05 else 0.1 if up else lone
    pick = {}
    for e, i, c, d, b in seen:
        if d > (0.03 if len(e["text"].strip()) == 1 and maths else need[c.isupper()]):
            pick.setdefault(id(e), (e, {}))[1][i] = b
    for k, (e, at) in named.items():
        q, xs = pick.setdefault(k, (e, {}))[1], edit.char_layout(e)[0]
        for i in at:
            x = _start(gray, xs[i][0] - 0.12 * e["size"], e["y"], e["size"])
            q[i] = (xs[i][0] + 0.04 * e["size"] if x is None or abs(x - xs[i][0]) > 0.35 * e["size"] else x, 0, 0, 0)
    done, k_ = [], formula.scale(maths, texts, font)
    body = [e["size"] for e in texts if len(e["text"]) > 7]
    body = float(np.median(body)) if body else 1.0
    for e, at in pick.values():
        xs, t, s = edit.char_layout(e)[0], e["text"], e["size"]
        fn = [(m.start(), m.end()) for m in funcs(t, maths)] if id(e) in named else []
        pr = [(a, b) for a, b in formula.primes(t) if not any(a < q and b > p for p, q in fn)] if id(e) in named else []
        fn += pr
        runs = sorted(fn + [(m.start(), m.end()) for m in formula.RUN.finditer(t) if any(m.start() <= i < m.end() for i in at) and not any(m.start() < q and m.end() > p for p, q in fn)])
        for n in range(len(runs) - 1, 0, -1):              # 붙은 두 글자(ab)는 한 식으로
            if runs[n - 1][1] == runs[n][0]:
                runs[n - 1:n + 1] = [(runs[n - 1][0], runs[n][1])]
        whole = FORMULA.fullmatch(t.strip()) is not None
        if whole:
            runs = [(len(t) - len(t.lstrip()), len(t.rstrip()))]
        stand = bool(pr) and _stands(gray, e, t, pr, it, _find(faces, ("lmroman10-regular", "stixtwotext-regular") if light else ("stixtwotext-regular", "lmroman10-regular")))
        parts, k, end = [], 0, None
        for a_, b_ in runs + [(len(t), len(t))]:
            a = k + len(t[k:a_]) - len(t[k:a_].lstrip())
            if t[a:a_].strip():
                p = dict(e, text=t[a:a_].rstrip(), x=xs[a][0])
                if end is not None:                        # 식 다음 말은 스캔에서 그 말이 시작하는 자리에('f(x)는'의 는이 괄호와 겹쳤다)
                    lsb = tight(e["face"], p["text"][0])[0] / 200 * s
                    x_ = _start(gray, end - 0.08 * s, e["y"], s)
                    x_ = end + 0.04 * s if x_ is None or x_ < end - 0.02 * s else x_
                    n_, d_ = p["text"].count(" "), x_ - lsb - p["x"]
                    if abs(d_) < 0.9 * s:
                        p["x"] += d_
                        if n_ and e["face"].adv(" ") * s + e.get("wsp", 0.0) - d_ / n_ > 0.12 * s:      # 줄의 끝은 그대로
                            p["wsp"] = e.get("wsp", 0.0) - d_ / n_
                parts.append(p)
            if a_ < b_:
                first = min((i for i in at if a_ <= i < b_), default=None)
                x0 = at[first][0]
                if first > a_:                             # 앞 글자는 스캔에서 못 찾았다: 찾은 변수에서 앞쪽 폭만큼 거슬러 간다
                    r = formula.make(formula.latex(t[a_:first]), 0.0, 0.0, body * k_, font, e["bgr"], S)
                    x0 -= r[1] + 0.03 * s if r else 0.5 * s
                r = formula.make(formula.latex(t[a_:b_], stand), x0, e["y"], (body if abs(s / body - 1) < 0.35 else s) * k_, font, e["bgr"], S)
                if r is None:
                    parts = None
                    break
                parts.append(r[0])
                end = r[1]
                done.append(re.sub(r"\s+", "", t[a_:b_]))
            k = b_
        if not parts:
            continue
        words = [q for q in parts if q["type"] == "text"]
        maths += [q for q in parts if q["type"] == "math"]
        for q in words[1:]:
            q["fit"] = None
            q.pop("id", None)
        j = next(n for n, v in enumerate(texts) if v is e)
        first = words[0] if words else None
        texts[j + 1:j + 1] = words[1:]
        if first is None:
            del texts[j]
        else:
            e.clear()
            e.update(first)
    return done


def case(texts, faces, gray):
    """홀로 선 글자의 큰·작은 글자(표 머리의 x를 X로): 모양이 닮은 짝은 본문 크기에 맞는 쪽으로. 바꾼 글자들"""
    body = [e["size"] for e in texts if re.search("[가-힣]", e["text"]) and len(e["text"]) > 5]
    it = [f for f in (_find(faces, ("stixtwotext-italic",)), _find(faces, ("lmroman10-italic",))) if f]
    if len(body) < 3 or not it:
        return []
    body, out = float(np.median(body)), []
    for e in texts:
        c = e["text"].strip()
        if len(c) != 1 or c not in "XxCcSsVvWwZzUuKkPp" or e.get("rot") or e.get("rise"):
            continue
        X, s = edit.char_layout(e)[0][e["text"].index(c)], e["size"]
        r = _scan(gray, X[0] - 0.1 * s, X[1] + 0.1 * s, e["y"] - 1.0 * s, e["y"] + 0.4 * s, 2)
        if r is None:
            continue
        o, best = c.swapcase(), {}
        for k in (c, o):
            v = [(_match(r[0], f, k), abs(math.log(r[0].shape[0] / ((lambda q: q[3] - q[1])(tight(f, k)) / 200) / body))) for f in it + ([e["face"]] if e["face"].supports(k) else [])]
            best[k] = max(m - 0.35 * max(0.0, d - 0.08) for m, d in v)
        if best[o] > best[c] + 0.05:
            e["text"] = e["text"].replace(c, o)
            q, p = tight(e["face"], o), r[1]
            e["size"] = float(r[0].shape[0] / ((q[3] - q[1]) / 200))
            e["fit"] = None
            out.append(c + "→" + o)
    return out
