"""줄 읽기 모델(PP-OCRv5 korean mobile)을 이어 배우게 할 합성 줄 그림. 앱에 넣는 무료 글꼴과 사전 낱말만 쓴다(실제 스캔은 쓰지 않는다).
그림은 앱이 모델에 주는 것과 같게 만든다: 폰으로 찍어 편 쪽에서 줄을 오려(ranked.gray_line) 높이 48로 줄인 것(ppocr.LineReader.read)."""
import glob, gzip, math, os, random, re, sys
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

H = 48
CIRC, HANC, HANG = "①②③④⑤⑥⑦⑧⑨⑩⑪⑫⑬⑭⑮⑯⑰⑱⑲⑳", "㉠㉡㉢㉣㉤㉥㉦", "㉮㉯㉰㉱"
ROMAN, GREEK = "ⅠⅡⅢⅣⅤⅥⅦⅧⅨⅩ", "αβγδεθλμνπρστφχψωΔΘΛΣΦΨΩ"
OPS, MARK = "−×÷±≤≥≠≈∴∵→←↑↓↔⇒⇔∞∠√∫∑∈⊂∪∩⊥", "△□○●◎■▲▼◆◇★☆※·•℃°"
SUP, SUB, QUO = "²³¹⁰⁴⁵⁶⁷⁸⁹⁺⁻", "₀₁₂₃₄₅₆₇₈₉", "「」『』〈〉《》"
JAMO = "ㄱㄴㄷㄹㅁㅂㅅ"
NEW = "".join(dict.fromkeys(CIRC + HANC + HANG + "ⓐⓑⓒⓓⓔ" + ROMAN + GREEK + OPS + MARK + SUP + SUB + QUO))   # 글자표에 없으면 더할 것
KO_ALL = "".join(bytes((a, b)).decode("euc_kr") for a in range(0xB0, 0xC9) for b in range(0xA1, 0xFF))
HANJA = "".join(bytes((a, b)).decode("euc_kr", "ignore") for a in range(0xCA, 0xFE) for b in range(0xA1, 0xFF))
EN = ("the of and to in is that for it was on are as with his they be at one have this from which according passage following answer blank underlined best sentence "
      "author purpose because however students experiment energy light system change during between figure value Moon Earth star people would there their what about "
      "when make can like time just him know take into year your good some could them see other than then now look only come over think also back after use two how our "
      "work first well way even new want any these give day most us").split()
TAIL = "이 가 은 는 을 를 의 에 에서 으로 로 와 과 도 만 까지 부터 보다 처럼 이다 이다. 에는 에서는 이며 이고 인 일 때 에서의 이라고".split()
UNIT = "m cm mm km kg g mg s h L mL J W N Pa V A Ω Hz mol K eV m/s km/h m/s² g/cm³ °C ℃ % 점 분 초 개 명 년 월 일 회 배 쪽 번".split()
ELEM = "H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Fe Cu Zn Ag I".split()


CHO, JUNG, JONG = "ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ", "ㅏㅐㅑㅒㅓㅔㅕㅖㅗㅘㅙㅚㅛㅜㅝㅞㅟㅠㅡㅢㅣ", " ㄱㄲㄳㄴㄵㄶㄷㄹㄺㄻㄼㄽㄾㄿㅀㅁㅂㅄㅅㅆㅇㅈㅊㅋㅌㅍㅎ"
NEAR = ("ㄱㅋ ㄴㄷㄹ ㄷㅌㄸ ㅁㅇㅂ ㅂㅍㅃ ㅅㅈㅊ ㅈㅊㅍ ㅇㅎ ㄱㄲ ㅈㅉ ㅅㅆ".split(), "ㅏㅑㅐ ㅓㅕㅔ ㅐㅔㅒ ㅗㅛㅜ ㅜㅠㅡ ㅏㅓㅣ ㅚㅟㅘ ㅝㅞㅙ ㅡㅢㅣ ㅕㅖ".split(),
        " ㄴㄹ ㄱㄲㅋ ㄺㄱㄹ ㄻㅁㄹ ㄼㄹㅂ ㅁㅇㅂ ㅅㅈㅊ ㄷㅌㄹ ㅂㅍㅄ ㅅㅆ ㅀㅎㄹ ㄶㄴㅎ ㄵㄴㅈ".split(" ")[1:])


def twist(r, w):
    """한 글자의 자모 하나를 닮은 것으로 바꾼 낱말(잰↔젠, 묽↔묶, 젓↔첫): 낱말 짐작이 아니라 그림을 보고 읽게 한다"""
    at = [i for i, c in enumerate(w) if "가" <= c <= "힣"]
    if not at:
        return w
    i = r.choice(at); v = ord(w[i]) - 0xAC00
    p = [v // 588, v // 28 % 21, v % 28]; k = r.choice((0, 1, 2, 2) if p[2] else (0, 1))
    T = (CHO, JUNG, JONG)[k]
    q = [c for g in NEAR[k] if T[p[k]] in g for c in g if c != T[p[k]]]
    if not q:
        return w
    p[k] = T.index(r.choice(q)); c = chr(0xAC00 + p[0] * 588 + p[1] * 28 + p[2])
    return w[:i] + c + w[i + 1:] if c in KO_ALL else w


class Words:
    def __init__(self, lex, school):
        self.f, self.w, self.n = [], [], []
        for l in gzip.open(lex, "rt", encoding="utf-8").read().split("\n"):
            q = l.split("\t")
            if len(q) > 1 and re.search("섹스|섹시|강간|씨발|시발|새끼|년놈|창녀|좆|보지|자지|포르노|병신|개같", q[1]):
                continue
            if q[0] == "F" and len(q) > 2:
                self.f.append(q[1]); self.w.append(float(q[2]) ** .5)
            elif q[0] == "N" and len(q) > 1:
                self.n.append(q[1])
        self.s = [l.strip() for l in open(school, encoding="utf-8") if l.strip() and l[0] != "#"]
        self.cw = np.cumsum(self.w).tolist()

    def word(self, r):
        return twist(r, self.word_(r)) if r.random() < .1 else self.word_(r)

    def word_(self, r):
        k = r.random()
        if k < .42:
            return r.choices(self.f, cum_weights=self.cw)[0]
        if k < .72:
            return r.choice(self.s) + r.choice(TAIL).split()[0]
        if k < .9:
            return r.choice(self.n) + (r.choice(TAIL) if r.random() < .6 else "")
        return "".join(r.choice(KO_ALL) for _ in range(r.randint(1, 4)))


def num(r):
    k = r.random()
    return str(r.randint(0, 9)) if k < .4 else str(r.randint(10, 99)) if k < .6 else f"{r.randint(0, 99)}.{r.randint(0, 9)}" if k < .8 else str(r.randint(100, 3000))


def sgn(r):
    return r.choice(("−", "−", "+", "", "", "", "")) + num(r)


def formula(r):
    x = r.choice("xyabtnkmfghpqv")
    return r.choice((
        lambda: f"{x} = {num(r)}", lambda: f"f({x})", lambda: f"f′({x})", lambda: f"y = {r.randint(2, 9)}{x} {r.choice('+−')} {num(r)}", lambda: f"{x}² {r.choice('+−')} {r.randint(2, 9)}{x}",
        lambda: f"f({x}) = {x}{r.choice('²³')} {r.choice('+−')} {r.randint(2, 9)}{x} {r.choice('+−')} {num(r)}", lambda: f"({num(r)}, {sgn(r)})", lambda: f"{x} {r.choice('<>≤≥≠=≈')} {sgn(r)}",
        lambda: f"{r.choice('αβθφδλπ')} = {num(r)}°", lambda: f"h = 90° − φ + δ", lambda: f"{num(r)} × 10{r.choice(SUP[:10])}", lambda: f"sin {r.choice('θαβφ')}", lambda: f"{r.choice('ΔΣ')}{x}",
        lambda: f"{r.choice(ELEM)}{r.choice(SUB[2:5] + ' ').strip()}{r.choice(ELEM)} → {r.choice(ELEM)}{r.choice(SUP[:3] + '⁺⁻')}", lambda: f"v(t) = t² − {r.randint(2, 9)}t + {r.randint(1, 9)}"))()


def symword(r, W):
    """기호가 든 토막: 시험지·교과서에 나오는 꼴"""
    J = TAIL[:15]
    return r.choice((
        lambda: f"{r.choice(CIRC[:5])} {sgn(r)}", lambda: f"{r.choice(CIRC[:5])} {r.choice(JAMO[:3])}", lambda: f"{r.choice(CIRC[:5])} ㄱ, {r.choice('ㄴㄷ')}", lambda: f"{r.choice(CIRC[:5])} ㄱ, ㄴ, ㄷ",
        lambda: f"{r.choice(CIRC)} {W.word(r)}", lambda: f"({r.choice('가나다라마')}){r.choice(J) if r.random() < .6 else ''}", lambda: f"({r.choice('가나다라마')})", lambda: f"{r.choice(JAMO[:5])}. {W.word(r)}",
        lambda: f"{r.choice(HANC)}{r.choice(J)}", lambda: f"{r.choice(HANC)}과 {r.choice(HANC)}의 합은", lambda: f"{r.choice(HANC + HANG)}", lambda: f"그림 {r.choice(ROMAN)}-{r.randint(1, 20)}{r.choice(J) if r.random() < .5 else ''}",
        lambda: f"{r.choice(('수학', '물리학', '화학', '영어', '국어', '제', '미적분'))} {r.choice(ROMAN[:4])}", lambda: f"{r.choice(ROMAN)}. {W.word(r)}", lambda: f"{r.choice(GREEK)}{r.choice(J)}",
        lambda: f"위도가 φ인", lambda: f"적위 δ를", lambda: f"각 {r.choice('θαβφ')}{r.choice(J)}", lambda: f"[{r.randint(1, 9)}점]", lambda: f"{num(r)}{r.choice(('', ' '))}{r.choice(UNIT)}{r.choice(J) if r.random() < .4 else ''}",
        lambda: f"{num(r)}°", lambda: f"{sgn(r)}.{r.randint(0, 9)}°", lambda: f"약 {r.randint(1, 90)}.{r.randint(0, 9)}°", lambda: f"(북위 {r.randint(20, 45)}.{r.randint(0, 9)}°)에서", lambda: f"{r.choice('ㄱㄴㄷ')}. {r.choice(HANC)}과 {r.choice(HANC)}의 합은 {num(r)}이다.",
        lambda: ", ".join("ㄱㄴㄷㄹ"[:r.randint(1, 4)]), lambda: f"ㄱ, {r.choice('ㄴㄷ')}", lambda: f"{r.randint(1, 9) * 10} °C{r.choice(J)}", lambda: f"({r.randint(1, 9)})", lambda: f"적위 δ를 이용하여", lambda: "<보기>", lambda: f"{r.choice('ABC')}~{r.choice('CDE')}{r.choice(J)}", lambda: f"{r.randint(1, 12)}월 {r.randint(1, 31)}일", lambda: f"{r.randint(1, 12)}월 {r.randint(1, 31)}일경",
        lambda: f"{r.choice('ABCDPQXY')}{r.choice(J)}", lambda: f"{r.choice(OPS)}", lambda: f"{r.choice(MARK)} {W.word(r)}", lambda: f"{r.choice('ⓐⓑⓒⓓⓔ')} {W.word(r)}", lambda: f"「{W.word(r)}」", lambda: f"『{W.word(r)}』",
        lambda: f"{formula(r)}{r.choice(J) if r.random() < .5 else ''}", lambda: formula(r), lambda: f"{r.randint(1, 30)}. {W.word(r)}", lambda: f"({r.randint(1, 9)}) {W.word(r)}", lambda: f"“{W.word(r)}”", lambda: f"‘{W.word(r)}’",
        lambda: f"{W.word(r)}·{W.word(r)}", lambda: f"{W.word(r)}({W.word(r)})", lambda: f"- {r.randint(1, 20)} -", lambda: f"{r.randint(1, 9)} / {r.randint(2, 20)}", lambda: f"※ {W.word(r)}", lambda: f"M{r.randint(1, 110)}",
        lambda: f"{r.randint(0, 23)}h {r.choice(('30m', ''))}".strip(), lambda: f"{W.word(r)} → {W.word(r)}", lambda: f"제{r.randint(1, 3)}학년", lambda: f"({r.randint(10, 90)}분)"))()


def text(r, W, kind, n):
    out = []
    if kind == "choice":        # 선지 한 줄
        k = r.random()
        for i in range(r.randint(1, 5)):
            out.append(CIRC[i] + " " + (sgn(r) if k < .5 else formula(r) if k < .65 else ", ".join(sorted(r.sample("ㄱㄴㄷㄹ", r.randint(1, 3)))) if k < .85 else W.word(r)))
        return " ".join(out)
    while len(" ".join(out)) < n:
        k = r.random()
        if kind == "sym":
            out.append(symword(r, W) if k < .6 else W.word(r))
        elif kind == "soup":    # 드문 기호를 고루
            out.append("".join(r.choice(r.choice((CIRC, HANC + HANG, ROMAN, GREEK, OPS, MARK, SUP[:4], QUO, JAMO, "ⓐⓑⓒⓓⓔ", "0123456789", "abcxyzABCXYZ"))) for _ in range(r.randint(1, 3))))
        elif kind == "en":
            w = r.choice(EN) if k < .85 else "".join(r.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(r.randint(2, 9)))
            out.append((w.capitalize() if r.random() < .12 else w) + r.choice(("", "", "", "", "", ",", ".")))
        elif kind == "hanja":
            out.append(W.word(r) if k < .6 else f"{W.word(r)}({''.join(r.choice(HANJA) for _ in range(r.randint(1, 3)))})")
        else:
            out.append(W.word(r) + (r.choice((",", ".", ".", "?")) if r.random() < .16 else "") if k < .93 else symword(r, W))
    t = " ".join(out)
    return t + r.choice(("", ".", ".", "?")) if kind == "ko" and r.random() < .5 else t


class Fonts:
    def __init__(self, d):
        from fontTools.ttLib import TTFont, TTCollection
        self.cov, self.c, self.b = {}, {}, {}
        for p in sorted(glob.glob(os.path.join(d, "*.[ot]tf"))):
            try:
                self.cov[p] = frozenset(TTFont(p, lazy=True).getBestCmap())
            except Exception:
                pass
        has = lambda p, s: all(ord(c) in self.cov[p] for c in s)
        name = lambda p: os.path.basename(p).lower()
        self.ko = [p for p in self.cov if has(p, "가학편뷁")]
        self.en = [p for p in self.cov if has(p, "aQz19(") and p not in self.ko]
        self.it = [p for p in self.en if "italic" in name(p) or "oblique" in name(p)] or self.en
        plain = [p for p in self.cov if not any(k in name(p) for k in ("gaegu", "pen", "brush", "melody", "gamja", "dokdo", "cute"))]
        self.by = {c: [p for p in plain if ord(c) in self.cov[p]] for c in NEW + JAMO}
        heavy = lambda p: any(k in name(p) for k in ("black", "extrabold", "heavy"))
        # 본문에 흔한 글꼴(바탕·고딕)을 자주
        self.main = [p for p in self.ko if any(k in name(p) for k in ("batang", "dotum", "myeongjo", "gothic", "notosans", "notoserif", "pretendard", "hahmlet", "gowun")) and not heavy(p)] or self.ko
        self.main += [p for p in self.main if not any(k in name(p) for k in ("bold", "medium", "semi"))] * 2

    def f(self, p, size):
        k = (p, size)
        if k not in self.c:
            if len(self.c) > 400:
                self.c.clear()
            self.c[k] = ImageFont.truetype(p, size)
        return self.c[k]

    def blank(self, p, ch):
        """글자표에는 있는데 그림이 빈 글자(줄인 글꼴의 한자)"""
        k = (p, ch)
        if k not in self.b:
            self.b[k] = self.f(p, 40).getmask(ch).getbbox() is None
        return self.b[k]

    def runs(self, r, t, base, latin):
        """글자마다 글꼴: 바탕 글꼴에 없는 글자는 다른 글꼴에서(문서 프로그램이 하듯)"""
        out, alt = [], {}
        for ch in t:
            p = base
            if ch.isascii() and ch.isalpha() and latin:
                p = latin
            if ch != " " and (ord(ch) not in self.cov[p] or ch > "\u33ff" and not "가" <= ch <= "힣" and self.blank(p, ch)):
                if ch not in alt:
                    q = self.by.get(ch) or [x for x in self.cov if ord(ch) in self.cov[x]]
                    q = [x for x in q if not self.blank(x, ch)]
                    alt[ch] = r.choice(q) if q else None
                p = alt[ch]
                if p is None:
                    return None
            if out and out[-1][0] == p:
                out[-1][1] += ch
            else:
                out.append([p, ch])
        return out


def render(r, F, t, size):
    """잉크 0..1 그림(두 배 크기로 그린 것)"""
    base = r.choice(F.main if r.random() < .75 else F.ko)
    latin = None if r.random() < .5 else r.choice(F.it if r.random() < .5 else F.en)
    q = F.runs(r, t, base, latin)
    if q is None:
        return None
    S = size * 2
    track = 0 if r.random() < .5 else r.uniform(-.05, .14) * S
    gap = r.uniform(.6, 1.1) if r.random() < .75 else r.uniform(1.1, 2.6)     # 양쪽 맞춤으로 벌어진 띄어쓰기
    w = sum(F.f(p, S).getlength(s) for p, s in q) + max(track, 0) * len(t) + t.count(" ") * S * max(0, gap - .3) + 4 * S
    if w > 9000:
        return None
    im = Image.new("L", (int(w), int(S * 2.6)), 0)
    d, x, y = ImageDraw.Draw(im), S, S * 1.7
    for p, s in q:
        f = F.f(p, S)
        if track or " " in s:
            for ch in s:
                if ch == " ":
                    x += gap * .3 * S
                    continue
                d.text((x, y), ch, font=f, fill=255, anchor="ls")
                x += f.getlength(ch) + track
        else:
            d.text((x, y), s, font=f, fill=255, anchor="ls")
            x += f.getlength(s)
    a = np.asarray(im, np.float32) / 255
    k = 1.0 if r.random() < .5 else r.uniform(.8, 1.1)      # 장평
    return a[:, :int(x + S)] if k == 1 else cv2.resize(a[:, :int(x + S)], None, fx=k, fy=1, interpolation=cv2.INTER_AREA)


def bokeh(r, u):
    """렌즈 초점이 어긋난 번짐: 속이 옅은 타원 고리이거나, 조금 떨어진 두 점(한쪽이 더 진하기도 하다)"""
    a = r.uniform(3, 7.5) * u
    e, t = a * r.uniform(.3, 1), r.gauss(0, .35) if r.random() < .8 else r.uniform(0, math.pi)
    n = 2 * int(math.ceil(a / 2)) + 3
    y, x = np.mgrid[:n * 6, :n * 6].astype(np.float32)
    x, y = (x + .5) / 6 - n / 2, (y + .5) / 6 - n / 2
    x, y = x * math.cos(t) + y * math.sin(t), y * math.cos(t) - x * math.sin(t)
    if r.random() < .6:
        d = (x / (a / 2)) ** 2 + (y / (e / 2)) ** 2
        k = (d <= 1) * (np.where(d > r.uniform(.2, .6), 1, r.uniform(0, .6)))
    else:
        k = (np.hypot(x - a / 2 + .5, y) < .8) * 1.0 + (np.hypot(x + a / 2 - .5, y) < .8) * r.uniform(.4, 1)
    k = cv2.resize(k.astype(np.float32), (n, n), interpolation=cv2.INTER_AREA)
    return k / max(1e-6, k.sum())


def spoil(r, a, size, hard):
    """인쇄 → 찍기 → 펴기에서 생기는 흠. a: 두 배 크기 잉크. 돌려주는 것: 회색 그림(0..255)과 글자 상자"""
    rs = np.random.RandomState(r.randint(0, 2 ** 31 - 1))
    h, w = a.shape
    if r.random() < .3:         # 토너가 번지거나 야윈 획
        a = (cv2.dilate if r.random() < .35 else cv2.erode)(a, np.ones((2, 2) if r.random() < .7 else (3, 3), np.uint8))
    if r.random() < .4:         # 토너가 군데군데 덜 묻어 획이 가늘고 끊긴 인쇄(보통 종이에 레이저로 뽑은 것)
        z = cv2.resize(rs.rand(max(2, h // r.randint(2, 5)), max(2, w // r.randint(2, 5))).astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
        e = cv2.erode(a, np.ones((3, 3), np.uint8))
        a = np.where(z < r.uniform(.25, .6), e, a) * (z > r.uniform(-.2, .16))
        a = a.astype(np.float32)
    if r.random() < .07:        # 회색 글자의 망점
        n, lev = r.uniform(3, 6), r.uniform(.45, .8)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        a = a * ((np.sin((xx + yy) * math.pi / n) * np.sin((xx - yy) * math.pi / n)) * .5 + .5 < lev)
    # 휨·기울기·원근
    xs = np.arange(w, dtype=np.float32)
    amp, wl, sk, sh = r.uniform(0, .05) * h if r.random() < .4 else 0, r.uniform(.6, 3) * max(w, 6 * h), math.tan(math.radians(r.gauss(0, .5))), math.tan(math.radians(r.gauss(0, 2)))
    dy = amp * np.sin(xs / wl * 2 * math.pi + r.random() * 6) + sk * (xs - w / 2)
    dy = np.clip(dy, -.18 * h, .18 * h)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    a = cv2.remap(a.astype(np.float32), xx + sh * (yy - h / 2), yy + dy[None], cv2.INTER_LINEAR)
    b = cv2.resize(a, (max(8, w // 2), max(8, h // 2)), interpolation=cv2.INTER_AREA)
    h, w = b.shape
    ys, xs_ = np.nonzero(b.max(1) > .3)[0], np.nonzero(b.max(0) > .3)[0]
    if not len(ys) or not len(xs_):
        return None
    box = [int(xs_[0]), int(ys[0]), int(xs_[-1]) + 1, int(ys[-1]) + 1]
    u = size / 27.0
    if r.random() < .12:        # 위·아래 줄의 끄트머리
        s = np.roll(b, r.randint(1, w), 1)
        off = int((box[3] - box[1]) + r.uniform(-.04, .12) * size) * r.choice((-1, 1))
        b = np.maximum(b, cv2.warpAffine(s, np.float32([[1, 0, 0], [0, 1, off]]), (w, h)))
    if r.random() < .08:        # 밑줄·표의 선
        y = int(np.clip(r.choice((box[1] - 2, box[3] + 1)) + r.randint(-1, 2), 0, h - 1))
        cv2.line(b, (0 if r.random() < .5 else box[0], y), (w, y), r.uniform(.5, 1), 1)
        if y >= box[3]: box[3] = min(h, y + 1)
    sg = abs(r.gauss(.75, .35)) * u if not hard else r.uniform(1.0, 2.3) * u
    if r.random() < .15:        # 한쪽으로 갈수록 흐려지는 책 쪽
        z = cv2.GaussianBlur(b, (0, 0), max(.3, sg + r.uniform(.8, 1.8) * u))
        g = np.clip((np.arange(w) / w - r.uniform(0, .6)) / .4, 0, 1)
        g = g if r.random() < .7 else g[::-1]
        b = cv2.GaussianBlur(b, (0, 0), max(.3, sg * .6)) * (1 - g) + z * g
    else:
        b = cv2.GaussianBlur(b, (0, 0), max(.3, sg))
    if r.random() < .12:        # 초점이 안 맞은 귀퉁이: 획이 두 겹(고리·쌍)으로 번진다(신문 목차, 사용자: "흐린 부분만 보정하는 방법이 없나?")
        b = cv2.filter2D(b, -1, bokeh(r, u))
    if r.random() < .15:        # 손떨림
        n = r.randint(2, max(2, int(3 * u)) + 1)
        k = np.zeros((n, n), np.float32); cv2.line(k, (0, r.randint(0, n - 1)), (n - 1, r.randint(0, n - 1)), 1, 1)
        b = cv2.filter2D(b, -1, k / k.sum())
    ink, paper = r.uniform(20, 110) if r.random() < .8 else r.uniform(110, 190), 255 - abs(r.gauss(0, 10))
    if r.random() < .1:
        paper = r.uniform(190, 235)     # 회색 바탕 칸
    g = paper - (paper - ink) * np.clip(b, 0, 1)
    if r.random() < .15:
        g += cv2.resize(rs.randn(3, 6).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC) * r.uniform(1, 6)
    if r.random() < .35:
        g += cv2.GaussianBlur(rs.randn(h, w).astype(np.float32), (0, 0), r.uniform(.3, .9)) * r.uniform(1, 9)
    if r.random() < .5:         # 선명하게 하기
        g += (g - cv2.GaussianBlur(g, (0, 0), r.uniform(.8, 2))) * r.uniform(.3, 1.5)
    g = np.clip(g, 0, 255).astype(np.uint8)
    if r.random() < .5:
        g = cv2.imdecode(cv2.imencode(".jpg", g, [cv2.IMWRITE_JPEG_QUALITY, r.randint(45, 95)])[1], 0)
    return g, box


def to_input(r, g, box):
    """앱의 ranked.gray_line + ppocr.LineReader.read 와 같은 셈"""
    j = max(1, int(.05 * (box[3] - box[1])))
    e0, e1 = [int(r.uniform(0, .4) * (box[3] - box[1])) if r.random() < .15 else 0 for _ in '..']      # 옆 낱말이 커서 높은 줄 상자
    x0, y0, x1, y1 = box[0] + r.randint(-j, 1), box[1] + r.randint(-j, 1) - e0, box[2] + r.randint(-1, j), box[3] + r.randint(-1, j) + e1
    im = g[max(0, y0 - 2):y1 + 2, max(0, x0 - 2):x1 + 2].astype(np.float32)
    if min(im.shape) < 6:
        return None
    hi, lo = float(np.percentile(im, 90)), float(np.percentile(im, 1))
    if hi - lo < 25:
        return None
    s = np.clip((hi - 6 - im) / max(20.0, hi - 6 - lo), 0, 1)
    h, w = s.shape
    m = max(2, int(round(.12 * h)))
    k = H / (h + 2 * m)
    nw = int(np.clip(round((w + 2 * m) * k), 16, 2400))
    im = cv2.resize(cv2.copyMakeBorder(1 - s, m, m, m, m, cv2.BORDER_CONSTANT, value=1.0), (nw, H), interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)
    return np.clip(im, 0, 1) * 2 - 1


KINDS = (("ko", .42), ("sym", .27), ("choice", .08), ("soup", .08), ("en", .11), ("hanja", .04))


def sample(r, F, W, kind=None, n=None, hard=None):
    """(그림 48×w, 글)"""
    for _ in range(20):
        k = kind or r.choices([a for a, _ in KINDS], [b for _, b in KINDS])[0]
        n_ = n or r.choice((2, 5, 9, 16, 28))
        t = " ".join(text(r, W, k, n_).split())[:60].strip()
        size = r.randint(16, 40)
        a = render(r, F, t, size)
        if a is None:
            continue
        s = spoil(r, a, size, r.random() < .15 if hard is None else hard)
        im = s and to_input(r, *s)
        if im is None:
            continue
        if im.shape[1] / 8 < len(t) * 1.25 + 2 or im.shape[1] > 1500:       # 칸보다 글자가 많으면 배울 수 없다
            continue
        return im, t
    return sample(r, F, W, "ko", 9, False)


if __name__ == "__main__":      # 눈으로 보기: python gen.py <글꼴 폴더> <py 폴더> <그림>
    F, W, r = Fonts(sys.argv[1]), Words(sys.argv[2] + "/ko_lex.txt.gz", sys.argv[2] + "/ko_school.txt"), random.Random(int(sys.argv[4]) if len(sys.argv) > 4 else 1)
    import time
    t0, rows = time.time(), []
    S = [sample(r, F, W) for _ in range(44)]
    print("한 줄 ms", (time.time() - t0) / 44 * 1000, "글꼴", len(F.ko), len(F.en), len(F.it), "글꼴 없는 기호", [c for c in F.by if not F.by[c]])
    c = np.full((44 * 52, 1500), 1.0, np.float32)
    for i, (im, t) in enumerate(S):
        c[i * 52:i * 52 + 48, :im.shape[1]] = im; print(i, t)
    cv2.imwrite(sys.argv[3], (np.hstack([c[:22 * 52], c[22 * 52:]]) * 127 + 128).astype(np.uint8))
