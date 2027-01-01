"""수식 상자를 줄 단위로 고친다(1063). 찾기 모델은 긴 식을 중간에서 끊고(cos(α − β) = cos α | cos β + …) 여러 줄을 한 덩이로 물곤 한다.
앞의 것은 한 줄의 글꼴·크기가 토막마다 달라지고, 뒤의 것은 TeX의 줄 간격으로 다시 그려 스캔과 어긋나 그 자리를 글로 또 읽었다."""
import re

import cv2
import numpy as np


def _split(box, C, u):
    """여러 줄을 문 상자를 줄마다. 줄 사이에는 9u 넘는 빈 띠가 있다(분수·극한의 위아래 틈은 그보다 좁다)"""
    x0, y0, x1, y1 = box
    L = [c for c in C if x0 <= c[0] + c[2] / 2 <= x1 and y0 <= c[1] and c[1] + c[3] <= y1]
    if not L:
        return [box]
    L.sort(key=lambda c: c[1])
    rows, end = [[L[0]]], L[0][1] + L[0][3]
    for c in L[1:]:
        if c[1] - end > 9 * u:
            rows.append([])
        rows[-1].append(c)
        end = max(end, c[1] + c[3])
    tall = lambda r: max(c[1] + c[3] for c in r) - min(c[1] for c in r)
    poor = lambda r: tall(r) < 12 * u or len(r) < 3
    while len(rows) > 1 and poor(rows[0]):                     # 윗줄·아랫줄에서 걸쳐 들어온 조각
        rows.pop(0)
    while len(rows) > 1 and poor(rows[-1]):
        rows.pop()
    if len(rows) < 2 and len(L) == len(rows[0]) or any(tall(r) < 12 * u or len(r) < 3 for r in rows):
        return [box]
    return [(min(c[0] for c in r), min(c[1] for c in r), max(c[0] + c[2] for c in r), max(c[1] + c[3] for c in r)) for r in rows]


def _widen(box, C, han, u):
    """같은 줄에서 바로 이어지는 잉크까지(한글 앞, 큰 틈 앞에서 멈춘다)"""
    x0, y0, x1, y1 = box
    L = [c for c in C if x0 <= c[0] + c[2] / 2 <= x1 and y0 <= c[1] + c[3] / 2 <= y1]
    whole = [c for c in L if c[1] >= y0 - 2 * u and c[1] + c[3] <= y1 + 2 * u]
    L = whole or L                                             # 위·아랫줄에서 걸친 획은 빼고
    if not L:
        return box
    hs = [c[3] for c in L if 8 * u < c[3] < 60 * u]
    h = float(np.median(hs)) if hs else 24 * u
    t, b = min(c[1] for c in L), max(c[1] + c[3] for c in L)
    mid = (t + b) / 2
    for side in (1, -1):
        while True:
            edge = x1 if side > 0 else x0
            best = None
            for c in C:
                a, e, cy = c[0], c[0] + c[2], c[1] + c[3] / 2
                if (a + e) / 2 * side <= edge * side or abs(cy - mid) > max(0.5 * (b - t), 0.9 * h) or c[3] > 3.2 * h or c[2] > 14 * h:
                    continue
                gap = a - edge if side > 0 else edge - e
                if gap <= 1.0 * h and (best is None or gap < best[0]):
                    best = (gap, c)
            if best is None:
                break
            c = best[1]
            if any(q[0] - 2 * u <= c[0] + c[2] / 2 <= q[1] + 2 * u and abs(q[2] - (c[1] + c[3] / 2)) < 1.1 * h for q in han):
                break
            x0, x1 = min(x0, c[0]), max(x1, c[0] + c[2])
            t, b = min(t, c[1]), max(b, c[1] + c[3])
            if c[2] > 0.8 * h and c[3] < 0.3 * h:               # 분수의 가로줄이면 그 위아래의 수도 함께
                for p in C:
                    if c[0] - 2 * u <= p[0] + p[2] / 2 <= c[0] + c[2] + 2 * u and 6 * u < p[3] < 2 * h and min(abs(c[1] - p[1] - p[3]), abs(p[1] - c[1] - c[3])) < 0.7 * h:
                        t, b = min(t, p[1]), max(b, p[1] + p[3])
                mid = (t + b) / 2
    return x0, t - 2 * u, x1, b + 2 * u


def _label(box, sym, u):
    """앞에 붙은 문항 번호 '(1)', '①', '1.'은 식이 아니다 → 그 뒤부터"""
    x0, y0, x1, y1 = box
    S = sorted((q for q in sym if x0 - 3 * u <= q[0] <= x1 and y0 <= q[1] <= y1), key=lambda q: q[0])
    m = re.match(r"\(?[0-9가-힣ㄱ-ㅎ]{1,2}\)(?![+=\-−×÷^])|\(\)|[①-⑳㉠-㉻]|\d{1,2}\.(?!\d)", "".join(q[2] for q in S[:5]))
    if m and len(S) > m.end():
        x0 = (S[m.end() - 1][0] + S[m.end()][0]) / 2
    return x0, y0, x1, y1


_FN = re.compile("sin|cos|tan|log|lim")


def _named(sym, u):
    """글자로 읽힌 함수 이름(sin, cos, tan, log, lim)의 자리 [(x0, y, x1)]"""
    out, L = [], sorted(sym, key=lambda q: q[0])
    for a in (q for q in L if q[2] in "sctl"):
        w, e = a[2], a
        for q in L:
            if len(w) < 3 and 0 < q[0] - e[0] < 32 * u and abs(q[1] - a[1]) < 6 * u:
                w, e = w + q[2], q
        if _FN.fullmatch(w):
            out.append((a[0], a[1], e[0]))
    return out


def fix(boxes, ink, han, sym, u):
    """boxes: [(x1, y1, x2, y2, 점수, 갈래)]. ink: 잉크 가면. 고친 상자를 앞에, 원래 상자는 뒤에(고친 것이 떨어지면 쓴다). → (새 목록, 고친 수)"""
    n, _, st, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), 8)
    C = [tuple(int(v) for v in st[i][:4]) for i in range(1, n) if st[i][4] >= 5 * u * u and st[i][3] < 200 * u]
    new, seed = [], []
    if len(boxes) >= 3:                                        # 식이 여럿인 쪽: 찾기 모델이 놓친 등호 둘레도 식이다
        for x, y, c in sym:
            if c == "=" and len(seed) < 10 and not any(b[0] - 2 * u <= x <= b[2] + 2 * u and b[1] - 2 * u <= y <= b[3] + 2 * u for b in boxes + seed):
                w = _widen((x - 9 * u, y - 7 * u, x + 9 * u, y + 7 * u), C, han, u)
                if w[2] - w[0] > 60 * u:
                    seed.append((*w, 0.6, boxes[0][5]))
    words = [q for q in han if any(q is not p and abs(p[2] - q[2]) < 12 * u and min(abs(p[0] - q[1]), abs(q[0] - p[1])) < 22 * u for p in han)]      # 홀로 선 한글은 분수를 잘못 읽은 것('5/4' → '우')
    for x0, y, x1 in _named(sym, u):                           # 'cos 5/4 π'처럼 찾기 모델이 놓친 함수도 식이다
        if len(seed) < 16 and not any(b[0] - 2 * u <= (x0 + x1) / 2 <= b[2] + 2 * u and b[1] - 2 * u <= y <= b[3] + 2 * u for b in boxes + seed):
            w = _widen((x0 - 7 * u, y - 9 * u, x1 + 7 * u, y + 9 * u), C, words, u)
            if w[2] - w[0] > x1 - x0 + 34 * u:
                seed.append((*w, 0.6, boxes[0][5] if boxes else "named"))
    for q in list(boxes) + seed:
        for r in _split(q[:4], C, u):
            w = _label(_widen(r, C, han, u), sym, u)
            hit = next((k for k, p in enumerate(new) if min(w[2], p[2]) - max(w[0], p[0]) > 0.5 * min(w[2] - w[0], p[2] - p[0])
                        and min(w[3], p[3]) - max(w[1], p[1]) > 0.5 * min(w[3] - w[1], p[3] - p[1])), None)
            if hit is None:
                new.append((*w, max(q[4], 0.65), q[5]))
            else:
                p = new[hit]
                new[hit] = (min(w[0], p[0]), min(w[1], p[1]), max(w[2], p[2]), max(w[3], p[3]), max(q[4], p[4]), q[5])
    same = lambda a, b: abs(a[0] - b[0]) < 12 * u and abs(a[2] - b[2]) < 12 * u and abs(a[1] - b[1]) < 14 * u and abs(a[3] - b[3]) < 14 * u
    fixed = [p for p in new if not any(same(p, q) for q in boxes)]
    return fixed + list(boxes), len(fixed)


class _Face:
    """글자 모양만 견줄 때 쓰는 가벼운 글꼴"""

    def __init__(self, path):
        self.path, self._f = path, {}

    def pil(self, size):
        from PIL import ImageFont
        if size not in self._f:
            self._f[size] = ImageFont.truetype(self.path, int(size))
        return self._f[size]


def roundness(gray, boxes, straight, rounded, most=24):
    """식 속의 낱글자가 둥근 꼴(rounded: TeX·교과서의 x, y)과 곧은 꼴(straight: STIX) 가운데 어느 쪽을 더 닮았나.
    → (차이의 가운데값: 0보다 크면 둥근 쪽, 견준 글자 수). 식 전체를 겹쳐 보면 간격 차이가 글자 모양을 덮어 버린다(1063)"""
    import variables
    S, R, D = _Face(straight), _Face(rounded), []
    for x0, y0, x1, y1 in boxes:
        h = y1 - y0
        for z, b in variables._each(gray, x0, x1, y0, y1, 2):
            if len(D) >= most:
                break
            hh, ww = z.shape
            if not 9 <= hh <= 70 or not 0.35 < ww / hh < 1.5:
                continue
            best = [max((variables._match(z, f, c), c) for c in "𝑥𝑦𝑎𝑏𝑓𝑐") for f in (S, R)]
            if max(best)[0] > 0.8 and max(best)[1] in "𝑥𝑦𝑎𝑏𝑓":
                D.append(best[1][0] - best[0][0])
    return (float(np.median(D)) if D else 0.0), len(D)


_MARK = re.compile(r"^\s*(?:\\(?:odot|rhd|star|bullet|circledast|ast|circledcirc|triangleright)(?![a-zA-Z])\s*)+")
_OF = re.compile(r"(d\s*[a-z])\s*(?:\^\s*\{\s*(?:\\O|\\o|\\circ|\\emptyset|\\underline\s*\{[^{}]*\}|[0oO])\s*\}\s*(?:\]|\\rbrack|\||[lI1])?|\\O\s*\]?|[0oO]\s*\])\s*$")


def trim(tex, ink, u):
    """식 앞의 그림 글머리(⊙)와 적분 뒤에 붙은 '의'(dx^{Ø}]로 읽힌다)를 식에서 뗀다. → (LaTeX, 잉크)"""
    a, b = _MARK.match(tex), _OF.search(tex)
    if not (a or b) or not ink.any():
        return tex, ink
    col = np.nonzero(ink.any(0))[0]
    cut = [(int(p), int(q)) for p, q in zip(col, col[1:]) if q - p > 1.5 * u]
    if a and len(tex) > a.end() and cut:
        p, q = cut[0]
        if p - col[0] < 0.25 * (col[-1] - col[0]):
            ink = ink.copy()
            ink[:, :q] = False
            tex = tex[a.end():]
            b = _OF.search(tex)
    if b and "\\int" in tex:
        best = None
        for p, q in cut:
            r = np.nonzero(ink[:, q:].any(1))[0]
            if not len(r):
                continue
            k = (col[-1] + 1 - q) / (r[-1] + 1 - r[0])                  # 한글 한 글자는 거의 정사각형
            if 0.7 < k < 1.3 and r[-1] - r[0] > 14 * u and (best is None or abs(k - 0.95) < best[0]):
                best = (abs(k - 0.95), q)
        if best:
            ink = ink.copy()
            ink[:, best[1]:] = False
            tex = tex[:b.start()] + b[1]
    return tex, ink


def prose(tex):
    """영어 낱말뿐인 것('\\mathrm{d i s t a n c e}', '\\mathrm{k e e p ~ t h e ~ g o o d …}'): 식이 아니라 글이다.
    수식 글꼴로 그려져 영어 글 가운데 몇 줄만 글꼴이 달랐다(1064 사용자 영상). 함수 이름(sin·log·lim…)만 있는 것은 식이다"""
    t = re.sub(r"\\(?:mathrm|mathbf|mathit|mathsf|textrm|textbf|textit|text|operatorname|rm|bf|it|sf)\b\*?", "", tex)
    t = re.sub(r"\\[,;:! ]|\\q?quad|~", "_", t)
    t = re.sub(r"(?<=[a-z])([\s}]*)(?:\^\s*(?:\{\s*\\prime\s*\}|\\prime)|['’])(?=[\s{]*(?:s|t|re|ve|ll|d)[\s}]*(?:_|$))", r"\1", t)      # insect's의 작은따옴표는 프라임이 아니다
    if "\\" in t or re.search(r"[=+<>^&|/]|_\s*\{", t):
        return False
    t = re.sub(r"[{}\s]", "", t)
    W = [w for w in re.split(r"[^A-Za-z]+", t) if w]
    long_ = [w for w in W if re.search("[a-z]{4}", w) and w not in ("sinh", "cosh", "tanh", "arcsin", "arccos", "arctan")]
    return bool(long_) and len(re.findall("[A-Za-z]", t)) >= 0.8 * len(re.sub("_", "", t))
