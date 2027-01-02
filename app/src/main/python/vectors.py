"""벡터 화살표(1065): 글자 위의 →를 원본 잉크에서 직접 세어, 바르게 읽은 벡터 식이 버려지지 않게 한다.

수식 모델은 \\vec{a}, \\overrightarrow{AB}를 잘 읽는데, 그다음 확인에서 떨어졌다: 글자 읽기가 화살표 붙은 글자를
한글로 착각하고(ㅎ·증), 활자마다 화살표의 길이·높이가 달라 겹침 점수도 낮다(전문수학 벡터 단원, 사용자 2027-01-01).
"""
import re

import cv2
import numpy as np

_VEC = re.compile(r"\\(?:vec|overrightarrow)(?![a-zA-Z])")


def tidy(tex):
    """같은 것을 달리 적은 것을 하나로: \\stackrel{\\rightarrow}{a}·\\overrightarrow{a} → \\vec{a}"""
    tex = re.sub(r"\\stackrel\s*\{\s*\\(?:long)?rightarrow\s*\}\s*\{", r"\\overrightarrow {", tex)
    tex = re.sub(r"\\overrightarrow\s*\{\s*([a-z0-9])\s*\}", r"\\vec { \1 }", tex)
    tex = re.sub(r"\\(?:overrightarrow|vec)\s*\{\s*\}", "", tex)
    # 앞에 물린 문제 번호 ❸·❷: \\textcircled{\\ominus}, 혼자 선 \\Theta·\\mathbb{O}·\\oplus. 바로 뒤가 벡터일 때만
    return re.sub(r"^\s*(?:\\textcircled\s*\{[^{}]*\}|\\(?:mathbb|mathbf)\s*\{\s*[OΘ]\s*\}|\\(?:Theta|ominus|oplus|odot|otimes|bullet))\s*(?=(?:\\[!,:;]\s*)*[({\s]*\\(?:vec|overrightarrow))", "", tex)


def badge(tex, crop):
    """식 앞의 '풀이' 같은 배지까지 읽었으면(\\fbox{…}로 읽힌다) 그 배지의 오른쪽 끝, 아니면 0"""
    at = tex.find("\\fbox")
    first = _VEC.search(tex[at:]) if 0 <= at <= 40 else None
    if not first:
        return 0
    dark = (crop.min(2) < 0.9 * float(np.percentile(crop.min(2), 85))).sum(0)
    xs = np.nonzero(dark)[0]
    if not len(xs) or xs[0] > 0.2 * crop.shape[1]:
        return 0
    gap = np.nonzero(dark[xs[0]:] == 0)[0]
    end = xs[0] + int(gap[0]) if len(gap) else crop.shape[1]
    w = end - xs[0]                                        # 글자보다 넓고, 세로로 꽉 차 있다
    return end if 0.35 * crop.shape[0] <= w <= 0.4 * crop.shape[1] and dark[xs[0]:end].mean() >= 0.2 * crop.shape[0] and dark[xs[0]:end].min() >= 0.1 * crop.shape[0] else 0


def count(tex):
    return len(_VEC.findall(tex))


def boxes(ink, H=None):
    """글자 위에 놓인 오른쪽 화살표들: [(x0, y0, x1, y1), 밑 글자까지의 (왼쪽, 오른쪽, 아래)]. 윗줄(촉이 없다)·빼기(위가 아니다)는 아니다"""
    ink = (np.asarray(ink) > 0).astype(np.uint8)
    n, cc, st, _ = cv2.connectedComponentsWithStats(ink, 8)
    if n < 3:
        return []
    if H is None:
        H = float(np.median(np.sort(st[1:, 3])[-max(1, (n - 1) // 3):]))      # 글자 높이쯤
    X, Y, W_, T = (st[:, k].astype(float) for k in range(4))
    idx = np.arange(n)
    got = []
    for c in np.nonzero((T >= 0.08 * H) & (T <= 0.55 * H) & (W_ >= 1.5 * T) & (W_ >= 0.35 * H) & (W_ <= 6 * H) & (idx > 0))[0]:
        x, y, w, h = (int(v) for v in st[c, :4])
        under = (idx > 0) & (idx != c) & (T >= 1.2 * h) & (T <= 2.2 * H) & (Y + 0.35 * H >= y + 0.5 * h) & (Y - (y + h) <= 0.6 * H) & (Y > y)
        under &= np.minimum(x + w, X + W_) - np.maximum(x, X) >= 0.3 * np.minimum(w, W_)
        if not under.any():
            continue
        g = cc[y:y + h, x:x + w] == c
        col = np.where(g.any(0), h - g[::-1].argmax(0) - g.argmax(0), 0).astype(float)
        left, right = float(np.median(col[: max(1, w // 2)])), float(col[w // 2:].max())
        peak = w // 2 + int(col[w // 2:].argmax())
        if right >= 1.7 * max(1.0, left) and right >= 0.6 * h and peak < w - 1 + (w < 8):       # 촉은 끝으로 갈수록 다시 뾰족해진다
            own = under & (W_ <= max(1.6 * w, 1.3 * H))                     # 바로 밑의 글자(옆 한글과 붙은 덩이는 빼고)
            a, b = (min(x, int(X[own].min())), max(x + w, int((X + W_)[own].max()))) if own.any() else (x, x + w)
            got.append(((x, y, x + w, y + h), (a, b, float((Y + T)[under].max()))))
    return got


def arrows(ink):
    return len(boxes(ink))


def lead(ink, part, seeds, H):
    """식 앞의 문제 번호(속이 찬 동그라미 ❶, '(1)')는 식이 아니다 → 식이 시작하는 왼쪽 끝"""
    end, k = part[0][2], 1
    while k < len(part) and part[k][0] <= end + 0.28 * H:
        end, k = max(end, part[k][2]), k + 1
    first = part[:k]
    if k == len(part) or end - part[0][0] > 2.4 * H or any(part[0][0] - 1 <= s <= end for s in seeds):
        return part[0][0]
    x, y, b, d = first[0]
    disc = (0.7 * H <= b - x <= 1.8 * H and 0.75 <= (b - x) / max(1, d - y) <= 1.33 or 1.2 * H <= b - x and d - y >= 0.9 * H) and ink[y:d, x:b].mean() >= 0.5      # ❶, 색 칠한 '풀이'
    thin = [c for c in (first[0], first[-1]) if c[2] - c[0] <= 0.5 * (c[3] - c[1]) and c[3] - c[1] >= 0.7 * H]
    return part[k][0] if disc or (3 <= k <= 4 and len(thin) == 2 and part[k][0] - end >= 0.3 * H) else x


def merge(found, boxes, H):
    """찾기 모델의 상자와 합친다: 화살표로 찾은 것과 겹치는 모델 상자는 버린다. 모델이 한 줄에서 멀리 떨어진 여러 식을 찾았으면
    그 사이에 글이 있다는 뜻이라 모델을 따른다. 돌려주는 값: (상자들, 바꾸거나 더한 수)"""
    boxes, n = list(boxes), 0
    for x0, y0, x1, y1, _ in found:
        hit = []
        for b in boxes:
            w, h = min(x1, b[2]) - max(x0, b[0]), min(y1, b[3]) - max(y0, b[1])
            if w > 0 and h > 0 and w * h >= 0.5 * min((x1 - x0) * (y1 - y0), (b[2] - b[0]) * (b[3] - b[1])):
                hit.append(b)
        hit.sort()
        if any(q[0] - p[2] > 1.5 * H for p, q in zip(hit, hit[1:])) or any(b[3] - b[1] > 1.3 * (y1 - y0) for b in hit):
            continue
        if len(hit) == 1 and max(abs(hit[0][0] - x0), abs(hit[0][2] - x1)) <= 0.2 * H:
            continue
        boxes = [b for b in boxes if b not in hit] + [(x0, y0, x1, y1, max([0.8] + [b[4] for b in hit]), "isolated" if not hit else hit[0][5])]
        n += 1
    return sorted(boxes, key=lambda b: (b[1], b[0])), n


def find(ink, han, H):
    """쪽 전체에서 벡터 식의 상자: 화살표를 씨앗으로, 한글에 닿을 때까지 같은 줄의 이웃 획으로 넓힌다.
    han: 한글 글자 [(x0, x1, 가운데 y)]. 화살표 바로 밑의 '한글'은 잘못 읽은 것이라 벽으로 보지 않는다.
    돌려주는 값: [(x0, y0, x1, y1, 화살표 수)]"""
    ink = (np.asarray(ink) > 0).astype(np.uint8)
    seeds = boxes(ink, H)
    if not seeds:
        return []
    n, _, st, _ = cv2.connectedComponentsWithStats(ink, 8)
    comp = [tuple(int(v) for v in s[:4]) for s in st[1:] if s[3] <= 2.4 * H and s[2] <= 6 * H and s[4] >= 6]
    wall = []
    for a, b, y in han:
        if not any(s[1] - 0.3 * H <= y <= low[2] + 0.3 * H and min(b, s[2]) - max(a, s[0]) >= 0.35 * (b - a) for s, low in seeds):
            wall.append((a, b, y))
    out, used = [], set()
    for k, (s, low) in sorted(enumerate(seeds), key=lambda t: t[1][0][0]):
        if k in used:
            continue
        top, (x0, x1, bot) = s[1], low
        row = [(x, y, x + w, y + h) for x, y, w, h in comp if y + h > top - 0.15 * H and y < bot + 0.3 * H and y >= top - 0.5 * H and y + h <= bot + 0.6 * H]
        stop = [(a, b) for a, b, y in wall if top - 0.2 * H <= y <= bot + 0.3 * H]
        grown = True
        while grown:
            grown = False
            for a, t, b, d in row:
                if (a >= x0 and b <= x1) or a > x1 + 0.75 * H or b < x0 - 0.75 * H:
                    continue
                if any(min(b, q) - max(a, p) > 0.3 * min(b - a, q - p) for p, q in stop):
                    continue
                x0, x1, grown = min(x0, a), max(x1, b), grown or a < x0 or b > x1
        inside = [j for j, (q, l2) in enumerate(seeds) if q[0] >= x0 - 1 and q[2] <= x1 + 1 and abs(q[1] - s[1]) < 0.7 * H]
        used.update(inside)
        part = sorted(c for c in row if c[0] >= x0 and c[2] <= x1)
        while len(part) > 1 and part[0][3] - part[0][1] <= 0.5 * H and part[0][1] >= bot - 0.45 * H:      # 앞말의 쉼표
            part = part[1:]
        x0 = lead(ink, part, [q[0] for j, (q, _) in enumerate(seeds) if j in inside], H) if part else x0
        part = [c for c in part if c[0] >= x0]
        if not part or max(c[3] - c[1] for c in part) < 0.5 * H:      # 글자가 옆 한글과 붙어 화살표만 남았다 → 모델에 맡긴다
            continue
        y0, y1 = min(c[1] for c in part), max(c[3] for c in part)
        for a, t, b, d in part:                            # 분수: 가로줄 위아래의 것까지
            if b - a >= 1.1 * H and d - t <= 0.18 * H and not any(abs(a - seeds[j][0][0]) <= 2 and abs(t - seeds[j][0][1]) <= 2 for j in inside):
                near = [(y, y + h) for x, y, w, h in comp if a - 0.1 * H <= x + w / 2 <= b + 0.1 * H and abs(y + h / 2 - t) <= 1.5 * H]
                y0, y1 = min([y0] + [q[0] for q in near]), max([y1] + [q[1] for q in near])
        out.append((x0, y0, x1, y1, len(inside)))
    return out


def plain(tex):
    """한 줄뿐인 \\begin{array}{c}…\\end{array}는 벗긴다"""
    m = re.fullmatch(r"\s*\\begin\s*\{(array|matrix|aligned|gathered)\}\s*(?:\{[\s clr|]*\})?(.*)\\end\s*\{\1\}\s*", tex, re.S)
    if not m or r"\\" in m[2] or "&" in m[2]:
        return tex
    t = m[2].strip()
    while t.startswith("{") and t.endswith("}"):
        d, ok = 0, True
        for i, ch in enumerate(t):
            d += (ch == "{") - (ch == "}")
            if d == 0 and i < len(t) - 1:
                ok = False
                break
        if not ok:
            break
        t = t[1:-1].strip()
    return t


def sure(tex, ink, gray=None):
    """읽은 식의 화살표가 잉크에도 그만큼 있는가. gray: 다른 글을 지운 그 자리의 밝기. 가는 화살표의 촉은 한 가지 기준으로 가르면
    대와 끊긴다('OA = a, OB = b'가 0개로 세어졌다) → 기준을 몇 가지로 바꿔 세어 본다"""
    k = count(tex)
    ok = lambda z: max(1, 0.6 * k) <= arrows(z) <= k + 1
    if k == 0 or ok(ink):
        return k > 0
    if gray is None:
        return False
    paper = float(np.percentile(gray, 85))
    near = cv2.dilate((np.asarray(ink) > 0).astype(np.uint8), np.ones((5, 21), np.uint8)) > 0      # 화살표의 대는 옆으로 길다
    return sum(ok((gray < t * paper) & near) for t in (0.6, 0.67, 0.75, 0.82)) >= 2
