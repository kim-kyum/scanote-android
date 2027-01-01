"""한 글상자는 한 글꼴·한 크기(사용자, 1061: "하나의 글상자는 거의 동일한 글꼴이되, 큰 차이가 있을 때만 다른 굵기·강조…를 허락").
줄마다 따로 잰 크기는 짧은 줄('값은? [4점]')이나 수식 옆 토막에서 27.5 → 25.4, 23, 31로 흔들렸다. 스캔에 찍힌 글자의 키를 다시 재어
둘레의 본문과 같으면 본문 크기로, 정말 다르면(작은 단서, 큰 제목) 그대로 둔다."""
import re

import cv2
import numpy as np

import edit
import variables

HAN = re.compile("[가-힣]")


def tall(e, gray):
    """스캔에 찍힌 키로 짐작한 크기: 글 전체의 잉크 높이 ÷ 그 글꼴로 그렸을 때의 높이(크기 1). 못 재면 None"""
    b = variables.tight(e["face"], e["text"])
    if not b or b[3] - b[1] < 60:
        return None
    s, y = e["size"], e["y"]
    xs = edit.char_layout(e)[0]
    x0, x1 = xs[0][0], max(q[1] for q in xs)
    X0, X1, Y0, Y1 = max(0, int(x0)), min(gray.shape[1], int(x1) + 1), max(0, int(y - 1.15 * s)), min(gray.shape[0], int(y + 0.5 * s))
    if X1 - X0 < 8 or Y1 - Y0 < 8:
        return None
    z = gray[Y0:Y1, X0:X1].astype(np.float32)
    paper, dark = float(np.percentile(z, 92)), float(np.percentile(z, 3))
    if paper - dark < 40:
        return None
    n, cc, st, ct = cv2.connectedComponentsWithStats((z < (paper + dark) / 2 + 0.1 * (paper - dark)).astype(np.uint8), connectivity=8)
    on = [i for i in range(1, n) if st[i][4] > 3 and st[i][2] < 0.8 * (X1 - X0) + s and y - 0.95 * s < Y0 + ct[i][1] < y + 0.2 * s]
    if not on:
        return None
    a, c = min(st[i][1] for i in on), max(st[i][1] + st[i][3] for i in on)
    if a <= 0 or c >= Y1 - Y0:                             # 윗줄·아랫줄과 붙었다
        return None
    return (c - a) / ((b[3] - b[1]) / 200)


def gaps(e, gray):
    """띄어쓰기마다 스캔에 정말 빈틈이 있나: [(글자 번호, 빈틈의 폭)]"""
    s, xs = e["size"], edit.char_layout(e)[0]
    x0 = max(0, int(xs[0][0] - 0.2 * s))
    z = gray[max(0, int(e["y"] - 0.9 * s)):int(e["y"] + 0.1 * s), x0:int(xs[-1][1] + 0.2 * s)].astype(np.float32)
    if z.size == 0:
        return []
    paper, dark = float(np.percentile(z, 92)), float(np.percentile(z, 3))
    on = np.r_[True, (z < paper - 0.3 * (paper - dark)).any(0), True]
    out = []
    for m in re.finditer(" ", e["text"]):
        c = (xs[m.start()][0] + xs[m.start()][1]) / 2 - x0 + 1
        best, k = 0, max(0, int(c - 0.45 * s))
        while k < min(len(on), c + 0.45 * s):
            j = k
            while j < len(on) and not on[j]:
                j += 1
            best = max(best, j - k)
            k = max(j, k + 1)
        out.append((m.start(), best))
    return out


def _cracks(e, gray):
    """붙여 쓴 두 한글 사이마다 스캔의 빈틈: [(뒤 글자 번호, 폭)]"""
    s, xs, t = e["size"], edit.char_layout(e)[0], e["text"]
    x0 = max(0, int(xs[0][0] - 0.2 * s))
    z = gray[max(0, int(e["y"] - 0.9 * s)):int(e["y"] + 0.1 * s), x0:int(xs[-1][1] + 0.2 * s)].astype(np.float32)
    if z.size == 0:
        return []
    paper, dark = float(np.percentile(z, 92)), float(np.percentile(z, 3))
    on = np.r_[True, (z < paper - 0.3 * (paper - dark)).any(0), True]
    out = []
    for i in range(1, len(t)):
        if not (HAN.match(t[i - 1]) and HAN.match(t[i])):
            continue
        k = int(round((xs[i - 1][1] + xs[i][0]) / 2 - x0 + 1))
        near = [j for j in range(max(1, k - int(0.22 * s)), min(len(on) - 1, k + int(0.22 * s) + 1)) if not on[j]]
        if not near:
            out.append((i, 0))
            continue
        a = b = min(near, key=lambda j: abs(j - k))
        while not on[a - 1]:
            a -= 1
        while not on[b + 1]:
            b += 1
        out.append((i, b - a + 1))
    return out


def spaces(texts, gray):
    """붙여 읽은 띄어쓰기('춘다면꽃은'): 같은 줄의 띄어쓰기만큼 벌어져 있고 다른 글자 사이보다 훨씬 넓은 틈. 바꾼 글"""
    out = []
    for e in texts:
        t = e["text"]
        if e.get("rot") or e.get("rise") or t.count(" ") < 3 or "  " in t or len(HAN.findall(t)) < 8 or np.mean(e["bgr"]) > 170:
            continue
        g, c = [w for _, w in gaps(e, gray)], _cracks(e, gray)
        if not g or len(c) < 5:
            continue
        lo, mid = min(w for w in sorted(g)[len(g) // 5:]), float(np.median([w for _, w in c]))
        top = sorted(w for _, w in c)
        for i, w in reversed(c):
            if w >= max(0.95 * lo, 0.17 * e["size"], 2.2 * mid + 1) and w > 1.4 * top[-2 if w == top[-1] else -1]:
                xs = edit.char_layout(e)[0]
                right = xs[-1][1]
                e["text"] = t = t[:i] + " " + t[i:]
                q = dict(e, wsp=0.0)
                e["wsp"] = (right - edit._right(q)) / t.count(" ")
                e["fit"] = None
                out.append(t[max(0, i - 4):i + 5])
    return out


def dots(texts, gray):
    """낱말 끝에 또렷이 남아 있는데 글에는 없는 마침표·쌍점을 채운다: 다시 읽은 줄이 끝의 점을 잃곤 한다('distance: the' → 'distance the'). 채운 글"""
    out = []
    for e in texts:
        t, s = e["text"].rstrip(), e["size"]
        if e.get("rot") or e.get("rise") or len(t) < 2 or "  " in t:
            continue
        xs = edit.char_layout(e)[0]
        x0, y0 = max(0, int(xs[0][0] - 0.2 * s)), max(0, int(e["y"] - 0.95 * s))
        z = gray[y0:int(e["y"] + 0.3 * s), x0:int(xs[len(t) - 1][1] + 0.9 * s)].astype(np.float32)
        if min(z.shape) < 6:
            continue
        if np.mean(e["bgr"]) > 170:
            z = 255 - z
        paper, dark = float(np.percentile(z, 85)), float(np.percentile(z, 3))
        if paper - dark < 50:
            continue
        n, _, st, _ = cv2.connectedComponentsWithStats((z < paper - 0.42 * (paper - dark)).astype(np.uint8), connectivity=8)
        D = [(x + x0, y + y0, x + w + x0, y + h + y0, a) for x, y, w, h, a in st[1:] if a >= 0.45 * w * h]
        ends = [i for i in range(1, len(t)) if t[i] == " "] + [len(t)]
        for i in reversed(ends):
            c = t[i - 1]
            if not (HAN.match(c) or c.isascii() and c.islower()):
                continue
            r = xs[i - 1][1]
            stop = xs[i + 1][0] - 0.06 * s if i < len(t) else r + 0.8 * s
            near = [d for d in D if r - 0.4 * s < d[0] and d[2] < stop and d[1] > e["y"] - 0.8 * s]
            tiny = [d for d in near if 0.07 * s <= max(d[2] - d[0], d[3] - d[1]) <= 0.24 * s and 0.6 < (d[2] - d[0]) / (d[3] - d[1]) < 1.6 and d[0] < r + 0.3 * s]
            if len(tiny) != 2:                             # 점 하나는 글자에서 떨어진 획일 수도 있어 더 좁은 자리만
                near, tiny = [d for d in near if d[0] > r - 0.16 * s], [d for d in tiny if d[0] > r - 0.16 * s]
                if len(near) != len(tiny):
                    continue
            low = [d for d in tiny if abs(d[3] - e["y"]) < 0.11 * s]
            mark = ""
            if len(tiny) == 2 and len(low) == 1:
                a, b = sorted(tiny, key=lambda d: d[1])
                # 흐린 'e'가 끊긴 두 조각도 쌍점처럼 보인다: 쌍점이면 그 세로줄에 다른 먹이 없다(1062, 'she: does')
                free = (i == len(t) or min(a[0], b[0]) > r - 0.05 * s) and not any(d[0] < max(a[2], b[2]) and d[2] > min(a[0], b[0]) - 0.05 * s and d not in tiny and d[3] > e["y"] - 0.8 * s
                               for d in [(x + x0, y + y0, x + w + x0, y + h + y0, a_) for x, y, w, h, a_ in st[1:]] if d[3] - d[1] > 0.15 * s)
                if free and abs(a[0] - b[0]) < 0.06 * s and 0.2 * s < b[3] - a[3] < 0.5 * s:
                    mark = ":"
            elif len(tiny) == 1 and low and (i == len(t) or c in "다요오까"):
                mark = "."
            if mark and not (mark == "." and i == len(t) and not (c in "다요오까음함됨임" or c.isascii() and " " in t)):
                right = xs[len(t) - 1][1]
                e["text"] = t[:i] + mark + t[i:]
                k = t.count(" ")
                if i < len(t):
                    e["wsp"] = (right - edit._right(dict(e, wsp=0.0))) / k
                elif k and mark == ":":                    # 점의 폭까지 띄어쓰기가 떠안고 있던 줄
                    e["wsp"] = float(np.clip((tiny[0][2] + 0.07 * s - edit._right(dict(e, wsp=0.0))) / k, -0.1 * s, max(0.0, e.get("wsp") or 0.0)))
                t, e["fit"] = e["text"], None
                xs = edit.char_layout(e)[0]
                out.append(t[max(0, i - 6):i + 3])
    return out


def resize(e, size, gray):
    """크기를 바꾸되 양 끝은 스캔 자리 그대로: 늘거나 준 폭은 띄어쓰기가 받는다. 스캔에 빈틈이 없는 띄어쓰기('값 은 ?')는 잘못 넣은 것이라 뺀다"""
    left, right, t = e["x"], edit._right(e), e["text"]
    for i, w in reversed(gaps(e, gray)):
        if t[i + 1:i + 2] in ")]?!.," or w < 0.17 * size and (HAN.match(t[i - 1:i]) or t[i - 1:i] in "[(0123456789") and t[i + 1:i + 2] not in "([-−":
            t = t[:i] + t[i + 1:]
    q = dict(e, text=t, size=size, wsp=0.0)
    over, k = right - edit._right(q), t.count(" ")
    if k:
        q["wsp"] = max(over / k, 0.16 * size - q["face"].adv(" ") * size)      # 띄어쓰기가 사라질 만큼은 줄이지 않는다
    q["x"] = left + (right - edit._right(q)) / 2 if not k or right < edit._right(q) else left      # 남거나 넘치는 폭은 양쪽으로 반씩
    e.update(text=t, size=size, wsp=q["wsp"], x=q["x"])


def sizes(texts, gray, seen=None, walls=()):
    """글상자의 본문 크기로 맞춘 줄의 수. walls: 수식·그림의 상자(글을 그 위로 밀지 않는다)"""
    L = [e for e in texts if not e.get("rot") and not e.get("rise") and HAN.search(e["text"]) and e["face"] is not None and "_rev" not in e]
    est = {id(e): tall(e, gray) for e in L}
    n_ = lambda e: len(e["text"].replace(" ", ""))
    long = [e for e in L if n_(e) >= 8 and est[id(e)] and (e.get("score") or 0) > 0.7]
    if len(long) < 3:
        return 0
    bias = float(np.median([est[id(e)] / e["size"] for e in long]))
    box = {id(e): (e["x"], e["y"] - e["size"], edit._right(e), e["y"]) for e in L}
    fam = lambda e: e["face"].family
    was = {id(e): e["size"] for e in L}

    def mode(W):
        c = max(W, key=lambda k: sum(w for j, w in W.items() if abs(j / k - 1) < 0.03) + 0.01 * W[k])
        return max((k for k in W if abs(k / c - 1) < 0.03), key=lambda k: W[k])      # 두 무리의 한가운데가 아니라 정말 많이 쓰인 값
    page = {}
    for q in long:
        W = page.setdefault(fam(q), {})
        W[round(q["size"], 1)] = W.get(round(q["size"], 1), 0) + n_(q)
    page = {f: mode(W) for f, W in page.items()}
    plan = []
    for e in L:
        v, a, s = est[id(e)], box[id(e)], e["size"]
        near, same = {}, None
        for q in L:                                        # 같은 단에서 위아래로 가까운 긴 줄들의 크기(글자 수로 센다)
            b = box[id(q)]
            if q is e or fam(q) != fam(e):
                continue
            if n_(q) >= 8 and abs(b[3] - a[3]) < 7 * s and min(a[2], b[2]) > max(a[0], b[0]) - 3 * s:
                near[round(q["size"], 1)] = near.get(round(q["size"], 1), 0) + n_(q)
            # 앞줄의 문장이 끝나지 않고 이 줄로 이어진다: 한 문장 안에서 크기가 바뀌는 일은 없다
            if n_(q) >= 5 and 1.1 * s < a[3] - b[3] < 2.3 * s and abs(a[0] - b[0]) < 1.6 * s and b[2] - b[0] > 6 * s and not re.search(r"[.?!:\])]\s*$", q["text"]) \
                    and not re.match(r"\s*([①-⑳<\[(■●○•※-]|\d+[.)]|[ㄱ-ㅎ][.)])", e["text"]):
                same = q
        if page.get(fam(e)):
            near[page[fam(e)]] = near.get(page[fam(e)], 0) + 30
        if v is None or not near:
            continue
        v /= bias
        body = mode(near)
        if abs(body / page[fam(e)] - 1) < 0.08:            # 본문의 크기는 쪽에 하나다
            body = page[fam(e)]
            # 옆 단의 작은 글(교과서 날개)은 본문과 8% 차이여도 제 크기가 있다: 가까운 긴 줄들의 잰 키가 함께 말해 줄 때(1061)
            W = sorted(was[id(q)] for q in L if n_(q) >= 8 and fam(q) == fam(e) and abs(box[id(q)][3] - a[3]) < 13 * s and abs(box[id(q)][0] - a[0]) < 1.2 * s)
            m = max(W, key=lambda k: sum(abs(np.log(q / k)) < 0.012 for q in W), default=None)
            if m and sum(abs(np.log(q / m)) < 0.012 for q in W) >= max(3, 0.7 * len(W)) and abs(np.log(m / body)) > 0.03:
                body = m
        flow = any(q is not e and n_(q) >= 5 and abs(box[id(q)][3] - a[3]) < 0.25 * s and max(a[0], box[id(q)][0]) - min(a[2], box[id(q)][2]) < 1.5 * s for q in L)
        tol = 0.05 + (0.08 / np.sqrt(len(HAN.findall(e["text"]))) if flow or n_(e) >= 8 or same is not None else 0)       # 그림 속 이름표는 제 크기가 따로 있다
        if same is not None:
            tol = max(tol, 0.3 if n_(e) < 8 else 0.085)    # 긴 줄은 잰 키를 믿는다: '(단, a는 상수이다.)'만 12% 작게 찍은 시험지
        if seen is not None:
            seen.append((e["text"][:24], round(s, 1), round(v, 1), body, round(float(tol), 3)))
        # 홀로 선 짧은 소제목을 줄였더니 남는 폭이 띄어쓰기로만 간다('그림자가   겹치는   날'): 제 크기가 맞던 것이다
        k = e["text"].strip().count(" ")
        if k and same is None and not flow and n_(e) <= 14 and body < s and abs(e.get("wsp") or 0) < 0.14 * s and (1 - body / s) * (a[2] - a[0]) / k > 0.26 * body:
            continue
        # 긴 제목 한 줄도 같다: 띄어쓰기가 제 폭이던 것이 줄이면 벌어진다('벌이  똑바로  아래로  달리며'). 이어지는 줄이 있으면 양쪽 맞춤이라 못 믿는다
        go_on = any(q is not e and n_(q) >= 5 and 1.1 * s < box[id(q)][3] - a[3] < 2.3 * s and abs(a[0] - box[id(q)][0]) < 1.6 * s for q in L)
        if k >= 3 and same is None and not flow and not go_on and e["face"].weight >= 600 and body < s and abs(e.get("wsp") or 0) < 0.07 * s and (1 - body / s) * (a[2] - a[0]) / k > 0.14 * body:
            continue
        if min(v, s) < body < max(v, s) and same is None and n_(e) >= 6:      # 폭으로 잡은 크기와 잰 키가 본문을 사이에 두고 엇갈린다
            tol = max(tol, 0.12)
        if abs(s / body - 1) > 0.012 and abs(np.log(v / body)) < tol and abs(s / body - 1) < 0.35:
            plan.append((e, body))
    # 줄이 이어지는 말의 옆 토막('값은?' 옆의 '[4점]')도 함께
    for e, body in list(plan):
        for q in L:
            b, a = box[id(q)], box[id(e)]
            if q is not e and not any(q is p for p, _ in plan) and abs(b[3] - a[3]) < 0.2 * body and -0.3 * body < b[0] - a[2] < 1.2 * body \
                    and fam(q) == fam(e) and 0.7 < q["size"] / body < 1.3 and abs(q["size"] / body - 1) > 0.012 \
                    and (est[id(q)] is None or abs(np.log(est[id(q)] / bias / body)) < 0.075):      # '[4점]'은 11% 작게 찍는 시험지가 흔하다
                plan.append((q, body))
    for e, body in plan:
        resize(e, body, gray)
    # 커진 줄이 옆 토막에 닿았으면('값은?[4점]') 오른쪽 것을 원래 틈만큼 민다. 그 오른쪽이 비어 있을 때만
    done = {id(e) for e, _ in plan}
    for e in sorted(L, key=lambda e: e["x"]):
        a, body = box[id(e)], e["size"]
        q = min((q for q in L if q is not e and abs(box[id(q)][3] - a[3]) < 0.2 * body and box[id(q)][0] > a[0]), key=lambda q: box[id(q)][0], default=None)
        if q is None or not (id(e) in done or id(q) in done):
            continue
        gap, now = box[id(q)][0] - a[2], q["x"] - edit._right(e)
        want = min(max(gap, 0.0), 0.3 * body) if gap > 0.12 * body else now
        end = edit._right(q)
        if now < want - 1 and gap < 1.2 * body and not any(end - 1 < b[0] < end + want - now + 0.2 * body and b[1] < e["y"] and b[3] > e["y"] - 0.7 * body for b in (*walls, *(v for k, v in box.items() if k != id(q)))):
            q["x"] += want - now
    return len(plan)


def numbers(texts):
    """문항 번호('1.', '2.')는 뒤따르는 첫 줄과 같은 크기다: 한 글자의 높이로 잰 크기는 흐림에 흔들려 저마다 달랐다. 맞춘 수"""
    K = []
    for e in texts:
        if not re.fullmatch(r"\d{1,2}\.", e["text"].strip()) or e.get("rot") or e.get("rise"):
            continue
        s = e["size"]
        q = [k for k in texts if k is not e and abs(k["y"] - e["y"]) < 0.2 * s and 0 < k["x"] - e["x"] < 3 * s and len(k["text"].strip()) >= 5]
        if q:
            K.append((e, min(q, key=lambda k: k["x"])["size"]))
    if not K or not 0.85 < float(np.median([e["size"] / b for e, b in K])) < 1.15:
        return 0
    n = 0
    for e, b in K:
        if 0.02 < abs(e["size"] / b - 1) < 0.2:
            e["size"] = float(b)
            n += 1
    return n


def twice(texts, maths, W, H):
    """같은 자리에 글과 식으로 두 번 놓인 것: 식을 남긴다(표의 f′(x)가 겹쳐 굵어 보였다). 지운 글 목록"""
    out = []
    for m in maths:
        a = edit.bbox(m, W, H)
        for e in list(texts):
            b = edit.bbox(e, W, H)
            w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
            if w > 0 and h > 0 and w * h > 0.6 * (b[2] - b[0]) * (b[3] - b[1]) and w > 0.75 * (a[2] - a[0]):
                texts[:] = [q for q in texts if q is not e]
                out.append(e["text"])
    return out


def natural(texts, gray, S):
    """낱말 사이가 유난히 벌어진 굵은 제목: 글자를 조금 작게 잡아 남은 폭이 빈칸으로 간 것이다. 빈칸이 제 폭이 되는 크기로.
    같은 글꼴·비슷한 크기의 제목들은 함께 정하고 함께 바꾼다. 고친 수"""
    import facefix
    G, n = [], 0
    for e in texts:
        t = e["text"].strip()
        k = t.count(" ")
        if e.get("rot") or e.get("rise") or np.mean(e["bgr"]) > 170 or e["face"].weight < 600 or len(t) > 40 or not re.search("[가-힣]{2}", t) or "  " in t or "\u3000" in t:
            continue
        s, w = e["size"], float(e.get("wsp") or 0.0)
        X = edit.char_layout(e)[0]
        wide = X[-1][1] - X[0][0]
        new = s * wide / max(1.0, wide - k * w) if k and abs(w) < 0.6 * s else None
        for g in G:
            if g[0][0]["face"].family == e["face"].family and str(g[0][0].get("role")) == str(e.get("role")) and abs(g[0][0]["size"] / s - 1) < 0.07:
                g.append((e, new))
                break
        else:
            G.append([(e, new)])
    for g in G:
        v = sorted(q for _, q in g if q)
        if not v:
            continue
        new, now = float(np.median(v)), float(np.median([e["size"] for e, _ in g]))
        if not 1.025 < new / now < 1.13:
            continue
        late, good, bad = [], 0, 0
        for e, _ in g:
            f = facefix._fit(e, gray, S)
            if f is None:                                  # 밑줄·이름표에 닿아 잉크를 따로 뗄 수 없는 제목은 다른 제목을 따른다
                late.append(e)
                continue
            a, b = (f.fine(e["face"]), f.refit(e["face"], new / S.REF, f.implied_delta(e["face"], new / S.REF) if f.nsp else 0.0)) if f else (None, None)
            if a is None or b is None or b["score"] < a["score"] - (0.04 if e["text"].count(" ") else 0.015):
                bad += 1
                late.append(e)                             # 셋 가운데 둘이 맞으면 나머지도 같은 제목이다
                continue
            e.update(size=b["size"], x=b["x"], y=b["y"], wsp=b["wsp"], score=b["score"], fit=None)
            n += 1
            good += 1
        for e in late if good > bad else ():
            resize(e, new, gray)
            e["fit"] = None
            n += 1
    return n


def edges(texts):
    """위아래로 이어진 줄의 왼쪽 끝을 하나로: 조금씩 들쭉날쭉한 것은 읽기·맞추기의 오차다(들여쓰기처럼 크게 다른 것은 그대로). 옮긴 줄 수"""
    L = sorted((e for e in texts if not e.get("rot") and not e.get("rise") and "_rev" not in e and len(e["text"].replace(" ", "")) >= 2 and "table" not in e), key=lambda e: e["y"])
    left, n = list(L), 0
    head = lambda e, X: not any(q is not e and abs(q["y"] - e["y"]) < 0.4 * e["size"] and -0.2 * e["size"] < e["x"] - edit._right(q) < 1.5 * e["size"] for q in X)
    left = [e for e in left if head(e, L)]                 # 앞에 다른 토막이 붙어 있으면 줄의 시작이 아니다
    while left:
        run = [left.pop(0)]
        for e in list(left):
            p = run[-1]
            if e["y"] - p["y"] > 2.6 * max(p["size"], e["size"]):
                break
            if e["y"] - p["y"] > 0.8 * p["size"] and 0.75 < e["size"] / p["size"] < 1.33 and abs(e["x"] - np.median([q["x"] for q in run])) < 0.42 * e["size"]:
                run.append(e)
                left = [q for q in left if q is not e]
        if len(run) < 3:
            continue
        x = float(np.median([e["x"] for e in run]))
        for e in run:
            if abs(e["x"] - x) > 0.3:
                e["x"] = x
                n += 1
    return n


POINT = re.compile(r"\[\s*\d(?:\.\d)?\s*점\s*\]")


TICK = re.compile(r"[+−-]?\d{1,4}(?:\.\d+)?(?:°|h(?: \d+m)?)?")


def ticks(texts, gray):
    """그래프·성도의 눈금 숫자: 하나씩 재면 1px에도 5%씩 흔들리지만 여럿의 가운데값은 정확하다. 한 그림의 눈금은 모두 그 크기로. 고친 수"""
    long = [tall(e, gray) / e["size"] for e in texts if not e.get("rot") and len(e["text"]) >= 9 and HAN.search(e["text"]) and tall(e, gray)]
    if len(long) < 3:
        return 0
    bias = float(np.median(long))
    T = [(e, tall(e, gray)) for e in texts if not e.get("rot") and not e.get("rise") and TICK.fullmatch(e["text"].strip()) and np.mean(e["bgr"]) < 170]
    name = lambda e: e["role"][0] if isinstance(e.get("role"), tuple) else None
    G = []
    for e, v in T:
        if name(e) != "이름표":
            continue
        for g in G:
            if g[0][0]["face"] is e["face"] and abs(np.log(g[0][0]["size"] / e["size"])) < 0.12:
                g.append((e, v))
                break
        else:
            G.append([(e, v)])
    n = 0
    for g in G:
        w = [v / bias for _, v in g if v]
        if len(w) < 4:
            continue
        size = 1.025 * float(np.median(w))                 # 숫자는 한글보다 낮게 재인다
        now = float(np.median([e["size"] for e, _ in g]))
        if abs(np.log(size / now)) < 0.035:
            size = now
        x0, x1, y0, y1 = min(e["x"] for e, _ in g), max(e["x"] for e, _ in g), min(e["y"] for e, _ in g), max(e["y"] for e, _ in g)
        # 나중에 따로 주운 숫자(칸도 이름표도 아닌 것)도 그 그림 안이면 한 무리
        late = [(e, v) for e, v in T if e.get("role") is None and x0 - 2 * size < e["x"] < x1 + 2 * size and y0 - 2 * size < e["y"] < y1 + 2 * size and abs(np.log(e["size"] / size)) < 0.5 and v and abs(np.log(v / bias / size)) < 0.12]
        for e, _ in g + late:
            if abs(e["size"] / size - 1) > 0.004:
                resize(e, size, gray)
                e["fit"] = None
                n += 1
            if e.get("role") is None and e["face"].weight < 600:
                e["face"] = g[0][0]["face"]
    return n


def ghosts(texts, pools, W, H):
    """글자 뒤에 겹쳐 남은 조각: 못 읽어 도형으로 두었던 획이, 줄을 통째로 다시 읽은 뒤에도 남아 글자가 번져 보인다. 지운 수"""
    B = []
    for e in texts:
        if e.get("rot") or e.get("rise") or len(e["text"].strip()) < 4 and not re.fullmatch("[가-힣]{2,3}", e["text"].strip()) or e.get("score", 1) < (0.4 if len(e["text"]) > 10 else 0.5):      # 긴 줄은 비스듬해서 낮을 뿐이다
            continue
        s, X = e["size"], edit.char_layout(e)[0]
        B.append((X[0][0], e["y"] - 0.95 * s, X[len(e["text"].rstrip()) - 1][1], e["y"] + 0.25 * s, s, [q for q, c in zip(X, e["text"]) if c != " "]))

    def under(g):
        if "table" in g or g.get("type") in ("image", "text", "math"):
            return False
        b = edit.bbox(g, W, H)
        w, h, cx = b[2] - b[0], b[3] - b[1], (b[0] + b[2]) / 2
        for x0, y0, x1, y1, s, X in B:
            if b[0] > x0 - 0.1 * s and b[2] < x1 + 0.1 * s and b[1] > y0 - 2 and b[3] < y1 + (0.25 * s if h > 0.5 * s else 2) and h < 0.98 * s and not (h < 0.2 * s and w > 0.75 * s):
                return w > 1.2 * s or any(p - 0.06 * s < cx < q + 0.06 * s for p, q in X)
        return False
    n = 0
    for z in pools:
        for g in list(z):
            if g.get("type") == "group":
                if g.get("items") and all(under(i) for i in g["items"]):
                    z[:] = [k for k in z if k is not g]
                    n += 1
            elif under(g):
                z[:] = [k for k in z if k is not g]
                n += 1
    return n


def named(texts):
    """이름 칸: ')번이름('은 언제나 ')번 이름('이고, 홀로 떨어진 닫는 괄호는 그 줄의 글과 같은 크기다. 고친 수"""
    n = 0
    for e in texts:
        if e.get("rot"):
            continue
        t = re.sub(r"(?<=번)(?=이름)", " ", e["text"])
        if t != e["text"]:
            c = (e["x"] + edit._right(e)) / 2
            e.update(text=t, fit=None)
            e["x"] += c - (e["x"] + edit._right(e)) / 2
            n += 1
        if e["text"].strip() in ("(", ")"):
            k = min((q for q in texts if q is not e and not q.get("rot") and re.search("[()]", q["text"]) and len(q["text"].strip()) > 1 and abs(q["y"] - e["y"]) < 0.3 * e["size"]),
                    key=lambda q: abs(q["x"] - e["x"]), default=None)
            if k is not None and 0.012 < abs(np.log(k["size"] / e["size"])) < 0.3:
                c = (e["x"] + edit._right(e)) / 2
                e.update(size=k["size"], face=k["face"], y=k["y"], wsp=0.0, fit=None)
                e["x"] += c - (e["x"] + edit._right(e)) / 2
                n += 1
    return n


def points(texts, gray):
    """시험지의 배점 '[4점]'은 문제 글보다 작게 찍는 일이 많다: 쪽의 배점들을 함께 재어 모두 같은 크기로. 줄 끝에 붙은 것은 떼어 낸다. 고친 수"""
    L = [e for e in texts if not e.get("rot") and POINT.search(e["text"])]
    long = [e for e in texts if not e.get("rot") and len(HAN.findall(e["text"])) >= 8 and not POINT.search(e["text"])]
    if not L or len(long) < 3:
        return 0
    for e in L:                                            # '[7점 ]'
        e["text"] = re.sub(r"\[\s*(\d{1,2})\s*점\s*\]", r"[\1점]", e["text"])
    alone = [e for e in L if POINT.fullmatch(e["text"].strip())]
    vote = {}
    for e in L:
        vote.setdefault(e["face"].label, []).append(e["face"])
    most = max(vote.values(), key=len)
    if len(most) >= 3 and len(most) >= 0.6 * len(L):       # 홀로 선 배점 하나만 다른 글꼴이면 나머지를 따른다
        for e in alone:
            if e["face"].label != most[0].label:
                e.update(face=most[0], fit=None)
    R = [(tall(e, gray), e["size"]) for e in long]
    R = [v / s for v, s in R if v]
    if len(R) < 3:
        return 0
    bias = float(np.median(R))
    sizes_ = {}
    for e in long:
        sizes_[round(e["size"], 1)] = sizes_.get(round(e["size"], 1), 0) + len(e["text"])
    body = max(sizes_, key=sizes_.get)
    cut, P = [], []
    for e in L:
        m = POINT.search(e["text"])
        if e["text"][m.end():].strip():
            continue
        X = edit.char_layout(e)[0]
        q = dict(e, text=m[0], x=X[m.start()][0], wsp=0.0, fit=None)
        for k in ("id", "blk", "role", "ctx"):
            q.pop(k, None)
        # 짧은 글은 키(글자마다 다른 괄호 높이)보다 폭이 정확하다
        x0, x1, y0, y1 = max(0, int(q["x"] - 0.14 * e["size"])), min(gray.shape[1], int(edit._right(q) + 0.3 * e["size"])), max(0, int(e["y"] - 0.9 * e["size"])), int(e["y"] + 0.2 * e["size"])
        z = gray[y0:y1, x0:x1]
        w = variables.tight(q["face"], m[0])
        if z.size and w:
            on = np.nonzero((z < 0.5 * (int(np.percentile(z, 92)) + int(np.percentile(z, 3)))).any(0))[0]
            hop = np.nonzero(np.diff(on) > 0.12 * e["size"])[0] if len(on) and on[0] == 0 else []
            on = on[hop[0] + 1:] if len(hop) and hop[0] < 0.3 * e["size"] else on      # 창의 왼쪽 끝에 걸린 앞 글자의 꼬리
            on = [k for k in np.split(on, np.nonzero(np.diff(on) > 0.5 * e["size"])[0] + 1) if len(k)]      # 옆 낱말의 끝이 끼면 뗀다
            k = max(on, key=lambda k: k[-1] - k[0]) if on else []
            if len(k) > 5:
                P.append((k[-1] - k[0] + 1) / ((w[2] - w[0]) / 200) / body)
        cut.append((e, m.start(), q))
    if not P:
        return 0
    r = float(np.median(P))
    if not 0.75 < r < 1.2:
        return 0
    size, n = body if r > 0.955 else body * r, 0
    for e, i, q in cut:
        left = q["x"]
        if i and e["text"][:i].strip():
            # '의 값은? [3점]'이 통째로 배점의 크기로 잡혔다(띄어쓰기만 넓다): 앞의 글은 본문 크기로
            slim = abs(size / e["size"] - 1) < 0.03 and body / e["size"] > 1.05 and float(e.get("wsp") or 0) > 0.18 * e["size"]
            if abs(size / e["size"] - 1) < 0.03 and not slim:
                continue
            # 거꾸로 배점까지 한 폭으로 맞추다 조금 커진 것(띄어쓰기는 좁아졌다)
            slim = slim or 1.03 < e["size"] / body < 1.12 and float(e.get("wsp") or 0) < -0.08 * e["size"]
            rest = e["text"][:i].rstrip()
            e["text"] = rest
            if slim:
                resize(e, body, gray)
                e["fit"] = None
                if edit._right(e) > left - 0.1 * body and " " in rest:
                    e["wsp"] = float(e.get("wsp") or 0) - (edit._right(e) - left + 0.25 * body) / rest.count(" ")
            q["size"], q["x"] = size, left
            texts.append(q)
        elif abs(size / e["size"] - 1) < 0.004:
            continue
        else:
            c = (e["x"] + edit._right(e)) / 2
            e["size"], e["wsp"] = size, 0.0
            e["x"] += c - (e["x"] + edit._right(e)) / 2
        n += 1
    return n


def alike(texts, gray):
    """같은 부류의 이름표('백조자리·독수리자리', 'M11·M27')는 색·크기·글꼴이 같다: 스캔에서 똑같이 진한 것끼리 많은 쪽으로. 고친 수"""
    B, n = {}, 0
    for e in texts:
        t = e["text"].strip()
        key = "M" if re.fullmatch(r"[A-Z]\d{1,3}", t) else "()" if re.fullmatch(r"\(\d\)", t) else t[-2:] if re.fullmatch("[가-힣]{3,6}", t) else None
        r = e.get("role")
        if key and not e.get("rot") and np.mean(e["bgr"]) <= 170 and not (isinstance(r, tuple) and r[0] == "본문"):
            B.setdefault(key, []).append(e)
    for g in B.values():
        D = {}
        for e in g:
            b = [max(0, int(v)) for v in edit.bbox(e, gray.shape[1], gray.shape[0])]
            v = gray[b[1]:b[3], b[0]:b[2]]
            v = v[v < 170]
            D[id(e)] = float(np.percentile(v, 25)) if v.size > 12 else None
        g = [e for e in g if D[id(e)] is not None]
        if len(g) < 3:
            continue
        mid, size = float(np.median([D[id(e)] for e in g])), float(np.median([e["size"] for e in g]))
        g = [e for e in g if abs(D[id(e)] - mid) < 26 and abs(e["size"] / size - 1) < 0.16]
        if len(g) < 3:
            continue
        size = float(np.median([e["size"] for e in g]))
        most = lambda f: max({f(e) for e in g}, key=lambda v: (sum(f(e) == v for e in g), str(v)))
        # 색은 비슷한 것끼리 묶어 센다. 옅게 찍힌 글이 검정으로 읽히는 일은 있어도 그 반대는 드물다
        bw = lambda e: float(np.mean(e["bgr"])) > 60
        gray_ = sum(bw(e) for e in g) * 2 >= len(g)
        c = np.median([np.asarray(e["bgr"], float) for e in g if bw(e) == gray_], axis=0).round().astype(np.uint8)
        lab = most(lambda e: e["face"].label)
        face = next(e["face"] for e in g if e["face"].label == lab)
        for e in g:
            if np.abs(np.asarray(e["bgr"], float) - c).max() > 2 or abs(e["size"] / size - 1) > 0.005 or e["face"].label != lab:
                x = (edit._right(e) + e["x"]) / 2
                e["y"] += 0.36 * (size - e["size"])
                e.update(bgr=c.copy(), size=size, face=face, fit=None, wsp=0.0)
                e["x"] += x - (edit._right(e) + e["x"]) / 2
                n += 1
    return n


def colons(texts, gray):
    """'distance. the longer' — 마침표로 읽었는데 스캔에는 그 위에 똑같은 점이 하나 더 있으면 쌍점이다. 고친 토막 목록"""
    out = []
    for e in texts:
        t, s = e["text"], e["size"]
        if e.get("rot") or e.get("rise") or np.mean(e["bgr"]) > 170 or len(t) < 6 or s < 18:
            continue
        X = edit.char_layout(e)[0]
        for i in [m.start() for m in re.finditer(r"(?<=[A-Za-z가-힣)])\.(?=\s|$)", t)]:
            x0, x1 = int(X[i - 1][1] - 0.02 * s), int(X[i + 1][0] + 0.2 * s if i + 1 < len(t) else X[i][1] + 0.12 * s)
            x0, x1 = max(0, x0 - 1), min(gray.shape[1], max(x1, x0 + int(0.3 * s)))
            y0, y1 = max(0, int(e["y"] - 0.85 * s)), min(gray.shape[0], int(e["y"] + 0.12 * s))
            z = gray[y0:y1, x0:x1]
            if min(z.shape) < 5:
                continue
            n, cc, st, ct = cv2.connectedComponentsWithStats((z < 150).astype(np.uint8), connectivity=8)
            # 옆 글자에 붙은 덩어리(상자 가장자리에 닿은 것)는 빼고, 작고 동그란 점만
            P = [(ct[k], st[k]) for k in range(1, n) if st[k][0] > 0 and st[k][0] + st[k][2] < z.shape[1] and 0.05 * s < st[k][2] < 0.24 * s and 0.05 * s < st[k][3] < 0.24 * s and st[k][4] > 0.5 * st[k][2] * st[k][3]]
            low = [p for p in P if abs(p[0][1] + y0 - e["y"] + 0.06 * s) < 0.1 * s]
            if len(low) != 1:
                continue
            up = [p for p in P if p is not low[0] and abs(p[0][0] - low[0][0][0]) < 0.07 * s and 0.22 * s < low[0][0][1] - p[0][1] < 0.6 * s and 0.6 < p[1][4] / low[0][1][4] < 1.6]
            if len(up) == 1 and len(P) <= 3 and e["face"].supports(":"):
                t = t[:i] + ":" + t[i + 1:]
                e["text"] = t
                out.append(t[max(0, i - 6):i + 1])
    return out


def glue(texts, gray):
    """한 낱말을 둘로 읽은 것('dir ection', 'dar k'): 로마자 사이의 띄어쓰기 자리가 스캔에서 글자 사이만큼 좁으면 붙인다. 고친 글"""
    out = []
    for e in texts:
        t, s = e["text"], e["size"]
        if e.get("rot") or e.get("rise") or np.mean(e["bgr"]) > 170 or not 1 <= t.count(" ") <= 2 or not re.fullmatch(r"[A-Za-z ,.'’-]+", t):
            continue
        X = edit.char_layout(e)[0]
        y0, y1, x0, x1 = max(0, int(e["y"] - 0.8 * s)), int(e["y"] + 0.25 * s), max(0, int(X[0][0] - 0.1 * s)), int(X[-1][1] + 0.1 * s)
        z = gray[y0:y1, x0:x1].astype(np.float32)
        if min(z.shape) < 6:
            continue
        paper, dark = float(np.percentile(z, 92)), float(np.percentile(z, 3))
        on = (z < paper - 0.4 * (paper - dark)).any(0)
        for i in reversed([m.start() for m in re.finditer(r"(?<=[a-z]) (?=[a-z])", t)]):
            k = int(round((X[i][0] + X[i][1]) / 2)) - x0
            a, b = max(0, k - int(0.45 * s)), min(len(on), k + int(0.45 * s))
            run = best = 0
            for v in on[a:b]:
                run = 0 if v else run + 1
                best = max(best, run)
            if best < 0.17 * s and X[i][1] - X[i][0] < 0.23 * s:
                left, right = e["x"], edit._right(e)
                e["text"] = t = t[:i] + t[i + 1:]
                e.update(fit=None, wsp=0.0)
                e["x"] += (left + right - e["x"] - edit._right(e)) / 2
                out.append(t)
    return out


def tops(texts, pools, W, H):
    """막대그래프의 막대 위에 적힌 값들은 한 모양이다: 폭이 같고 바닥이 같은 막대 셋 이상 바로 위의 숫자들을 많은 쪽 글꼴·크기로. 고친 수"""
    R = []

    def look(z):
        for e in z:
            if e.get("type") == "group":
                look(e["items"])
            elif e.get("type") == "rect" and "table" not in e and not e.get("stroke") and e["h"] > 4:
                R.append(e)
    for z in pools:
        look(z)
    n, seen = 0, set()
    for a in R:
        if id(a) in seen:
            continue
        g = [b for b in R if abs(b["w"] - a["w"]) < 0.06 * a["w"] + 2 and abs(b["y"] + b["h"] - a["y"] - a["h"]) < 5]
        seen |= {id(b) for b in g}
        xs = sorted(b["x"] for b in g)
        if len(g) < 3 or min((q - p for p, q in zip(xs, xs[1:])), default=0) < 0.8 * a["w"]:
            continue
        L = []
        for b in g:
            c = b["x"] + b["w"] / 2
            k = [e for e in texts if re.fullmatch(r"[\d.,%]+", e["text"].strip()) and not e.get("rot") and abs((e["x"] + edit._right(e)) / 2 - c) < 0.2 * b["w"] and 0 <= b["y"] - e["y"] < 1.0 * e["size"]]
            if len(k) == 1:
                L.append(k[0])
        if len(L) < 3:
            continue
        lab = max(dict.fromkeys(e["face"].label for e in L), key=lambda v: sum(e["face"].label == v for e in L))
        same = [e for e in L if e["face"].label == lab]
        if len(same) * 2 <= len(L):
            continue
        size, face, col = float(np.median([e["size"] for e in same])), same[0]["face"], same[0]["bgr"]
        for e in L:
            if e["face"].label != lab or abs(e["size"] / size - 1) > 0.01:
                c = (e["x"] + edit._right(e)) / 2
                e.update(face=face, size=size, bgr=col, fit=None, wsp=0.0)
                e["x"] += c - (e["x"] + edit._right(e)) / 2
                n += 1
    return n


def row(texts, shapes, W, H):
    """한 줄만 든 상자의 낱말들(보기 상자의 'angle  distance  dark  direction')은 한 글꼴·한 크기·한 높이다. 고친 수"""
    n = 0
    for r in shapes:
        if r.get("type") != "rect" or not r.get("stroke") or "table" in r:
            continue
        a, b, c, d = edit.bbox(r, W, H)
        g = [e for e in texts if not e.get("rot") and not e.get("rise") and a < e["x"] and edit._right(e) < c and b < e["y"] - 0.3 * e["size"] < d]
        if len(g) < 3 or d - b > 3.2 * float(np.median([e["size"] for e in g])):
            continue
        size, base = float(np.median([e["size"] for e in g])), float(np.median([e["y"] for e in g]))
        kind = {bool(re.search("[가-힣]", e["text"])) for e in g}
        if len(kind) > 1 or any(abs(e["y"] - base) > 0.2 * size or abs(e["size"] / size - 1) > 0.16 or not re.search(r"\w", e["text"]) for e in g):
            continue
        votes = {}
        for e in g:
            votes[e["face"].label] = votes.get(e["face"].label, 0) + len(e["text"])
        lab = max(votes, key=votes.get)
        if votes[lab] < 0.6 * sum(votes.values()):
            continue
        face = next(e["face"] for e in g if e["face"].label == lab)
        for e in g:
            if e["face"].label != lab or abs(e["size"] / size - 1) > 0.005 or abs(e["y"] - base) > 0.5:
                if not all(face.supports(k) for k in e["text"] if not k.isspace()):
                    continue
                m = (e["x"] + edit._right(e)) / 2
                e.update(face=face, size=size, y=base, fit=None, wsp=0.0)
                e["x"] += m - (e["x"] + edit._right(e)) / 2
                n += 1
    return n


def spread(texts, gray):
    """작은 글자에 띄어쓰기만 넓힌 줄('가까우면  더  더울까?'): 줄의 너비는 맞지만 낱말 사이가 스캔과 다르다.
    스캔의 빈틈에 띄어쓰기를 맞추고 남는 너비만큼 글자 크기를 고친다. 고친 글"""
    out = []
    for e in texts:
        t, s = e["text"], e["size"]
        w = t.split(" ")
        if e.get("rot") or e.get("rise") or len(w) < 2 or "" in w or len(HAN.findall(t)) < 4 or len(w) > 6 or not edit._right(e) - e["x"] > 2.5 * s:
            continue
        if sum(k["face"].label == e["face"].label and abs(k["size"] / s - 1) < 0.02 for k in texts) > 4:
            continue                                       # 본문처럼 여러 줄이 함께 정한 크기는 한 줄 때문에 바꾸지 않는다
        ink = [variables.tight(e["face"], k) for k in w]
        if not all(ink):
            continue
        xs, at, box = edit.char_layout(e)[0], 0, []
        for k, q in zip(w, ink):
            box.append((xs[at][0] + q[0] / 200 * s, xs[at][0] + q[2] / 200 * s))
            at += len(k) + 1
        draw = [b[0] - a[1] for a, b in zip(box, box[1:])]
        scan = [g for _, g in gaps(e, gray)]
        if len(scan) != len(draw) or min(scan) < 0.1 * s:
            continue
        d = np.array(scan, float) - draw
        if not (d.min() > 0.09 * s or d.max() < -0.09 * s) or np.ptp(d) > 0.2 * s:
            continue
        m, n = float(np.median(d)), len(draw)
        L = edit._right(e) - e["x"]
        flat = L - n * (e.get("wsp") or 0.0)               # 띄움을 뺀 너비는 크기에 비례한다
        s2 = s * (L - n * ((e.get("wsp") or 0.0) + m)) / flat
        h = tall(e, gray)
        if not 0.88 < s2 / s < 1.14 or h is None or abs(h / s2 - 1) > min(0.09, abs(h / s - 1) + 0.004):
            continue
        right = edit._right(e)
        e.update(size=float(s2), fit=None, wsp=0.0)
        e["wsp"] = (right - edit._right(e)) / n
        out.append(t)
    return out


def marks(texts, gray):
    """줄 앞의 ①②③만 회색으로 찍힌 차례: 뒤의 본문보다 뚜렷이 옅으면 떼어 회색으로 둔다. 뗀 수"""
    H, W = gray.shape

    def deep(e, a, b):
        z = gray[max(0, int(e["y"] - 0.95 * e["size"])):int(e["y"] + 0.22 * e["size"]), max(0, int(a)):int(b)]
        z = z[z < 215]
        return float(np.percentile(z, 10)) if z.size > 20 else None
    got = []
    for e in texts:
        t = e["text"]
        if e.get("rot") or e.get("rise") or not re.match(r"[①-⑳] \S", t) or max(e["bgr"]) > 60:
            continue
        xs = edit.char_layout(e)[0]
        m, k = deep(e, xs[0][0] - 2, xs[0][1] + 2), deep(e, xs[2][0], xs[-1][1] + 2)
        if m is not None and k is not None and m > 118 and m - k > 70:
            got.append((e, m, xs))
    gray_ = [e for e in texts if re.fullmatch(r"[①-⑳]", e["text"].strip()) and 60 < np.mean(e["bgr"]) < 170]      # 같은 차례에서 이미 회색인 것
    if not got or len(got) + len(gray_) < 2:
        return 0
    col = np.array(gray_[0]["bgr"], np.uint8) if gray_ else np.array([int(np.clip(np.median([m for _, m, _ in got]) - 45, 70, 140))] * 3, np.uint8)
    for e, _, xs in got:
        head = {k: v for k, v in e.items() if k not in ("id", "ctx", "alts", "ul", "st", "hl", "fit")}
        head.update(text=e["text"][0], bgr=col.copy(), fit=None, wsp=0.0, x=e["x"])
        e.update(text=e["text"][2:], fit=None, first=False)
        e["x"] += xs[2][0] - edit.char_layout(e)[0][0][0]
        for k in ("ul", "st", "hl", "ctx", "alts"):
            e.pop(k, None)
        texts.append(head)
    x, s = float(np.median([e["x"] for e in texts if e["text"][:1] in "①②③④⑤" and e["bgr"][0] == col[0]])), float(np.median([e["size"] for e, _, _ in got]))
    for e in gray_:
        e["bgr"] = col.copy()
        if abs(e["x"] - x) < 0.3 * s and abs(e["size"] / s - 1) < 0.15:
            e.update(x=x, size=s, fit=None)
    return len(got)


def settle(texts, maths, gray, W, H):
    """다 정해진 글을 스캔의 잉크 위에 앉힌다: 네 변이 같은 쪽으로 밀려 있으면 그만큼 옮긴다(굵은 '추분' 뒤의 '9월'이 5px 밀려 밑의 9가 비쳤다).
    옆에 딴 글·선이 붙어 있어 잉크를 가를 수 없으면 두고, 폭이나 높이가 안 맞으면 자리가 아니라 크기의 문제이니 두지 옮기지 않는다. 옮긴 글"""
    out, raw = [], []
    B = [(e, edit.bbox(e, W, H)) for e in list(texts) + list(maths)]
    for e in texts:
        t, s = e["text"].strip(), e["size"]
        w = t.split(" ")
        if e.get("rot") or e.get("rise") or not t or "" in w or np.mean(e["bgr"]) > 170 or len(t) < 2:
            continue
        a, z, full = variables.tight(e["face"], w[0]), variables.tight(e["face"], w[-1]), variables.tight(e["face"], t.replace(" ", ""))
        if not a or not z or not full:
            continue
        xs = edit.char_layout(e)[0]
        n = len(e["text"]) - len(e["text"].lstrip())
        x0, x1 = xs[n][0] + a[0] / 200 * s, xs[n + len(t) - len(w[-1])][0] + z[2] / 200 * s
        y0, y1 = e["y"] + full[1] / 200 * s, e["y"] + full[3] / 200 * s
        m = 0.42 * s
        p0, q0, p1, q1 = max(0, int(x0 - m)), max(0, int(y0 - m)), min(W, int(x1 + m) + 1), min(H, int(y1 + m) + 1)
        if any(k is not e and b[0] < p1 and b[2] > p0 and b[1] + 0.12 * s < q1 and b[3] - 0.12 * s > q0 for k, b in B):
            # 옆 글이 가까우면 그 글까지의 가운데서 자른다(한 줄에서 나뉜 토막). 위아래로 겹치면 가를 수 없다
            near = [b for k, b in B if k is not e and b[0] < p1 and b[2] > p0 and b[1] + 0.12 * s < q1 and b[3] - 0.12 * s > q0]
            if any(b[0] < x1 - 0.1 * s and b[2] > x0 + 0.1 * s for b in near):
                q0, q1 = max(q0, int(y0 - 0.1 * s)), min(q1, int(y1 + 0.1 * s) + 1)
                if any(b[0] < x1 - 0.1 * s and b[2] > x0 + 0.1 * s and b[1] + 0.12 * s < q1 and b[3] - 0.12 * s > q0 for b in near):
                    continue
            for b in near:
                if b[2] <= x0 + 0.1 * s:
                    p0 = max(p0, int((b[2] + x0) / 2) - 1)
                elif b[0] >= x1 - 0.1 * s:
                    p1 = min(p1, int((b[0] + x1) / 2) + 2)
        g = gray[q0:q1, p0:p1].astype(np.float32)
        if min(g.shape) < 6 or np.percentile(g, 90) < 190:
            continue
        lo = float(np.percentile(g, 1.5))
        k = g < (float(np.percentile(g, 92)) + lo) / 2
        cx, cy = np.nonzero(k.any(0))[0], np.nonzero(k.any(1))[0]
        if not len(cx) or cx[0] == 0 or cx[-1] == k.shape[1] - 1 or cy[0] == 0 or cy[-1] == k.shape[0] - 1:
            continue
        l, r, o, u = p0 + cx[0] - x0, p0 + cx[-1] + 1 - x1, q0 + cy[0] - y0, q0 + cy[-1] + 1 - y1
        dx, dy = (l + r) / 2, (o + u) / 2
        raw.append((e, dx, e["x"], abs(l - r) < 0.12 * s and l * r > 0))
        dx = dx if abs(l - r) < 0.09 * s and l * r > 0 and abs(dx) > 0.19 * s else 0.0      # 이보다 작은 것은 나란히 맞춘 줄을 흩뜨릴 뿐이다
        dy = dy if abs(o - u) < 0.09 * s and o * u > 0 and abs(dy) > 0.15 * s else 0.0
        if (dx or dy) and abs(l - r) < 0.16 * s and abs(o - u) < 0.16 * s:
            e.update(x=e["x"] + dx, y=e["y"] + dy, fit=None)
            out.append((t[:14], round(dx / s, 2), round(dy / s, 2)))
    # 왼쪽 끝을 함께 맞춘 줄들(제목·부제·머리말)이 다 같이 밀려 있으면 다 같이 옮긴다
    for e, dx, x, ok in raw:
        if e["x"] == x and ok and abs(dx) > 0.08 * e["size"]:
            mate = [d for k, d, q, _ in raw if k is not e and k["x"] != q and abs(q - x) < 2 and abs(d - dx) < 0.16 * e["size"]]
            side = [d for k, d, q, _ in raw if abs(q - x) < 2]
            if mate and sum(abs(d - dx) < 0.16 * e["size"] for d in side) > 0.7 * len(side):
                e.update(x=x + dx, fit=None)
                out.append((e["text"][:14], round(dx / e["size"], 2), "같은 줄 맞춤"))
    return out
