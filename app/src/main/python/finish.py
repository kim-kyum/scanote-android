"""마지막 손질(1065): 다 놓은 뒤에도 획으로 남은 <보기>의 'ㄱ.', 식 바로 뒤의 조사, 짝 잃은 괄호를 모양으로 찾아 글로 놓고,
스캔은 진한데 옅게 잡힌 글의 색을 되돌린다. 읽는 모델을 다시 부르지 않는다(글꼴로 그려 견주기만 한다)."""
import re

import cv2
import numpy as np

import edit
import leftovers
import variables

JAMO = "ㄱㄴㄷㄹㅁㅂ"
JOSA = ("로", "와", "과", "의", "은", "는", "이", "가", "을", "를", "에", "도", "일", "인")
_KEEP = ("id", "blk", "role", "ul", "st", "hl", "ctx", "alts", "kin", "fit")


def _free(b, boxes, lim=0.25):
    """이미 글이나 식이 놓인 자리가 아닌가"""
    return not any((min(b[2], q[2]) - max(b[0], q[0])) * (min(b[3], q[3]) - max(b[1], q[1])) > lim * (b[2] - b[0]) * (b[3] - b[1])
                   for q in boxes if min(b[2], q[2]) > max(b[0], q[0]) and min(b[3], q[3]) > max(b[1], q[1]))


def _put(like, t, x0, y, dx=0.0):
    f, s = like["face"], like["size"]
    e = {k: v for k, v in like.items() if k not in _KEEP}
    q = variables.tight(f, t[0])
    e.update(text=t, x=float(x0 - q[0] / 200 * s + dx), y=float(y), wsp=0.0, fit=None, score=0.9)
    return e


def _sizes(face, c, s):
    q = variables.tight(face, c)
    return None if q is None else ((q[2] - q[0]) / 200 * s, (q[3] - q[1]) / 200 * s, q[3] / 200 * s)


def markers(texts, maths, pools, gray, W, H):
    """'ㄴ.'은 섰는데 그 위의 'ㄱ.'이 없다(또는 'ㄷ.'이 아래에 없다): 같은 세로줄에서 그 모양의 잉크를 찾는다. 놓은 글"""
    said = []
    for _ in range(3):
        M = [(e, re.fullmatch(r"([ㄱ-ㅎ])\s*[.,]?(?:\s.*)?", e["text"].strip())) for e in texts if not e.get("rot") and "_rev" not in e]
        M = [(e, m[1]) for e, m in M if m and m[1] in JAMO]
        M = [(e, c) for e, c in M if re.match(r"[ㄱ-ㅎ]\s*\.", e["text"].strip())]
        new = None
        for e, c in M:
            s, f = e["size"], e["face"]
            left = e["x"] + variables.tight(f, c)[0] / 200 * s
            col = [(q, d) for q, d in M if abs(q["x"] - e["x"]) < 0.5 * s]
            for way in (-1, 1):
                k = JAMO.index(c) + way
                if not 0 <= k < len(JAMO) or any(d == JAMO[k] and 0 < way * (q["y"] - e["y"]) for q, d in col) or not f.supports(JAMO[k]):
                    continue
                if way > 0 and len(col) < 2 and not any(d == JAMO[k - 2] for _, d in col):      # 아래쪽은 위에 둘 있을 때만('ㄱ.', 'ㄴ.' 둘뿐인 보기도 많다)
                    continue
                w, h, _d = _sizes(f, JAMO[k], s)
                y0, y1 = (e["y"] - 9 * s, e["y"] - 1.1 * s) if way < 0 else (e["y"] + 0.4 * s, e["y"] + 9 * s)
                box = [edit.bbox(q, W, H) for q in texts + maths]
                best = None
                for z, b in variables._each(gray, left, left + w, max(0, y0), min(H, y1), 0.25 * s):
                    if abs(np.log((b[2] - b[0]) / w)) > 0.3 or abs(np.log((b[3] - b[1]) / h)) > 0.3 or abs(b[0] - left) > 0.3 * s or not _free(b, box):
                        continue
                    v = variables._match(z, f, JAMO[k])
                    r = max([variables._match(z, f, d) for d in JAMO if d != JAMO[k] and f.supports(d)] or [0])
                    gap = abs(b[3] - e["y"])
                    if v > 0.8 and v > r + 0.06 and (best is None or gap < best[0]):
                        best = (gap, b)
                if best is None:
                    continue
                b = best[1]
                y = b[3] - _d
                row = [q["y"] if q.get("type") == "text" or "text" in q else q["ty"] for q in texts + maths
                       if not q.get("rot") for r in [edit.bbox(q, W, H)] if 0 < r[0] - b[2] < 2.5 * s]
                row = [v for v in row if abs(v - y) < 0.2 * s]
                new = _put(e, JAMO[k] + ".", b[0], float(np.median(row)) if row else y)
                texts.append(new)
                leftovers._purge(pools, (b[0] - 1, b[1] - 1, b[2] + 1, b[3] + 1), W, H)
                said.append(new["text"])
                break
            if new is not None:
                break
        if new is None:
            break
    return said


def josa(texts, maths, pools, gray, W, H):
    """식 바로 뒤에 획으로 남은 한 글자 조사('y = −x² + 2x로'의 로): 본문 글꼴로 그려 뚜렷이 하나일 때만. 놓은 글"""
    e0, said = leftovers._body(texts), []
    if e0 is None:
        return said
    left = [edit.bbox(q, W, H) for z in pools for q in z if q.get("type") in ("group", "path", "line", "rect")]
    left = [b for b in left if b[2] - b[0] < 1.3 * e0["size"] and b[3] - b[1] < 1.3 * e0["size"]]
    for m in list(maths):
        b = edit.bbox(m, W, H)
        near = [e for e in texts if not e.get("rot") and re.search("[가-힣]", e["text"]) and abs(e["y"] - m["ty"]) < 0.3 * e["size"] and abs(e["size"] / e0["size"] - 1) < 0.2]
        like = min(near, key=lambda e: abs(edit._right(e) - b[0]), default=e0)
        s, f = like["size"], like["face"]
        zone = (b[2] - 0.15 * s, m["ty"] - 0.95 * s, b[2] + 1.35 * s, m["ty"] + 0.3 * s)
        if not any(q[0] > zone[0] and q[2] < zone[2] + 0.3 * s and q[1] > zone[1] and q[3] < zone[3] for q in left):
            continue
        box = [edit.bbox(q, W, H) for q in texts + maths]
        r = variables._scan(gray, b[2] + 0.02 * s, b[2] + 1.05 * s, zone[1], zone[3], 0)
        got = [r] if r is not None else []
        got += variables._each(gray, b[2] + 0.02 * s, b[2] + 1.1 * s, zone[1], zone[3], 0)
        best = None
        for z, q in got:
            if not _free(q, box):
                continue
            v = []
            for c in JOSA:
                w = _sizes(f, c, s) if f.supports(c) else None
                if w and abs(np.log((q[2] - q[0]) / w[0])) < 0.25 and abs(np.log((q[3] - q[1]) / w[1])) < 0.25:
                    v.append((variables._match(z, f, c), c, q, w[2]))
            v.sort(key=lambda k: -k[0])
            if v and v[0][0] > 0.82 and (len(v) < 2 or v[0][0] > v[1][0] + (0.015 if v[0][0] > 0.93 and {v[0][1], v[1][1]} == {"을", "를"} else 0.06)) and (best is None or v[0][0] > best[0]):
                best = v[0]
        if best is None:
            continue
        _, c, q, d = best
        y = q[3] - d
        texts.append(_put(like, c, q[0], m["ty"] if abs(m["ty"] - y) < 0.15 * s else y))
        leftovers._purge(pools, (q[0] - 2, q[1] - 2, q[2] + 2, q[3] + 2), W, H)
        said.append(c)
    return said


def brackets(texts, pools, gray, W, H):
    """'이름 (        )'의 닫는 괄호가 획으로 남은 것: 같은 줄에 '('로 끝난 글이 있고 모양이 ')'일 때만. 놓은 글"""
    said = []
    for e in list(texts):
        t = e["text"].rstrip()
        if e.get("rot") or not t.endswith("(") or not e["face"].supports(")"):
            continue
        s, f, x = e["size"], e["face"], edit._right(e)
        row = [q for q in texts if q is not e and abs(q["y"] - e["y"]) < 0.35 * s and edit._right(q) > x]
        if any(")" in q["text"] for q in row):
            continue
        w = _sizes(f, ")", s)
        end = min([q["x"] for q in row] + [min(W - 2, x + 14 * s)])
        for p in pools:
            for g in list(p):
                b = edit.bbox(g, W, H)
                if g.get("type") == "image" or not (x + 0.3 * s < b[0] and b[2] < end + 0.1 * s) or not 0.5 * w[1] < b[3] - b[1] < 1.3 * w[1] or b[2] - b[0] > 2.2 * w[0] or abs((b[1] + b[3]) / 2 - (e["y"] + w[2] - w[1] / 2)) > 0.3 * s:
                    continue
                r = variables._scan(gray, b[0] - 0.1 * s, b[2] + 0.1 * s, e["y"] - 1.0 * s, e["y"] + 0.4 * s, 3)
                if r is None or variables._match(r[0], f, ")") < 0.8 or any(variables._match(r[0], f, c) > variables._match(r[0], f, ")") - 0.03 for c in "(|1" if f.supports(c)):
                    continue
                texts.append(_put(e, ")", r[1][0], e["y"]))
                leftovers._purge(pools, (r[1][0] - 2, r[1][1] - 2, r[1][2] + 2, r[1][3] + 2), W, H)
                said.append(")")
                break
            else:
                continue
            break
    return said


def minus(texts, gray):
    """'−1'이 '~ 1'로 읽혀 놓인 것: 물결 자리의 잉크가 곧은 가로획이면 빼기표다. 바꾼 글"""
    said = []
    for e in texts:
        m = re.fullmatch(r"([①-⑳]\s?)?[~～]\s*(\d+(?:\.\d+)?)", e["text"].strip())
        if not m or e.get("rot"):
            continue
        s = e["size"]
        x0 = e["x"] + (edit.char_layout(e)[0][len(m[1])][0] if m[1] else 0) - 0.15 * s
        z = gray[max(0, int(e["y"] - 0.62 * s)):int(e["y"] - 0.05 * s), max(0, int(x0)):int(x0 + 1.0 * s)].astype(np.float32)
        if min(z.shape) < 6:
            continue
        n, cc, st, _ = cv2.connectedComponentsWithStats((z < np.percentile(z, 90) - 45).astype(np.uint8), connectivity=8)
        L = [st[i] for i in range(1, n) if st[i][2] > 0.3 * s and st[i][1] > 0]
        if len(L) != 1 or L[0][3] > 0.3 * L[0][2] or L[0][4] < 0.72 * L[0][2] * L[0][3]:      # 물결은 제 상자를 반쯤만 채운다
            continue
        t = (m[1] or "") + ("−" if e["face"].supports("−") else "-") + m[2]
        e.update(text=t, fit=None, wsp=0.0 if " " not in t else e.get("wsp", 0.0), x=e["x"] if m[1] else float(int(x0) + L[0][0]) - 0.05 * s)
        said.append(t)
    return said


def twins(maths, W, H):
    """같은 자리에 두 번 놓인 같은 식(표 머리의 x가 굵어 보였다). 뺀 수"""
    L, n = [(m, edit.bbox(m, W, H), re.sub(r"\s+", "", m["latex"])) for m in maths], 0
    for i, (m, b, t) in enumerate(L):
        if any(t == q and not _free(b, [c], 0.6) and not _free(c, [b], 0.6) for _, c, q in L[:i]):
            maths[:] = [k for k in maths if k is not m]
            n += 1
    return n


NUM = re.compile(r"[−+-]?\d+(?:\.\d+)?|[+−]")


def cells(texts, gray):
    """가까운 줄에 나란한 수(표의 −1 0 1)는 글꼴도 크기도 하나다: 셋 넘게 같은 것이 있고, 잉크의 높이도 그 크기에 맞을 때만. 고친 수"""
    N, n = [e for e in texts if NUM.fullmatch(e["text"].strip()) and not e.get("rot") and not e.get("rise") and "_rev" not in e], 0
    for e in N:
        s = e["size"]
        K = [q for q in N if q is not e and abs(q["y"] - e["y"]) < 4 * s]
        use = {}
        for q in K:
            use.setdefault(id(q["face"]), []).append(q)
        K = max(use.values(), key=len) if use else []
        if len(K) < 3:
            continue
        f, size = K[0]["face"], float(np.median([q["size"] for q in K]))
        if sum(abs(q["size"] / size - 1) < 0.06 for q in K) < 0.7 * len(K) or f is e["face"] and abs(s / size - 1) < 0.1:
            continue
        c = e["text"].strip()[-1]
        if not c.isdigit() or not all(f.supports(k) for k in e["text"].strip()):
            continue
        x1 = edit._right(e)
        r = variables._scan(gray, x1 - 0.55 * s, x1, e["y"] - 1.0 * s, e["y"] + 0.35 * s, 0.1 * s)
        w = _sizes(f, c, size)
        if r is None or abs(np.log(r[0].shape[0] / w[1])) > 0.18 or variables._match(r[0], f, c) < 0.75:
            continue
        mid = (e["x"] + x1) / 2
        e.update(face=f, size=size, text=e["text"].strip(), wsp=0.0, fit=None, y=float(r[1][3] - w[2]))
        e["x"] += mid - (e["x"] + edit._right(e)) / 2
        n += 1
    return n


def faded(texts, maths, flat, W, H):
    """스캔의 획은 둘레의 검은 글만큼 진한데 회색으로 잡힌 짧은 글·식(쪽의 옅은 색 칸을 물려받았다) → 검정. 고친 수"""
    mn = flat.min(2)

    def deep(b):
        at = np.s_[max(0, int(b[1])):int(b[3]) + 1, max(0, int(b[0])):int(b[2]) + 1]
        z, p = mn[at], flat[at]
        on = z < 180
        if on.sum() <= 12:
            return None
        d = float(np.percentile(z[on], 25))
        c = np.median(p[on & (z <= d)].astype(float), 0)
        return None if c[2] - c[0] > 12 or abs(c[2] - c[0]) > 45 else d      # 붉은 잉크(신문의 차례)는 검정이 아니다. 카메라는 검은 잉크를 조금 푸르게 찍는다
    L = []
    for e in texts + maths:
        if e.get("bgr") is None or e.get("rot") or "_rev" in e or e.get("_pale") or e.get("_own"):
            continue
        c = np.asarray(e["bgr"], int)
        if np.ptp(c) > 24:
            continue
        b = edit.bbox(e, W, H)
        s = e["size"] if "size" in e else 100 * e["s"]
        L.append((e, b, s, int(c.max()), len(e.get("text") or "xxx")))
    dark, n = [q for q in L if q[3] < 40], 0
    memo = {}

    def depth(q):
        if id(q[0]) not in memo:
            memo[id(q[0])] = deep(q[1])
        return memo[id(q[0])]
    def same(q):
        """옅어서 굵기를 잘못 보았다: 이웃한 같은 글꼴의 글과 같은 굵기로('이름 (', '⑤')"""
        e, b, s = q[0], q[1], q[2]
        if "text" not in e:
            return
        ring = bool(re.fullmatch("[①-⑳]", e["text"].strip()))
        K = [k[0] for k in dark if "text" in k[0] and k[0]["face"].family == e["face"].family and abs(k[2] / s - 1) < 0.1
             and (not ring or re.match("[①-⑳]", k[0]["text"].strip())) and abs((k[1][1] + k[1][3]) - (b[1] + b[3])) / 2 < (0.3 if ring else 2) * s
             and max(k[1][0] - b[2], b[0] - k[1][2]) < (20 if ring else 3) * s]
        F = [k["face"] for k in K]
        if ring and len(K) >= 2 and np.ptp([k["size"] for k in K]) < 0.6:      # 동그라미 번호는 크기도 하나다
            d, size = variables.tight(e["face"], e["text"].strip())[0] / 200, float(np.median([k["size"] for k in K]))
            e["x"], e["size"] = e["x"] + d * (e["size"] - size), size
        if F and all(f is F[0] for f in F) and F[0] is not e["face"] and all(F[0].supports(c) for c in e["text"] if c != " "):
            e.update(face=F[0], fit=None)
    for q in [q for q in L if 60 <= q[3] <= 225 and q[4] <= 8]:       # 더 밝은 것은 띠·배지 위의 흰 글자다
        d = depth(q)
        if d is None:
            continue
        b, s = q[1], q[2]
        near = [k for k in dark if abs(k[2] / s - 1) < 0.2 and abs((k[1][1] + k[1][3]) - (b[1] + b[3])) / 2 < 4 * s]
        near = [v for v in (depth(k) for k in sorted(near, key=lambda k: abs(k[1][1] + k[1][3] - b[1] - b[3]) + 0.3 * abs(k[1][0] + k[1][2] - b[0] - b[2]))[:8]) if v is not None]
        lie = d < q[3] - 30                                # 잡힌 색보다 실제 획이 훨씬 진하다: 그 색일 수 없다
        if len(near) >= 3 and d <= max(near) + (14 if lie else 4) or lie and d < 130 and len(near) < 3:
            q[0]["bgr"] = np.zeros(3, np.uint8)
            n += 1
            same(q)
    for q in [q for q in L if 60 <= q[3] <= 225 and q[4] <= 8 and np.max(q[0]["bgr"]) >= 60]:      # '⑤'와 '5': 바로 붙은 짝은 같은 잉크다
        b, s = q[1], q[2]
        if any(k[0] is not q[0] and np.max(k[0]["bgr"]) < 40 and abs(k[2] / s - 1) < 0.2 and abs((k[1][1] + k[1][3]) - (b[1] + b[3])) / 2 < 0.3 * s
               and max(k[1][0] - b[2], b[0] - k[1][2]) < 0.9 * s and (depth(k) or 0) > (depth(q) or 255) - 25 for k in L):
            q[0]["bgr"] = np.zeros(3, np.uint8)
            n += 1
            same(q)
    return n


def _box(e):
    """낱개 획·점의 (x0, y0, x1, y1)"""
    t = e.get("type")
    if t == "line":
        r = float(e.get("sw") or 0) / 2
        return min(e["x1"], e["x2"]) - r, min(e["y1"], e["y2"]) - r, max(e["x1"], e["x2"]) + r, max(e["y1"], e["y2"]) + r
    if t == "ellipse":
        return e["cx"] - e["rx"], e["cy"] - e["ry"], e["cx"] + e["rx"], e["cy"] + e["ry"]
    if t == "rect":
        return e["x"], e["y"], e["x"] + e["w"], e["y"] + e["h"]
    return None


def dashes(texts, pools, W, H):
    """부호 표의 '−'가 가는 네모로 남은 것: 같은 행에 '+'가 있으면 그것과 같은 글로 놓는다. 놓은 수"""
    n = 0
    for q in [e["table"] for p in pools for e in p if e.get("table")]:
        cell = lambda b: next((z for z in q.get("cells", ()) if z[0] < (b[0] + b[2]) / 2 < z[2] and z[1] < (b[1] + b[3]) / 2 < z[3]), None)
        plus = [(e, cell(edit.bbox(e, W, H))) for e in texts if e["text"].strip() == "+"]
        put = [edit.bbox(e, W, H) for e in texts]
        for p in pools:
            for e in list(p):
                b = _box(e) if not e.get("dash") else None
                z = cell(b) if b is not None else None
                k = next((t for t, y in plus if z and y and y[1] == z[1]), None)
                if k is None or not 0.3 * k["size"] < b[2] - b[0] < 1.0 * k["size"] or b[3] - b[1] > 0.25 * (b[2] - b[0]) or not k["face"].supports("−"):
                    continue
                if not _free((z[0] + 2, z[1] + 2, z[2] - 2, z[3] - 2), put, 0.02):
                    continue
                t = {i: v for i, v in k.items() if i not in ("id", "fit", "alts", "ctx")}
                t.update(text="−", fit=None)
                r = edit.bbox(t, W, H)
                t["x"] += (b[0] + b[2]) / 2 - (r[0] + r[2]) / 2
                texts.append(t)
                p[:] = [i for i in p if i is not e]
                n += 1
    return n


_MORE = re.compile(r"(?:때|며|면|고|서|여|나|만|데|니|까|자)$")


def crumbs(texts, pools, W, H):
    """글을 놓은 뒤에도 그 글자 위에 남은 낱개 획은 지우고(때의 ㅐ가 굵어 보였다), 글 바로 뒤 줄 바닥의 점은 쉼표·마침표로. (지운 수, 채운 글)"""
    n, said = 0, []
    for e in texts:
        if e.get("rot") or not re.search("[가-힣]$", e["text"]):
            continue
        s, b = e["size"], edit.bbox(e, W, H)
        on = b[2] - 0.95 * s                               # 마지막 글자
        for p in pools:
            for q in list(p):
                z = _box(q)
                if z is None or q.get("id") is None and q.get("table") or max(z[2] - z[0], z[3] - z[1]) > 1.1 * s or z[1] < e["y"] - 0.98 * s or z[3] > e["y"] + 0.3 * s:
                    continue
                w, h, m = z[2] - z[0], z[3] - z[1], (z[0] + z[2]) / 2
                if q["type"] == "line" and h > 0.5 * s and w < 0.2 * s and on < m < b[2]:
                    p[:] = [i for i in p if i is not q]
                    n += 1
                elif q["type"] in ("ellipse", "rect") and max(w, h) < 0.25 * s and b[2] - 0.08 * s < m < b[2] + 0.45 * s and abs((z[1] + z[3]) / 2 - e["y"]) < 0.17 * s:
                    c = "," if _MORE.search(e["text"]) else "." if e["text"].endswith("다") else None
                    if c and e["face"].supports(c):
                        e.update(text=e["text"] + c, fit=None)
                        p[:] = [i for i in p if i is not q]
                        said.append(e["text"][-6:])
                        break
    return n, said


def run(texts, maths, pools, flat, gray, W, H):
    """→ 적을 말"""
    out = []
    a = markers(texts, maths, pools, gray, W, H) + josa(texts, maths, pools, gray, W, H)
    if a:
        out.append("획으로 남은 글을 모양으로 찾음: " + " ".join(a))
    a = minus(texts, gray)
    if a:
        out.append("물결로 읽힌 빼기표: " + " ".join(a))
    n = dashes(texts, pools, W, H)
    if n:
        out.append(f"표의 빼기표 {n}개를 글로")
    n, a = crumbs(texts, pools, W, H)
    if n or a:
        out.append(f"글자 위에 남은 획 {n}개를 지우고, 점을 글로: " + " ".join(a))
    n = twins(maths, W, H)
    if n:
        out.append(f"두 번 놓인 식 {n}개를 뺌")
    n = cells(texts, gray)
    if n:
        out.append(f"나란한 수 {n}개의 글꼴과 크기를 하나로")
    n = faded(texts, maths, flat, W, H)
    if n:
        out.append(f"옅게 잡혔지만 스캔은 진한 글·식 {n}개를 검정으로")
    a = brackets(texts, pools, gray, W, H)                 # 앞의 '('와 같은 색·굵기로: 색을 바로잡은 뒤에
    if a:
        out.append(f"짝 잃은 괄호 {len(a)}개를 채움")
    return out
