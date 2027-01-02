"""줄에서 떨어져 나간 뒷토막과 자루가 지워진 화살표를 되살린다(1061).
 - rest: '⑤ ㄱ,'까지만 글로 읽히고 'ㄴ, ㄷ'은 획 토막으로 남던 것. 줄 전체를 둘째 읽기로 다시 읽어 앞이 똑같고 확신이 높으면 한 줄로 잇는다.
 - stubs: 옅은 자루는 사라지고 화살촉만 점으로 남은 것(표의 ↘). 스캔에서 이어진 옅은 획까지 따라 다시 그린다."""
import re

import cv2
import numpy as np

import edit
import formula
import ranked


def rest(texts, pools, gray, u, W, H, read):
    """pools: 토막이 든 목록들(못 읽은 글, 도형, 그림). 이은 글 목록"""
    P = []
    for z in pools:
        for e in z:
            if e.get("type") == "image" or "table" in e or e.get("_in_cell"):
                continue
            b = edit.bbox(e, W, H)
            if max(b[2] - b[0], b[3] - b[1]) < 60 * u:
                P.append((e, b, z))
    T = [(e, edit.bbox(e, W, H)) for e in texts if not e.get("rot")]
    said = []
    for e, _ in T:
        s = e["size"]
        t = "".join(e["text"].split())
        if len(t) < 1 or s > 60 * u or e["face"] is None or re.fullmatch(r"\d{1,2}[.,]", t):     # 따로 선 문항 번호에 본문을 붙이지 않는다
            continue
        xs, _, _ = edit.char_layout(e)
        left, right, top, bot = xs[0][0], max(v[1] for v in xs), e["y"] - 0.95 * s, e["y"] + 0.35 * s
        row = lambda b: b[1] >= top - 2 and b[3] <= bot + 2
        wall = min([W] + [b[0] for q, b in T if q is not e and b[0] > right - 0.2 * s and b[1] < e["y"] - 0.1 * s and b[3] > top + 0.3 * s])
        got, x = [], right
        for p in sorted((p for p in P if row(p[1]) and right - 0.3 * s <= p[1][0] < wall), key=lambda p: p[1][0]):
            if p[1][0] - x > 1.6 * s:
                break
            got.append(p)
            x = max(x, p[1][2])
        if len(got) < 2 and not (got and got[0][0].get("type") == "group" and "ocr" in got[0][0]):
            continue
        box = (int(left) - 2, int(min([top + 0.1 * s] + [p[1][1] for p in got])) - 1, int(x) + 4, int(max([e["y"] + 0.15 * s] + [p[1][3] for p in got])) + 3)
        ink, _ = ranked.gray_line(gray, box)
        v = read(ink) if ink is not None else None
        if not v or v["conf"] < 90 or min(v["probs"][:] or [0]) < 0.85:
            continue
        new = " ".join(v["words"])
        n = "".join(new.split())
        if len(n) <= len(t) or not n.startswith(t) or not all(e["face"].supports(c) for c in n):
            continue
        q = dict(e, text=new)
        gap = x - max(b for _, b in edit.char_layout(q)[0])
        if new.count(" ") and abs(gap) > 0.12 * s:
            q["wsp"] = e.get("wsp", 0.0) + float(np.clip(gap / new.count(" "), -0.2 * s, 0.6 * s))
            gap = x - max(b for _, b in edit.char_layout(q)[0])
        if abs(gap) > 0.8 * s:
            continue
        e.update(text=new, wsp=q.get("wsp", e.get("wsp", 0.0)))
        for p in got:
            p[2][:] = [k for k in p[2] if k is not p[0]]
            P[:] = [k for k in P if k is not p]
        said.append(new)
    return said


def respace(texts, gray, u, read):
    """띄어쓰기만 틀린 줄('실수전체의', '합 은?')을 둘째 읽기의 띄어쓰기로: 글자가 똑같고 확신이 높으며, 스캔의 빈틈 수도 그쪽에 가까울 때만. 고친 수"""
    n = 0
    for e in texts:
        t = e["text"].strip()
        c = "".join(t.split())
        if e.get("rot") or len(re.findall("[가-힣]", c)) < 2 or len(c) < 3 or e["face"] is None:
            continue
        s = e["size"]
        xs = edit.char_layout(e)[0]
        x0, x1 = int(xs[0][0]) - 2, int(xs[-1][1]) + 3
        z = gray[max(0, int(e["y"] - 0.85 * s)):int(e["y"] + 0.1 * s), max(0, x0):x1].astype(np.float32)
        if z.size == 0:
            continue
        on = (z < np.percentile(z, 92) - 0.3 * (np.percentile(z, 92) - np.percentile(z, 3))).any(0)
        at = np.nonzero(on)[0]
        if len(at) < 3:
            continue
        holes = int((np.diff(at) > 0.27 * s).sum())        # 글자 사이보다 넓은 빈틈
        if holes == t.count(" "):
            continue
        ink, _ = ranked.gray_line(gray, (x0, int(e["y"] - 0.95 * s), x1, int(e["y"] + 0.28 * s)))
        v = read(ink) if ink is not None else None
        if not v or v["conf"] < 90 or "".join(v["words"]) != c:
            continue
        new = " ".join(v["words"])
        if new == t or abs(new.count(" ") - holes) >= abs(t.count(" ") - holes):
            continue
        right, q = xs[-1][1], dict(e, text=new, wsp=0.0)
        if new.count(" "):
            q["wsp"] = max((right - edit._right(q)) / new.count(" "), 0.16 * s - e["face"].adv(" ") * s)
        e.update(text=new, wsp=q["wsp"])
        n += 1
    return n


def clear(texts, maths, shapes, gray, u, W, H):
    """식 위로 올라탄 다음 말('f(x)는')을 식 뒤로 밀고, ']' 바로 옆에 한 번 더 그려진 세로 획을 지운다. (민 수, 지운 수)"""
    import variables
    n = k = 0
    M = [edit.bbox(m, W, H) for m in maths]
    for e in texts:
        if e.get("rot"):
            continue
        s, x, r = e["size"], e["x"], edit._right(e)
        for m in M:
            if abs((m[1] + m[3]) / 2 - (e["y"] - 0.33 * s)) < 0.45 * s and x < m[2] - 0.04 * s and m[0] < x and r > m[2] + 0.3 * s and m[2] - x < 0.8 * s:
                a = variables._start(gray, m[2] - 0.1 * s, e["y"], s)
                a = m[2] + 0.05 * s if a is None or not m[2] - 0.1 * s < a < m[2] + 0.6 * s else max(a, m[2] + 0.02 * s)
                d = a - variables.tight(e["face"], e["text"][0])[0] / 200 * s - x
                c = e["text"].count(" ")
                e["x"] = x + d
                if c and e["face"].adv(" ") * s + e.get("wsp", 0.0) - d / c > 0.14 * s:
                    e["wsp"] = e.get("wsp", 0.0) - d / c
                n += 1
                break
        if e["text"].rstrip().endswith("]"):
            r = edit._right(e)
            for q in list(shapes):
                b = edit.bbox(q, W, H)
                if b[2] - b[0] < 4 * u and 0.5 * s < b[3] - b[1] < 1.2 * s and r - 0.35 * s < b[0] < r + 0.25 * s and b[1] > e["y"] - 1.1 * s and b[3] < e["y"] + 0.4 * s:
                    shapes[:] = [v for v in shapes if v is not q]
                    k += 1
    return n, k


def jamo(texts, pools, gray, W, H):
    """'ㄱ' 뒤에 떨어져 남은 점: 바로 뒤 밑줄 자리에 작은 점이 하나 있으면 'ㄱ.'으로. 고친 글"""
    out = []
    for e in texts:
        if not re.fullmatch("[ㄱ-ㅂ]", e["text"].strip()) or e.get("rot"):
            continue
        s, x = e["size"], edit._right(e)
        y0, y1, x0, x1 = int(e["y"] - 0.9 * s), int(e["y"] + 0.15 * s), int(x - 0.15 * s), int(x + 0.45 * s)
        if y0 < 0 or x0 < 0 or y1 > H or x1 > W:
            continue
        z = gray[y0:y1, x0:x1]
        _, _, st, ct = cv2.connectedComponentsWithStats((z < 0.5 * (int(np.percentile(z, 95)) + int(z.min())) + 15).astype(np.uint8), connectivity=8)
        D = [q for q in st[1:] if q[4] >= 3 and q[2] < 0.22 * s and q[3] < 0.22 * s and q[0] > 0 and q[1] + q[3] > 0.72 * (y1 - y0) and q[1] + q[3] < y1 - y0]
        if len(D) == 1 and int(z.min()) < 190:
            e["text"] = e["text"].strip() + "."
            e["fit"] = None
            b = (x0 + D[0][0] - 2, y0 + D[0][1] - 2, x0 + D[0][0] + D[0][2] + 2, y0 + D[0][1] + D[0][3] + 2)
            for p in pools:
                p[:] = [k for k in p if "table" in k or not (lambda q: q[0] >= b[0] and q[1] >= b[1] and q[2] <= b[2] and q[3] <= b[3])(edit.bbox(k, W, H))]
            out.append(e["text"])
    return out


def josa(texts, maths, unread, gray, u, W, H, read, pools=()):
    """수식 바로 뒤에 붙어 못 읽은 채 획으로 남은 한두 글자('… + 2x로'의 로): 그것만 다시 읽어 옆 줄의 글꼴로 놓는다. 읽은 글 목록"""
    T = [(e, edit.bbox(e, W, H)) for e in texts if not e.get("rot") and re.search("[가-힣]", e["text"])]
    M = [edit.bbox(e, W, H) for e in maths]
    said = []
    for g in list(unread):
        if g.get("type") != "group":
            continue
        b = edit.bbox(g, W, H)
        m = next((m for m in M if -4 * u <= b[0] - m[2] <= 12 * u and min(b[3], m[3]) - max(b[1], m[1]) > 0.5 * (b[3] - b[1])), None)
        near = [e for e, t in T if abs((t[1] + t[3]) / 2 - (b[1] + b[3]) / 2) < 0.6 * e["size"] and e["size"] > 0.8 * (b[3] - b[1])]
        if m is None or not near:
            continue
        e = min(near, key=lambda e: abs(edit._right(e) - b[0]))
        s = e["size"]
        ink, _ = ranked.gray_line(gray, (int(max(b[0] - 3, m[2] - 1)), int(min(b[1], e["y"] - 0.85 * s)) - 2, int(b[2]) + 4, int(max(b[3], e["y"] + 0.12 * s)) + 3))
        v = read(ink) if ink is not None else None
        t = "".join(v["words"]) if v else ""
        if not re.fullmatch("[가-힣]{1,3}[.,?]?", t) or min(v["probs"][:] or [0]) < 0.9 or not all(e["face"].supports(c) for c in t):
            continue
        q = dict(e, text=t, x=0.0, fit=None, wsp=0.0)
        q.pop("id", None)
        xs = edit.char_layout(q)[0]
        if not 0.6 < (b[2] - b[0]) / (xs[-1][1] - xs[0][0]) < 1.25:
            continue
        q["x"] = (b[0] + b[2]) / 2 - (xs[0][0] + xs[-1][1]) / 2
        texts.append(q)
        unread[:] = [k for k in unread if k is not g]
        for p in pools:                                    # 그 글자의 가로획이 도형으로도 남아 취소선처럼 보였다
            p[:] = [k for k in p if "table" in k or not (lambda a: a[0] >= b[0] - 6 and a[1] >= b[1] - 4 and a[2] <= b[2] + 6 and a[3] <= b[3] + 4)(edit.bbox(k, W, H))]
        said.append(t)
    return said


def stubs(shapes, gray, u, W, H, S):
    """작은 점 도형이 스캔에서는 옅은 획의 끝일 때: 이어진 획 전체를 그 자리에 다시 그린다. 고친 수"""
    n = 0
    for i, e in enumerate(list(shapes)):
        if e["type"] not in ("ellipse", "path") or e.get("bgr") is None:
            continue
        b = edit.bbox(e, W, H)
        w, h = b[2] - b[0], b[3] - b[1]
        if not 3 * u < max(w, h) < 18 * u:
            continue
        m = int(24 * u)
        x0, y0, x1, y1 = max(0, int(b[0]) - m), max(0, int(b[1]) - m), min(W, int(b[2]) + m), min(H, int(b[3]) + m)
        z = gray[y0:y1, x0:x1]
        paper = float(np.percentile(z, 85))
        k, cc, st, _ = cv2.connectedComponentsWithStats((z < paper - 28).astype(np.uint8), connectivity=8)
        at = cc[int(b[1]) - y0:int(np.ceil(b[3])) - y0, int(b[0]) - x0:int(np.ceil(b[2])) - x0]
        at = at[at > 0]
        if not len(at):
            continue
        j = int(np.bincount(at).argmax())
        x, y, a, c, area = (int(v) for v in st[j])
        if x <= 0 or y <= 0 or x + a >= z.shape[1] or y + c >= z.shape[0] or max(a, c) < 1.7 * max(w, h) or area > 0.6 * a * c:
            continue
        M = cc[y:y + c, x:x + a] == j
        if gray[y0 + y:y0 + y + c, x0 + x:x0 + x + a][M].min() > paper - 60:
            continue
        M = np.pad(M, 3)
        paths = S.trace_mask(M)
        if not paths:
            continue
        shapes[next(q for q, v in enumerate(shapes) if v is e)] = S.shift_el(dict(type="path", subpaths=paths, bgr=e["bgr"], id=e.get("id")), x0 + x - 3, y0 + y - 3)
        n += 1
    return n


def period(maths, texts, W, H, font, S):
    """식 끝에 지어 붙인 마침표('4x .  위의 점')를 뗀다: 바로 뒤에 말이 이어지면 마침표일 수 없다. 고친 수"""
    n = 0
    for i, m in enumerate(maths):
        t = m.get("latex") or ""
        r = re.search(r"(?:\\mathrm\s*\{\s*(?:~\s*)*\.\s*\}|(?:~\s*|\\,\s*|\\ )*\.)\s*$", t)
        if not r or not t[:r.start()].strip() or not m.get("s"):
            continue
        b = edit.bbox(m, W, H)
        h = b[3] - b[1]
        if not any(re.match("[가-힣]", e["text"].strip()) and e["y"] - e["size"] < (b[1] + b[3]) / 2 < e["y"] + 0.2 * e["size"] and -0.3 * h < e["x"] - b[2] < 1.2 * e["size"] for e in texts):
            continue
        k = formula.make(t[:r.start()].strip(), b[0], m["ty"], m["s"] * 100, m.get("font") or font, m["bgr"], S)
        if k:
            maths[i] = k[0]
            n += 1
    return n


def arrows(texts, gray, W, H):
    """화살촉이 없는 화살표는 줄표나 빼기다(1066): '음(−)이면'이 '음(→)이면', '방출—물질'이 '방출←물질'로 읽혔다. 잉크의 높이로 가린다"""
    said = []
    for e in texts:
        t, s = e["text"], e["size"]
        if e.get("rot") or not re.search("[←→]", t):
            continue
        q = re.sub(r"(?<=[음양])(\s?\()\s?[←→]\s?(?=\))", lambda m: m[1] + ("−" if e["face"].supports("−") else "-"), t)
        if q != t:                                         # '음(−)': 괄호 안에 화살표만 있을 수는 없다
            said.append(f"{t[:12]} → {q[:12]}")
            t = q
            e.update(text=t, fit=None)
        wide = lambda q: edit._right(dict(e, text=q, fit=None)) - e["x"] if q else 0.0
        for m in list(re.finditer("[←→]", t)):
            i = m.start()
            if "∞" in t[i + 1:i + 3]:                      # 한없이 커진다는 뜻의 화살표
                continue
            x0, x1 = e["x"] + wide(t[:i + 1]) - wide(t[i]), e["x"] + wide(t[:i + 1])
            a, b = max(0, int(x0 - 0.2 * s)), min(W, int(x1 + 0.2 * s) + 1)
            c, d = max(0, int(e["y"] - 0.72 * s)), min(H, int(e["y"] + 0.02 * s) + 1)
            z = gray[c:d, a:b]
            if z.size == 0 or float(np.percentile(z, 90)) - float(np.percentile(z, 2)) < 40:
                continue
            ink = (z < 0.5 * (float(np.percentile(z, 90)) + float(np.percentile(z, 2)))).astype(np.uint8)
            n, _, st, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
            C = [q for q in st[1:n] if q[2] > 0.3 * s and a + q[0] + q[2] / 2 > x0 and a + q[0] + q[2] / 2 < x1]
            long_ = len(C) == 1 and C[0][2] > 0.6 * s
            if len(C) != 1 or C[0][3] > 0.2 * s or C[0][2] < 2.5 * C[0][3]:
                # 흐려서 옆 글자와 붙었을 수 있다: 가운데에서 양쪽으로 막대를 따라가 높은 글자를 만나면 선다.
                # 그 사이에 막대보다 높은 칸이 이어지면 촉이다('n → ∞'의 작은 촉을 빼기로 바꿨다). 헷갈리면 읽은 대로 둔다
                tall = np.where(ink.any(0), ink.shape[0] - np.argmax(ink[::-1], 0) - np.argmax(ink, 0), 0)
                m0 = min(len(tall) - 1, max(0, int((x0 + x1) / 2) - a))
                l_ = r_ = m0
                while l_ > 0 and 0 < tall[l_ - 1] <= 0.45 * s:
                    l_ -= 1
                while r_ < len(tall) - 1 and 0 < tall[r_ + 1] <= 0.45 * s:
                    r_ += 1
                v = tall[l_:r_ + 1]
                if not 0 < tall[m0] <= 0.2 * s or len(v) < max(6, 0.6 * (x1 - x0)) or (v > 0.2 * s).sum() > max(1, 0.06 * s):
                    continue
                long_ = True
            l, r = t[i - 1:i], t[i + 1:i + 2]
            ch = "—" if re.search("[가-힣]", l) and re.search("[가-힣 ]", r) and long_ else "−"
            if not e["face"].supports(ch):
                ch = "–" if e["face"].supports("–") else "-"
            t = t[:i] + ch + t[i + 1:]
            said.append(f"{e['text'][max(0, i - 4):i + 5]} → {t[max(0, i - 4):i + 5]}")
        if t != e["text"]:
            e.update(text=t, fit=None)
    return said
