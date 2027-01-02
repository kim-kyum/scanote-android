"""쪽 전체를 놓고 마지막으로 고르게 맞춘다(1061, 신문). 신문처럼 짧은 줄이 수백 개인 쪽에서는 줄마다 따로 정한 색·글꼴·굵기가 들쭉날쭉해진다.
- hues: 글자색을 스캔에서 다시 잰다(붉은 제목 몇 개만 검게 남던 것)
- faces: 본문과 다른 글꼴·굵기로 잡힌 줄을 잉크의 양으로 다시 가린다
- bars: 말 사이의 가는 세로 막대('| 지도교사')가 'Ⅰ·I·1·/'로 읽힌 것
- strikes: 글자의 가로획(ㅗ·ㅛ·ㅠ)이 이어져 보여 줄로 그려진 것"""
import re

import cv2
import edit
import numpy as np

import linetone
import onebox
import variables

HAN = re.compile("[가-힣]")


def _n(e):
    return len(e["text"].replace(" ", ""))


def _flat(e):
    return not e.get("rot") and not e.get("rise") and "_rev" not in e


def _tint(e, lab, W, H):
    """글줄의 가장 진한 잉크의 색기 (a, b)와 밝기. 못 재면 None"""
    x0, y0, x1, y1 = [int(v) for v in edit.bbox(e, W, H)]
    c = lab[max(0, y0):y1, max(0, x0):x1].reshape(-1, 3)
    if len(c) < 60:
        return None
    k = c[c[:, 0] <= np.percentile(c[:, 0], 12)]
    return np.median(k, 0)


def unseen(texts, gray, u):
    """흰 종이 위에 흰 글로 놓여 안 보이는 글을 검정으로: 되찾은 줄이 옆의 띠 제목을 본떠 흰색이 되어, 질문 네 개가 사라진 것처럼 보였다. 고친 글"""
    H, W = gray.shape[:2]
    out = []
    for e in texts:
        if min(e["bgr"]) < 200:
            continue
        x0, y0, x1, y1 = (int(v) for v in edit.bbox(e, W, H))
        m = int(3 * u)
        g = gray[max(0, y0 - m):y1 + m, max(0, x0 - m):x1 + m]
        if g.size > 60 and np.percentile(g, 65) > 225 and np.percentile(g, 4) < 170:
            e["bgr"] = np.zeros(3, np.uint8)
            e.pop("_rev", None)
            out.append(e["text"][:14])
    return out


def hues(texts, flat):
    """검정이 아닌 색으로 찍힌 글(어두운 붉은 제목)과 검은 글을 스캔의 색기로 다시 가른다. 그 색인 글이 없으면 스캔에서 색을 찾는다. 고친 수"""
    H, W = flat.shape[:2]
    lab = cv2.cvtColor(flat.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)
    ok = [e for e in texts if _flat(e) and _n(e) >= 2 and np.max(e["bgr"]) < 190]
    black = [e for e in ok if np.max(e["bgr"]) < 40]
    color = [e for e in ok if np.ptp(np.asarray(e["bgr"], int)) >= 30]
    if len(black) < 5:
        return 0
    T = {id(e): _tint(e, lab, W, H) for e in black + color}
    col = {}
    for e in color:
        if T[id(e)] is not None:
            col.setdefault(tuple(int(v) for v in e["bgr"]), []).append(T[id(e)][1:])
    zero = [T[id(e)][1:] for e in black if T[id(e)] is not None]
    zero = np.array(zero)[np.argsort(np.hypot(*np.array(zero).T))[: max(3, len(zero) // 2)]].mean(0)       # 검은 글의 색기(카메라의 색 쏠림)
    C = [(c, np.median(v, 0) - zero) for c, v in col.items() if len(v) >= 3]
    C = [(c, v) for c, v in C if np.hypot(*v) > 7]
    if not C:
        # 앱에서는 신문의 붉은 제목 40줄이 모두 검정으로 잡혀 기준이 없었다. 붉은 잉크는 10~20, 검은 잉크는 카메라가 푸르게 찍어도 7 아래
        far = [T[id(e)] for e in black if T[id(e)] is not None and _n(e) >= 3 and np.hypot(*(T[id(e)][1:] - zero)) > 9]
        if len(far) >= 4:
            m = np.median(far, 0)
            near = [t for t in far if float((t[1:] - zero) @ (m[1:] - zero)) > 0.9 * np.hypot(*(t[1:] - zero)) * np.hypot(*(m[1:] - zero))]
            if len(near) >= max(4, 0.7 * len(far)):
                near.sort(key=lambda t: -np.hypot(*(t[1:] - zero)))
                near = near[: max(4, len(near) // 2)]                                   # 또렷하게 찍힌 쪽의 색
                m = np.median(near, 0)
                core = []                                                               # 가는 획은 가장자리가 섞여 옅게 재진다: 밝기는 획 속의 것으로
                for e in black:
                    if any(T[id(e)] is t for t in near):
                        x0, y0, x1, y1 = (int(max(0, q)) for q in edit.bbox(e, W, H))
                        q = lab[y0:y1, x0:x1, 0]
                        if q.size:
                            core.append(float(np.percentile(q, 5)))
                m = np.array([min(m[0], np.median(core)) if core else m[0], *(m[1:] - zero)], np.float32)
                rgb = cv2.cvtColor(m.reshape(1, 1, 3), cv2.COLOR_LAB2BGR).ravel()
                C = [(tuple(int(v) for v in np.clip(rgb * 255, 0, 255)), m[1:])]
    n = 0
    if not C:
        return 0
    for e in black + color:
        t = T[id(e)]
        if t is None:
            continue
        v = t[1:] - zero
        c, m = max(C, key=lambda q: float(v @ q[1]) / (np.hypot(*q[1]) * (np.hypot(*v) + 1e-6)))
        r, cos = float(np.hypot(*v)) / float(np.hypot(*m)), float(v @ m) / (float(np.hypot(*m)) * (float(np.hypot(*v)) + 1e-6))
        dark = np.max(e["bgr"]) < 40
        if dark and r > 0.38 and np.hypot(*v) > 6 and cos > 0.9:
            e["bgr"] = np.array(c, np.uint8)
            n += 1
        elif not dark and tuple(int(q) for q in e["bgr"]) == c and r < 0.25 and _n(e) >= 4:
            e["bgr"] = np.zeros(3, np.uint8)
            n += 1
    return n


def _block(dark, s):
    """세 배로 키운 그림에서 꽉 찬 네모 바탕의 자리. 고리만 있으면 None"""
    n, cc, st, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(dark.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)))
    for i in range(1, n):
        x, y, w, h, a = (int(v) for v in st[i])
        if 0.45 * s < w / 3 < 1.5 * s and 0.75 < w / h < 1.33 and a > 0.71 * w * h:      # 번진 글자는 0.69까지
            k = max(2, int(0.16 * min(w, h)))
            q = cc[y:y + h, x:x + w] == i
            if sorted((q[:k, :k].mean(), q[:k, -k:].mean(), q[-k:, :k].mean(), q[-k:, -k:].mean()))[-1] > 0.5:      # 귀가 찬 것만(종이가 휘면 몇은 빈다): 동그라미는 네 귀가 다 빈다
                return x, y, w, h
    return None


def circled(texts, gray, images=None):
    """images를 주면, 어두운 네모 속의 고리(신문의 흐린 Q 표시)를 ①로 읽은 것은 그 자리를 스캔 그대로 남긴다.
    줄 앞의 ①②③인데 스캔의 그 자리에 동그라미가 없는 것: 뺀다. 신문의 '연구 활동과'가 '① 연 구활동과'로 읽혔다. 뺀 글"""
    H, W = gray.shape[:2]
    out = []
    for e in texts:
        only = images is not None and re.fullmatch(r"\s*[①-⑳]\s*", e["text"]) is not None
        m = re.match(r"[①-⑳]\s*(?=[가-힣A-Za-z])", e["text"])
        if not (m or only) or e.get("ring") or not _flat(e) or _n(e) < 2 and not only:
            continue
        s = e["size"]
        x0, x1 = int(max(0, e["x"] - 0.7 * s)), int(min(W, e["x"] + 1.9 * s))
        y0, y1 = int(max(0, e["y"] - 1.15 * s)), int(min(H, e["y"] + 0.4 * s))
        c = gray[y0:y1, x0:x1].astype(np.float32)
        if min(c.shape) < 8:
            continue
        c = cv2.resize(c, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
        lo, hi, ring = float(np.percentile(c, 2)), float(np.percentile(c, 92)), False
        for th in (0.3, 0.45, 0.6, 0.75, 0.87):
            cn, hi_ = cv2.findContours((c < lo + (hi - lo) * th).astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
            for q, h in zip(cn, hi_[0] if hi_ is not None else []):
                _, _, w_, h_ = cv2.boundingRect(q)
                if h[3] < 0 <= h[2] and 0.6 * s < w_ / 3 < 1.25 * s and 0.6 * s < h_ / 3 < 1.25 * s and 0.75 < w_ / h_ < 1.33:
                    k, a = h[2], 0.0
                    while k >= 0:
                        a, k = a + cv2.contourArea(cn[k]), hi_[0][k][0]
                    ring = max(ring, a / (w_ * h_))
        if DBG is not None:
            DBG.append((e["text"][:8], round(float(ring), 2)))
        dark = c < lo + 0.5 * (hi - lo)
        ys, xs = np.nonzero(dark)
        block = images is not None and len(ys) > 30 and hi - lo > 40 and next(filter(None, (_block(c < lo + v * (hi - lo), s) for v in (0.5, 0.6, 0.7))), None)
        if (ring > 0.45 or only) and not block:     # 진짜 ①은 0.57~0.66, '연'·'교'를 잘못 읽은 것은 0.31 아래
            continue
        if block:
            a, b, w_, h_ = (int(v / 3) for v in block)
            q = gray[max(0, y0 + b - 2):y0 + b + h_ + 3, max(0, x0 + a - 2):x0 + a + w_ + 3]
            images.append(dict(type="image", id=f"photo-{len(images) + 1}", x=max(0, x0 + a - 2), y=max(0, y0 + b - 2), bgr=cv2.merge([q] * 3), alpha=np.full(q.shape, 255, np.uint8)))
        if only:
            out.append(e["text"])
            e["text"] = ""
            continue
        t, r = e["text"][m.end():], edit._right(e)
        q = dict(e, text=t, fit=None)
        x = e["x"] + edit.char_layout(e)[0][m.end()][0] - edit.char_layout(e)[0][0][0]
        c = np.nonzero((gray[max(0, int(e["y"] - 0.6 * s)):int(e["y"]), max(0, int(e["x"] - 0.3 * s)):int(x) + 2] < lo + 0.55 * (hi - lo)).sum(0) >= 2)[0]
        x = min(x, max(0, int(e["x"] - 0.3 * s)) + int(c[0])) if len(c) else x       # 번호가 덮고 있던 첫 글자의 자리부터
        k = t.count(" ")
        q["x"] = x
        q["wsp"] = float(np.clip((r - edit._right(dict(q, wsp=0.0))) / k, -0.12 * s, 0.5 * s)) if k else 0.0
        out.append(e["text"][:12])
        e.update(text=t, x=q["x"], wsp=q["wsp"], fit=None)
    texts[:] = [e for e in texts if e["text"]]
    return out


_AI = re.compile(r"(?<![A-Za-z가-힣\d])(A[l1I|]?|시)(?=$|[\s·,.)」』-]|(?:의|와|를|가|는|로|도|에|인|및)(?![가-힣]))")


def _like(e, text, x, size, gray, S, W, H, span):
    """x에서 시작하는 낱말을 그렸을 때 스캔과 닮은 정도(자리를 조금씩 옮겨 가장 좋은 값)"""
    s = size
    m = int(0.45 * s)
    x0, x1, y0, y1 = int(x) - m, int(x + span) + m, int(e["y"] - 0.95 * s), int(e["y"] + 0.25 * s)
    if x0 < 0 or y0 < 0 or x1 > W or y1 > H:
        return -1.0
    q = dict(e, text=text, x=x - x0 + 0.0, y=e["y"] - y0, wsp=0.0, fit=None, bgr=np.zeros(3, np.uint8))
    q.pop("id", None)
    pic = cv2.GaussianBlur(255.0 - S.render([q], x1 - x0, y1 - y0)[..., 0].astype(np.float32), (0, 0), 0.06 * s)
    scan = 255.0 - gray[y0:y1, x0:x1].astype(np.float32)
    r = cv2.matchTemplate(scan, pic[int(0.08 * s):-int(0.08 * s) or None, m - int(0.1 * s):-(m - int(0.1 * s))], cv2.TM_CCOEFF_NORMED)
    return float(r.max())


def initials(texts, gray, S):
    """AI를 다루는 글에서 'A의', '시 기술', 'Al'로 읽힌 AI. 쪽에 또렷이 읽힌 AI가 드물수록 더 엄하게 보고(하나도 없으면 'A'만: '시'·'Al'은 진짜 낱말·알루미늄일 수 있다), 그려 봐서 스캔과 더 닮을 때만 바꾼다. 바꾼 토막"""
    known = sum(len(re.findall(r"(?<![A-Za-z])AI(?![A-Za-z])", e["text"])) for e in texts)
    H, W = gray.shape[:2]
    out = []
    for e in texts:
        if not _flat(e):
            continue
        for m in reversed(list(_AI.finditer(e["text"]))):
            t = e["text"]
            if m.group(1) == "AI" or not known and m.group(1) != "A":
                continue
            end = re.match(r"[가-힣]*", t[m.end():]).end() + m.end()
            xs = edit.char_layout(e)[0]
            x, s = xs[m.start()][0], e["size"]
            old, neu = t[m.start():end], "AI" + t[m.end():end]
            span = max(edit._right(dict(e, text=k, x=0.0, wsp=0.0, fit=None)) for k in (old, neu))
            a, b = (max(_like(e, k, x + d * s, s, gray, S, W, H, span) for d in (-0.25, 0.0, 0.25)) for k in (old, neu))
            if DBG is not None:
                DBG.append((t[max(0, m.start() - 6):end + 4], old, round(a, 2), round(b, 2)))
            if b < a + (0.0 if m.group(1) in ("Al", "A1", "A|") else 0.05 if known > 1 else 0.12 if known else 0.2) or b < 0.45:
                continue
            r = edit._right(e)
            e.update(text=t[:m.start()] + neu + t[end:], fit=None)
            k = e["text"].count(" ")
            if k:
                e["wsp"] = float(np.clip(float(e.get("wsp") or 0) + (r - edit._right(e)) / k, -0.15 * s, 1.5 * s))
            out.append(t[max(0, m.start() - 4):end + 3])
    return out


def heavier(texts, faces, gray, S):
    """굵은 글이 글꼴의 굵게(700)보다 더 굵게 찍힌 쪽: 같은 가족의 800이 줄마다 더 맞으면 그쪽으로 함께. 700이 맞는 프린트 열 장은
    점수 차 -0.02~0.002에 잉크가 남고(+0.06~), 신문은 +0.02에 잉크가 모자란다(-0.11). 고친 수"""
    import facefix
    B, big, n = {}, 2.2 * float(np.median([e["size"] for e in texts] or [1])), 0
    for e in texts:
        if e["size"] > big and _flat(e) and _n(e) >= 4 and e["face"].weight == 700 and not e["face"].italic and np.max(e["bgr"]) < 190:
            # 큰 제목은 번짐이 적어 한 줄로도 잴 수 있다
            up = next((f for f in faces if f.family == e["face"].family and f.weight == 800 and not f.italic), None)
            f = facefix._fit(e, gray, S) if up is not None else None
            a, b = (f.fine(e["face"]), f.fine(up)) if f is not None else (None, None)
            if DBG is not None and a and b:
                DBG.append((e["text"][:10], round(b["score"] - a["score"], 3), round(facefix._mass(f, a), 2), round(facefix._mass(f, b), 2)))
            if a and b and b["score"] > a["score"] + 0.003 and facefix._mass(f, a) < -0.07 and abs(facefix._mass(f, b)) < 0.12:
                r = edit._right(e)
                e.update(face=up, fit=None)
                k = e["text"].count(" ")
                if k:
                    e["wsp"] = float(e.get("wsp") or 0) + (r - edit._right(e)) / k
                n += 1
        elif _flat(e) and e["face"].weight == 700 and not e["face"].italic and np.max(e["bgr"]) < 190:
            B.setdefault(e["face"].family, []).append(e)
    for fam, L in B.items():
        up = next((f for f in faces if f.family == fam and f.weight == 800 and not f.italic), None)
        long = sorted((e for e in L if _n(e) >= 4), key=lambda e: -_n(e))[:16]
        if up is None or len(long) < 6:
            continue
        V = []
        for e in long:
            f = facefix._fit(e, gray, S)
            a, b = (f.fine(e["face"]), f.fine(up)) if f is not None else (None, None)
            if a and b:
                V.append((b["score"] - a["score"], facefix._mass(f, a), facefix._mass(f, b)))
        if len(V) < 6:
            continue
        d, a, b = np.median(V, 0)
        if d > 0.011 and a < -0.05 and abs(b) < abs(a) + 0.02:
            for e in L:
                if all(up.supports(c) for c in e["text"] if not c.isspace()):
                    r = edit._right(e)
                    e.update(face=up, fit=None)
                    k = e["text"].count(" ")
                    if k:
                        e["wsp"] = float(e.get("wsp") or 0) + (r - edit._right(e)) / k
                    n += 1
    return n


def titles(texts, faces):
    """위아래로 이어진 큰 제목 두 줄은 한 글꼴이다(한 줄만 보통 굵기가 됐다). 굵은 쪽으로. 고친 수"""
    L = [e for e in texts if _flat(e) and _n(e) >= 2]
    if len(L) < 5:
        return 0
    mid, n = float(np.median([e["size"] for e in L])), 0
    big = sorted((e for e in L if e["size"] > 2.2 * mid), key=lambda e: e["y"])
    for a in big:
        for b in big:
            s = max(a["size"], b["size"])
            under = 0.9 * s < abs(b["y"] - a["y"]) < 1.7 * s and abs(a["x"] - b["x"]) < 0.4 * s
            beside = abs(b["y"] - a["y"]) < 0.25 * s and min(abs(b["x"] - edit._right(a)), abs(a["x"] - edit._right(b))) < 0.7 * s      # 한 줄이 토막 난 것
            if a is b or not (under or beside) or abs(a["size"] / b["size"] - 1) > 0.12:
                continue
            if a["face"].weight >= 600 and a["face"].weight > b["face"].weight and all(a["face"].supports(c) for c in b["text"] if not c.isspace()):
                r = edit._right(b)
                b.update(face=a["face"], fit=None)
                k = b["text"].count(" ")
                if k:
                    b["wsp"] = float(b.get("wsp") or 0) + (r - edit._right(b)) / k
                n += 1
    return n


def closers(texts, maths):
    """'「… HALO」'의 닫는 낫표를 아래 첨자 L로 읽어 식이 된 것을 글로. 고친 글"""
    out = []
    for m in list(maths):
        t = re.fullmatch(r"\\mathrm\{([A-Za-z]{2,})\}_\{(?:\\mathrm\{)?[LlJ]\}?\}", re.sub(r"\s", "", m.get("latex") or ""))
        if not t or sum(e["text"].count("「") - e["text"].count("」") for e in texts) < 1:
            continue
        L = [e for e in texts if _flat(e) and 0 < m["tx"] - e["x"] and abs(e["y"] - m["ty"]) < 0.6 * e["size"] and -0.5 * e["size"] < m["tx"] - edit._right(e) < 2 * e["size"]]
        if not L:
            continue
        e = max(L, key=edit._right)
        k = round((m["tx"] - edit._right(e)) / (0.28 * e["size"])) > 0
        e.update(text=e["text"].rstrip() + " " * k + t.group(1) + "」", fit=None)
        maths[:] = [q for q in maths if q is not m]
        out.append(e["text"][-12:])
    return out


def shouts(texts, gray):
    """줄 끝 글자 뒤에 남은 느낌표(가늘고 긴 획 + 아래 점)를 글에 돌려준다: 다시 읽으며 빠졌다. 고친 글"""
    H, W = gray.shape[:2]
    out = []
    for e in texts:
        if not _flat(e) or _n(e) < 4 or not re.search(r"[요다까오]$", e["text"]) or np.max(e["bgr"]) > 190:
            continue
        s, r = e["size"], edit._right(e)
        x0, x1, y0, y1 = int(r - 0.06 * s), int(r + 0.75 * s), int(e["y"] - 0.95 * s), int(e["y"] + 0.2 * s)
        if x0 < 0 or y0 < 0 or x1 > W or y1 > H:
            continue
        c = gray[y0:y1, x0:x1].astype(np.float32)
        lo, hi = float(np.percentile(gray[y0:y1, int(e["x"]):x1], 3)), float(np.percentile(c, 90))
        if hi - lo < 60 or hi < 200:
            continue
        n, _, st, _ = cv2.connectedComponentsWithStats((c < (lo + hi) / 2).astype(np.uint8))
        q = [tuple(int(v) for v in b[:4]) for b in st[1:] if b[4] > 3 and b[0] > 0]
        bar = [b for b in q if 0.38 * s < b[3] < 0.75 * s and b[2] < 0.24 * s]
        dot = [b for b in q if b[3] < 0.24 * s and b[2] < 0.24 * s]
        if len(q) == 2 and len(bar) == len(dot) == 1 and abs(bar[0][0] + bar[0][2] / 2 - dot[0][0] - dot[0][2] / 2) < 0.1 * s and 0 < dot[0][1] - bar[0][1] - bar[0][3] < 0.25 * s:
            e.update(text=e["text"] + "!", fit=None)
            out.append(e["text"][-10:])
    return out


def _upright(gray, y, s, a=0.21):
    """기준선 y를 축으로 a만큼 기운 글을 바로 세운 둘레 그림과 그 첫 줄의 y"""
    H, W = gray.shape[:2]
    y0, y1 = max(0, int(y - 1.3 * s)), min(H, int(y + 0.5 * s))
    return cv2.warpAffine(gray[y0:y1], np.float32([[1, a, -a * (y - y0)], [0, 1, 0]]), (W, y1 - y0), flags=cv2.INTER_LINEAR, borderValue=255), y0


def slanted(texts, gray, S):
    """한글까지 비스듬히 찍힌 줄(신문의 작은 제목)을 기울임으로. 여러 각도로 세워 보아 세로획이 가장 또렷이 모이는 각도를 본다:
    신문 다섯 장과 프린트의 860줄에서 곧은 줄은 0~0.09, 기운 줄은 모두 0.18이고 또렷함이 2.5배였다. 고친 글"""
    H, W = gray.shape[:2]
    A = np.arange(-0.06, 0.34, 0.03)
    out = []
    for e in texts:
        if not _flat(e) or _n(e) < 3 or e["face"].italic or e.get("sk") or not re.search("[가-힣]", e["text"]) or np.max(e["bgr"]) > 190:
            continue
        x0, y0, x1, y1 = (int(v) for v in edit.bbox(e, W, H))
        q = gray[max(0, y0):y1, max(0, x0):x1]
        if min(q.shape) < 8:
            continue
        k = 48 / q.shape[0]
        q = 255 - cv2.resize(q, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC).astype(np.float32)
        q = np.clip(q - np.percentile(q, 50), 0, None)
        v = [float((np.diff(cv2.warpAffine(q, np.float32([[1, a, 0], [0, 1, 0]]), (q.shape[1] + 20, 48)).sum(0)) ** 2).sum()) for a in A]
        i = int(np.argmax(v))
        if not 0.13 < A[i] < 0.27 or v[i] < 1.7 * v[2]:
            continue
        e["sk"] = True
        s = e["size"]
        g, top = _upright(gray, e["y"], s)
        near = _ends(dict(e, y=e["y"] - top), [], g, W, g.shape[0])
        if near and max(map(abs, near)) < 1.2:              # 세워 놓고 두 끝을 맞춘다
            n = e["text"].count(" ")
            e["x"] += near[0] * s
            d = (near[1] - near[0]) * s
            if n and abs(d) < 0.3 * s * n:
                e["wsp"] = float(e.get("wsp") or 0) + d / n
        out.append(e["text"])
        for q in texts:                                     # 같은 줄에 떨어져 잡힌 앞뒤 낱말('외부')
            if q is not e and _flat(q) and not q.get("sk") and abs(q["y"] - e["y"]) < 0.2 * s and abs(q["size"] / s - 1) < 0.2 and re.search("[가-힣]", q["text"]):
                if -0.3 * s < e["x"] - edit._right(q) < 0.8 * s or -0.3 * s < q["x"] - edit._right(e) < 0.8 * s:
                    q["sk"] = True
    return out


def ands(texts, gray, S):
    """한글 낱말 사이의 S·8은 '&'일 때가 많다('학생자치회장S학년회장'): 둘 다 그려 스캔과 더 닮은 쪽으로. 고친 글"""
    H, W = gray.shape[:2]
    out = []
    for e in texts:
        for m in list(re.finditer(r"(?<=[가-힣])(?:[Ss]|(?<!제)8)(?=[가-힣])", e["text"])) if _flat(e) else []:
            t, s, i = e["text"], e["size"], m.start()
            x = edit.char_layout(e)[0][i][0]
            g, top = _upright(gray, e["y"], s) if e.get("sk") else (gray, 0)
            f = dict(e, y=e["y"] - top, sk=False)
            span = max(edit._right(dict(f, text=k, x=0.0, wsp=0.0, fit=None)) for k in (t[i], "&"))
            a, b = (max(_like(f, k, x + d * s, s, g, S, W, g.shape[0], span) for d in (-0.2, 0.0, 0.2)) for k in (t[i], "&"))
            if DBG is not None:
                DBG.append((t, round(a, 2), round(b, 2)))
            if b > a + (0.12 if t[i] == "8" else 0.05) and b > 0.5 and e["face"].supports("&"):
                r = edit._right(e)
                e.update(text=t[:i] + "&" + t[i + 1:], fit=None)
                k = e["text"].count(" ")
                if k:
                    e["wsp"] = float(np.clip(float(e.get("wsp") or 0) + (r - edit._right(e)) / k, -0.15 * s, 1.5 * s))
                out.append(e["text"][max(0, i - 4):i + 5])
    return out


def bangs(texts, gray):
    """'소개합니다!'가 '소개합니다?'로: 우리 읽기는 느낌표를 물음표로 자주 읽는다. 느낌표는 제 키의 3분의 1보다 가늘고 물음표는 반이 넘는다.
    줄 끝에 찍힌 마지막 기호의 폭으로 가린다. 바꾼 글"""
    H, W = gray.shape[:2]
    out = []
    for e in texts:
        t = e["text"]
        if not _flat(e) or t[-1:] not in "?!" or _n(e) < 3 or t[-2] in "?! ":
            continue
        s, xs = e["size"], edit.char_layout(e)[0]
        r = edit._right(e)
        x0, x1 = int(xs[len(t) - 1][0] - 0.45 * s), int(r + 0.6 * s)
        y0, y1 = int(e["y"] - 0.95 * s), int(e["y"] + 0.12 * s)
        # 바로 뒤에 다른 글('[4점]')이 있으면 그 앞까지만: '['을 재고 '값은?'을 '값은!'으로 바꿨다(1062)
        nx = [float(o["x"]) for o in texts if o is not e and abs(o["y"] - e["y"]) < 0.6 * s and o["x"] > r - 0.35 * s]
        if nx:
            x1 = min(x1, int(min(nx) - 0.06 * s))
        if x1 - x0 < 0.4 * s:
            continue
        if x0 < 0 or y0 < 0 or x1 > W or y1 > H:
            continue
        g = cv2.resize(gray[y0:y1, x0:x1].astype(np.float32), None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
        lo, hi = float(np.percentile(g, 2)), float(np.percentile(g, 90))
        if hi - lo < 50:
            continue
        k = g < (lo + hi) / 2
        col = np.nonzero(k.sum(0) >= 2)[0]
        if not len(col) or col[-1] >= k.shape[1] - 2:
            continue
        a = b = int(col[-1])                              # 줄의 마지막 잉크 덩어리
        for v in col[::-1]:
            if a - v > 2:
                break
            a = int(v)
        rows = np.nonzero(k[:, a:b + 1].any(1))[0]
        w, h = (b - a + 1) / 3, (rows[-1] - rows[0] + 1) / 3
        if DBG is not None:
            DBG.append((t[-6:], round(w / s, 2), round(h / s, 2)))
        if not 0.5 * s < h < 1.0 * s:                    # 점 하나이거나 옆 글자와 붙었다
            continue
        c = "!" if w < 0.3 * h else "?" if 0.42 * h < w < 0.85 * h else t[-1]
        if c != t[-1]:
            e.update(text=t[:-1] + c, fit=None)
            out.append(e["text"][-8:])
    return out


def bars(texts, gray):
    """말 사이에 홀로 선 가는 세로 막대: 셋 이상 되풀이될 때만 '|'로. 고친 수"""
    tok = re.compile(r"(?:(?<=[)\]])\s?|^)[ⅠIl|ㅣ∣](?=\s?[가-힣]|\s*$)")
    L = [(e, m) for e in texts if _flat(e) and HAN.search(e["text"]) for m in [tok.search(e["text"])] if m]
    if len(L) < 3:
        return 0
    n = 0
    for e in texts:
        if not _flat(e) or not HAN.search(e["text"]):
            continue
        t = tok.sub(lambda m: " |" if m.start() else "|", e["text"])
        t = re.sub(r"(?<=[)\]])\s[1/](?=\s[가-힣]|\s*$)", " |", t)
        t = re.sub(r"\|(?=[가-힣])", "| ", t)
        if t == e["text"]:
            continue
        x, r = e["x"], edit._right(e)
        e.update(text=t, fit=None)
        k = t.count(" ")
        if k:
            e["wsp"] = float(e.get("wsp") or 0) + (r - edit._right(e)) / k
        e["x"] = x
        n += 1
    return n


def strikes(texts, pools, W, H, S):
    """글 속을 지나는 짧은 가로줄인데 글자의 가로획이 그 높이에 이미 이어져 있으면 줄이 아니라 글자의 획이다. 뺀 수"""
    n = 0
    seen = {}
    for e in texts:
        for w in e["text"].split():
            w = re.sub("[^가-힣]", "", w)
            if len(w) >= 3:
                seen[w] = seen.get(w, 0) + 1
    for pool in pools:
        for q in list(pool):
            if q.get("type") != "line" or abs(q["y1"] - q["y2"]) > 0.05 * abs(q["x1"] - q["x2"]) + 1:
                continue
            a, b, y = min(q["x1"], q["x2"]), max(q["x1"], q["x2"]), (q["y1"] + q["y2"]) / 2
            for e in texts:
                z = e["size"]
                r = edit._right(e)
                if not _flat(e) or not 1.2 * z < b - a < 3.4 * z or a < e["x"] - 0.2 * z or b > r + 0.2 * z or not -0.8 * z < y - e["y"] < 0.3 * z:
                    continue
                X0, X1, Y0, Y1 = int(a), int(b), int(y - 0.13 * z), int(y + 0.13 * z) + 1
                if min(X0, Y0) < 0 or X1 > W or Y1 > H:
                    break
                p = S.render([S.shift_el(dict(e, bgr=np.zeros(3, np.uint8)), -X0, -Y0)], X1 - X0, Y1 - Y0)[..., :3].min(2) < 150
                cover = float(p.mean(1).max()) if p.size else 0.0
                t, m = e["text"], len(e["text"])
                part = t[max(0, int((a - e["x"]) / (r - e["x"]) * m) - 2):int((b - e["x"]) / (r - e["x"]) * m) + 3]
                often = max((seen.get(re.sub("[^가-힣]", "", w), 0) for w in t.split() if any(w[i:i + 2] in part for i in range(max(1, len(w) - 1)))), default=0)
                if DBG is not None:
                    DBG.append((round((y - e["y"]) / z, 2), round((b - a) / z, 1), round(cover, 2), often, t[:20]))
                if y - e["y"] < 0.05 * z and cover > 0.5 or often >= 5 and y - e["y"] < 0.12 * z:
                    pool[:] = [k for k in pool if k is not q]
                    n += 1
                break
    return n


DBG = None


def _worn(e, face):
    """같은 자리·같은 폭으로 다른 글꼴을 입힌 글(재어 보기용)"""
    q = dict(e, face=face, fit=None, wsp=0.0)
    w, a = edit._right(e) - e["x"], edit._right(q) - e["x"]
    if a > 0:
        q["size"] = e["size"] * float(np.clip(w / a, 0.85, 1.12))
    return q


def _put(e, face, size):
    """글꼴·크기를 바꾸되 양 끝과 띄어쓰기는 그대로. (onebox.resize는 스캔의 빈틈과 안 맞는 띄어쓰기를 지우는데, 글꼴을 막 바꾼 글은
    낱말의 자리가 어긋나 있어 맞는 띄어쓰기까지 지웠다: '중인한국인유학생들의안내를')"""
    x, right, k = e["x"], edit._right(e), e["text"].strip().count(" ")
    e.update(face=face, size=float(size), wsp=0.0, fit=None)
    over = right - edit._right(e)
    if k:
        e["wsp"] = max(over / k, (0.16 - face.adv(" ")) * size)
    over = right - edit._right(e)
    e["x"] = x + (over / 2 if not k or over < 0 else 0.0)


def sizes(texts, gray):
    """한 단의 본문에서 몇 줄만 글자가 큰 것('강의동 등 다양한 건물을 둘러보며예일대학교의'): 띄어쓰기를 빠뜨려 글자로 너비를 채운 줄이다.
    같은 자리에서 시작하고 글꼴이 같은 줄이 여덟 넘게 있고 열에 여섯이 한 크기면 나머지도 그 크기로. 남는 폭은 띄어쓰기가 받는다. 고친 수"""
    L = [e for e in texts if _flat(e) and _n(e) >= 8 and np.max(e["bgr"]) < 190 and HAN.search(e["text"]) and " " in e["text"].strip()]
    n, seen = 0, set()
    for a in sorted(L, key=lambda e: (e["x"], e["y"])):
        if id(a) in seen:
            continue
        same = [e for e in L if e["face"].label == a["face"].label and abs(np.log(e["size"] / a["size"])) < 0.2 and np.abs(np.asarray(e["bgr"], int) - np.asarray(a["bgr"], int)).max() < 30]
        z = [e for e in same if id(e) not in seen and -0.3 * a["size"] <= e["x"] - a["x"] < 0.9 * a["size"]]
        seen |= {id(e) for e in z}
        if len(z) < 8:
            continue
        m = float(np.median([e["size"] for e in z]))
        if np.mean([abs(e["size"] / m - 1) < 0.025 for e in z]) < 0.6:
            m = float(np.median([e["size"] for e in same]))       # 이 단은 뒤섞였다 → 쪽의 본문 크기로(이 단에도 그 크기의 줄이 넷에 하나는 있을 때)
            if np.mean([abs(e["size"] / m - 1) < 0.025 for e in same]) < 0.5 or np.mean([abs(e["size"] / m - 1) < 0.025 for e in z]) < 0.25:
                continue
        for e in z:
            if 0.04 < e["size"] / m - 1 < 0.17:
                _put(e, e["face"], m)
                n += 1
    return n


def labels(texts, gray, S):
    """짝들('우수상'·'은상' 쉰 개)은 모두 굵고 작은데 몇 개만 본문의 굵기·크기로 놓인 이름표: 짝의 글꼴로 스캔에 다시 맞춰 보고,
    크기가 짝과 같게 나오면 그 자리·그 크기로. 고친 글"""
    import facefix
    L = [e for e in texts if _flat(e) and 2 <= _n(e) <= 5 and np.max(e["bgr"]) < 190 and HAN.search(e["text"])]
    out = []
    for e in L:
        mate = [q for q in L if q is not e and abs(np.log(q["size"] / e["size"])) < 0.35 and (q["text"] == e["text"] or abs(q["x"] - e["x"]) < 0.8 * e["size"])]
        c = {}
        for q in mate:
            c.setdefault(q["face"].label, []).append(q)
        if len(mate) < 6 or e["face"].label in c and len(c[e["face"].label]) > 0.25 * len(mate):
            continue
        z = max(c.values(), key=len)
        to, m = z[0]["face"], float(np.median([q["size"] for q in z]))
        if len(z) < 0.6 * len(mate) or to.weight < 600 or not all(to.supports(k) for k in e["text"] if not k.isspace()):
            continue
        f = facefix._fit(e, gray, S)
        a, b = (f.fine(e["face"]), f.fine(to)) if f is not None else (None, None)
        if not a or not b or b["score"] < max(0.5, a["score"] - 0.01) or abs(b["size"] / m - 1) > 0.1 or facefix._mass(f, a) > facefix._mass(f, b) - 0.02:
            continue
        # 굵은 짝들에 제 글꼴을 입혔을 때와 견준다. 흐린 스캔은 잉크가 늘어 보여, 정해 둔 값으로는 정말 보통 글('특상')까지 굵어졌다
        ref = []
        for q in sorted(z, key=lambda q: abs(q["y"] - e["y"]))[:5]:
            fq = facefix._fit(q, gray, S)
            bq = fq.fine(to) if fq is not None else None
            if bq:
                ref.append(facefix._mass(fq, bq))
        ma, mb = facefix._mass(f, a), facefix._mass(f, b)
        if DBG is not None:
            DBG.append((e["text"], round(a["score"], 2), round(b["score"], 2), round(b["size"], 1), round(m, 1), round(ma, 2), round(mb, 2), [round(v, 2) for v in ref]))
        if len(ref) < 3 or mb - float(np.median(ref)) > 0.4 * (mb - ma):
            continue
        e.update(face=to, size=m, x=float(b["x"]), y=float(b["y"]), wsp=float(b["wsp"]), fit=None)
        out.append(e["text"])
    return out


def serifs(texts, gray, S, all_=()):
    """한 단이 통째로 명조로 잡힌 고딕 본문(신문 2면): 크기가 같은 글의 다수가 고딕이면, 명조로 잡힌 줄들을 그 고딕으로도 맞춰 본다.
    잘못 잡힌 단은 고딕이 0.045 더 맞고, 정말 명조인 글은 명조가 0.08 넘게 더 맞는다. 고친 수"""
    import facefix
    L = [e for e in texts if _flat(e) and _n(e) >= 2 and np.max(e["bgr"]) < 190 and HAN.search(e["text"])]
    if len(L) < 40:
        return 0
    n, seen = 0, set()
    plain = {w: next((f for f in all_ if f.family == "Noto Sans KR" and f.weight == w and not f.italic), None) for w in (400, 700)}
    for e in sorted(L, key=lambda e: -_n(e)):
        if id(e) in seen or not S.is_serif(e["face"]):
            continue
        heavy = e["face"].weight >= 600
        z = [q for q in L if abs(q["size"] / e["size"] - 1) < 0.14 and (q["face"].weight >= 600) == heavy]
        sf, go = [q for q in z if S.is_serif(q["face"])], [q for q in z if not S.is_serif(q["face"])]
        seen |= {id(q) for q in sf}
        long = sorted((q for q in sf if _n(q) >= 6), key=lambda q: -_n(q))[:16]
        if len(long) < 4 or len(go) < max(12, 1.2 * len(sf)):
            continue
        c = {}
        for q in go:
            c.setdefault(q["face"].label, []).append(q)
        g_ = max(c.values(), key=len)
        to, size, D = g_[0]["face"], float(np.median([q["size"] for q in g_])), []
        for q in long:
            f = facefix._fit(q, gray, S)
            if f is None:
                continue
            # 쪽의 고딕이 꼭 맞는 글꼴이 아닐 수도 있다 → 가장 수수한 고딕으로도 그려 보고 나은 쪽으로 견준다
            a, b = f.fine(q["face"]), [r for r in (f.fine(c_) for c_ in {to.label: to, "": plain[700 if heavy else 400] or to}.values()) if r]
            if a and b:
                D.append(max(r["score"] for r in b) - a["score"])
        if DBG is not None:
            DBG.append(("명조→고딕", e["text"][:8], len(sf), len(go), to.label, D and round(float(np.median(D)), 3)))
        if len(D) < 4 or np.median(D) < 0.02 or np.mean(np.array(D) > 0) < 0.7:
            continue
        for q in sf:
            if not all(to.supports(k) for k in q["text"] if not k.isspace()):
                continue
            w = _worn(q, to)
            _put(q, to, size if abs(w["size"] / size - 1) < 0.17 else w["size"])
            n += 1
    return n


def faces(texts, flat, S):
    """줄이 아주 많은 쪽(신문)에서 본문의 글꼴·굵기를 고르게. 보통 굵기로 그렸을 때 드는 잉크와 스캔의 잉크를 둘레의 글과 견주면
    보통 글은 0.85~1.2배, 굵은 글은 1.3배가 넘는다. 그 갈래 안에서 열 줄 넘게, 열에 일곱이 같은 글꼴이면 나머지도 그 글꼴이다. 고친 수"""
    H, W = flat.shape[:2]
    L = [e for e in texts if _flat(e) and _n(e) >= 2 and np.max(e["bgr"]) < 190 and HAN.search(e["text"])]
    if len(L) < 80:
        return 0
    cnt = {}
    for e in L:
        cnt[e["face"].family] = cnt.get(e["face"].family, 0) + _n(e)
    fam = max(cnt, key=cnt.get)
    wt = {}
    for e in L:
        wt.setdefault((e["face"].family, e["face"].weight), e["face"])
    base = wt.get((fam, 400))
    if base is None:
        return 0
    g, gray = 255 - flat.min(2).astype(np.float32), cv2.cvtColor(flat, cv2.COLOR_BGR2GRAY)
    X = []
    for e in L:
        a = linetone.amount(_worn(e, base), g, S, W, H)
        if a:
            X.append((e, a))
    ref = [(e, a) for e, a in X if _n(e) >= 8]
    G, ink = {}, {}
    for e, a in X:
        near = sorted((q for q in ref if q[0] is not e and abs(np.log(q[0]["size"] / e["size"])) < 0.3),
                      key=lambda q: abs(q[0]["y"] - e["y"]) + 0.7 * max(0, q[0]["x"] - edit._right(e), e["x"] - edit._right(q[0])))[:9]
        if len(near) < 5:
            continue
        k = a / float(np.percentile([q[1] for q in near], 35))
        cut = 1.24 if _n(e) <= 4 else 1.32       # '동상'처럼 짧은 이름표는 굵기에 비해 잉크가 덜 잡힌다
        kind = "굵" if k > cut else "보통" if k < cut - 0.02 else None
        if kind:
            G.setdefault((kind, np.ptp(np.asarray(e["bgr"], int)) >= 30), []).append(e)
            ink[id(e)] = k
    seen, bolds = {}, [k for (_, w), k in wt.items() if w >= 600 and not S.is_serif(k)][:3]

    def fake(z):
        """잉크는 보통인데 굵은 명조로 잡힌 줄들: 같은 굵기의 고딕으로 그려도 그만큼 맞으면 흐려서 잘못 고른 것이다(신문 오른쪽 단, 1065)"""
        import facefix
        long = sorted((q for q in z if _n(q) >= 6), key=lambda q: -_n(q))[:7]
        key = tuple(id(q) for q in long)
        if key not in seen:
            D = []
            for q in long:
                f = facefix._fit(q, gray, S)
                if f is None:
                    continue
                a, B_ = f.fine(q["face"]), [v for v in (f.fine(k) for k in {k.label: k for k in (base, *bolds)}.values()) if v]
                if a and B_:
                    D.append(max(v["score"] for v in B_) - a["score"])
            seen[key] = len(D) >= 3 and float(np.median(D)) > -0.01
        return seen[key]
    n = 0
    for (kind, _), g_ in G.items():
        done = set()
        for e in sorted(g_, key=lambda e: e["size"]):
            if id(e) in done:
                continue
            z = [q for q in g_ if abs(q["size"] / e["size"] - 1) < 0.14]
            sf = [q for q in z if S.is_serif(q["face"])]
            if kind == "보통" and len(sf) >= 12 and fake([q for q in sf if q["face"].weight >= 600]):
                sf = [q for q in sf if q["face"].weight < 600]
            if 12 <= len(sf) <= len(z) - 12:                # 명조 제목이 열두 줄 넘게 섞여 있으면 고딕 본문과는 다른 무리다
                z = sf if any(q is e for q in sf) else [q for q in z if not S.is_serif(q["face"])]
            c, m = {}, {}
            for q in z:
                c[q["face"].label] = c.get(q["face"].label, 0) + 1
                m[q["face"].label] = q["face"]
            top = max(c, key=c.get)
            if kind == "굵":                               # 굵은 이름표의 셋에 하나가 보통 굵기로 잡혔다: 굵은 것들끼리의 으뜸 글꼴로
                hv = {k: v for k, v in c.items() if m[k].weight >= 600}
                if sum(hv.values()) >= max(4, 0.25 * len(z)):
                    top = max(hv, key=hv.get)
                    size = float(np.median([q["size"] for q in z if q["face"].label == top]))
                    for q in [e] if e["face"].weight < 600 and ink[id(e)] > 1.43 and hv[top] >= 0.6 * sum(hv.values()) else []:
                        w = _worn(q, m[top])
                        _put(q, m[top], size if abs(w["size"] / size - 1) < 0.07 else w["size"])
                        n += 1
                        done.add(id(q))
                    if e["face"].weight < 600 or id(e) in done:
                        continue
                    c, z = hv, [q for q in z if q["face"].weight >= 600]
            if len(z) < 10 or c[top] < 0.7 * len(z) or (kind == "보통" and m[top].family == fam and m[top].weight > 500):
                continue
            size = float(np.median([q["size"] for q in z if q["face"].label == top]))
            done.add(id(e))
            if e["face"].label != top:
                q = _worn(e, m[top])
                to = size if abs(q["size"] / size - 1) < 0.07 else q["size"]
                _put(e, m[top], to)
                n += 1
    if any(seen.values()):                                 # 잉크를 못 가린 줄도 같은 단의 위아래를 따른다
        for e in [e for e in L if S.is_serif(e["face"]) and e["face"].weight >= 600 and ink.get(id(e), 1.0) < 1.32]:
            mate = [q for q in L if q is not e and abs(q["size"] / e["size"] - 1) < 0.14 and abs(q["y"] - e["y"]) < 12 * e["size"]
                    and min(edit._right(q), edit._right(e)) - max(q["x"], e["x"]) > 0.5 * min(edit._right(q) - q["x"], edit._right(e) - e["x"])]
            own = [q for q in mate if q["face"] is base]
            if len(own) >= 5 and len(own) >= 0.6 * len(mate):
                size, w = float(np.median([q["size"] for q in own])), _worn(e, base)
                _put(e, base, size if abs(w["size"] / size - 1) < 0.07 else w["size"])
                n += 1
    # 같은 이름표('우수상'·'동상')나 한 세로줄에 선 짧은 이름표는 굵기가 같다
    tag = [e for e, _ in X if _n(e) <= 5 and id(e) in ink]
    was = {id(e): e["face"].weight >= 600 for e in tag}
    for e in tag * 2:                                      # 두 번: 앞에서 굵어진 이름표가 뒤의 근거가 된다
        if was[id(e)] or ink[id(e)] < 1.2:
            continue
        mate = [q for q in tag if q is not e and abs(np.log(q["size"] / e["size"])) < 0.15 and S.is_serif(q["face"]) == S.is_serif(e["face"])
                and (q["text"] == e["text"] or abs(q["x"] - e["x"]) < 0.4 * e["size"])]
        up = [q for q in mate if was[id(q)]]
        if len(mate) >= 4 and len(up) >= 0.6 * len(mate):
            c = {}
            for q in up:
                c.setdefault(q["face"].label, []).append(q)
            top = max(c.values(), key=len)
            w = _worn(e, top[0]["face"])
            size = float(np.median([q["size"] for q in top]))
            _put(e, top[0]["face"], size if abs(w["size"] / size - 1) < 0.07 else w["size"])
            was[id(e)] = True
            n += 1
    # 쪽 곳곳에 흩어진 같은 꼴의 소제목('첫째 날'…'여섯째 날'): 다 함께 잉크가 많고 둘 넘게 굵으면 모두 굵다
    row = {}
    for e in tag:
        row.setdefault((e["text"].strip()[-2:], round(np.log(e["size"]) / 0.15)), []).append(e)
    for z in row.values():
        up = [e for e in z if e["face"].weight >= 600]
        if len(z) < 4 or len(up) < 2 or np.median([ink[id(e)] for e in z]) < 1.33:
            continue
        c = {}
        for e in up:
            c.setdefault(e["face"].label, []).append(e)
        lead = max(c.values(), key=len)[0]["face"]            # 굵은 것들끼리도 한 글꼴로('첫째 날'만 명조였다)
        for e in z:
            if e["face"].label != lead.label and (e["face"].weight >= 600 or ink[id(e)] > 1.1):
                r, k = edit._right(e), e["text"].count(" ")
                e.update(face=lead, fit=None, wsp=0.0)
                e["x"] += (r - edit._right(e)) / 2                # 가운데에 놓인 소제목은 가운데 그대로
                n += 1
    return n


def _ends(e, B, gray, W, H):
    """줄의 (왼쪽, 오른쪽) 끝이 스캔의 잉크에서 벗어난 폭(글자 크기의 몇 배). 옆 글과 가를 수 없으면 None"""
    t, s = e["text"], e["size"]
    w = t.split(" ")
    a, z = variables.tight(e["face"], w[0]), variables.tight(e["face"], w[-1])
    if not a or not z:
        return None
    xs = edit.char_layout(e)[0]
    x0, x1 = xs[0][0] + a[0] / 200 * s, xs[len(t) - len(w[-1])][0] + z[2] / 200 * s
    p0, p1, q0, q1 = max(0, int(x0 - 1.6 * s)), min(W, int(x1 + 1.6 * s) + 1), max(0, int(e["y"] - 0.62 * s)), min(H, int(e["y"] - 0.05 * s))
    for k, b in B:
        if k is e or b[1] >= q1 or b[3] <= q0:
            continue
        if b[0] < x1 - 0.5 * s and b[2] > x0 + 0.5 * s:
            if min(b[3], q1) - max(b[1], q0) > 0.25 * (q1 - q0):
                return None
        elif b[2] <= x0 + 0.5 * s:
            p0 = max(p0, int(b[2]) + 1)
        elif b[0] >= x1 - 0.5 * s:
            p1 = min(p1, int(b[0]) - 1)
    g = gray[q0:q1, p0:p1].astype(np.float32)
    if min(g.shape) < 6 or np.percentile(g, 90) < 190:
        return None
    c = np.nonzero((g < (float(np.percentile(g, 92)) + float(np.percentile(g, 3))) / 2).sum(0) >= 2)[0] + p0
    mid = c[(c > x0) & (c < x1)]
    if not len(mid):
        return None
    l, r = int(mid[0]), int(mid[-1])
    for v in c[c < l][::-1]:                    # 글자 하나보다 넓게 떨어진 잉크는 남의 것이다
        if l - v >= 0.6 * s:
            break
        l = int(v)
    for v in c[c > r]:
        if v - r >= 0.6 * s:
            break
        r = int(v)
    if l <= p0 and p0 or r >= p1 - 1 and p1 < W:       # 잉크가 자른 자리까지 이어져 끝을 모른다
        return None
    return (l - x0) / s, (r + 1 - x1) / s


def _deal(soft, ch, adv, s):
    """줄의 잉크를 넓은 빈틈에서 나눈 도막들에 글자를 차례로 나눠 담는다. 빈틈이 두 갈래로 또렷이 갈리고 도막의 폭이 글자 수와 맞을 때만
    → 뒤를 띄울 글자 번호들"""
    on = np.nonzero(soft.max(0) >= 0.3)[0]
    if len(on) < 5:
        return None
    at = np.nonzero(np.diff(on) > 1)[0]
    g = (np.diff(on)[at] - 1).astype(float)
    v = np.sort(g)[::-1]
    v = v[v > 0.12 * s]
    if len(v) < 2:
        return None
    k = int(np.argmax(v[:-1] / v[1:])) + 1 if len(v) > 2 else len(v)
    if len(v) > 2 and v[k - 1] / v[k] < 1.45:
        k = len(v)                                          # 좁은 틈은 이미 0.12글자 아래로 걸러졌다
    if v[k - 1] < 0.25 * s:
        return None
    cut = at[g >= v[k - 1]]
    a, b = np.r_[on[0], on[cut + 1]], np.r_[on[cut], on[-1]] + 1
    w, n = (b - a).astype(float), len(ch)
    K = len(w)
    if K >= n:
        return None
    P = np.r_[0.0, np.cumsum(adv)]
    e = w.sum() / (P[-1] - 0.09 * K)
    D = np.maximum(P[None, :] - P[:, None] - 0.09, 0.05)
    D[np.tril_indices(n + 1)] = 1e6
    for _ in range(3):
        c, back = np.full(n + 1, 1e9), []
        c[0] = 0
        for q in range(K):
            z = c[:, None] + (D - w[q] / e) ** 2
            back.append(z.argmin(0))
            c = z.min(0)
        j, J = n, [n]
        for q in range(K - 1, -1, -1):
            j = int(back[q][j])
            J.append(j)
        J = J[::-1]
        nat = np.array([D[J[q], J[q + 1]] for q in range(K)])
        if nat.max() > 1e5:
            return None
        e = float((w * nat).sum() / (nat * nat).sum())
    if np.abs(nat - w / e).max() > 0.42:
        return None
    return {j if j < n - 1 and ch[j] in ".,)]!?" else j - 1 for j in J[1:-1]}       # 부호 앞은 띄우지 않는다


def _sensible(t, words):
    """새로 띄운 자리가 말이 되는가: 한두 글자 옮겨 띄웠을 때 아는 낱말이 늘어나면 잘못 나눈 것이다('희생자들을추 모하기위' → '희생자들을 추모하기위').
    모르는 낱말이 있다고 막으면 맞게 나눈 고유명사('센트럴파크는 경기북과학고등학교')까지 막힌다"""
    try:
        import korean_lm
        L = korean_lm.lexicon()
    except Exception:
        return True
    q = t.split()
    for a, b in zip(q, q[1:]):
        if a in words and b in words or not re.fullmatch("[가-힣]+", a) or not re.fullmatch("[가-힣]+", b):
            continue
        n = L.known(a) + L.known(b)
        for k in (-2, -1, 1, 2):
            m = len(a) + k
            if 2 <= m <= len(a + b) - 2 and L.known((a + b)[:m]) + L.known((a + b)[m:]) > n:
                return False
    return True


def loose(texts, gray, S):
    """낱말 사이가 터무니없이 벌어진 줄('등   미국동부의여러도시를')은 붙여 읽은 것이다: 스캔의 빈틈에 글자를 나눠 맞춰 띄어쓰기를 다시 정한다. 고친 글"""
    H, W = gray.shape[:2]
    out = []
    for e in texts:
        s, w = e["size"], float(e.get("wsp") or 0)
        if not _flat(e) or _n(e) < 8 or w < 0.16 * s or " " not in e["text"].strip() or not re.search("[가-힣]{5}", e["text"]) or np.max(e["bgr"]) > 190:
            continue
        r = edit._right(e)
        x0, x1, y0, y1 = max(0, int(e["x"] - 0.25 * s)), min(W, int(r + 0.25 * s)), max(0, int(e["y"] - 0.85 * s)), min(H, int(e["y"] + 0.12 * s))
        c = gray[y0:y1, x0:x1].astype(np.float32)
        if min(c.shape) < 8:
            continue
        lo, hi = float(np.percentile(c, 3)), float(np.percentile(c, 90))
        if hi - lo < 60:
            continue
        f, words = e["face"].pil(100.0), e["text"].split()
        adv = [S.t_len(f, q, e.get("lang")) for q in "".join(words)]
        ch = "".join(words)
        sp = _deal(np.clip((hi - c) / (hi - lo), 0, 1), ch, np.array(adv) / 100.0, s)
        if sp is None:
            continue
        old = set(np.cumsum([len(q) for q in words])[:-1] - 1)
        t = "".join(q + (" " if i in sp else "") for i, q in enumerate(ch)).strip()
        if old - sp or any(re.fullmatch("[가-힣]", q) and q not in "등한그이수것더및또두세네내제첫각몇때곳뒤약총전후중앞옆안밖위날말일못안꼭잘큰" and q not in words for q in t.split()):
            continue                                        # 있던 띄어쓰기가 사라지거나('저 희는') 한 글자가 떨어져 나오면('내려다보 니') 글자를 잘못 나눈 것이다
        if t.count(" ") <= e["text"].strip().count(" ") or not _sensible(t, words):
            continue
        q = dict(e, text=t, wsp=0.0, fit=None)
        k = (r - edit._right(q)) / t.count(" ")
        if not -0.15 * s < k < 0.75 * w:
            continue
        e.update(text=t, wsp=k, fit=None)
        out.append(t[:24])
    return out


def narrow(texts, maths, pools, gray, W, H):
    """종이가 말려 가로로 눌린 단(신문 오른쪽 끝): 줄마다 스캔보다 넓게 놓여 쪽 밖으로 나갔다. 같은 자리에서 시작하는 줄이 여섯 넘게 다 그러면
    그 단의 글자를 한 크기로 줄이고 남는 폭은 띄어쓰기가 받는다. 고친 줄의 수"""
    B = [(e, edit.bbox(e, W, H)) for e in list(texts) + list(maths)]
    for e in (e for p in pools for e in p if "table" not in e):
        b = edit.bbox(e, W, H)
        if b[2] - b[0] < 0.04 * W or e.get("type") == "image":
            B.append((e, b))
    L = sorted((e for e in texts if _flat(e) and _n(e) >= 8 and HAN.search(e["text"]) and np.max(e["bgr"]) < 190), key=lambda e: e["x"])
    used, n = set(), 0
    for a in L:
        if id(a) in used:
            continue
        g = [e for e in L if id(e) not in used and 0 <= e["x"] - a["x"] < 0.9 * a["size"] and abs(np.log(e["size"] / a["size"])) < 0.16]
        used |= {id(e) for e in g}
        if len(g) < 6:
            continue
        D = {id(e): _ends(e, B, gray, W, H) for e in g}
        D = {i: d for i, d in D.items() if d is not None and abs(d[0]) < 0.9 and -3.5 < d[1] < 1.5}
        if len(D) < 6 or np.median([d[1] - d[0] for d in D.values()]) > -0.7 or np.mean([d[1] - d[0] < -0.35 for d in D.values()]) < 0.7:
            continue
        K = []
        for e in g:
            if id(e) in D:
                q = dict(e, wsp=0.0, fit=None)
                K.append((edit._right(e) + (D[id(e)][1] - D[id(e)][0]) * e["size"] - e["x"]) / max(1.0, edit._right(q) - e["x"]) * e["size"])
        size = float(np.clip(np.median(K) * 1.01, 0.84 * np.median([e["size"] for e in g]), np.median([e["size"] for e in g])))
        for e in g:
            s, r, d = e["size"], edit._right(e), D.get(id(e))
            q = dict(e, size=size, wsp=0.0, fit=None)
            sp = e["text"].count(" ")
            if d:
                q["x"] = e["x"] + d[0] * s
                if sp:
                    q["wsp"] = float(np.clip((r + d[1] * s - edit._right(q)) / sp, -0.14 * size, 0.3 * size))
            e.update(size=size, x=q["x"], wsp=q["wsp"], fit=None)
            n += 1
    return n


def outside(texts, W):
    """단의 다른 줄들보다 오른쪽으로 튀어나와 쪽 끝을 넘거나 닿은 줄(짧은 앞 토막 '지나갔다.' 뒤에 따로 놓여 narrow에서 빠진 '사진이나 멀리…'):
    단의 오른쪽 끝에 맞춰 띄어쓰기와 크기를 줄인다. 같은 줄의 앞 토막도 같은 크기로. 고친 글"""
    L = [e for e in texts if _flat(e) and HAN.search(e["text"])]
    out = []
    for e in L:
        s, r = e["size"], edit._right(e)
        if r < W - 1.2 * s or _n(e) < 6:
            continue
        m = [edit._right(q) for q in L if q is not e and _n(q) >= 8 and abs(q["y"] - e["y"]) < 45 * s and abs(q["size"] / s - 1) < 0.2
             and min(r, edit._right(q)) - max(e["x"], q["x"]) > 0.6 * (r - e["x"]) and edit._right(q) < W - 4]
        if len(m) < 5:
            continue
        to = float(np.percentile(m, 75))
        if r < to + 0.3 * s or to - e["x"] < 0.75 * (r - e["x"]):
            continue
        q = dict(e, wsp=0.0, fit=None)
        k, z = e["text"].strip().count(" "), 1.0
        if k:
            q["wsp"] = min(float(e.get("wsp") or 0), max(-0.1 * s, (to - edit._right(q)) / k))
        z = float(np.clip((to - e["x"]) / (edit._right(q) - e["x"]), 0.82, 1.0))
        for p in L:                                         # 같은 줄에 나란히 놓인 토막
            if p is not e and abs(p["y"] - e["y"]) < 0.3 * s and abs(p["size"] / s - 1) < 0.03 and 0 < e["x"] - edit._right(p) < s and z < 0.97:
                p.update(size=p["size"] * z, wsp=float(p.get("wsp") or 0) * z, fit=None)
        e.update(size=s * z, wsp=q["wsp"] * z, fit=None)
        out.append(e["text"][:16])
    return out


def ends(texts, maths, pools, gray, W, H):
    """스캔보다 눈에 띄게 좁게(또는 밀려) 놓인 제목·줄을 스캔의 두 끝에 맞춘다. 신문 제목 스무 줄이 글자 한 칸씩 좁고 오른쪽으로 밀려 있었다.
    띄어쓰기를 제 폭으로 두고 크기로 맞추고, 크기가 8% 넘게 달라져야 하면 나머지는 띄어쓰기가 받는다. 고친 수"""
    B = [(e, edit.bbox(e, W, H)) for e in list(texts) + list(maths)]
    for e in (e for p in pools for e in p if "table" not in e):
        b = edit.bbox(e, W, H)
        if b[2] - b[0] < 0.04 * W or e.get("type") == "image":      # 제목 앞의 색 막대는 옆 요소, 글을 두른 상자는 아니다
            B.append((e, b))
    n = 0
    for e in texts:
        t = e["text"]
        if not _flat(e) or _n(e) < 8 or t != t.strip() or "  " in t or not HAN.search(t) or np.max(e["bgr"]) > 190:
            continue
        d = _ends(e, B, gray, W, H)
        # 줄이 스캔보다 넓은 것은 글자를 덜 읽었거나 흐린 끝이다. 좁은 것만 고친다
        if d is None or max(abs(d[0]), abs(d[1])) < 0.3 or d[1] - d[0] < 0.25 or d[1] - d[0] > 0.12 * _n(e) or d[0] > 0.9:
            continue
        s = e["size"]
        left, right = e["x"] + d[0] * s, edit._right(e) + d[1] * s
        q = dict(e, wsp=0.0, fit=None)
        k = (right - left) / max(1.0, edit._right(q) - e["x"])
        q["size"] = s * min(1.08, max(0.95, k))
        q["x"] = left
        sp = t.count(" ")
        over = right - edit._right(q)
        if sp:
            q["wsp"] = min(0.35 * s, max(over / sp, -0.12 * s))
        elif abs(over) > 0.3 * s:
            continue
        old = dict(e)
        e.update(size=q["size"], x=q["x"], wsp=q["wsp"], fit=None)
        z = _ends(e, B, gray, W, H)
        if z is None or max(abs(z[0]), abs(z[1])) > 0.6 * max(abs(d[0]), abs(d[1])):
            e.update(old)
            continue
        n += 1
    return n
