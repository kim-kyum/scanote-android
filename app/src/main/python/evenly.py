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


def hues(texts, flat):
    """검정이 아닌 색으로 찍힌 글(어두운 붉은 제목)과 검은 글을 스캔의 색기로 다시 가른다. 이미 그 색인 글이 셋은 있어야 한다. 고친 수"""
    H, W = flat.shape[:2]
    lab = cv2.cvtColor(flat.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)
    ok = [e for e in texts if _flat(e) and _n(e) >= 2 and np.max(e["bgr"]) < 190]
    black = [e for e in ok if np.max(e["bgr"]) < 40]
    color = [e for e in ok if np.ptp(np.asarray(e["bgr"], int)) >= 30]
    if len(color) < 3 or len(black) < 5:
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
    G = {}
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
    n = 0
    for (kind, _), g_ in G.items():
        done = set()
        for e in sorted(g_, key=lambda e: e["size"]):
            if id(e) in done:
                continue
            z = [q for q in g_ if abs(q["size"] / e["size"] - 1) < 0.14]
            c, m = {}, {}
            for q in z:
                c[q["face"].label] = c.get(q["face"].label, 0) + 1
                m[q["face"].label] = q["face"]
            top = max(c, key=c.get)
            if len(z) < 10 or c[top] < 0.7 * len(z) or (kind == "보통" and m[top].family == fam and m[top].weight > 500):
                continue
            size = float(np.median([q["size"] for q in z if q["face"].label == top]))
            done.add(id(e))
            if e["face"].label != top:
                q = _worn(e, m[top])
                to = size if abs(q["size"] / size - 1) < 0.07 else q["size"]
                e.update(face=m[top], fit=None)
                onebox.resize(e, to, gray)
                n += 1
    return n
