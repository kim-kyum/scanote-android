"""한 줄의 토막들을 한 줄답게(1066, 사용자: "글자 위치가 이상한 버그"). 한 줄이 여러 토막으로 읽히면 토막마다 따로 스캔에 맞춰져
기준선이 2~5px씩 어긋나고 사이가 벌어졌다('수직선 위를 | 움직이는 점', '일부가 | 여전히', '충돌들뜸 | 은')."""
import math
import re

import numpy as np

import edit


def _rows(texts, maths):
    """같은 줄에 나란한 토막들의 묶음(왼쪽부터). 사이가 글자 하나보다 좁고, 크기가 비슷하고, 기준선이 거의 같은 것"""
    E = [e for e in texts if e["text"].strip() and not e.get("rot") and not e.get("rise") and not e.get("_rev") and re.search(r"[0-9A-Za-z가-힣]", e["text"])]
    R = {id(e): edit._right(e) for e in E}
    E.sort(key=lambda e: e["x"])
    nxt = {}
    for a in E:
        s = a["size"]
        c = [b for b in E if b is not a and b["x"] > a["x"] and -0.3 * s < b["x"] - R[id(a)] < 1.0 * s
             and abs(b["y"] - a["y"]) < 0.24 * min(s, b["size"]) and 0.85 < b["size"] / s < 1.18
             and abs(float(np.mean(b["bgr"])) - float(np.mean(a["bgr"]))) < 90]
        if c:
            nxt[id(a)] = min(c, key=lambda b: b["x"])
    head = {id(b) for b in nxt.values()}
    out = []
    for e in E:
        if id(e) in head:
            continue
        g = [e]
        while id(g[-1]) in nxt and len(g) < 40:
            g.append(nxt[id(g[-1])])
        if len(g) > 1:
            out.append(g)
    return out


def _key(e):
    return e["face"].label, tuple(np.round(np.asarray(e["bgr"], float) / 40).astype(int)), bool(e.get("ul")), bool(e.get("st")), e.get("hl")


def run(texts, maths, gray, S):
    """(기준선을 맞춘 토막 수, 이은 글들)"""
    import facefix
    moved, joined = 0, []
    W = [edit.bbox(m, gray.shape[1], gray.shape[0]) for m in maths]
    for g in _rows(texts, maths):
        n = [max(1, len(re.sub(r"\s", "", e["text"]))) for e in g]
        # 기준선: 긴 토막일수록 잘 재어졌다. 구부러진 줄이 아니라면 모두 한 높이
        o = np.argsort([e["y"] for e in g])
        c = np.cumsum([n[i] for i in o])
        y = float(g[o[int(np.searchsorted(c, c[-1] / 2))]]["y"])
        if len(g) == 2 and min(n) >= 4:
            y = float(np.average([e["y"] for e in g], weights=n))
        for e in g:
            if abs(e["y"] - y) > 0.02 * e["size"]:
                moved += 1
            e["y"] = y
        # 같은 글꼴로 갈라진 토막은 한 글로 잇는다. 보기 번호·답 칸처럼 일부러 띄운 것은 사이가 넓어 묶음에 들지 않는다
        k = 0
        while k + 1 < len(g):
            a, b = g[k], g[k + 1]
            s, gap = a["size"], b["x"] - edit._right(a)
            between = any(q[0] < b["x"] and q[2] > edit._right(a) and q[1] < y and q[3] > y - 0.6 * s for q in W)
            if between or _key(a) != _key(b) or not 0.12 * s < gap < 0.95 * s or re.match(r"[①-⑳㉠-㉿]|[ㄱ-ㅎ]\.", b["text"].strip()) or a.get("blk") != b.get("blk") \
                    or not (re.search("[가-힣]", a["text"]) and re.search("[가-힣]", b["text"])):
                k += 1
                continue
            t = a["text"].rstrip() + " " + b["text"].lstrip()
            x0, x1 = a["x"], edit._right(b)
            e = dict(a, text=t, fit=None, wsp=float(a.get("wsp") or 0.0), size=(a["size"] * n[0] + b["size"] * n[-1]) / (n[0] + n[-1]) if abs(a["size"] - b["size"]) > 0.3 else a["size"])
            f = facefix._fit(e, gray, S)
            r = f.fine(a["face"]) if f is not None else None
            need = (a.get("score", 0) * len(a["text"]) + b.get("score", 0) * len(b["text"])) / (len(a["text"]) + len(b["text"])) - 0.08
            if r is not None and r["score"] >= need and abs(math.log(r["size"] / s)) < 0.06 and abs(r["x"] - x0) < 0.25 * s:
                e.update(size=r["size"], x=r["x"], wsp=r["wsp"], score=r["score"])
            else:                                              # 다시 맞출 수 없으면 두 끝을 지키며 띄어쓰기로
                e["wsp"] = 0.0
                w = edit._right(e) - e["x"]
                e["wsp"] = (x1 - x0 - w) / max(1, t.count(" "))
                if not -0.12 * s < e["wsp"] < 0.7 * s:
                    k += 1
                    continue
                e["score"] = min(a.get("score", 0), b.get("score", 0))
            e["y"] = y
            keep = {q: v for q, v in a.items() if q not in e}
            a.clear()
            a.update(e, **keep)
            texts[:] = [q for q in texts if q is not b]
            g.pop(k + 1)
            n[k] += n.pop(k + 1)
            joined.append(t)
    return moved, joined
