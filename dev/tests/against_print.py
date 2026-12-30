#!/usr/bin/env python3
"""우리 프린트를 찍은 스캔의 변환 결과를 원본과 맞대어 틀린 곳을 센다: 글자·간격·글꼴·크기·자리·색·그림.
사용: python dev/tests/against_print.py <정답 폴더> <문서> <결과 폴더(elements.pkl)> <prepared.png> [--png 그림]"""
import difflib
import json
import os
import pickle
import re
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "app", "src", "main", "python"))
import edit
import scan2svg as S

FAM = {"Batang2": "HCR Batang", "Serif": "Noto Serif KR", "serif": "Noto Serif KR", "Sans": "Noto Sans KR", "Pret": "Pretendard", "Maru": "MaruBuri", "Lora": "Lora", "Pen": "Nanum Pen"}
SYM = {"to": "→", "int": "∫", "lim": "lim", "prime": "′", "le": "≤", "leq": "≤", "ge": "≥", "geq": "≥", "cdots": "⋯", "ldots": "⋯", "dots": "⋯", "nearrow": "↗", "searrow": "↘", "times": "×", "cdot": "·",
       "alpha": "α", "beta": "β", "theta": "θ", "delta": "δ", "phi": "φ", "pi": "π", "circ": "°", "pm": "±", "rightarrow": "→"}


def flat(t):
    """LaTeX·글자를 견줄 수 있는 한 줄로(칸·꾸밈을 버린다)"""
    t = re.sub(r"\\begin\s*\{cases\}|\\left\s*\\(\{|lbrace)", "❴", t)      # 경우를 나누는 큰 중괄호
    t = re.sub(r"\\(begin|end)\{[a-z*]+\}(\{[lcr|]+\})?|\\(left|right)\s*\.|\\(left|right|displaystyle|textstyle|limits|quad|qquad)(?![a-z])|\\[,;:! ]|\\\\|&", "", t)
    t = re.sub(r"\\(c?frac|dfrac|tfrac|text|mathrm|mathbf|mathit|operatorname\*?|textrm)(?![a-z])", "", t)
    t = re.sub(r"\\([a-z]+)", lambda m: SYM.get(m[1], m[1]), t)
    t = re.sub(r"[\\{}^_\s\u3000]", "", t)
    for a, b in (("℃", "°C"), ("ℓ", "L"), ("-", "−"), ("–", "−"), ("'", "′"), ("’", "′"), ("…", "⋯"), ("...", "⋯"), ("²", "2"), ("³", "3"), ("㎝", "cm"), ("․", "."), ("ㆍ", "·")):
        t = t.replace(a, b)
    return t


def register(truth, scan):
    """정답 그림의 점 → 스캔의 점. 원근 변환 + 남은 휨(3차 다항식)"""
    g1, g2 = (cv2.cvtColor(q, cv2.COLOR_BGR2GRAY) for q in (truth, scan))
    k1, k2 = 1100 / g1.shape[1], 1100 / g2.shape[1]
    a, b = cv2.resize(g1, None, fx=k1, fy=k1, interpolation=cv2.INTER_AREA), cv2.resize(g2, None, fx=k2, fy=k2, interpolation=cv2.INTER_AREA)
    o = cv2.SIFT_create(5000) if hasattr(cv2, "SIFT_create") else cv2.AKAZE_create()
    (p, d), (q, e) = o.detectAndCompute(a, None), o.detectAndCompute(b, None)
    M = [m for m, n in cv2.BFMatcher(cv2.NORM_L2 if d.dtype == np.float32 else cv2.NORM_HAMMING).knnMatch(d, e, k=2) if m.distance < 0.75 * n.distance]
    P, Q = np.float32([p[m.queryIdx].pt for m in M]) / k1, np.float32([q[m.trainIdx].pt for m in M]) / k2
    Hm, _ = cv2.findHomography(P, Q, cv2.RANSAC, 14.0)
    R = Q - cv2.perspectiveTransform(P[:, None], Hm)[:, 0]
    keep = np.hypot(*R.T) < 110
    P, R = P[keep], R[keep]
    for _ in range(3):                                    # 둘레의 짝들과 다르게 움직인 짝은 버린다
        D = np.hypot(P[:, None, 0] - P[None, :, 0], P[:, None, 1] - P[None, :, 1])
        N = np.argsort(D, 1)[:, 1:13]
        keep = np.hypot(*(R - np.median(R[N], 1)).T) < 9
        P, R = P[keep], R[keep]
    w, h = truth.shape[1], truth.shape[0]

    def basis(X, n=5):
        x, y = X[:, 0] / w * 2 - 1, X[:, 1] / h * 2 - 1
        return np.stack([x ** i * y ** j for i in range(n + 1) for j in range(n + 1 - i)], 1)
    C = np.linalg.lstsq(np.vstack([basis(P), 0.3 * np.eye(21)]), np.vstack([R, np.zeros((21, 2))]), rcond=None)[0]
    left = R - basis(P) @ C
    # 남은 것은 한 칸(40px)마다 둘레 짝들의 무게 평균으로
    gx, gy = np.arange(0, w + 41, 40, np.float32), np.arange(0, h + 41, 40, np.float32)
    X, Y = np.meshgrid(gx, gy)
    d2 = (X.ravel()[:, None] - P[None, :, 0]) ** 2 + 2.5 * (Y.ravel()[:, None] - P[None, :, 1]) ** 2
    wt = np.exp(-d2 / (2 * 70.0 ** 2))
    loc = (wt @ left / (wt.sum(1, keepdims=True) + 0.4)).reshape(X.shape + (2,)).astype(np.float32)

    def bend(X):
        if len(X) > 20000:
            return np.vstack([bend(X[i:i + 20000]) for i in range(0, len(X), 20000)])
        q = X.astype(np.float32) / 40
        return basis(X) @ C + np.stack([cv2.remap(loc[..., i], q[:, :1], q[:, 1:2], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[:, 0] for i in (0, 1)], 1)

    def go(X):
        X = np.asarray(X, np.float32).reshape(-1, 2)
        return cv2.perspectiveTransform(X[:, None], Hm)[:, 0] + bend(X)

    def back(Y):
        Y = np.asarray(Y, np.float32).reshape(-1, 2)
        inv = np.linalg.inv(Hm)
        X = cv2.perspectiveTransform(Y[:, None], inv)[:, 0]
        for _ in range(6):
            X = cv2.perspectiveTransform((Y - bend(X)).astype(np.float32)[:, None], inv)[:, 0]
        return X
    go.bend = float(np.percentile(np.hypot(*(basis(P) @ C).T), 98))
    return go, back, float(np.median(np.hypot(*(R - bend(P)).T))), len(P)


def lines(T, k):
    """정답을 글줄로: [(상자, [토막])]"""
    R = []
    for t in T["text"]:
        a = [i for i, c in enumerate(t["t"]) if not c.isspace()]
        if a and abs(t.get("rot", 0)) < 5:
            R.append(dict(kind="글", s=t["t"], c=[(t["c"][i][0] * k, t["c"][i][1] * k) for i in range(len(t["t"]))] if len(t["c"]) == len(t["t"]) else None,
                          x0=t["x0"] * k, x1=t["x1"] * k, top=(t["y"] - 0.82 * t["size"]) * k, bot=(t["y"] + 0.18 * t["size"]) * k, y=t["y"] * k, size=t["size"] * k, fam=t["fam"], w=t["w"], it=t["it"], col=t["col"]))
    for m in T["math"]:
        R.append(dict(kind="식", s=flat(m["tex"]), x0=m["x0"] * k, x1=m["x1"] * k, top=m["top"] * k, bot=m["bot"] * k, size=m["size"] * k * 1.06, tex=m["tex"]))
    R.sort(key=lambda r: r["x0"])
    L = []
    for r in sorted(R, key=lambda r: (r["kind"] == "식", r["x0"])):
        best = None
        for l in L:
            ov = min(r["bot"], l["bot"]) - max(r["top"], l["top"])
            gap = max(r["x0"] - l["x1"], l["x0"] - r["x1"])
            if ov > 0.55 * min(r["bot"] - r["top"], l["bot"] - l["top"]) and gap < 1.0 * r["size"] and (best is None or gap < best[0]):
                best = (gap, l)
        if best:
            l = best[1]
            l["R"].append(r)
            l.update(x0=min(l["x0"], r["x0"]), x1=max(l["x1"], r["x1"]))
            if r["kind"] == "글":
                l.update(top=min(l["top"], r["top"]), bot=max(l["bot"], r["bot"]))
        else:
            L.append(dict(R=[r], x0=r["x0"], x1=r["x1"], top=r["top"], bot=r["bot"]))
    ch = True
    while ch:                                             # 수식이 이어 준 두 토막
        ch = False
        for a in L:
            for b in L:
                if a is not b and min(a["bot"], b["bot"]) - max(a["top"], b["top"]) > 0.6 * min(a["bot"] - a["top"], b["bot"] - b["top"]) and max(a["x0"] - b["x1"], b["x0"] - a["x1"]) < 0.8 * a["R"][0]["size"]:
                    a["R"] += b["R"]
                    a.update(x0=min(a["x0"], b["x0"]), x1=max(a["x1"], b["x1"]), top=min(a["top"], b["top"]), bot=max(a["bot"], b["bot"]))
                    L.remove(b)
                    ch = True
                    break
            if ch:
                break
    for l in L:
        l["R"].sort(key=lambda r: r["x0"])
    return L


def main():
    tdir, doc, res, prep = sys.argv[1:5]
    T, tim, sc = json.load(open(os.path.join(tdir, doc + ".json"), encoding="utf-8")), cv2.imread(os.path.join(tdir, doc + ".png")), cv2.imread(prep)
    if doc.startswith("8_book"):                          # 펼친 책은 한 쪽씩 찍는다
        half, left = tim.shape[1] // 2, doc != "8_book_right"
    go, back, err, n = register(tim, sc)
    k = tim.shape[1] / T["size"][0]
    E = pickle.load(open(os.path.join(res, "elements.pkl"), "rb"))
    W, H = E["W"], E["H"]
    els = [e for _, _, z in E["layers"] for e in z]
    seen = back([[0, 0], [W, 0], [W, H], [0, H]])         # 스캔에 나온 범위
    bx = (seen[:, 0].min(), seen[:, 1].min(), seen[:, 0].max(), seen[:, 1].max())
    L = [l for l in lines(T, k) if l["x0"] > bx[0] and l["x1"] < bx[2] and l["top"] > bx[1] and l["bot"] < bx[3]]
    ratio = float(np.linalg.norm(np.subtract(*go([[200, 800], [1200, 800]]))) / 1000)
    tok = []
    for e in els:
        if e["type"] == "text":
            X = edit.char_layout(e)[0]
            for i, c in enumerate(e["text"]):
                if not c.isspace():
                    tok.append(dict(s=flat(c), x0=X[i][0], x1=X[i][1], y=e["y"], cy=e["y"] - 0.32 * e["size"], size=e["size"], e=e))
        elif e["type"] == "math":
            b = edit.bbox(e, W, H)
            tok.append(dict(s=flat((e.get("latex") or e.get("tex") or "?").replace("~", "")), x0=b[0], x1=b[2], y=b[3], cy=(b[1] + b[3]) / 2, size=e.get("size", 0), e=e))
    if tok:
        A, B, C = (back([[t[a], t[b]] for t in tok]) for a, b in (("x0", "cy"), ("x1", "cy"), ("x0", "y")))
        for t, a, b, c in zip(tok, A, B, C):
            t.update(X0=a[0], X1=b[0], CY=(a[1] + b[1]) / 2, Y=c[1], line=None)
    for t in tok:
        cx, best = (t["X0"] + t["X1"]) / 2, None
        for i, l in enumerate(L):
            z = l["R"][0]["size"]
            if l["x0"] - 0.7 * z < cx < l["x1"] + 0.7 * z:
                top, bot = min(r["top"] for r in l["R"]), max(r["bot"] for r in l["R"])
                d = abs(t["CY"] - (l["top"] + l["bot"]) / 2)
                if top - 0.35 * z < t["CY"] < bot + 0.35 * z and (best is None or d < best[0]):
                    best = (d, i)
        t["line"] = best and best[1]
    # 쪽 번호: 화면에서 잰 자리와 인쇄된 자리가 다르다(브라우저가 쪽 맨 아래로 내린다) → 글이 같은 토막을 찾아 짝짓는다
    for i, l in enumerate(L):
        s = "".join(flat(c) for r in l["R"] for c in r["s"] if not c.isspace())
        if any(t["line"] == i for t in tok) or len(s) > 5 or not re.search(r"\d", s):
            continue
        U = sorted((t for t in tok if t["line"] is None and t["CY"] > 0.9 * tim.shape[0] and abs((t["X0"] + t["X1"]) / 2 - (l["x0"] + l["x1"]) / 2) < 3 * l["R"][0]["size"]), key=lambda t: t["X0"])
        got = "".join(t["s"] for t in U)
        if got and re.sub(r"\D", "", got) == re.sub(r"\D", "", s) and abs(len(got) - len(s)) < 2:
            dy = np.median([t["CY"] for t in U]) - (l["top"] + l["bot"]) / 2
            for r in l["R"]:
                r.update(top=r["top"] + dy, bot=r["bot"] + dy, **({"y": r["y"] + dy} if "y" in r else {}))
            l.update(top=l["top"] + dy, bot=l["bot"] + dy)
            for t in U:
                t["line"] = i
    F = []                                                # 틀린 곳: (갈래, 자리, 말)

    def add(kind, box, msg):
        F.append((kind, [int(v) for v in box], msg))
    nch = 0
    for i, l in enumerate(L):
        got = sorted((t for t in tok if t["line"] == i), key=lambda t: t["X0"])
        want = []
        for r in l["R"]:
            if r["kind"] == "식":
                want += [dict(s=c, r=r, x0=r["x0"], x1=r["x1"], first=j == 0, last=j == len(r["s"]) - 1) for j, c in enumerate(r["s"])]
            else:
                for j, c in enumerate(r["s"]):
                    if not c.isspace():                    # ℃ → °C: 한 글자가 둘로 풀리면 자리도 나눈다
                        z_, (a_, b_) = flat(c) or c, r["c"][j][:2]
                        want += [dict(s=q, r=r, x0=a_ + (b_ - a_) * n_ / len(z_), x1=a_ + (b_ - a_) * (n_ + 1) / len(z_), first=n_ == 0, last=n_ == len(z_) - 1) for n_, q in enumerate(z_)]
        have = [dict(s=c, t=t, x0=t["X0"], x1=t["X1"], first=j == 0, last=j == len(t["s"]) - 1) for t in got for j, c in enumerate(t["s"])]
        a, b = "".join(w["s"][0] for w in want), "".join(h["s"][0] for h in have)
        nch += len(a)
        box = (l["x0"], l["top"], l["x1"], l["bot"])
        P = []
        for op, i0, i1, j0, j1 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
            if op == "equal":
                P += list(zip(range(i0, i1), range(j0, j1)))
            else:
                add("글자", box, f"'{a[max(0, i0 - 4):i0]}[{a[i0:i1]}→{b[j0:j1]}]{a[i1:i1 + 4]}'")
        # 간격
        for (i0, j0), (i1, j1) in zip(P, P[1:]):
            if i1 == i0 + 1 and j1 == j0 + 1 and want[i0]["last"] and want[i1]["first"] and have[j0]["last"] and have[j1]["first"]:
                z = want[i0]["r"]["size"]
                d = (have[j1]["x0"] - have[j0]["x1"]) - (want[i1]["x0"] - want[i0]["x1"])
                if abs(d) > 0.27 * z:
                    add("간격", box, f"'{a[max(0, i0 - 3):i0 + 1]}|{a[i1:i1 + 3]}' {d / z:+.2f}자")
        for r in l["R"]:
            M = [(want[p], have[q]) for p, q in P if want[p]["r"] is r]
            if not M:
                continue
            e = max(((h["t"]["e"]) for _, h in M), key=lambda e: sum(h["t"]["e"] is e for _, h in M))
            rb = (r["x0"], r["top"], r["x1"], r["bot"])
            if r["kind"] == "글" and e["type"] == "text":
                fc = e["face"]
                ko = any("가" <= c <= "힣" for c in r["s"])
                if FAM.get(r["fam"], r["fam"]).replace(" ", "") not in fc.label.replace(" ", ""):
                    add("글꼴", rb, f"'{r['s'][:12]}' {FAM.get(r['fam'])} → {fc.label}")
                elif (r["w"] >= 600) != (fc.weight >= 600):
                    add("굵기", rb, f"'{r['s'][:12]}' {r['w']} → {fc.label}")
                if bool(r["it"]) != bool(fc.italic):
                    add("기울임", rb, f"'{r['s'][:12]}' {fc.label}")
                q = e["size"] / ratio / r["size"]
                if abs(q - 1) > 0.06:
                    add("크기", rb, f"'{r['s'][:12]}' {q:.2f}배")
                c0, c1 = np.mean([int(v) for v in re.findall(r"\d+", r["col"])[:3]]), float(np.mean(e["bgr"]))
                if abs(c0 - c1) > 60:
                    add("색", rb, f"'{r['s'][:12]}' {c0:.0f} → {c1:.0f}")
                dy = np.median([h["t"]["Y"] - r["y"] for _, h in M if h["t"]["e"]["type"] == "text"])
                if abs(dy) > 0.14 * r["size"]:
                    add("자리", rb, f"'{r['s'][:12]}' 세로 {dy / r['size']:+.2f}자")
            elif r["kind"] == "식":
                if e["type"] == "text" and re.search(r"[a-zA-Z]", r["s"]):
                    add("수식 글꼴", rb, f"'{r['s'][:14]}' {e['face'].label}")
                hh = [h["t"] for _, h in M if h["t"]["e"]["type"] == "math"]
                if hh and len(hh[0]["s"]) == len(r["s"]) and "frac" not in r["tex"]:      # 분수 막대의 여백은 브라우저마다 다르다
                    q = (hh[0]["X1"] - hh[0]["X0"]) / max(1, r["x1"] - r["x0"])
                    if abs(q - 1) > 0.1 and abs(hh[0]["X1"] - hh[0]["X0"] - r["x1"] + r["x0"]) > 5:
                        add("크기", rb, f"식 '{r['s'][:14]}' 폭 {q:.2f}배")
    ps = "".join(flat(p) for p in T.get("pseudo", ()))       # CSS가 써 넣은 글(<보기> 이름표)은 글자 상자가 없다
    ex = [t for t in tok if t["line"] is None and bx[0] < t["X0"] and t["s"] not in ps]
    for t in ex:
        r_ = any(abs(q.get("rot", 0)) >= 5 for q in T["text"])
        add("없던 글", (t["X0"], t["CY"] - 14, t["X1"], t["CY"] + 14), f"'{t['s']}'")
    # 그림: 한쪽에만 있는 잉크
    yy, xx = np.mgrid[0:tim.shape[0], 0:tim.shape[1]]
    st = 8
    G = go(np.stack([xx[::st, ::st].ravel(), yy[::st, ::st].ravel()], 1)).reshape(xx[::st, ::st].shape + (2,)).astype(np.float32)
    big = cv2.warpAffine(G, np.float32([[st, 0, 0], [0, st, 0]]), (tim.shape[1], tim.shape[0]), borderMode=cv2.BORDER_REPLICATE)
    me = S.render(els, W, H)[..., :3]
    w2 = cv2.remap(me, big[..., 0], big[..., 1], cv2.INTER_LINEAR, borderValue=(255, 255, 255))
    ok = (big[..., 0] > 6) & (big[..., 0] < W - 6) & (big[..., 1] > 6) & (big[..., 1] < H - 6)
    a, b = (cv2.cvtColor(q, cv2.COLOR_BGR2GRAY) for q in (tim, w2))
    for name, p, q in (("빠진 그림", a, b), ("더해진 그림", b, a)):
        D = (p < 165) & ok
        far = cv2.erode(q, np.ones((13, 13), np.uint8)) > 200
        m = (D & far).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        c, _, s_, _ = cv2.connectedComponentsWithStats(m)
        for j in range(1, c):
            x, y, w, h, ar = s_[j]
            if ar > 25 and max(w, h) > 8:
                add(name, (x, y, x + w, y + h), f"{w}×{h}")
    kinds = {}
    for f in F:
        kinds[f[0]] = kinds.get(f[0], 0) + 1
    bad = sum(len(re.search(r"\[(.*)→(.*)\]", f[2])[1]) or len(re.search(r"\[(.*)→(.*)\]", f[2])[2]) for f in F if f[0] == "글자")
    print(f"== {doc} ← {os.path.basename(res)}: 맞춤 오차 {err:.1f}px({n}점), 덜 펴진 휨 {go.bend:.0f}px, 글자 {nch}자 가운데 {bad}자 틀림({100 * bad / max(1, nch):.2f}%), 모두 {len(F)}곳 {kinds}")
    seen_ = {}
    for f in sorted(F, key=lambda f: ("그림" in f[0], f[0], f[1][1])):
        seen_[f[0]] = seen_.get(f[0], 0) + 1
        if "그림" not in f[0] or seen_[f[0]] <= 25:
            print("  ", f[0], f[1], f[2])
    if "--png" in sys.argv:
        O = [tim.copy(), w2.copy()]
        for kd, x, _ in F:
            for o in O:
                cv2.rectangle(o, (x[0] - 3, x[1] - 3), (x[2] + 3, x[3] + 3), (0, 0, 255) if kd in ("글자", "빠진 그림") else (0, 140, 255) if "그림" in kd or kd == "없던 글" else (220, 80, 0), 2)
        cv2.imwrite(sys.argv[sys.argv.index("--png") + 1], np.hstack(O))


if __name__ == "__main__":
    main()
