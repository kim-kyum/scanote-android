"""어두운 띠 위의 흰 글(1061): 흐린 띠 제목은 낱말의 일부만 글이 되고('지구과학 · 동지', ')번이') 나머지는 사라졌다.
띠의 줄마다 흰 잉크의 자리를 세어, 글이 덮지 못한 자리가 있으면 그 토막을 명암째로 다시 읽어 통째로 바꾼다."""
import re

import numpy as np

import edit
import ranked

OK = re.compile(r"[가-힣A-Za-z0-9①-⑳().,:~·\-− ]+")


def _row(gray, y, s, x):
    """x를 지나는 어두운 띠의 (왼쪽, 오른쪽)"""
    a, b = max(0, int(y - 0.95 * s)), int(y + 0.3 * s)
    col = np.percentile(gray[a:b], 25, axis=0) < 165
    col = np.convolve(np.pad(col, 6, "edge").astype(float), np.ones(13) / 13, "valid") > 0.5
    x = int(np.clip(x, 0, len(col) - 1))
    if not col[x]:
        return None
    l = r = x
    while l > 0 and col[l - 1]:
        l -= 1
    while r < len(col) - 1 and col[r + 1]:
        r += 1
    return l, r


def _runs(gray, y, s, l, r):
    """흰 잉크의 토막들 [(x0, x1)]"""
    z = gray[max(0, int(y - 0.9 * s)):int(y + 0.22 * s), l:r].astype(np.float32)
    if min(z.shape) < 8:
        return []
    mid, hi = float(np.median(z)), float(np.percentile(z, 99.3))
    if hi - mid < 60:
        return []
    m = z > mid + 0.5 * (hi - mid)
    on = np.nonzero(m.sum(0) >= 2)[0]
    if len(on) == 0:
        return []
    out = [[int(on[0]), int(on[0])]]
    for k in on[1:]:
        if k - out[-1][1] > 0.62 * s:
            out.append([int(k), int(k)])
        out[-1][1] = int(k)
    return [(l + a, l + b + 1) for a, b in out if m[:, a:b + 1].sum() > 0.05 * s * s]


def run(texts, pools, gray, W, H, read, S):
    """바꾼 글 목록"""
    import facefix
    import variables
    white = [e for e in texts if not e.get("rot") and not e.get("rise") and np.mean(e["bgr"]) > 170 and e["text"].strip()]
    rows, said = [], []
    for e in sorted(white, key=lambda e: e["x"]):
        for g in rows:
            if abs(g[0]["y"] - e["y"]) < 0.4 * e["size"]:
                g.append(e)
                break
        else:
            rows.append([e])
    for g in rows:
        while g:
            e = g[0]
            at = _row(gray, e["y"], e["size"], (e["x"] + edit._right(e)) / 2)
            if at is None or at[1] - at[0] < 5 * e["size"]:
                g.pop(0)
                continue
            mine = [q for q in g if at[0] <= (q["x"] + edit._right(q)) / 2 <= at[1]]
            g[:] = [q for q in g if not any(q is k for k in mine) and q is not e]
            size = float(np.median([q["size"] for q in mine]))
            y = float(np.median([q["y"] for q in mine]))
            new = []
            for a, b in _runs(gray, y, size, at[0] + int(0.3 * size), at[1] - int(0.3 * size)):
                own = [q for q in mine if min(b, edit._right(q)) - max(a, q["x"]) > 0.3 * min(b - a, edit._right(q) - q["x"])]
                cover = np.zeros(b - a, bool)
                for q in own:
                    for (p0, p1), c in zip(edit.char_layout(q)[0], q["text"]):
                        cover[max(0, int(p0 - a - 0.05 * size)):max(0, int(p1 - a + 0.05 * size))] = True
                hole = max((len(k) for k in np.split(np.arange(b - a), np.nonzero(np.diff(cover))[0] + 1) if len(k) and not cover[k[0]]), default=0)
                if hole < 0.45 * size and own:
                    continue
                s = float(np.median([q["size"] for q in own])) if own else size
                ink, _ = ranked.shaded_line(gray, (int(a - 0.3 * s), int(y - 1.0 * s), int(b + 0.3 * s), int(y + 0.34 * s)))
                v = read(ink) if ink is not None else None
                t = " ".join(v["words"]).strip() if v and v["words"] else ""
                had = "".join(q["text"] for q in sorted(own, key=lambda q: q["x"])).replace(" ", "")
                now = t.replace(" ", "")
                if not now or v["conf"] < (88 if len(now) > 1 else 80) or not OK.fullmatch(t) or len(now) <= len(had):
                    continue
                if len(now) == 1 and now not in "()":
                    continue
                new.append((a, b, t, own))
            for a, b, t, own in new:
                like = max(own or mine, key=lambda q: len(q["text"]))
                if not all(like["face"].supports(c) for c in t if c != " "):
                    like = next((q for q in mine if all(q["face"].supports(c) for c in t if c != " ")), None)
                    if like is None:
                        continue
                q = dict(like, text=t, y=y if not own else float(np.median([k["y"] for k in own])), wsp=0.0, fit=None)
                q.pop("id", None)
                box = variables.tight(q["face"], t)
                if not box:
                    continue
                q["x"] = a - box[0] / 200 * q["size"]
                n = t.count(" ")
                if n:
                    q["wsp"] = (b - a - (box[2] - box[0]) / 200 * q["size"]) / n
                    if q["wsp"] > 0.5 * q["size"] or q["wsp"] < -0.2 * q["size"]:
                        q["wsp"] = 0.0
                f = facefix._fit(q, gray, S)
                r = f.fine(q["face"]) if f is not None else None
                if r and abs(r["size"] / q["size"] - 1) < 0.2 and r["score"] > 0.5:
                    q.update(size=r["size"], x=r["x"], y=r["y"], wsp=r["wsp"], score=r["score"])
                elif not n:                                # 폭으로 크기를 잡는다
                    k = (b - a) / max(1.0, (box[2] - box[0]) / 200 * q["size"])
                    if 0.8 < k < 1.25 and len(t) > 1:
                        q["size"] *= k
                        q["x"] = a - box[0] / 200 * q["size"]
                for k in own:
                    texts[:] = [e_ for e_ in texts if e_ is not k]
                texts.append(q)
                mine = [m for m in mine if not any(m is k for k in own)] + [q]
                for z in pools:                            # 못 읽어 조각으로 남긴 획
                    z[:] = [k for k in z if "table" in k or k.get("type") in ("image",) or not (lambda c: c[0] >= a - 3 and c[2] <= b + 3 and c[1] >= y - 1.05 * size and c[3] <= y + 0.4 * size)(edit.bbox(k, W, H))]
                said.append(t)
    return said


def even(texts, gray):
    """한 띠에 나란한 작은 글들('지구과학 활동지 ②', '1학년(', ')번 이름(')은 한 크기·한 글꼴·한 줄이다. 고친 수"""
    white = [e for e in texts if not e.get("rot") and not e.get("rise") and np.mean(e["bgr"]) > 170 and e["text"].strip()]
    n_, seen = 0, set()
    for e in white:
        if id(e) in seen:
            continue
        at = _row(gray, e["y"], e["size"], (e["x"] + edit._right(e)) / 2)
        if at is None or at[1] - at[0] < 5 * e["size"]:
            continue
        tag = [q for q in white if id(q) not in seen and abs(q["y"] - e["y"]) < 0.25 * e["size"] and abs(np.log(q["size"] / e["size"])) < 0.24 and at[0] <= (q["x"] + edit._right(q)) / 2 <= at[1]]
        seen |= {id(q) for q in tag}
        if len(tag) < 2:
            continue
        w = sorted((q["size"], len(q["text"].replace(" ", ""))) for q in tag)
        c = np.cumsum([k for _, k in w])
        m = w[int(np.searchsorted(c, c[-1] / 2))][0]
        face = {}
        for q in tag:
            face.setdefault(q["face"].label, [q["face"], 0])[1] += len(q["text"].replace(" ", ""))
        fc, y = max(face.values(), key=lambda v: v[1])[0], float(np.median([q["y"] for q in tag]))
        for q in tag:
            fits = all(fc.supports(k) for k in q["text"] if k != " ")
            if abs(q["size"] / m - 1) < 0.004 and (q["face"] is fc or not fits):
                continue
            l, r = q["x"], edit._right(q)
            q.update(size=m, fit=None, y=y, face=fc if fits else q["face"])
            k = q["text"].count(" ")
            if k:
                q["wsp"] = 0.0
                q["wsp"] = float(np.clip((r - edit._right(q)) / k, -0.12 * m, 0.4 * m))
            else:
                q["x"] = (l + r) / 2 - (edit._right(q) - q["x"]) / 2
            n_ += 1
    return n_


def badges(texts, pools, gray, u, W, H, read, S):
    """제목 앞 작은 어두운 칸 속의 흰 글자('A 본문에서 알맞은…'): 뒤집어 읽어 흰 글로 놓는다. 놓은 글 목록"""
    import cv2
    import sweep
    import variables
    n, cc, st, _ = cv2.connectedComponentsWithStats((cv2.GaussianBlur(gray, (0, 0), 0.8 * u) < 168).astype(np.uint8), connectivity=8)
    done, plate, T = [], [], [edit.bbox(e, W, H) for e in texts if not e.get("rot")]
    for x, y, w, h, a in st[1:]:
        if not (22 * u < w < 95 * u and 20 * u < h < 52 * u) or a < 0.6 * w * h or x < 4 or y < 4 or x + w > W - 4:
            continue
        cy = y + h / 2
        if any(min(b[2], x + w) - max(b[0], x) > 0.25 * min(w, b[2] - b[0]) and b[1] < cy < b[3] for b in T):
            continue                                       # 이미 읽었다
        head = min((e for e in texts if not e.get("rot") and abs(e["y"] - 0.36 * e["size"] - cy) < 0.35 * h and 0 < e["x"] - x - w < 2.2 * e["size"] and len(e["text"]) > 3), key=lambda e: e["x"], default=None)
        if head is None:
            continue
        m = max(2, int(0.1 * h))
        z = gray[y + m:y + h - m, x + m:x + w - m].astype(np.float32)
        lo, hi = float(np.percentile(z, 25)), float(np.percentile(z, 99))
        if hi - lo < 60:
            continue
        on = (z > lo + 0.5 * (hi - lo)).astype(np.uint8)
        k, c2, s2, _ = cv2.connectedComponentsWithStats(on, connectivity=8)
        keep = [i for i in range(1, k) if s2[i][0] > 0 and s2[i][1] > 0 and s2[i][0] + s2[i][2] < on.shape[1] and s2[i][1] + s2[i][3] < on.shape[0] and s2[i][4] > 5 * u * u]      # 칸 가장자리에 닿은 흰 자리는 글자가 아니다
        if not keep:
            continue
        b0, b1 = min(s2[i][0] for i in keep), min(s2[i][1] for i in keep)
        b2, b3 = max(s2[i][0] + s2[i][2] for i in keep), max(s2[i][1] + s2[i][3] for i in keep)
        if not 0.3 * h < b3 - b1 < 0.85 * h:
            continue
        im = np.full((b3 - b1 + 16, b2 - b0 + 16), 255.0, np.float32)
        im[8:-8, 8:-8] = 255 - np.clip((z[b1:b3, b0:b2] - lo) / (hi - lo), 0, 1) * 235
        t, conf, _ = sweep._read3(im.astype(np.uint8), (3, 3, im.shape[1] - 3, im.shape[0] - 3), read)
        t = t.strip()
        t = {"0": "O"}.get(t, t) if any(re.fullmatch("[A-Z]", q[0]["text"]) for q in done) else t
        if not re.fullmatch(r"[A-Z가-힣]|\d{1,2}|[A-Z가-힣]{2}", t) or conf < 70 or not head["face"].supports(t[0]):
            continue
        q = variables.tight(head["face"], t)
        if not q or q[3] <= q[1]:
            continue
        s = (b3 - b1) * 200.0 / (q[3] - q[1])
        e = dict(type="text", text=t, face=head["face"], size=float(s), wsp=0.0, fit=None, rot=None, score=conf / 100, lang=head.get("lang"), locl=False, fallback=False, bgr=np.array([255] * 3, np.uint8),
                 x=float(x + m + (b0 + b2) / 2 - (q[0] + q[2]) / 400 * s), y=float(y + m + b3 - q[3] / 200 * s))
        done.append((e, (x + m + b0, y + m + b1, x + m + b2, y + m + b3)))
        plate.append((int(x), int(y), int(w), int(h), lo))
    if len(done) > 2:                                      # 나란한 칸들의 글자는 한 크기
        s = float(np.median([e["size"] for e, _ in done]))
        for e, b in done:
            if abs(e["size"] / s - 1) < 0.25:
                r = edit._right(e) - e["x"]
                e["x"] += r * (1 - s / e["size"]) / 2
                e["y"] += 0.36 * (s - e["size"])
                e["size"] = s
    mw, mh = (float(np.median([p[i] for p in plate])) if plate else 0 for i in (2, 3))
    even_ = len(plate) >= 3 and all(abs(p[2] / mw - 1) < 0.15 and abs(p[3] / mh - 1) < 0.15 for p in plate)
    tone = []

    def fills(z):
        for e in z:
            if e.get("type") == "group":
                yield from fills(e["items"])
            elif e.get("bgr") is not None and not e.get("stroke") and isinstance(e["bgr"], np.ndarray) and e["bgr"].ndim == 1:
                yield e
    for x, y, w, h, _ in plate:
        c = [(edit.bbox(e, W, H), e["bgr"]) for z in pools for e in fills(z)]
        tone += [v for q, v in c if abs(q[0] - x) < 5 and abs(q[1] - y) < 5 and abs(q[2] - x - w) < 5 and abs(q[3] - y - h) < 5 and np.mean(v) < 170][:1]
    for (e, b), (x, y, w, h, lo) in zip(done, plate):
        sweep._drop(pools, (b[0] - 3, b[1] - 3, b[2] + 3, b[3] + 3), W, H)
        if even_ and tone:                                 # 닮은 칸들은 한 모양·한 색으로(종이가 울어 저마다 조금씩 기울었다)
            sweep._drop(pools, (x - 3, y - 3, x + w + 3, y + h + 3), W, H)
            pools[0].append(dict(type="rect", x=x + (w - mw) / 2, y=y + (h - mh) / 2, w=mw, h=mh, rx=0.0, bgr=np.median(tone, axis=0).round().astype(np.uint8)))
        texts.append(e)
    return [e["text"] for e, _ in done]


def alike(texts, gray, u, W, H, S):
    """나란한 어두운 칸 속의 글자(A·B·C·D)는 한 벌이다: 색·글꼴·크기를 같게, 차례도 이어지게.
    저마다 따로 읽혀 B만 검고 D만 글꼴이 달랐다(1064 사용자 영상). 고친 글 목록"""
    import cv2
    import variables
    G = []
    n, cc, st, _ = cv2.connectedComponentsWithStats((cv2.GaussianBlur(gray, (0, 0), 0.8 * u) < 168).astype(np.uint8), connectivity=8)
    plate = [(int(x), int(y), int(w), int(h)) for x, y, w, h, a in st[1:] if 22 * u < w < 95 * u and 20 * u < h < 52 * u and a > 0.6 * w * h]
    for x, y, w, h in plate:
        e = [e for e in texts if not e.get("rot") and len(e["text"].strip()) == 1 and x < (e["x"] + edit._right(e)) / 2 < x + w and y < e["y"] - 0.36 * e["size"] < y + h]
        if len(e) != 1:
            continue
        m = max(2, int(0.1 * h))
        z = gray[y + m:y + h - m, x + m:x + w - m].astype(np.float32)
        lo, hi = float(np.percentile(z, 25)), float(np.percentile(z, 99))
        if hi - lo < 60:
            continue
        k, c2, s2, _ = cv2.connectedComponentsWithStats((z > lo + 0.5 * (hi - lo)).astype(np.uint8), connectivity=8)
        q = [s2[i] for i in range(1, k) if s2[i][0] > 0 and s2[i][1] > 0 and s2[i][0] + s2[i][2] < z.shape[1] and s2[i][1] + s2[i][3] < z.shape[0] and s2[i][4] > 5 * u * u]
        if not q:
            continue
        b = (x + m + min(i[0] for i in q), y + m + min(i[1] for i in q), x + m + max(i[0] + i[2] for i in q), y + m + max(i[1] + i[3] for i in q))
        if 0.3 * h < b[3] - b[1] < 0.9 * h:
            G.append((e[0], b, (x, y, w, h), np.clip((gray[y:y + h, x:x + w].astype(np.float32) - lo) / (hi - lo), 0, 1)))
    if len(G) < 3:
        return []
    mw, mh = (float(np.median([g[2][i] for g in G])) for i in (2, 3))
    G = sorted((g for g in G if abs(g[2][2] / mw - 1) < 0.2 and abs(g[2][3] / mh - 1) < 0.2), key=lambda g: (g[2][0] // int(3 * mw), g[2][1]))
    if len(G) < 3:
        return []
    size = lambda f, t, b: (lambda q: None if not q or q[3] <= q[1] else (float((b[3] - b[1]) * 200.0 / (q[3] - q[1])), q))(variables.tight(f, t))

    def put(f, t, b, s=None):
        """글자 t를 칸 속 흰 자국의 한가운데에 놓은 것"""
        k = size(f, t, b)
        if k is None or not f.supports(t):
            return None
        s, q = s or k[0], k[1]
        return dict(type="text", text=t, face=f, size=s, wsp=0.0, fit=None, rot=None, bgr=np.array([255] * 3, np.uint8),
                    x=float((b[0] + b[2]) / 2 - (q[0] + q[2]) / 400 * s), y=float((b[1] + b[3]) / 2 - (q[1] + q[3]) / 400 * s))

    def close(f, t, g):
        e = put(f, t, g[1])
        if e is None:
            return -1.0
        x, y, w, h = g[2]
        m = int(0.1 * h)
        a, c = cv2.GaussianBlur(S.text_alpha(e, x, y, x + w, y + h), (0, 0), 0.8 * u)[m:-m, m:-m], g[3][m:-m, m:-m]
        return float(np.corrcoef(a.ravel(), c.ravel())[0, 1]) if a.std() > 1e-3 else -1.0
    heads = []
    for g in G:                                            # 칸 바로 뒤 제목의 글꼴도 후보다
        x, y, w, h = g[2]
        q = min((e for e in texts if not e.get("rot") and abs(e["y"] - 0.36 * e["size"] - y - h / 2) < 0.35 * h and 0 < e["x"] - x - w < 2.2 * e["size"] and len(e["text"]) > 3), key=lambda e: e["x"], default=None)
        heads += [q["face"]] if q is not None else []
    faces = list({id(f): f for f in [g[0]["face"] for g in G] + heads}.values())[:8]
    face = max(faces, key=lambda f: sum(close(f, g[0]["text"].strip(), g) for g in G) + 0.02 * len(G) * (sum(h is f for h in heads) * 2 > len(heads)))
    T = [g[0]["text"].strip() for g in G]
    if sum("A" <= t <= "Z" for t in T) >= max(2, len(T) - 1):   # 8 하나가 낀 A 8 C D도(B를 8로 읽은 것). A B C C → A B C D: 하나만 차례에서 벗어났고 그림도 그 글자와 맞을 때
        for first in sorted({ord(t) - i for i, t in enumerate(T) if "A" <= t <= "Z"}):
            want = [chr(first + i) for i in range(len(T))]
            bad = [i for i in range(len(T)) if T[i] != want[i]]
            if len(bad) == 1 and "A" <= want[bad[0]] <= "Z" and close(face, want[bad[0]], G[bad[0]]) > close(face, T[bad[0]], G[bad[0]]) - 0.03:
                T[bad[0]] = want[bad[0]]
                break
    S_ = [k[0] for k in (size(face, t, g[1]) for t, g in zip(T, G)) if k]
    if not S_:
        return []
    s, out = float(np.median(S_)), []
    for t, g in zip(T, G):
        e, q = g[0], put(face, t, g[1], s)
        if q is None:
            continue
        if e["text"].strip() != t or e["face"] is not face or abs(e["size"] / s - 1) > 0.02 or np.asarray(e["bgr"]).min() < 250:
            out.append(f"{e['text'].strip()}→{t}" if e["text"].strip() != t else t)
        e.update(text=t, face=face, size=s, x=q["x"], y=q["y"], wsp=0.0, fit=None, bgr=q["bgr"], fallback=False)
        e["_own"] = e["_rev"] = True
    return out
