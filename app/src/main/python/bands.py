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
