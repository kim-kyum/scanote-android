"""통째로는 활자로 못 놓은 줄에서 맞는 낱말을 살린다(1060, 사용자: "조금씩이라도 차이나는 걸 다 원인 찾아서 고쳐").
인쇄한 예시를 찍은 것을 원본과 맞대 보니, 못 읽은 줄의 대부분은 두 글자쯤만 잘못 읽힌 멀쩡한 줄이었다: 글자 하나가 빠지거나 틀리면
뒤의 글자가 모두 밀려 겹침이 .4가 되고, 줄 전체가 윤곽으로 남았다. 낱말마다 읽은 자리에서 따로 그려 보고, 맞는 것끼리 다시 줄로 잇는다.
끝내 안 맞는 낱말만 윤곽으로 남긴다(틀린 글자를 보이지 않게)."""
import difflib
import re

import numpy as np

import ppocr
import scan2svg as S

PASS, PASS1, JOIN = 0.74, 0.82, 0.72


def _boxes(f):
    """두 읽기의 낱말들 [(글, x0, x1)] × 2(줄 그림 좌표)"""
    a = [(t, float(x0), float(x1)) for t, x0, x1 in getattr(f, "ws0", None) or []]
    b, v = [], getattr(f, "second", None)
    if v and v.get("chars"):
        q, ch = 0, v["chars"]
        for w in v["words"]:
            n = len(w)
            if q + n > len(ch) or "".join(c[0] for c in ch[q:q + n]) != w:
                b = []
                break
            b.append((w, float(ch[q][1]), float(ch[q + n - 1][2])))
            q += n
    return a, b


def _holes(soft, H):
    """글자가 없는 세로 틈들 (a, b)"""
    on = np.diff(np.r_[0, (soft.max(0) < 0.25).astype(np.int8), 0])
    return [(a, b) for a, b in zip(np.nonzero(on == 1)[0], np.nonzero(on == -1)[0]) if b - a >= max(2, 0.05 * H)]


def _cells(f):
    """낱말 자리들: [(x0, x1, [후보 글…])]. 두 읽기의 낱말 자리를 잉크의 틈에 맞춰 나눈다"""
    A, B = _boxes(f)
    base = A if len(A) >= 1 else B
    if not base:
        return []
    H, W = f.H, f.W
    hs = _holes(f.soft, H)

    def snap(x):
        c = [(abs((a + b) / 2 - x) - 0.35 * (b - a), (a + b) / 2) for a, b in hs]
        c = [q for q in c if q[0] < 0.55 * H]
        return min(c)[1] if c else x
    # 두 읽기가 함께 나눈 자리와, 한쪽만 나눴어도 틈이 넓은 자리에서 자른다
    cut = lambda L: [snap((p[2] + q[1]) / 2) for p, q in zip(L, L[1:])]
    ca, cb = cut(A), cut(B)
    wide = lambda x: any(a - 1 <= x <= b + 1 and b - a >= 0.2 * H for a, b in hs)
    cs = [x for x in ca if not cb or wide(x) or any(abs(x - y) < 0.25 * H for y in cb)]
    cs += [x for x in cb if (not ca or wide(x)) and all(abs(x - y) >= 0.25 * H for y in cs)]
    e = [0.0] + sorted(x for x in cs if 0.1 * H < x < W - 0.1 * H) + [float(W)]
    now = list(f.words)
    if A and len(now) == len(A):                       # 문맥 검사에서 고친 글도 후보로
        C = [(w, p[1], p[2]) for w, p in zip(now, A)]
    else:
        C = []
        for op, i0, i1, j0, j1 in difflib.SequenceMatcher(None, [p[0] for p in A], now, False).get_opcodes():
            if i1 - i0 == j1 - j0:
                C += [(now[j0 + k], A[i0 + k][1], A[i0 + k][2]) for k in range(i1 - i0)]
    out = []
    for a, b in zip(e, e[1:]):
        if b - a < 2:
            continue
        cand = []
        for L in (C, B, A):
            t = "".join(p[0] for p in L if a <= (p[1] + p[2]) / 2 < b)
            if t and t not in cand:
                cand.append(t)
        out.append((a, b, cand))
    return out


def _child(f, x0, x1, words):
    """줄의 한 토막(x0..x1)만의 LineFit"""
    x0, x1 = int(max(0, round(x0))), int(min(f.W, round(x1)))
    c = f.soft[:, x0:x1]
    ys, xs = np.nonzero(c > 0.25)
    if len(xs) < 4:
        return None
    ya, yb, xa, xb = int(ys.min()), int(ys.max()) + 1, x0 + int(xs.min()), x0 + int(xs.max()) + 1
    g = S.LineFit(" ".join(words), list(words), f.soft[ya:yb, xa:xb], f.x0 + xa, f.y0 + ya)
    g.amp_free, g.cut, g.result = f.amp_free, (xa, xb, ya, yb), None
    return g


def _best(g, cands, faces, size):
    """후보 글 × 글꼴 가운데 가장 잘 맞는 것 (값, 결과, 글)"""
    top = None
    for k, t in enumerate(cands):
        if not any(ch.isalnum() for ch in t):
            continue
        g.set_words([t])
        for fc in faces:
            if not all(fc.supports(ch) for ch in t):
                continue
            r = g.fine(fc)
            if r is None or size and not 0.8 < r["size"] / size < 1.25:
                continue
            v = r["score"] - 0.5 * g.mass_off(r) - 0.004 * k
            if top is None or v > top[0]:
                top = (v, r, t)
    return top


def _soft_best(g, cands, faces):
    """초점이 나간 자리(책의 접힌 쪽, 카메라가 기운 쪽)는 그 자리의 흐림만큼 흐리게 그려 겹쳐 본다 → (가장 잘 맞는 것, 흐린 자리인가)"""
    t = _best(g, cands, faces, None)
    if ppocr.sharpness(g.soft) >= 0.31:
        return t, False
    base, keep = S.LineFit.sigma, S.LineFit.sigma
    for k in (1.6, 2.3, 3.2):
        g.sigma = base * k if base > 0.5 else 0.5 * k
        z = _best(g, cands, faces, None)
        if z and (t is None or z[0] > t[0] + 0.01):
            t, keep = z, g.sigma
    g.sigma = keep
    return t, True


def _sure(f, t):
    """읽기 모델이 또렷이(글자마다 .9 위) 읽은 낱말인가"""
    c = getattr(f, "cand", None)
    i = "".join(z[0] for z in c).find(t) if c and t else -1
    return i >= 0 and min(z[1] for z in c[i:i + len(t)]) >= 0.9


def _least(f, t):
    """읽기 모델이 그 낱말에서 가장 자신 없던 글자의 확신"""
    c = getattr(f, "cand", None)
    i = "".join(z[0] for z in c).find(t) if c and t else -1
    return min(z[1] for z in c[i:i + len(t)]) if i >= 0 else 0.0


def _more(t):
    """둘 다 못 읽은 작은 °, 모델이 모르는 φ·δ를 넣어 본 글들(37.5)에서 → 37.5°)에서, 90°- → 90°-φ)"""
    out = [t[:m.end()] + "°" + t[m.end():] for m in re.finditer(r"\d+(?:\.\d+)?(?![\d.°])", t)]
    if re.search(r"[=+\-°]", t) and not re.search("[가-힣]", t):
        out += [t + c for c in "φθδ"] + [c + t for c in "φθδ"]
    return [x for x in out if x != t][:8]


def _give(f, g, comps):
    """줄이 갖던 것들을 토막에 물려준다"""
    xa, xb, ya, yb = g.cut
    ids = np.asarray(f.ids, np.int64)
    cx = comps[ids, 1] + comps[ids, 3] / 2 - f.x0 if len(ids) else np.zeros(0)
    g.ids = ids[(cx >= g.lim[0]) & (cx < g.lim[1])]
    g.bg, g.ink_label, g.mask = f.bg, f.ink_label, f.mask[ya:yb, xa:xb]
    g.conf = max(f.conf, 60.0)
    g.ocr_img = f.ocr_img[ya:yb, xa:xb]
    g.spans, g.second, g.pre_ctx, g.ctx, g.ws0 = [], None, [], [], None
    g.runner_up, g.wordy = list(getattr(f, "runner_up", []) or []), False
    for k in ("cell_box", "blk"):
        if hasattr(f, k):
            setattr(g, k, getattr(f, k))


def tilted(words, R, face, size):
    """비스듬히 찍힌 한 줄: 낱말마다 잘 맞았고 그 밑줄이 한 직선 위에 있으면, 반듯한 한 줄로 놓는다(낱말마다 따로 두면 계단처럼 오르내린다). 아니면 None"""
    if len(words) < 4:
        return None
    x, y = np.array([r["x"] for r in R], np.float64), np.array([r["y"] for r in R], np.float64)
    k, b = np.polyfit(x, y, 1)
    if abs(k) > 0.06 or abs(k) * (x[-1] - x[0]) < 0.12 * size or np.abs(y - k * x - b).max() > 0.2 * size:
        return None
    f, i = face.pil(200), np.arange(len(words), dtype=np.float64)
    gap = x - np.array([f.getlength(" ".join(words[:n]) + " ") if n else 0.0 for n in range(len(words))]) / 200 * size
    w, x0 = np.polyfit(i, gap, 1)
    if np.abs(gap - w * i - x0).max() > 0.4 * size or not -0.2 * size < w < 0.8 * size:
        return None
    return dict(score=float(np.mean([r["score"] for r in R])), face=face, size=size, wsp=float(w), s=size / S.REF, d=float(w * S.REF / size), x=float(x[0]), y=float(np.mean(y)))


def lines(fits_all, comps, doc, ok, hand, stats):
    """ok(f): 이대로 활자가 되는 줄인가. hand(f): 손글씨 비율. 살린 토막들로 바꾼 줄 목록을 돌려준다"""
    out, n = [], 0
    for f in fits_all:
        r = getattr(f, "result", None)
        if not f.text or f.H < 11 or getattr(f, "hash_lead", None) or ok(f) or not doc:
            out.append(f)
            continue
        v = getattr(f, "second", None)
        if max(f.conf, v["conf"] if v else 0) < 60 or hand(f) >= 0.5:
            out.append(f)
            continue
        cells = _cells(f)
        faces = list(dict.fromkeys(doc[:3] + ([r["face"]] if r and r["score"] >= 0.6 else [])))
        got = []
        for a, b, cand in cells:
            g = _child(f, a, b, ["·"])
            t, dim = _soft_best(g, cand, faces) if g is not None and cand else (None, False)
            if g is not None and cand and (t is None or t[1]["score"] < 0.8):      # 작은 기호가 빠진 낱말
                t3 = _best(g, [x for c in cand[:2] for x in _more(c)], faces, None)
                if t3 and (t is None or t3[0] > t[0] + 0.02):
                    t = t3
            need = PASS if t and len(t[2]) >= 2 else PASS1
            if t and _sure(f, t[2]):
                need = 0.6 if len(t[2]) >= 2 else 0.7
            if dim and t and sum("가" <= c <= "힣" for c in t[2]) >= 1:      # 흐린 자리에서는 읽기 모델을 더 믿는다. 모델도 망설인 낱말은 틀리기 쉬우니 스캔 조각으로 남긴다
                need = min(need, 0.52) if _least(f, t[2]) >= 0.62 else 9.0
            if g is not None and t:
                g.tried = t[1]["score"]
            got.append((a, b, cand, g, t if t and t[1]["score"] >= need and t[0] >= need - (0.2 if dim else 0.08) else None))
            if g is not None:
                g.dim = dim
        good = [q for q in got if q[4]]
        w = sum(q[1] - q[0] for q in good)
        if not good or w < 0.35 * f.W or len(cells) == 1 and good[0][4][1]["score"] < 0.8:
            out.append(f)
            continue
        # 한 줄은 한 글꼴: 맞은 낱말들이 가장 많이 고른 글꼴로 이어 본다
        use = {}
        for q in good:
            use[q[4][1]["face"]] = use.get(q[4][1]["face"], 0) + len(q[4][2]) * q[4][1]["score"]
        face = max(use, key=use.get)
        size = float(np.median([q[4][1]["size"] for q in good if len(q[4][2]) >= 2] or [q[4][1]["size"] for q in good]))
        parts, run = [], []

        def flush():
            if run:
                a, b, ws = run[0][0], run[-1][1], [q[4][2] for q in run]
                g = _child(f, a, b, ws)
                res = None
                if g is not None:
                    g.sigma = float(np.median([q[3].sigma for q in run]))
                    res = g.fine(face)
                    if len(ws) > 1 and (res is None or res["score"] < 0.86):
                        w_ = g.by_words(face)
                        if w_ is not None and (res is None or w_["score"] > res["score"] + 0.02):
                            res = w_
                    if len(ws) > 3 and (res is None or res["score"] < JOIN):
                        res = tilted(ws, [q[4][1] for q in run], face, size) or res
                if res is not None and (len(run) == 1 or res["score"] >= JOIN):
                    g.result, g.lim = res, (a, b)
                    parts.append(g)
                else:
                    for q in run:
                        q[3].set_words([q[4][2]])
                        q[3].result, q[3].lim = q[4][1], (q[0], q[1])
                        parts.append(q[3])
                run.clear()
        for q in got:
            if run and q[4] and max(q[3].sigma, run[-1][3].sigma) > 1.5 * min(q[3].sigma, run[-1][3].sigma):
                flush()                                    # 흐린 토막과 또렷한 토막은 따로 맞춘다
            if q[4] and 0.85 < q[4][1]["size"] / size < 1.18:
                run.append(q)
                continue
            flush()
            if q[4] and len(q[4][2]) >= 2 and q[4][1]["score"] >= 0.84:       # 한 줄로 묶인 크기 다른 이름표(M56 옆의 거문고자리)
                run.append(q)
                flush()
                continue
            if q[3] is not None:
                q[3].set_words([q[2][0]] if q[2] else [""])
                q[3].result, q[3].lim, q[3].lost = None, (q[0], q[1]), True
                parts.append(q[3])
        flush()
        if not any(g.result for g in parts):
            out.append(f)
            continue
        parts[0].lim = (-1e9, parts[0].lim[1])
        parts[-1].lim = (parts[-1].lim[0], 1e9)
        for g in parts:
            _give(f, g, comps)
            g.salvaged = g.result is not None
            out.append(g)
        lead = f.text.strip()[:1]
        g = parts[0]
        if lead and "①" <= lead <= "⑳" and g.result and g.text[:1] != lead:      # '⑤ 다른'이 '3°다른'으로: 또렷한 번호는 지킨다
            old, r0 = list(g.words), g.result
            g.set_words((lead + " " + re.sub(r"^[^가-힣A-Za-z]{1,3}", "", g.text)).split(" "))
            r1 = g.fine(r0["face"])
            if r1 is not None and r1["score"] > r0["score"] - 0.12:
                g.result = r1
            else:
                g.set_words(old)
        n += 1
        S.log("    낱말 살림: " + f.text + " → " + " | ".join((g.text if g.result else "×" + g.text + (f"({g.tried:.2f})" if getattr(g, "tried", None) else "")) for g in parts))
    if n:
        stats["salvaged"] = n
    return out
