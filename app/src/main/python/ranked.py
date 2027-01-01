"""줄 읽기를 순위로 정한다(1060, 사용자: "기호를 1순위 2순위 3순위 이런 식으로 보고 보정하는 방식을 사용하고 있나?").
인쇄한 예시 13장을 원본과 맞대 재 보니, 같은 줄을 기기 OCR(ML Kit)은 7.0%, PP-OCRv5에 원본 명암 그대로의 줄 그림을 주면 2.5%를 틀렸다.
PP-OCR이 틀린 글자의 3분의 2는 2순위에 정답이 있었다. 그래서
 1) 한글 줄은 PP-OCR을 으뜸으로 하고, 그 엔진이 모르는 기호(°, ㉠, 첨자 …)만 기기 OCR에서 받는다
 2) 확신이 낮은 글자는 2~6순위를 넣어 본 낱말 가운데 사전에 있는 것을 고른다"""
import difflib
import math
import re

import cv2
import numpy as np

CIRC = "①②③④⑤⑥⑦⑧⑨⑩⑪⑫⑬⑭⑮⑯⑰⑱⑲⑳"
ONLY_DEVICE = set("°℃℉㉠㉡㉢㉣㉤㉮㉯㉰㉱㉲²³¹⁰⁴⁵⁶⁷⁸⁹₀₁₂₃₄₅₆₇₈₉×÷±≤≥≠≈∴∵→←↑↓⇒⇔∞∠△□○●◎■▲▼◆◇★☆※·•―–—") | set(CIRC)
NEAR = [("묽", ("염산", "황산", "질산", "용액", "산", "수산화", "식초", "암모니아")), ("옳", ("것", "지", "게", "은"))]     # 다음 낱말로만 가려지는 것


def _hangul(c):
    return "가" <= c <= "힣"


def gray_line(gray, box, pad=2):
    """줄 자리의 명암 그대로 0(종이)..1(잉크)과 그림의 왼쪽 x"""
    x0, y0, x1, y1 = box
    X0, Y0 = max(0, x0 - pad), max(0, y0 - pad)
    im = gray[Y0:y1 + pad, X0:x1 + pad].astype(np.float32)
    if min(im.shape) < 6:
        return None, X0
    hi, lo = float(np.percentile(im, 90)), float(np.percentile(im, 1))
    if hi - lo < 25:
        return None, X0
    return np.clip((hi - 6 - im) / max(20.0, hi - 6 - lo), 0, 1), X0


def shaded_line(gray, box):
    """색 띠 위의 줄도 명암 그대로: 어두운 띠의 흰 글은 뒤집어서(잉크 조각으로 읽으면 ②가 ◎로, '이름'이 '이를'로 읽혔다, 1061)"""
    x0, y0, x1, y1 = box
    im = gray[max(0, y0):y1, max(0, x0):x1]
    if min(im.shape) < 6:
        return None, x0
    mid = float(np.median(im))
    if mid > 165:
        return gray_line(gray, box)
    X0, Y0 = max(0, x0 - 2), max(0, y0 - 2)
    z = 255 - gray[Y0:y1 + 2, X0:x1 + 2].astype(np.float32)
    band = z < 255 - mid + 25                              # 띠 밖(흰 종이)이 딸려 온 줄은 맡지 않는다
    hi, lo = float(np.percentile(z, 75)), float(np.percentile(z, 1))
    if hi - lo < 60 or band[0].mean() > 0.5 and lo < 25 and (z[0] < 40).mean() > 0.5 or (z[-1] < 40).mean() > 0.5:
        return None, X0
    return np.clip((hi - 6 - z) / max(20.0, hi - 6 - lo), 0, 1), X0


def by_rank(v, L):
    """확신이 낮은 글자를 순위 안의 다른 글자로 바꿔 아는 낱말이 되면 바꾼다. 바꾼 (전, 후)들"""
    if L is None or not v.get("alts"):
        return []
    done, q = [], 0
    ch = [c[0] for c in v["chars"]]
    text, at = "", []                       # 낱말 사이에 빈칸을 둔 글과 글자 번호
    for w in v["words"]:
        if text:
            text += " "
            at.append(-1)
        text += w
        at += list(range(q, q + len(w)))
        q += len(w)
    if len(at) != len(text) or q != len(ch):
        return []
    runs = [(m.start(), m.end()) for m in re.finditer("[가-힣]+", text)]
    for k, (a, b) in enumerate(runs):
        idx = at[a:b]
        w = "".join(ch[i] for i in idx)
        nxt = text[runs[k + 1][0]:runs[k + 1][1]] if k + 1 < len(runs) and runs[k + 1][0] - b == 1 else ""
        low = [i for i in idx if v["probs"][i] < 0.93]
        if not low or len(w) < 2:
            continue
        beam = [(0.0, "")]
        for i in idx:
            opt = [(c, p) for c, p in v["alts"][i][:8] if _hangul(c)] if i in low else []
            opt = opt or [(ch[i], 1.0)]
            if ch[i] not in [c for c, _ in opt]:
                opt.append((ch[i], max(0.01, v["probs"][i])))
            top = max(p for _, p in opt)
            beam = sorted(((s + float(np.log(max(p, 1e-4) / top)), t + c) for s, t in beam for c, p in opt), reverse=True)[:40]

        def val(s, t):
            k_ = (3.2 if L.solid(t) else 1.6 if L.known(t) else 0.0)
            if k_:
                k_ += 0.12 * float(np.log(1 + L.count(t)))
            for c, after in NEAR:
                if t.startswith(c) and any(nxt.startswith(x) for x in after):
                    k_ += 5.0
            return s + k_
        best = max(beam, key=lambda z: val(*z))
        if best[1] != w and val(*best) > val(0.0, w) + 0.5:
            for i, c in zip(idx, best[1]):
                if c != ch[i]:
                    v["chars"][i] = (c,) + tuple(v["chars"][i][1:])
                    ch[i] = c
                    v["probs"][i] = 0.95                # 순위와 사전이 함께 고른 글자
            done.append((w, best[1]))
    if done:
        q, ws = 0, []
        for w in v["words"]:
            ws.append("".join(ch[q:q + len(w)]))
            q += len(w)
        v["words"] = ws
    return done


_OPT = re.compile(r"[①②③④⑤\d)]*[,.\s7LlㄱㄴㄷㄹI기니디느그드]+$")
_TO = str.maketrans("7L그기니느lI디드", "ㄱㄴㄱㄱㄴㄴㄴㄴㄷㄷ")


def jamo_marks(v):
    """보기의 자모를 숫자·로마자로 읽은 것: '7.0초부터' → 'ㄱ.0초부터', '⑤7,L,ㄷ' → '⑤ㄱ,ㄴ,ㄷ'. 순위 안에 그 자모가 있을 때만"""
    s = "".join(c[0] for c in v["chars"])
    if not v.get("alts") or len(s) != len(v["alts"]):
        return
    near = lambda i, c: any(a == c and p > 0.002 for a, p in v["alts"][i][:8])
    ch = list(s)
    if len(s) <= 7 and _OPT.match(s) and (s[0] in CIRC or "," in s) and re.search("[7Lㄱㄴㄷ]", s[1:]):
        for i in range(1 if s[0] in CIRC else 0, len(s)):
            c = s[i].translate(_TO)
            if c != s[i] and (near(i, c) or i):
                ch[i] = c
    elif re.match(r"[7L1l][,.]", s) and len(s) > 6:
        c = s[0].translate(_TO) if s[0] in "7L" else ""
        if c and near(0, c) and (c == "ㄴ" or v["probs"][0] < 0.995):
            ch[0] = c
    if "".join(ch) != s:
        v["chars"] = [(c,) + tuple(o[1:]) for c, o in zip(ch, v["chars"])]
        q, ws = 0, []
        for w in v["words"]:
            ws.append("".join(ch[q:q + len(w)]))
            q += len(w)
        v["words"] = ws


def _gap(soft, a, b):
    """두 글자 한가운데 a, b 사이에서 잉크가 없는 가장 넓은 틈(px)"""
    a, b = int(max(0, a)), int(min(soft.shape[1], b + 1))
    if b - a < 2:
        return 0.0
    e = np.diff(np.r_[0, (soft[:, a:b].max(0) < 0.3).astype(np.int8), 0])
    s, t = np.nonzero(e == 1)[0], np.nonzero(e == -1)[0]
    return float((t - s).max()) if len(s) else 0.0


def _whole(ws, k):
    """기기가 읽은 줄의 k번째 글자가 든 낱말이 두 글자 이상의 한글이고 사전에 있나"""
    import korean_lm
    for w in ws:
        if k < len(w["text"]):
            t = w["text"].strip(".,?!()[]<>'\"")
            return len(t) >= 2 and all(map(_hangul, t)) and korean_lm.lexicon().known(t)
        k -= len(w["text"])
    return False


def join(ws, v, soft, hints=()):
    """기기 OCR의 낱말들 ws [{text, x, w, conf}]과 PP-OCR의 답 v를 합친다 → (새 낱말들, 글자마다 (글자, 확신, 순위들)) 또는 (ws, None).
    soft: 줄의 잉크(왼쪽 끝이 x=0). hints: [(x0, x1, "23.5°")] 수식 읽기가 본 각도"""
    B, pb, al = [c[0] for c in v["chars"]], v["probs"], v.get("alts") or [[]] * len(v["chars"])
    if not B:
        return ws, None
    H = soft.shape[0]
    bw, k = set(), 0                       # PP-OCR이 띄어 쓴 자리
    for w in v["words"][:-1]:
        k += len(w)
        bw.add(k)
    A, ax, aw = [], [], set()
    for w in ws:
        n = max(1, len(w["text"]))
        if A:
            aw.add(len(A))
        for i, c in enumerate(w["text"]):
            A.append(c)
            ax.append((w["x"] + w["w"] * i / n, w["x"] + w["w"] * (i + 1) / n))
    han = sum(map(_hangul, B))
    if A and (v["conf"] < 72 or han < 2 and sum(c.isalpha() and c.isascii() for c in A) >= 4 and v["conf"] < 97):
        return ws, None
    mid = [(c[1] + c[2]) / 2 for c in v["chars"]]
    on = soft.max(0) > 0.4

    def unread(z):
        """기기만 본 글자의 자리에 PP-OCR이 읽은 글자가 없고 잉크가 있나(φ처럼 모델이 모르는 글자)"""
        a, b = z[1], z[2]
        m = 0.15 * (b - a)
        return (z[0].isalnum() or z[0] == ":") and not any(a + m < x < b - m for x in mid) and on[int(max(0, a + m)):int(b - m) + 1].mean() > 0.4 if b - a > 3 else False
    out = []                                # (글자, x0, x1, 기기가 띄웠나, PP가 띄웠나, 확신, 순위들)
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, A, B, False).get_opcodes() if A else [("insert", 0, 0, 0, len(B))]:
        old, new = A[i1:i2], B[j1:j2]
        dev = [(c, ax[i1 + q][0], ax[i1 + q][1], i1 + q in aw, None, 0.5, []) for q, c in enumerate(old)]
        pp = [(c, v["chars"][j1 + q][1], v["chars"][j1 + q][2], None, j1 + q in bw, pb[j1 + q], al[j1 + q]) for q, c in enumerate(new)]
        if tag == "equal":
            out += [z[:3] + (dev[q][3],) + z[4:] for q, z in enumerate(pp)]
        elif tag == "delete":               # 기기만 본 글자: 기호와 끝의 문장부호, PP-OCR이 건너뛴 잉크
            keep = [z for z in dev if z[0] in ONLY_DEVICE or unread(z)]
            if not keep and i2 == len(A) and "".join(old) in (".", ",", "?", ")", "]", ".)"):
                keep = dev
            out += keep
        elif tag == "replace" and any(c in ONLY_DEVICE for c in old) and (not any(c in ONLY_DEVICE for c in new)) and len(old) <= 4 \
                and not (len(old) == 1 and old[0] in "·•" and new[0] in "ㆍ,"):
            out += dev
        elif tag == "replace" and len(old) == len(new) == 1 and _hangul(old[0]) and new[0].isascii() and new[0].isalpha() and _whole(ws, i1):
            out += dev                      # 드문 글자를 로마자로 읽은 것: '묽은'이 'y은'이 됐다(1064)
        elif tag == "replace" and old == [":"] and new == ["."]:      # 두 점을 하나로 잘못 보기는 쉬워도 거꾸로는 드물다(흰 제목 '성도 읽기:')
            out += dev
        else:
            if tag == "replace" and dev:
                pp[0] = pp[0][:3] + (dev[0][3],) + pp[0][4:]
            out += pp
    for x0, x1, t in hints:                 # 수식 읽기가 각도로 본 자리(23.5°)
        q = [i for i, z in enumerate(out) if x0 - 0.2 * H < (z[1] + z[2]) / 2 < x1 + 0.1 * H]
        if q and "°" not in "".join(out[i][0] for i in q) and out[q[-1]][0].isdigit():
            z = out[q[-1]]
            out[q[-1]] = (z[0], z[1], max(z[1] + 1, x1 - 0.25 * H)) + z[3:]
            out.insert(q[-1] + 1, ("°", x1 - 0.25 * H, x1, False, False, 0.9, []))
        elif not q:
            i = sum((z[1] + z[2]) / 2 < x0 for z in out)
            w = (x1 - x0) / len(t)
            out[i:i] = [(c, x0 + j * w, x0 + (j + 1) * w, j == 0, j == 0, 0.8, []) for j, c in enumerate(t)]
    if not out:
        return ws, None
    # 두 읽기가 엇갈린 띄어쓰기는 잉크의 틈으로 정한다: 함께 띄운 곳과 함께 붙인 곳의 틈 가운데
    g = [0.0] + [_gap(soft, (p[1] + p[2]) / 2, (q[1] + q[2]) / 2) for p, q in zip(out, out[1:])]
    yes = [g[i] for i, z in enumerate(out) if i and z[4] and z[3] is not False]
    no = [g[i] for i, z in enumerate(out) if i and z[4] is False and not z[3] and _hangul(z[0]) and _hangul(out[i - 1][0])]
    lim = (float(np.median(yes)) + float(np.percentile(no, 80))) / 2 if len(yes) >= 2 and len(no) >= 2 else 0.22 * H
    if len(yes) < 2 and len(no) >= 4:
        lim = max(0.16 * H, 1.9 * float(np.percentile(no, 80)))
    conf, words, cand = float(v["conf"]), [], []
    for i, z in enumerate(out):
        c, a, b, d_, p_ = z[:5]
        cand.append((c, float(z[5]), z[6]))
        if i and out[i - 1][0].isdigit() and c.isdigit() or i and c in "°.,)" and not (d_ and p_):
            sp = bool(d_ and p_)
        elif d_ is not None and p_ is not None and d_ == p_:
            sp = d_
        elif d_ is None and p_:             # PP-OCR만 읽은 자리에서 띄웠다고 본 것은 대개 맞다
            sp = g[i] > 0.6 * lim
        elif d_ is None and p_ is False and _hangul(c) and _hangul(out[i - 1][0]):      # 붙여 읽은 자리: 흐려서 옅어진 획의 틈을 띄어쓰기로 보지 않는다('태 양 을', 1061)
            sp = g[i] > 2.2 * lim
        else:
            sp = g[i] > lim
        if words and not sp and i:
            w = words[-1]
            w["text"] += c
            w["w"] = max(w["w"], b - w["x"])
        else:
            words.append(dict(text=c, x=float(max(0.0, a)), w=float(b - a), conf=conf))
    y = [w for w in ws if "y" in w]
    for w in words:
        if y:
            w["y"], w["h"] = y[0]["y"], y[0].get("h", 0.0)
    return words, cand


def _at(text):
    return [i for i, c in enumerate(text) if c != " "]


def hold(fits, L):
    """문맥 검사가 읽기 모델이 또렷이 읽은 글자를 비슷한 다른 낱말로 바꾼 것(수산화 → 수선화, 지필 → 자필, 수직인 → 수적인)을 되돌린다"""
    n = 0
    for f in fits:
        cand, r = getattr(f, "cand", None), getattr(f, "result", None)
        if not cand or r is None:
            continue
        now, ref = f.text.replace(" ", ""), "".join(c[0] for c in cand)
        if now == ref:
            continue
        pos, t, back, put = _at(f.text), list(f.text), [], []
        for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, now, ref, False).get_opcodes():
            if tag == "replace" and i2 - i1 == j2 - j1:
                for i, j in zip(range(i1, i2), range(j1, j2)):
                    if _hangul(ref[j]) and _hangul(now[i]) and cand[j][1] >= 0.9:
                        t[pos[i]] = ref[j]
                        back.append((now[i], ref[j]))
                        put.append(j)
        if not back:
            continue
        old = f.text
        f.set_words("".join(t).split(" "))
        rr = f.refit(r["face"], r["s"], r["d"])
        sure = min(c[1] for c in cand) >= 0.985 or min(cand[j][1] for j in put) >= 0.985            # 두 글자 낱말은 한 획 차이로도 점수가 크게 갈린다('동사'를 '농사'로)
        if rr is None or rr["score"] < r["score"] - (0.04 * min(2.5, max(1.0, 5 / len(now))) if sure else 0.04):
            f.set_words(old.split(" "))
            continue
        f.result = rr
        n += len(back)
    return n


LOOKS = ["0φθΦoO", "8δ6Sσ", "7ㄱ", "lI|1", "xX×χ", "uμ", "aα", "Bβ", "wω", "pρ", "-−–~∼", ".·"]


def symbols(fits):
    """확신이 낮은 숫자·로마자·기호를 순위 안의 글자와 닮은 글자로 그려 보고 잉크가 가장 잘 맞는 것으로 바꾼다(적위 8 → δ)"""
    n = 0
    for f in fits:
        cand, r = getattr(f, "cand", None), getattr(f, "result", None)
        if not cand or r is None or r["score"] < 0.6:
            continue
        done = 0
        for j, (c, p, al) in enumerate(cand):
            if _hangul(c) or c in CIRC or p >= 0.97 or done >= 4:
                continue
            now = f.text.replace(" ", "")
            ref = "".join(z[0] for z in cand)
            if now != ref:
                break
            opt = [a for a, q in al[:5] if a != c and q > 0.01 and not _hangul(a) and a not in CIRC and a.lower() != c.lower()]      # W·w는 모양으로 못 가린다
            for s in LOOKS:
                if c in s:
                    opt += [a for a in s if a != c and a not in opt]
            old, k, best = f.text, _at(f.text)[j], None
            if c.isascii() and c.isalpha() and (re.match("[a-z]", old[k + 1:k + 2]) or re.match("[a-zA-Z]", old[max(0, k - 1):k])):
                opt = [a for a in opt if a.isascii() and a.isalpha()]      # 영어 낱말의 글자는 글자끼리만('She' → '8he')
            if not opt:
                continue
            done += 1
            for a in opt[:7]:
                if not r["face"].supports(a):
                    continue
                f.set_words((old[:k] + a + old[k + 1:]).split(" "))
                rr = f.refit(r["face"], r["s"], r["d"])
                if rr is not None and rr["score"] > (best[0] if best else r["score"] + 0.004):
                    best = (rr["score"], a, rr)
            if best:
                f.set_words((old[:k] + best[1] + old[k + 1:]).split(" "))
                f.result = r = best[2]
                cand[j] = (best[1], 0.9, al)
                n += 1
            else:
                f.set_words(old.split(" "))
    return n


HANC = "㉠㉡㉢㉣"
_IN = {"㉠": "ㄱ", "㉡": "ㄴ", "㉢": "ㄷ", "㉣": "ㄹ"}
_SUS = re.compile(r"(?<![가-힣A-Za-z0-9.])[0-9OoQCGD@©®ㄱㄴㄷㅇ](?=(?:[과와의은는이가을를에로,~]|\s|$))(?!\s*[.)])")


def rings(m):
    """줄 그림에서 속에 글자가 든 동그라미들의 [왼쪽 x, 오른쪽 x] — 겉은 원이고 크기가 줄 높이만 하고 속에 잉크가 더 있다"""
    H = m.shape[0]
    q = (m > 0).astype(np.uint8)
    q = np.pad(q, 2)
    cn, hi = cv2.findContours(q, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    out = []
    for i, c in enumerate(cn):
        if hi[0][i][3] >= 0:
            continue
        x, y, w, h = cv2.boundingRect(c)
        if not (0.55 * H <= h and 0.8 <= w / h <= 1.25 and h >= 9):
            continue
        a = cv2.contourArea(c)
        if not 0.88 < a / (0.7854 * max(1, (w - 1) * (h - 1))) < 1.1:
            continue
        k = hi[0][i][2]                                       # 가장 큰 구멍이 원 넓이의 3분의 1은 돼야 테두리다
        holes = []
        while k >= 0:
            holes.append(cv2.contourArea(cn[k]))
            k = hi[0][k][0]
        yy, xx = np.ogrid[:h, :w]
        core = (xx - w / 2 + 0.5) ** 2 / (0.3 * w) ** 2 + (yy - h / 2 + 0.5) ** 2 / (0.3 * h) ** 2 <= 1
        ink = float(q[y:y + h, x:x + w][core].mean())
        if sum(holes) > 0.3 * a and 0.08 < ink < 0.75:
            out.append((x - 2, x + w - 2))
    return sorted(out)


def circled(fits):
    """줄 안의 ㉠·㉡을 6·ㄴ·0으로 읽은 것: 그 자리의 잉크가 속에 글자가 든 동그라미면 ㉠~㉣을 그려 보고 가장 잘 맞는 것으로"""
    n = 0
    for f in fits:
        r = getattr(f, "result", None)
        if r is None or r["score"] < 0.35 or not re.search("[가-힣]", f.text):
            continue
        at = [m.start() for m in _SUS.finditer(f.text)]
        if not at:
            continue
        # 가는 동그라미는 옅게 찍혀 끊어져 보인다 → 옅은 잉크까지 넣어 가며 찾는다
        ring = []
        for m_ in (f.mask, f.soft > 0.4, f.soft > 0.25, f.soft > 0.15):
            for g in rings(np.asarray(m_).astype(np.uint8)):
                if not any(abs(g[0] - q[0]) < 0.4 * f.H for q in ring):
                    ring.append(g)
        ring.sort()
        done = [i for i, c in enumerate(f.text) if c in CIRC or c in HANC or 0x24D0 <= ord(c) <= 0x24E9]
        # 동그라미가 줄의 어디쯤인지로 글자와 짝짓는다
        W, L = f.mask.shape[1], max(1, len(f.text))
        pos = {i: (i + 0.5) / L for i in range(L)}
        try:                                                  # 글자 폭이 저마다 달라('ㄱ. ㉠과') 고르게 나눈 자리로는 ㉡을 ㉠으로 여겼다(1061)
            pos.update({c[0]: (c[1] + c[2]) / 2 / W for c in f.cells(r)})
        except Exception:
            pass
        free = [g for g in ring if not any(abs((g[0] + g[1]) / 2 - pos[i] * W) < 0.45 * f.H for i in done)]
        near = [min(at, key=lambda i: abs((g[0] + g[1]) / 2 / W - pos[i])) for g in free]
        if not free or len(set(near)) != len(near) or any(abs((g[0] + g[1]) / 2 / W - pos[i]) > 0.12 for g, i in zip(free, near)):
            continue
        at = near
        seen = set()
        for i in at:
            old, best = f.text, None
            for c in HANC:
                if not r["face"].supports(c) or c in seen:
                    continue
                f.set_words((old[:i] + c + old[i + 1:]).split(" "))
                rr = max((q for q in (f.refit(r["face"], r["s"], r["d"]), f.fine(r["face"])) if q is not None), key=lambda q: q["score"], default=None)
                if rr is not None:                            # ㉡은 ㄴ보다 넓어서 폭도 다시 맞춰야 한다
                    v = rr["score"] + (0.02 if old[i] == _IN[c] else 0.0)
                    if best is None or v > best[0]:
                        best = (v, c, rr)
            if best and best[0] > r["score"] - 0.03:
                f.set_words((old[:i] + best[1] + old[i + 1:]).split(" "))
                f.result = r = best[2]
                seen.add(best[1])
                n += 1
            else:
                f.set_words(old.split(" "))
    # 그림 이름표: 쪽에 (가)가 있으면 홀로 선 (4)는 (나)다
    if any("(가)" in f.text for f in fits):
        for f in fits:
            r = getattr(f, "result", None)
            m = re.fullmatch(r"\(\s*([47L])\s*\)", f.text.strip())
            if r is None or not m:
                continue
            t = "(나)" if m.group(1) in "4L" else "(가)"
            if not r["face"].supports(t[1]) or m.group(1) == "7" and any(g.text.strip() == "(가)" for g in fits):
                continue
            twin = next((g.result for g in fits if g.text.strip() == "(가)" and getattr(g, "result", None)), r)      # 짝의 글꼴·크기로도
            n += _try(f, [(t, r["face"], r["s"], 0.0), (t, twin["face"], twin["s"], 0.0)], r, 0.12, free=True)
    return n


_DIG = {"6": "Sb", "5": "S", "0": "Oo", "1": "lI", "8": "B", "9": "g", "3": "B"}
_UNIT = re.compile(r"\d+(?:st|nd|rd|th|s|mm|cm|km|kg|mg|ml|mL|min|sec|hr|am|pm|px|nm|kcal|cal|mol|bit|h|m|g)$", re.I)


def latin(fits):
    """영어 낱말에 낀 숫자('6he flies' → 'She')를 닮은 글자로 그려 보고 잉크가 더 맞지 않아도 비슷하면 바꾼다: 그런 영어 낱말은 없다"""
    n = 0
    for f in fits:
        r = getattr(f, "result", None)
        if r is None or r["score"] < 0.6 or len(re.findall("[a-z]", f.text)) < 8:
            continue
        t = re.sub(r"(?<=[a-z])[′'’] ?s ?(?=[a-z]{3})", "’s ", f.text)      # insect′shead → insect’s head
        t = t if t == f.text or r["face"].supports("’") else t.replace("’", "'")
        if t != f.text and _try(f, [(t, r["face"], r["s"], d) for d in {r["d"], 0.0}], r, 0.06, free=True):
            r = f.result
            n += 1
        for m in list(re.finditer(r"(?<![\w.])[A-Za-z0-9]+(?![\w])", f.text)):
            w = m.group()
            q = re.fullmatch(r"([0-9])([a-z]{2,})|([A-Za-z]?[a-z]+)([0-9])([a-z]+)", w)
            if not q or _UNIT.match(w):
                continue
            k = m.start() + (0 if q.group(1) else len(q.group(3)))
            old, best = f.text, None
            for c in _DIG.get(old[k], ""):
                if not r["face"].supports(c):
                    continue
                f.set_words((old[:k] + c + old[k + 1:]).split(" "))
                rr = f.refit(r["face"], r["s"], r["d"])
                if rr is not None and (best is None or rr["score"] > best[0]):
                    best = (rr["score"], c, rr)
            if best and best[0] > r["score"] - 0.02:
                f.set_words((old[:k] + best[1] + old[k + 1:]).split(" "))
                f.result = r = best[2]
                n += 1
            else:
                f.set_words(old.split(" "))
    return n


def bars(f):
    """줄 그림에서 나란한 곧은 세로 막대 묶음(Ⅰ·Ⅱ·Ⅲ): [(왼쪽 x, 오른쪽 x, 막대 수, 바로 뒤가 짧은 가로줄(-)인가, 줄의 끝인가)]"""
    q = (np.asarray(f.soft) > 0.45).astype(np.uint8)
    H = q.shape[0]
    _, _, st, _ = cv2.connectedComponentsWithStats(q, 8)
    c = sorted((tuple(int(v) for v in s) for s in st[1:] if s[4] >= 0.004 * H * H), key=lambda s: s[0])
    out, i = [], 0

    def bar(s):
        return s[3] >= 0.45 * H and s[2] <= 0.36 * s[3] and s[4] >= 0.62 * s[2] * s[3]
    while i < len(c):
        if not bar(c[i]):
            i += 1
            continue
        k = i + 1
        while k < len(c) and bar(c[k]) and abs(c[k][3] / c[i][3] - 1) < 0.1 and abs(c[k][1] - c[i][1]) < 0.08 * H \
                and 0 < c[k][0] - c[k - 1][0] - c[k - 1][2] < 0.4 * c[i][3]:
            k += 1
        x1, h, top = c[k - 1][0] + c[k - 1][2], c[i][3], c[i][1]
        nx = c[k] if k < len(c) else None
        dash = nx is not None and nx[0] - x1 < 0.45 * h and nx[3] < 0.3 * h and 0.12 * h < nx[2] < 0.7 * h and 0.25 * h < nx[1] + nx[3] / 2 - top < 0.8 * h
        out.append((c[i][0], x1, k - i, dash, nx is None))
        i = k
    return out


_RTOK = r"(?:[ⅠⅡⅢⅣMmIVl|1!H] ?){1,5}"
_RFIG = re.compile(r"(?:^|(?<=[가-힣] )|(?<=[가-힣]))(" + _RTOK + r")(?=[-–−] ?\d)")
_REND = re.compile(r"(?<=[학어문사])\s?(" + _RTOK + r")$")


def numerals(fits):
    """'그림 Ⅲ-7', '수학 Ⅱ'의 로마 숫자는 세로 막대를 세어서 정한다(1061): 글꼴로 그려 견주면 Ⅲ보다 Ⅳ가 높게 나오기도 하고(1060의 Ⅳ-7)
    기기 OCR은 l·Ill·I1·!1로 읽었다"""
    n = 0
    for f in fits:
        r = getattr(f, "result", None)
        if r is None:
            continue
        for pat in (_RFIG, _REND):
            m = pat.search(f.text)
            if not m or not re.search("[^1 ]", m.group(1)):
                continue
            L, W = max(1, len(f.text)), f.soft.shape[1]
            at = (m.start(1) + m.end(1)) / 2 / L
            b = [q for q in bars(f) if q[2] <= 3 and (q[3] if pat is _RFIG else q[4] and q[2] >= 2) and abs((q[0] + q[1]) / 2 / W - at) < max(0.12, 2.5 / L)]
            if len(b) != 1:
                continue
            a = "ⅠⅡⅢ"[b[0][2] - 1]
            if m.group(1).strip() == a:
                continue
            old, best = f.text, None
            head = old[:m.start(1)].rstrip() + " " if pat is _REND else old[:m.start(1)]
            if not r["face"].supports(a):                    # 글꼴에 Ⅲ이 없으면 대문자 I로: 그 줄만 다른 글꼴이 되지 않게
                a = "I" * b[0][2]
            f.set_words((head + a + old[m.end(1):]).split(" "))
            for rr in (f.refit(r["face"], r["s"], r["d"]), f.fine(r["face"])):
                if rr is not None and (best is None or rr["score"] > best["score"]):
                    best = rr
            if best is not None and best["score"] > r["score"] - 0.2:
                f.result = best
                n += 1
            else:
                f.set_words(old.split(" "))
            break
    return n


_CASE = "cCkKoOpPsSvVwWxXzZ"


def cases(fits):
    """한글 사이에 홀로 선 로마자의 대·소문자(X에서 → x에서)는 높이로 정한다: 그 글꼴의 X와 x 가운데 스캔의 높이에 가까운 쪽"""
    n = 0
    for f in fits:
        r = getattr(f, "result", None)
        if r is None or r["score"] < 0.55 or not re.search("[가-힣]", f.text):
            continue
        at = [m.start() for m in re.finditer(r"(?<![A-Za-z0-9'^_=+×/])[" + _CASE + r"](?![A-Za-z0-9'^_=+×/(])", f.text)]
        if not at:
            continue
        cell = {j: (a, b) for j, a, b, *_ in f.cells(r)}
        for j in at[:6]:
            c = f.text[j]
            if j not in cell or not (r["face"].supports(c.upper()) and r["face"].supports(c.lower())):
                continue
            a, b = cell[j]
            a, b = max(0, int(a)), min(f.soft.shape[1], int(math.ceil(b)))
            if b - a < 5:
                continue
            _, _, st, _ = cv2.connectedComponentsWithStats((f.soft > 0.25).astype(np.uint8), 8)
            q = 0.25 * (b - a)                                 # 가는 빗금은 끊겨 여러 조각이다 → 칸 가운데에 걸친 조각을 모두 합쳐 잰다
            hit = [s for s in st[1:] if s[0] < b - q and s[0] + s[2] > a + q and s[4] > 3]
            if not hit:
                continue
            wide = max(s[0] + s[2] for s in hit) - min(s[0] for s in hit)
            h = float(max(s[1] + s[3] for s in hit) - min(s[1] for s in hit))
            ink = {}
            for ch in (c.upper(), c.lower()):
                box = r["face"].pil(200).getbbox(ch)
                ink[ch] = (box[3] - box[1]) * r["size"] / 200
            up, lo = ink[c.upper()], ink[c.lower()]
            if up - lo < 4 or not 0.8 * lo < h < 1.2 * up or wide > 1.4 * up:
                continue
            k = (h - 1 - lo) / (up - lo)                       # 1쯤은 번진 테두리
            t = c.upper() if k > 0.65 else c.lower() if k < 0.35 else c
            if t != c:
                old = f.text
                f.set_words((old[:j] + t + old[j + 1:]).split(" "))
                rr = max((q for q in (f.refit(r["face"], r["s"], r["d"]), f.fine(r["face"])) if q is not None), key=lambda q: q["score"], default=None)
                if rr is None or rr["score"] < r["score"] - 0.05:
                    f.set_words(old.split(" "))
                    continue
                f.result = r = rr
                n += 1
    return n


_ROMAN = re.compile(r"(?<=[가-힣] )(?=[ 1]{0,3}[MmIl|])(?:M ?[Il1|]?|m[Il1|]|[Il1|]{2,3})(?= ?-\d)")


def romans(fits):
    """'그림 Ⅲ-7'의 로마 숫자를 M·MI·II·ml로 읽은 것: Ⅱ·Ⅲ·Ⅳ를 그려 보고 잉크가 가장 잘 맞는 것으로"""
    n = 0
    for f in fits:
        r = getattr(f, "result", None)
        m = _ROMAN.search(f.text) if r is not None else None
        if not m:
            continue
        old, best = f.text, None
        for a in ("Ⅱ", "Ⅲ", "Ⅳ", "II", "III", "IV"):
            if not all(r["face"].supports(c) for c in a):
                continue
            f.set_words((old[:m.start()] + a + old[m.end():]).split(" "))
            rr = f.fine(r["face"])
            if rr is not None and (best is None or rr["score"] > best[0]):
                best = (rr["score"], a, rr)
        if best and best[0] > r["score"] - 0.005:
            a = {"II": "Ⅱ", "III": "Ⅲ", "IV": "Ⅳ"}.get(best[1], best[1])
            f.set_words((old[:m.start()] + (a if r["face"].supports(a) else best[1]) + old[m.end():]).split(" "))
            f.result = f.fine(r["face"]) or best[2]
            n += 1
        else:
            f.set_words(old.split(" "))
    return n


def trims(p, comps, cmap, u):
    """그림 속 이름표에 별자리 선·축·고리가 딸려 온 줄(M57, 데네브): 글자만 한 조각들만 남긴 줄 후보들. p의 사본을 돌려준다"""
    ids = np.asarray(p["ids"], np.int64)
    if not 3 <= len(ids) <= 40:
        return []
    b = comps[ids]
    big = b[:, 4] >= 9 * u
    if big.sum() < 2:
        return []
    out, seen = [], set()
    for h in sorted({int(np.median(b[big, 4])), int(np.percentile(b[big, 4], 25))}):
        ok = (np.maximum(b[:, 3], b[:, 4]) <= 1.7 * h) & (b[:, 4] <= 1.45 * h)
        q = ids[ok][np.argsort(b[ok, 1])]
        # 옆으로 가까이 이어지고 높이가 겹치는 조각끼리 묶는다
        runs = []
        for i in q:
            x, y, w, t = comps[i, 1:5]
            for r in runs:
                if x - r[2] < 0.75 * h and min(y + t, r[3]) - max(y, r[1]) > 0.3 * min(t, r[3] - r[1]) and max(y + t, r[3]) - min(y, r[1]) < 1.6 * h:
                    r[0].append(i)
                    r[1], r[2], r[3] = min(r[1], y), max(r[2], x + w), max(r[3], y + t)
                    break
            else:
                runs.append([[i], y, x + w, y + t])
        for r in runs:
            k = np.array(r[0], np.int64)
            key = tuple(sorted(k.tolist()))
            if len(k) < 2 or len(k) == len(ids) or key in seen:
                continue
            seen.add(key)
            x0, y0 = int(comps[k, 1].min()), int(comps[k, 2].min())
            x1, y1 = int((comps[k, 1] + comps[k, 3]).max()), int((comps[k, 2] + comps[k, 4]).max())
            if x1 - x0 < 1.2 * (y1 - y0) or y1 - y0 < 9:
                continue
            m = np.isin(cmap[y0:y1, x0:x1], k)
            a, c = y0 - p["box"][1], x0 - p["box"][0]
            near = cv2.dilate(m.astype(np.uint8), np.ones((5, 5), np.uint8))
            z = dict(p, ids=k, box=(x0, y0, x1, y1), mask=m)
            for f in ("soft", "ocr_img"):
                z[f] = (p[f][a:a + y1 - y0, c:c + x1 - x0] * near).astype(np.float32)
            if z["soft"].shape == m.shape:
                out.append(z)
    return out


def _try(f, cands, r, least, free=False):
    """줄의 글을 cands로 바꿔 그려 보고 가장 잘 맞는 것으로. least: 지금 점수보다 이만큼은 낮아도 된다. 바꿨으면 True"""
    old, best = f.text, None
    for c, face, s, d in cands:
        if not all(face.supports(ch) for ch in c if ch != " "):
            continue
        f.set_words(c.split(" "))
        for rr in (f.refit(face, s, d), f.fine(face) if free else None):       # free: 글자 수가 달라져 크기도 다시 재야 할 때
            if rr is not None and (best is None or rr["score"] > best[0]):
                best = (rr["score"], c, rr)
    if best and best[0] > r["score"] - least:
        f.set_words(best[1].split(" "))
        f.result = best[2]
        return best[1] != old or best[2]["face"] is not r["face"] or abs(best[2]["s"] / r["s"] - 1) > 0.02
    f.set_words(old.split(" "))
    return False


_CH = re.compile(r"([①-⑤])\s*([-−–]?\s?\d{1,3})?")
_QN = re.compile(r"(\d{1,2})\s?\.")


def choices(fits):
    """되풀이되는 번호는 한 글꼴·한 크기·한 높이로(사용자: "동일 내지 유사한 개체일 경우 같은 크기", "1 2 3 4 5 더 뒤죽박죽"):
    짧은 보기(① 1  ② 2 …)끼리, 문제 번호(1.  2. …)끼리. 사이의 빈칸을 놓치고 읽은 것은 글자를 크게 부풀려 맞춰 하나만 컸다"""
    return _same(fits, _CH, 5) + _same(fits, _QN, 3)


def _same(fits, pat, least_n):
    G = [(f, pat.fullmatch(f.text.strip())) for f in fits if getattr(f, "result", None)]
    G = [(f, m) for f, m in G if m]
    if len(G) < least_n:
        return 0
    if pat is _QN:                                        # 문제 번호는 왼쪽 끝이 맞는 것들만(단마다)
        G = [(f, m) for f, m in G if sum(abs(g.x0 - f.x0) < 0.8 * g.H for g, _ in G) >= 2]
        if len(G) < least_n:
            return 0
    # 글꼴은 점수를 모아 가장 많은 것, 크기는 그 글꼴로 맞춘 것들의 가운데 값(튄 크기는 빼고)
    H0 = float(np.median([f.result["size"] for f, _ in G]))
    vote = {}
    for f, _ in G:
        r = f.result
        if abs(r["size"] / H0 - 1) < 0.15:
            v = vote.setdefault(id(r["face"]), [0.0, []])
            v[0] += max(0.02, r["score"] - 0.6)
            v[1].append(r)
    if not vote:
        return 0
    top = max(vote.values(), key=lambda v: v[0])
    if len(top[1]) < 2:
        return 0
    face, s, n = top[1][0]["face"], float(np.median([r["s"] for r in top[1]])), 0
    ds = sorted({round(q["d"], 2) for q in top[1]})[:3]
    done = []
    for f, m in G:
        r = f.result
        if r["face"] is not face or abs(r["s"] / s - 1) > 0.01:
            a, b = m.group(1), re.sub(r"[−–]\s?|-\s", "-", m.group(2) or "") if pat is _CH else ""
            c = [a + "."] if pat is _QN else [a + " " + b, a + b] if b else [a]
            n += _try(f, [(t, face, s, d) for t in c for d in ds], r, 0.14 if r["score"] < 0.8 or abs(r["s"] / s - 1) > 0.1 else 0.1)
        if f.result["face"] is face and abs(f.result["s"] / s - 1) < 0.01:
            done.append(f)
    # 나란한 것은 한 높이로
    done.sort(key=lambda f: f.result["y"])
    k = 0
    while k < len(done):
        e = k + 1
        while e < len(done) and done[e].result["y"] - done[k].result["y"] < 0.25 * done[k].H:
            e += 1
        if e - k > 1:
            y = float(np.median([f.result["y"] for f in done[k:e]]))
            for f in done[k:e]:
                f.result = dict(f.result, y=y)
        k = e
    return n


def exam(fits):
    """시험지에서 정해진 꼴을 잘못 읽은 것: '13점]' → '[3점]', 식 뒤의 '0|' → '의', 보기의 '1.'·'L.' → 'ㄱ.'·'ㄴ.', '7,L,C' → 'ㄱ, ㄴ, ㄷ',
    상자 테두리를 '|'로 읽은 것. 늘 그려 보고 잉크가 맞을 때만 바꾼다"""
    n = 0
    ok = [f for f in fits if getattr(f, "result", None)]
    dots = [f for f in ok if re.match(r"[ㄴㄷ]\s?\.", f.text)]
    for f in ok:
        t, r, new, least = f.text, f.result, [], 0.04
        if re.search(r"(^|\s)[1lI|](\d\s?점\s?\])", t) and not re.search(r"\[\s?1?\d\s?점", t):
            new.append(re.sub(r"(^|\s)[1lI|](\d\s?점\s?\])", r"\1[\2", t))
        if re.search(r"(^|[0-9A-Za-z)])\s?[0Oo으]\s?[|l](?=\s|$)", t):
            new.append(re.sub(r"(^|[0-9A-Za-z)])\s?[0Oo으]\s?[|l](?=\s|$)", r"\1의", t))
        m = re.fullmatch(r"([①-⑤]\s?)[7ㄱ1]\s?,\s?[LlㄴI]\s?(?:,\s?[Ccㄷ])?", t)
        if m:
            least = 0.2                                   # 이 꼴로 찍힌 글은 자모뿐이다
            new += [m.group(1) + q for q in (("ㄱ, ㄴ, ㄷ", "ㄱ,ㄴ,ㄷ") if t.count(",") > 1 else ("ㄱ, ㄴ", "ㄱ,ㄴ"))]
        m = re.match(r"[71lIL|]\s?\.", t)
        if m and any(abs(g.x0 - f.x0) < 0.6 * g.H and g.y0 > f.y0 for g in dots):
            least = 0.2                                   # 아래에 ㄴ.·ㄷ.이 나란히 있다
            new += [q + t[m.end():] for q in ("ㄱ.", "ㄴ.")]
        if "()" in t and re.search(r"[가-힣]\s?\(\)", t):      # '제1학년 (   )반': 빈칸을 놓치고 괄호를 붙여 읽었다
            new += [t.replace("()", "(" + " " * k + ")") for k in range(1, 8)]
        if t.count("(") > t.count(")") and re.search(r"\([^()]*[}\]]", t) and "{" not in t and "[" not in t:
            least = 0.12                                  # 연 괄호와 같은 꼴로 닫는다: '(1}' → '(1)'
            new.append(re.sub(r"(\([^()]*)[}\]]", r"\1)", t))
        if re.search(r"\[\s?1?\d\s?점\s?[|1lI)}]?$", t):
            least = 0.12                                  # '[4점' → '[4점]'
            new.append(re.sub(r"\s?[|1lI)}]?$", "", t) + "]")
        if re.search(r"[가-힣0-9]\s?\|$", t) and len(t) <= 9:
            new.append(re.sub(r"\s?\|$", "", t))
        m = re.search(r"(?<=학)\s?[ⅢⅡⅠIl1|]{1,4}$", t)
        if m and t[m.start():].strip() not in ("Ⅱ", "Ⅰ"):
            least = 0.15
            new += [t[:m.start()] + q for q in ("Ⅱ", " Ⅱ", "II", " II")]
        if new:
            n += _try(f, [(q, r["face"], r["s"], d) for q in new for d in {r["d"], 0.0}], r, least, free=True)
    return n


def sequence(fits):
    """①②③④⑤는 차례대로 온다: 위에 ②, 아래에 ④가 나란한데 그 사이 줄이 '3°똑바로'로 시작하면 그 줄은 ③이다. 그려 보고 바꾼다"""
    ok = sorted((f for f in fits if getattr(f, "result", None)), key=lambda f: f.y0)
    mark = lambda f: CIRC.index(f.text.strip()[0]) + 1 if f.text.strip()[:1] in CIRC[:5] and f.text.strip() else 0
    n = 0
    for f in ok:
        t = f.text.strip()
        m = re.match(r"([^\s가-힣①-⑳]{1,3}?)\s?(?=[가-힣A-Z(\-−])", t)
        if not m or len(t) < m.end() + 2 or re.match(r"[(\[<\-−]", t):
            continue
        near = [g for g in ok if g is not f and mark(g) and abs(g.x0 - f.x0) < 0.7 * max(g.H, f.H) and abs(g.y0 - f.y0) < 6 * f.H]
        up, dn = [g for g in near if g.y0 < f.y0], [g for g in near if g.y0 > f.y0]
        a, b = mark(up[-1]) if up else 0, mark(dn[0]) if dn else 0
        k = a + 1 if a and (b == a + 2 or a == 4 and not b) else 1 if b == 2 and not a else 0
        if not k:
            continue
        r = f.result
        n += _try(f, [(CIRC[k - 1] + q + t[m.end():].strip(), r["face"], r["s"], d) for q in (" ", "") for d in {r["d"], 0.0}], r, 0.2, free=True)
    return n


_BOGI = re.compile(r"(그|[ㄱㄴㄷㄹ7LCcEeTt]|\[|=)(\s?[.,]\s?|\s+)(?=\S)")


def bogi(fits):
    """<보기>의 ㄱ. ㄴ. ㄷ.도 차례대로 온다: ㄴ. 바로 위의 '그 '나 '7.'은 ㄱ., ㄴ. 아래에 또 나온 'ㄴ.'은 ㄷ.이다(1061)"""
    ok = sorted((f for f in fits if getattr(f, "result", None)), key=lambda f: f.y0)
    H = [(f, m) for f, m in ((f, _BOGI.match(f.text)) for f in ok) if m and len(f.text) > m.end() + 2 and re.search("[가-힣]", f.text)]
    real = lambda q: q is not None and q[1].group(1) in "ㄱㄴㄷㄹ" and "." in q[1].group(2)
    n = 0
    for k, (f, m) in enumerate(H):
        col = [q for q in H if q[0] is not f and abs(q[0].x0 - f.x0) < 0.7 * max(q[0].H, f.H)]
        up = next((q for q in reversed(col) if 0 < f.y0 - q[0].y0 < 5.5 * f.H), None)
        dn = next((q for q in col if 0 < q[0].y0 - f.y0 < 5.5 * f.H), None)
        a, b, c = up[1].group(1) if real(up) else "", dn[1].group(1) if real(dn) else "", m.group(1)
        want = "ㄱ" if b == "ㄴ" and not a and c in "그7TtㄴL" else "ㄴ" if a == "ㄱ" and c in "LlCㄷㄱ" and b in ("ㄷ", "") and c != "ㄷ" else \
            "ㄷ" if a == "ㄴ" and c in "ㄴLCcEe[=" and b in ("ㄹ", "") else ""
        if not want or want == c and "." in m.group(2):
            continue
        r = f.result
        if _try(f, [(want + s + f.text[m.end():], r["face"], r["s"], d) for s in (". ", ".") for d in {r["d"], 0.0}], r, 0.12, free=True):
            H[k] = (f, _BOGI.match(f.text) or m)
            n += 1
    return n


_SHORT = set("""a i an am as at be by do go he if in is it me my no of oh ok on or so to up us we act add age ago air all and any are arm art ask
bad bag bar bat bed bee big bit box boy bus but buy can car cat cry cup cut day did die dog dry due ear eat egg end eye far few fit fix fly for fox
fun gas get god got gun guy had has hat her hey him his hit hot how ice ill its job key kid law lay led leg let lie lot low man map may men met mix
mom mud net new nor not now nut odd off oil old one our out own pay pen per pet pie pig put ran raw red rid row run sad sat saw say sea see set sex
she sir sit six sky son sun tax tea ten the tie tip too top toy try two use van via war was way web wet who why win won yes yet you""".split())


def gaps(fits):
    """영어 줄에서 낱말 가운데가 띄어진 것('fl ies', 'flow ers'): 짧은 쪽이 낱말이 아니면 붙여서 그려 보고 더 잘 맞으면 붙인다"""
    n = 0
    for f in fits:
        r = getattr(f, "result", None)
        if r is None or r["score"] < 0.5 or len(re.findall("[a-z]", f.text)) < 12:
            continue
        for _ in range(3):
            w = f.text.split(" ")
            at = [j for j in range(len(w) - 1) if re.fullmatch("[A-Za-z]?[a-z]+", w[j]) and re.fullmatch(r"[a-z]+[.,;:?!]?", w[j + 1])
                  and any(len(q) <= 3 and q.lower() not in _SHORT for q in (w[j], w[j + 1].rstrip(".,;:?!")))]
            hit = False
            for j in at:
                t = " ".join(w[:j] + [w[j] + w[j + 1]] + w[j + 2:])
                if _try(f, [(t, r["face"], r["s"], d) for d in {r["d"], 0.0}], r, 0.0, free=True):
                    r, hit = f.result, True
                    n += 1
                    break
            if not hit:
                break
    return n


_ECHO = {"①": "1Il|", "②": "2Zz", "③": "3", "④": "4", "⑤": "5Ss"}


def heads(fits, nums):
    """줄 맨 앞의 ①②③: 스캔의 그 자리에 동그라미가 없으면 뺀다(따로 떼어 둔 색 번호가 두 번 나오거나, 이어지는 줄에 ①이 붙었다).
    '⑤ S Y는'처럼 번호를 두 번 읽은 것과 '1~④'처럼 한쪽 동그라미를 놓친 것도 고친다(사용자: "1 2 3 4 5 더 뒤죽박죽")"""
    n = 0
    for f in fits:
        r = getattr(f, "result", None)
        if r is None:
            continue
        m = re.match(r"([①-⑳])\s*(?=\S)", f.text)
        if m and len(f.text) >= m.end() + 2:
            H = f.H
            has = any(g[0] < 0.9 * H for th in (None, 0.4, 0.25, 0.15)
                      for g in rings((f.mask if th is None else f.soft > th).astype(np.uint8)))
            twin = any(abs(q["y"] - (f.y0 + 0.8 * H)) < 0.6 * H and -0.3 * H < f.x0 - q["x"] < 4 * H for q in nums)
            if not has and (twin or r["score"] < 0.75):
                n += _try(f, [(f.text[m.end():], r["face"], r["s"], d) for d in {r["d"], 0.0}], r, 0.1 if twin else 0.0, free=True)
                r = f.result
        m = re.match(r"([①-⑤])\s*(\S)\s+(?=\S)", f.text) or re.match(r"([①-⑤])\s*(\d)(?=[가-힣])", f.text)      # '③ 3똑바로'
        if m and (m.group(2) in _ECHO[m.group(1)] or m.group(2) == "3" and r["score"] < 0.9) and len(f.text) > m.end() + 3:
            t = f.text[m.end():]
            n += _try(f, [(m.group(1) + " " + t, r["face"], r["s"], d) for d in {r["d"], 0.0}], r, 0.03, free=True)
            r = f.result
        t = re.sub(r"(?<![\w])([1-9])(?=\s?[~∼-]\s?[①-⑨])", lambda q: CIRC[int(q.group(1)) - 1], f.text)
        t = re.sub(r"(?<=[①-⑨][~∼])([1-9])(?!\d)", lambda q: CIRC[int(q.group(1)) - 1], t)      # '-'는 뺀다: 선지 '② -1'이 '②-①'이 됐다(1061)
        if t != f.text:
            n += _try(f, [(t, r["face"], r["s"], r["d"])], r, 0.03, free=True)
    return n


def number_faces(nums, texts, S):
    """따로 떼어 읽은 번호(①②③)의 글꼴을 옆 줄의 글꼴로: 모양만 보고 고르면 붓글씨나 굵은 글꼴이 붙었다. 동그라미 크기는 그대로"""
    near = []
    for q in nums:
        cy = q["y"] - 0.35 * q["size"]
        c = [el for el in texts if el is not q and el.get("fit") is not None and el["fit"].y0 - 4 <= cy <= el["fit"].y0 + el["fit"].H + 4
             and 0 < el["fit"].x0 - q["x"] < 4 * q["size"]]
        if c:
            near.append(min(c, key=lambda el: el["fit"].x0))
    vote = {}
    for el in near:
        if all(el["face"].supports(ch) for q in nums for ch in q["text"]):
            vote.setdefault(id(el["face"]), [0, el["face"]])[0] += 1
    if not vote:
        return 0
    face = max(vote.values(), key=lambda v: v[0])[1]

    def box(fc, ch):
        arr, off = S.render_ref(fc, ch)[:2]
        return off[0], off[1], off[0] + arr.shape[1], off[1] + arr.shape[0]
    n = 0
    for q in nums:
        if q["face"] is face:
            continue
        a, b = box(q["face"], q["text"]), box(face, q["text"])
        if a[3] - a[1] < 20 or b[3] - b[1] < 20:
            continue
        k = (a[3] - a[1]) / (b[3] - b[1])
        z = q["size"]
        q["x"] += (a[0] - b[0] * k) * z / S.REF
        q["y"] += (a[3] - b[3] * k) * z / S.REF
        q["size"], q["face"] = z * k, face
        n += 1
    return n


def _cut(f, a, b, t):
    """줄 그림의 a~b 토막만의 LineFit(줄이 갖던 것을 물려받는다)"""
    import salvage
    g = salvage._child(f, a, b, t.split(" "))
    if g is not None:
        xa, xb, ya, yb = g.cut
        for k, v in f.__dict__.items():
            if k not in g.__dict__:
                g.__dict__[k] = v
        if getattr(f, "mask", None) is not None:
            g.mask = f.mask[ya:yb, xa:xb]
    return g


def _put(e, f, r, t=None):
    if t is not None:
        e["text"] = t
    f.result = r
    e.update(fit=f, face=r["face"], size=r["size"], x=r["x"], y=r["y"], wsp=r["wsp"], score=r["score"])


def _tone(e):
    """(무채색인가, 검정인가)"""
    b = np.asarray(e["bgr"], int)
    return int(b.max() - b.min()) < 18, int(b.max()) < 60


def inks(texts, maths=()):
    """인쇄가 옅게 나온 자리는 몇 줄만 회색이 된다(토너가 모자라 오른쪽이 흐린 시험지의 '(단, …)', ②③④⑤). 뜻이 있는 회색은
    글꼴이나 크기도 다르다(줄 번호·부제목·그림 이름표) → 본문과 글꼴·크기가 같으면 본문의 검정으로, 같은 표·같은 줄도 마찬가지로. 바꾼 수"""
    import edit
    T = [e for e in texts if not e.get("_rev") and _tone(e)[0] and int(np.asarray(e["bgr"], int).max()) < 215]
    dark, gray = [e for e in T if _tone(e)[1]], [e for e in T if not _tone(e)[1]]
    n, black = 0, np.array([0, 0, 0], np.uint8)
    size = lambda L: sum(len(e["text"]) for e in L)

    def ink(e):
        nonlocal n
        e["bgr"] = black.copy()
        dark.append(e)
        n += 1
    gray = [e for e in gray if not e.get("_pale")]
    for e in list(gray):
        like = lambda q: q["face"] is e["face"] and abs(q["size"] / e["size"] - 1) < 0.07
        K = [q for q in dark if like(q)]
        G = [q for q in gray if like(q)]
        k = e.get("kin")
        mine = lambda q: isinstance(q.get("kin"), tuple) and q["kin"][:2] == k[:2]
        cell = isinstance(k, tuple) and [q for q in K if mine(q)]
        if isinstance(k, tuple):                          # 성도처럼 회색 이름이 여럿인 표는 뜻이 있는 회색이다
            some = sum(mine(q) for q in gray) <= 0.25 * sum(mine(q) for q in dark)
        else:
            some = True
        if some and (size(K) >= 60 and size(G) < 0.5 * size(K) or cell and len(cell) >= 3 and size(cell) >= 2 * size(G)):
            ink(e)
    for _ in range(3):                                    # 한 줄의 토막은 같은 잉크다
        for e in gray:
            if _tone(e)[1]:
                continue
            x0, x1 = e["x"], edit._right(e)
            if any(abs(q["y"] - e["y"]) < 0.35 * e["size"] and abs(q["size"] / e["size"] - 1) < 0.15
                   and max(q["x"] - x1, x0 - edit._right(q)) < (1.2 if len(q["text"]) >= 2 else 0.6) * e["size"] for q in dark):
                ink(e)
    return n


def minus(texts):
    """수식의 빼기표(−)는 하이픈보다 길다. 하이픈·물결로 읽힌 '① -2', '② ~1'을 −로도 그려 보고 더 맞으면 바꾼다"""
    n = 0
    for e in texts:
        f = e.get("fit")
        if f is None or f.result is None or f.text != e["text"] or e.get("wrap"):
            continue
        t = re.sub(r"(^|[①-⑳]\s?|[=(<>+,]\s?)[-–~](?=\s?\d)", "\\1−", e["text"])
        if t == e["text"] or not e["face"].supports("−"):
            continue
        old, r0 = list(f.words), f.fine(e["face"])
        f.set_words(t.split(" "))
        r = f.fine(e["face"])
        if r is not None and r["score"] >= (r0 or f.result)["score"] + 0.01 and abs(r["size"] / e["size"] - 1) < 0.3:
            _put(e, f, r, t)
            n += 1
        else:
            f.set_words(old)
    return n


def leads(texts):
    """'1.', '2.'는 굵은 번호로 따로 섰는데 '3. 다음은 …'은 번호가 줄에 붙어 본문 글꼴이 됐다 → 떼어서 같은 번호 글꼴로"""
    import edit
    n = 0
    lone = [e for e in texts if re.fullmatch(r"\d{1,2}[.,]", e["text"].strip())]
    for e in lone:                                        # 번호 뒤의 점을 쉼표로 읽은 것('4,'): 위아래에 '3.', '5.'가 나란히 섰으면 점이다(1061)
        if e["text"].strip()[-1] == "," and sum(q["text"].strip()[-1] == "." and abs(edit._right(q) - edit._right(e)) < 0.6 * e["size"] for q in lone) >= 2:
            e["text"] = e["text"].strip()[:-1] + "."
            n += 1
    no = [e for e in texts if re.fullmatch(r"\d{1,2}\.", e["text"].strip()) and e.get("fit") is not None and e["fit"].result is not None]
    if len(no) >= 3:                                      # 따로 선 번호끼리 먼저 한 글꼴로(합쳐서 가장 잘 맞는 것)
        best = None
        for fc in {id(e["face"]): e["face"] for e in no}.values():
            R = [e["fit"].fine(fc) for e in no]
            if all(R):
                size = float(np.median([r["size"] for r in R]))
                v = sum(r["score"] - 0.5 * e["fit"].mass_off(r) - (0.2 if abs(r["size"] / size - 1) > 0.15 else 0) for e, r in zip(no, R))
                if best is None or v > best[0]:
                    best = (v, fc, R, size)
        if best:
            for e, r in zip(no, best[2]):
                if e["face"] is not best[1] and r["score"] > e["score"] - 0.1 and abs(r["size"] / best[3] - 1) < 0.15:
                    _put(e, e["fit"], r)
                    n += 1
    used = {int(re.match(r"\d+", e["text"]).group()) for e in no}
    for e in list(texts):
        f, m = e.get("fit"), re.match(r"(\d{1,2}\.)\s*(?=[가-힣A-Z])", e["text"])
        if not m or f is None or f.result is None or len(e["text"]) < m.end() + 2:
            continue
        P = [q for q in no if abs(q["x"] - e["x"]) < 0.6 * e["size"] or abs(edit._right(q) - edit.char_layout(e)[0][m.end(1) - 1][1]) < 0.5 * e["size"]]
        if len(P) < 2 and len(no) >= 3 and int(m.group(1)[:-1]) not in used:      # 이 단에는 따로 선 번호가 없다: 쪽 전체의 번호로 본다
            P = no
        use = {}
        for q in P:
            use[q["face"]] = use.get(q["face"], 0) + 1
        fc = max(use, key=use.get) if use else None
        if len(P) < 2 or use[fc] < 0.6 * len(P) or fc is e["face"]:
            continue
        right = max(edit._right(q) - q["x"] for q in P)
        ink = f.soft.max(0)
        a, b = int(0.6 * right), int(min(len(ink) - 1, right + 1.3 * e["size"]))
        gap, k = None, a
        while k < b:                                      # 번호 뒤의 빈틈: 번호 끝 근처에서 가장 넓은 것
            j = k
            while j < b and ink[j] < 0.12:
                j += 1
            if j - k >= 0.12 * e["size"] and (gap is None or j - k > gap[1] - gap[0]):
                gap = (k, j)
            k = max(j, k + 1)
        if gap is None:
            continue
        A, B = _cut(f, 0, gap[0], m.group(1)), _cut(f, gap[1], f.W, e["text"][m.end():])
        ra, rb = (A.fine(fc) if A else None), (B.fine(e["face"]) if B else None)
        size = sorted(q["size"] for q in P)[len(P) // 2]
        if ra is None or ra["score"] < 0.6 or abs(ra["size"] / size - 1) > 0.2:
            continue
        if rb is None or rb["score"] < e["score"] - 0.08:   # 뒷말만으로는 다시 맞추지 못했다(뒤에 수식이 붙은 '8. 그림과 …', 1061) → 글꼴·크기는 그대로, 시작을 빈틈 뒤로
            t = e["text"][m.end():]
            rb = dict(f.result, x=float(f.x0 + gap[1]) - 0.04 * e["size"])
            over = edit._right(e) - edit._right(dict(e, text=t, x=rb["x"]))
            if not t.count(" ") and abs(over) > 0.3 * e["size"] or t.count(" ") and abs(over / t.count(" ")) > 0.35 * e["size"]:
                continue
            rb["wsp"] = e.get("wsp", 0.0) + (over / t.count(" ") if t.count(" ") else 0.0)
            B = B or f
        q = dict(e)
        _put(q, A, ra, m.group(1))
        _put(e, B, rb, e["text"][m.end():])
        texts.insert(next(i for i, v in enumerate(texts) if v is e), q)
        n += 1
    return n


def lost_marks(texts, unread, W, H):
    """선지 번호 ①~⑤ 가운데 못 읽어 획으로 남은 것: 차례에서 무엇인지 알 수 있다(①과 ③ 사이, ③ 다음 줄의 ④) → 다른 번호와 같은 글꼴의 글자로"""
    import edit
    M = [dict(k=CIRC.index(e["text"][0]) + 1, e=e, x=edit.char_layout(e)[0][0], y=e["y"]) for e in texts if e["text"][:1] and e["text"][0] in CIRC[:5]]
    if len(M) < 4:
        return 0
    use = {}
    for m in M:
        use[m["e"]["face"]] = use.get(m["e"]["face"], 0) + 1
    face = max(use, key=use.get)
    s = float(np.median([m["e"]["size"] for m in M]))
    gb = face.pil(200).getbbox(CIRC[0], anchor="ls")
    gx0, gy0, gx1, gy1 = [v * s / 200 for v in gb]
    R = []
    for g in unread:
        if g["type"] != "group":
            continue
        B = [(q, edit.bbox(q, W, H)) for q in g["items"]]
        for q, b in B:
            w, h = b[2] - b[0], b[3] - b[1]
            if q["type"] != "path" or len(q["subpaths"]) < 2 or not (0.75 < w / (gx1 - gx0) < 1.3 and 0.75 < h / (gy1 - gy0) < 1.3 and 0.8 < w / h < 1.25):
                continue
            if any(abs(r["cx"] - (b[0] + b[2]) / 2) < 0.4 * s and abs(r["b"] - b[3]) < 0.4 * s for r in R):
                continue
            R.append(dict(k=0, g=g, b=b[3], cx=(b[0] + b[2]) / 2, x=((b[0] + b[2]) / 2 - s / 2, 0), y=b[3] - gy1,
                          it=[p for p, c in B if b[0] - 2 <= (c[0] + c[2]) / 2 <= b[2] + 2 and b[1] - 2 <= (c[1] + c[3]) / 2 <= b[3] + 2]))
    if not R:
        return 0
    A = M + R
    row = lambda m: sorted((q for q in A if abs(q["y"] - m["y"]) < 0.4 * s), key=lambda q: q["x"][0])

    def chain(m):
        """m과 한 줄에 이어 선 번호들(사이가 10글자 안쪽)"""
        L = row(m)
        i = next(i for i, q in enumerate(L) if q is m)
        a = b = i
        while a > 0 and L[a]["x"][0] - L[a - 1]["x"][0] < 10 * s and L[a]["k"] != 1:
            a -= 1
        while b + 1 < len(L) and L[b + 1]["x"][0] - L[b]["x"][0] < 10 * s and L[b + 1]["k"] != 1:
            b += 1
        return L[a:b + 1], i - a
    n = 0
    for _ in range(3):
        for r in R:
            if r["k"]:
                continue
            L, i = chain(r)
            kn = [(j, q["k"]) for j, q in enumerate(L) if q["k"]]
            c = {k - (j - i) for j, k in kn}
            if not kn:                                     # 윗줄의 번호에 이어진다
                up = [q for q in A if q["k"] and 0.8 * s < r["y"] - q["y"] < 2.6 * s and abs(q["x"][0] - L[0]["x"][0]) < s]
                if up:
                    Z = chain(max(up, key=lambda q: q["y"]))[0]
                    if Z[-1]["k"]:
                        c = {Z[-1]["k"] + 1 + i}
            if len(c) == 1 and 1 <= next(iter(c)) <= 5 and len(L) <= 5:
                r["k"] = next(iter(c))
    for r in R:
        if not r["k"]:
            continue
        near = [m["y"] for m in M if abs(m["y"] - r["y"]) < 0.2 * s]
        ref = min((m["e"] for m in M if m["e"]["face"] is face), key=lambda e: abs(e["y"] - r["y"]))
        e = {k: v for k, v in ref.items() if k not in ("id", "fit", "wrap", "px", "py")}
        e.update(text=CIRC[r["k"] - 1], face=face, size=s, x=r["cx"] - (gx0 + gx1) / 2, y=near[0] if near else r["y"], wsp=0.0, score=0.8, fit=None)
        texts.append(e)
        drop = {id(p) for p in r["it"]}
        r["g"]["items"] = [p for p in r["g"]["items"] if id(p) not in drop]
        n += 1
    unread[:] = [g for g in unread if g["type"] != "group" or g["items"]]
    return n


def corners(shapes, flat, u):
    """둥글다고 본 테두리의 모서리를 스캔에서 다시 본다: 각진 꼭짓점 자리에 잉크가 차 있으면 각진 상자다(시험지 머리 상자가 둥글게 나왔다)"""
    import cv2
    g = cv2.GaussianBlur(cv2.cvtColor(flat, cv2.COLOR_BGR2GRAY), (0, 0), 0.6 * u).astype(np.float32)
    n = 0
    for e in shapes:
        r = e.get("rx", 0) if e["type"] == "rect" and e.get("stroke") else 0
        if r <= 1 or e.get("_round") or min(e["w"], e["h"]) < 30 * u or r > 0.3 * min(e["w"], e["h"]):
            continue
        sw, sq = max(1.0, e.get("sw") or 1.0), []
        for sx, sy in ((1, 1), (-1, 1), (1, -1), (-1, -1)):
            cx, cy = e["x"] + (e["w"] if sx < 0 else 0), e["y"] + (e["h"] if sy < 0 else 0)
            t = np.arange(0, max(2.0, 0.4 * r), 0.5)      # 꼭짓점에서 두 변을 따라: 둥글면 여기가 비어 있다
            best = {}
            for kind, X, Y in (("sq", np.r_[t, 0 * t], np.r_[0 * t, t]), ("rd", r - r * np.cos(np.linspace(0.2, 1.37, 24)), r - r * np.sin(np.linspace(0.2, 1.37, 24)))):
                best[kind] = 255.0
                for dx in np.arange(-3, 3.1, 1) * u:
                    for dy in np.arange(-3, 3.1, 1) * u:
                        a, b = cx + sx * (X + dx), cy + sy * (Y + dy)
                        if a.min() < 0 or b.min() < 0 or a.max() > g.shape[1] - 1 or b.max() > g.shape[0] - 1:
                            continue
                        v = cv2.remap(g, a.astype(np.float32)[None], b.astype(np.float32)[None], cv2.INTER_LINEAR)
                        best[kind] = min(best[kind], float(v.mean()))
            if min(best.values()) < 215:
                sq.append(best["sq"] < best["rd"] - 4)
        if len(sq) >= 2 and sum(sq) > 0.5 * len(sq):
            e["rx"] = 0.0
            n += 1
    for e in shapes:                                       # 거꾸로, 각지게 그렸는데 모서리가 살짝 둥근 상자
        if e["type"] != "rect" or not e.get("stroke") or e.get("rx") or "table" in e or min(e["w"], e["h"]) < 34 * u:
            continue
        D = [_round(g, e, sx, sy, u) for sx, sy in ((1, 1), (-1, 1), (1, -1), (-1, -1))]
        D = [d for d in D if d is not None]
        if (len(D) >= 3 and sorted(D)[1] > 2.3 * u or len(D) == 2 and min(D) > 4.5 * u) and max(D) < 0.12 * min(e["w"], e["h"]) + 3 * u:
            e["rx"] = round(min(float(np.median(D)) / 0.414, 0.3 * min(e["w"], e["h"])), 1)
            n += 1
    return n


def _round(g, e, sx, sy, u):
    """모서리에서 대각선을 따라 들어가 테두리를 만나는 거리(각지면 0, 반지름 r이면 0.414r)"""
    H, W = g.shape
    cx, cy = e["x"] + (e["w"] if sx < 0 else 0), e["y"] + (e["h"] if sy < 0 else 0)
    k = min(26 * u, 0.4 * min(e["w"], e["h"]))
    at = np.arange(0.6 * k, 1.2 * k, 1.0)
    off = np.arange(-5 * u, 5.1 * u, 0.5)
    get = lambda x, y: g[np.clip(np.round(y).astype(int), 0, H - 1), np.clip(np.round(x).astype(int), 0, W - 1)]
    vx = np.array([get(cx + o + 0 * at, cy + sy * at).mean() for o in off])
    vy = np.array([get(cx + sx * at, cy + o + 0 * at).mean() for o in off])
    if vx.min() > 200 or vy.min() > 200:
        return None
    mid = lambda v: float((off * np.clip(np.percentile(v, 80) - v, 0, None)).sum() / max(1e-6, np.clip(np.percentile(v, 80) - v, 0, None).sum()))
    X, Y = cx + mid(vx), cy + mid(vy)
    t = np.arange(-2 * u, 10 * u, 0.25)
    p = get(X + sx * t * 0.7071, Y + sy * t * 0.7071)
    p = np.convolve(np.pad(p, 2, "edge"), np.ones(5) / 5, "valid")
    if p.min() > 205:
        return None
    w = np.clip(p.min() + 45 - p, 0, None)
    return max(0.0, float((w * t).sum() / w.sum()))


def neutral(pools, flat, W, H):
    """스캔에서는 회색인데 팔레트의 하늘색·갈색으로 칠해진 가는 글자와 선을 회색으로 되돌린다
    (책의 머리글 '라 걸'이 하늘색, 시험지의 점선이 책상 갈색으로 나왔다). 진짜 색은 옅게 찍혀도 색기가 8 이상 남는다"""
    import cv2
    import edit
    LB = cv2.cvtColor(flat.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)
    n = 0
    for pool in pools:
        for g in pool:
            for q in (g["items"] if g["type"] == "group" else [g]):
                if "bgr" not in q or q.get("_rev"):
                    continue
                c = cv2.cvtColor(np.float32([[np.asarray(q["bgr"], float) / 255]]), cv2.COLOR_BGR2LAB)[0, 0]
                C = float(np.hypot(c[1], c[2]))
                if C < 18:
                    continue
                A = edit._el_alpha(q, W, H)
                if A is None:
                    continue
                x, y, a = A
                k = max(3, int(round(0.12 * q["size"])) if q["type"] == "text" else 3)      # 손글씨는 그린 자리가 조금 어긋난다: 둘레의 잉크까지 본다
                a = np.pad((a > 0.5).astype(np.uint8), k)
                x, y = x - k, y - k
                x0, y0 = max(0, x), max(0, y)
                R = LB[y0:y + a.shape[0], x0:x + a.shape[1]]
                cut = lambda z: z[y0 - y:y0 - y + R.shape[0], x0 - x:x0 - x + R.shape[1]] > 0
                v, w = R[cut(a)], R[cut(cv2.dilate(a, np.ones((2 * k + 1, 2 * k + 1), np.uint8)))]
                if len(v) < 6:
                    continue
                m = np.median(v[v[:, 0] <= np.percentile(v[:, 0], 50)], 0)
                i = np.median(w[np.argsort(w[:, 0])[:max(6, len(v) // 2)]], 0)
                S = max(float(np.hypot(m[1], m[2])), float(np.hypot(i[1], i[2])))
                if S < 7 and S < 0.45 * C:
                    k = int(np.clip(round(float(cv2.cvtColor(np.float32([[[min(m[0], c[0]), 0, 0]]]), cv2.COLOR_LAB2BGR)[0, 0, 0]) * 255), 0, 255))
                    q["bgr"] = np.array([k, k, k], np.uint8)
                    n += 1
    return n


def ghosts(texts, pools, W, H):
    """글자로 되살린 자리에 그 글자의 획이 그림으로도 남아 두 번 찍힌 것('햇별'의 별, '한겨울'의 울)을 뺀다"""
    import edit
    n = 0
    L = [(e, edit.bbox(e, W, H)) for e in texts if e.get("score", 0) >= 0.7 and _tone(e)[0]]
    for pool in pools:
        for g in list(pool):
            it = g["items"] if g["type"] == "group" else [g]
            if not it or len(it) > 4 or any(q["type"] not in ("path", "line") or not _tone(q)[0] or int(np.asarray(q["bgr"]).max()) > 200 for q in it):
                continue
            b = edit.bbox(g, W, H)
            w, h, cx, cy = b[2] - b[0], b[3] - b[1], (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
            pale = max(int(np.asarray(q["bgr"]).max()) for q in it) > 165
            for e, t in L:
                s = e["size"]
                sure = e["score"] >= 0.8                       # 잘 맞는 줄이면 두 글자에 걸친 조각(낱말의 '낱말')과 옅은 조각까지(1061)
                if not (t[0] < cx < t[2] and e["y"] - 0.9 * s < cy < e["y"] + 0.12 * s and w < (2.4 if sure or pale else 1.15) * s and 0.2 * s < h < 1.1 * s):
                    continue
                c = next((ch for ch, x in zip(e["text"], edit.char_layout(e)[0]) if x[0] <= cx < x[1]), " ")
                A = edit._el_alpha(e, W, H) if c.strip() else None
                if A is None:
                    continue
                x0, y0, a = A
                on = np.zeros((H, W), np.uint8)
                on[y0:y0 + a.shape[0], x0:x0 + a.shape[1]] = a > 0.4
                k = 2 * max(1, int(round(0.09 * s))) + 1
                import cv2
                # 옅은 조각은 색 면으로 갈릴 때 남은 획의 번짐이라, 띄어쓰기를 다시 맞춘 글자에서 옆으로 몇 픽셀 밀려 있다('녹는지 확인')
                on = cv2.dilate(on, np.ones((k, 2 * int(round(0.3 * s)) + 1 if pale else k), np.uint8))
                hit = tot = 0
                for q in it:
                    B = edit._el_alpha(q, W, H)
                    if B is not None:
                        m = B[2] > 0.4
                        tot += int(m.sum())
                        hit += int((m & (on[B[1]:B[1] + m.shape[0], B[0]:B[0] + m.shape[1]] > 0)).sum())
                if tot and hit >= 0.65 * tot:
                    pool[:] = [q for q in pool if q is not g]
                    n += 1
                    break
    return n


def bar_scars(rules, pools, W, H):
    """칠한 막대 뒤로 지나는 눈금선: 선을 지울 때 막대까지 파여 흰 자국이 남는다. 칠한 네모 안에서 눈금선 자리에 난 흰 조각과,
    네모의 가장자리에 붙은 비슷한 색 부스러기를 뺀다(1061, 막대그래프). 뺀 수"""
    import edit
    top = lambda q: int(np.asarray(q["bgr"], int).max())
    items = lambda g: g["items"] if g["type"] == "group" else [g]
    bars = [(b, q) for pool in pools for g in pool for q in items(g) if q["type"] == "rect" and not q.get("stroke") and _tone(q)[0] and 60 < top(q) < 235
            for b in [edit.bbox(q, W, H)] if min(b[2] - b[0], b[3] - b[1]) > 12]
    if not bars:
        return 0
    lines = [(min(r["x1"], r["x2"]), max(r["x1"], r["x2"]), r["y1"]) for r in rules if r.get("type") == "line" and abs(r["y1"] - r["y2"]) < 2 < abs(r["x1"] - r["x2"])]
    n = 0
    for pool in pools:
        for g in list(pool):
            L = items(g)
            bad = set()
            for q in L:
                if q["type"] not in ("path", "line", "rect") or not _tone(q)[0] or any(q is r for _, r in bars):
                    continue
                b = edit.bbox(q, W, H)
                for c, r in bars:
                    if not (c[0] - 4 <= b[0] and b[2] <= c[2] + 4 and c[1] - 4 <= b[1] and b[3] <= c[3] + 4):
                        continue
                    scar = top(q) > 240 and b[3] - b[1] <= 14 and any(x0 < b[2] and x1 > b[0] and b[1] - 4 <= y <= b[3] + 4 for x0, x1, y in lines)
                    side = min(b[2] - b[0], b[3] - b[1]) <= 16 and (b[0] <= c[0] + 2 or b[2] >= c[2] - 2 or b[1] <= c[1] + 2 or b[3] >= c[3] - 2)
                    if scar or side and q["type"] == "path" and abs(top(q) - top(r)) < 30:
                        bad.add(id(q))
                        break
            if not bad:
                continue
            n += len(bad)
            if g["type"] == "group" and len(bad) < len(L):
                g["items"] = [q for q in L if id(q) not in bad]
            else:
                pool[:] = [q for q in pool if q is not g]
    return n


def heavier(texts, shapes, extra=()):
    """표의 '평균' 열, 막대 위의 값처럼 한 무리가 통째로 굵은 것: 한 칸씩 보면 두 글자라 보통 굵기와 비긴다.
    무리의 평균을 이 쪽의 다른 숫자들과 견줘 정한다"""
    import edit
    N = [e for e in texts if re.fullmatch(r"[\d.,%]{1,6}", e["text"]) and e.get("fit") is not None and e["fit"].result is not None]
    if len(N) < 8:
        return 0
    mid = lambda e: 0.5 * (e["x"] + edit._right(e))
    use = {}
    for e in N:
        use[e["face"]] = use.get(e["face"], 0) + 1
    base = max(use, key=use.get)
    H = {}
    for fc in list(extra) + [e["face"] for e in texts]:
        if fc.family == base.family and fc.italic == base.italic and fc.weight > base.weight:
            H[fc.weight] = fc
    if not H:
        return 0

    def val(e, fc):
        r = e["fit"].fine(fc)
        return None if r is None else (r["score"] - 0.5 * e["fit"].mass_off(r), r)
    V = {id(e): {w: val(e, fc) for w, fc in [(0, base)] + list(H.items())} for e in N}
    G, left = [], list(N)
    while left:
        z = left[0]
        g = [e for e in left if abs(mid(e) - mid(z)) < 0.4 * z["size"] and abs(e["size"] / z["size"] - 1) < 0.25]
        left = [e for e in left if not any(e is q for q in g)]
        G.append(g)
    bars = [q for q in shapes if q["type"] == "rect" and q["h"] > 0.5 * q["w"]]
    top = [e for e in N if any(abs(mid(e) - q["x"] - q["w"] / 2) < 0.4 * e["size"] and 0 <= q["y"] - e["y"] < 1.2 * e["size"] for q in bars)]
    if len(top) >= 3:
        G = [[e for e in g if not any(e is q for q in top)] for g in G] + [top]
    n = 0
    for g in G:
        if len(g) < 3:
            continue
        rest = [e for e in N if not any(e is q for q in g)]
        best = None
        for w in H:
            d = lambda L: [V[id(e)][w][0] - V[id(e)][0][0] for e in L if V[id(e)][w] and V[id(e)][0]]
            a, b = d(g), d(rest)
            if len(a) == len(g) and len(b) >= 4 and np.mean(a) > -0.02 and np.mean(a) - np.median(b) > 0.05 and (best is None or np.mean(a) > best[0]):
                best = (float(np.mean(a)), w)
        if best:
            for e in g:
                if e["face"] is not H[best[1]]:
                    _put(e, e["fit"], V[id(e)][best[1]][1])
                    n += 1
    return n


def kin(texts, shapes, u):
    """같은 급끼리 맞춘다: 번호 붙은 제목('1. 목적', '2. 준비물')의 글꼴, 빠진 도 기호('20 C' → '20 °C'), 나란히 선 막대의 모서리, 같은 크기 동그라미의 테두리.
    (제목 수, 도 기호 수, 막대 수)"""
    import edit
    a = b = c = 0

    def flat(l):
        for e in l:
            if e["type"] == "group":
                yield from flat(e["items"])
            else:
                yield e
    shapes = list(flat(shapes))
    # 제목 옆의 굵은 막대는 도형으로 이미 있는데 글자 '|'로도 읽혔다('|1.목적') → 글자에서 뗀다
    for e in texts:
        f = e.get("fit")
        if f is None or f.result is None or not re.match(r"[|ㅣIl\[]\s?(\d{1,2}\s?\.|[가-힣])", e["text"]):
            continue
        x0, x1 = edit.char_layout(e)[0][0]
        q = next((q for q in shapes if q["type"] == "rect" and q["w"] < 0.5 * e["size"] and q["h"] > 0.8 * e["size"]
                  and q["x"] < x1 and q["x"] + q["w"] > x0 and q["y"] < e["y"] - 0.3 * e["size"] < q["y"] + q["h"]), None)
        t = re.sub(r"^(\d{1,2}\s?\.)(?=[가-힣])", r"\1 ", e["text"][1:].lstrip())
        g = None
        if q:
            ink = f.soft.max(0)
            k = max(0, int(q["x"] + q["w"] - f.x0))
            stop = k + int(0.3 * e["size"])
            while k < min(stop, len(ink) - 1) and ink[k] > 0.12:      # 막대의 번진 가장자리까지 지난다
                k += 1
            g = _cut(f, k, f.W, t)
        r = g.fine(e["face"]) if g is not None else None
        if r is not None and r["score"] > e["score"] - 0.1:
            g.result = r
            e.update(text=t, fit=g, size=r["size"], x=r["x"], y=r["y"], wsp=r["wsp"], score=r["score"])
    H = [e for e in texts if re.match(r"\d{1,2}\s?\.\s*[가-힣]", e["text"]) and len(e["text"]) <= 16 and e.get("fit") is not None and e["fit"].result is not None]
    H = [e for e in H if not any(q is not e and abs(q["y"] - e["y"]) < 0.4 * e["size"] and 0 <= q["x"] - edit._right(e) < 3 * e["size"] for q in texts)]
    while H:
        g = [e for e in H if abs(e["x"] - H[0]["x"]) < 0.8 * e["size"] and abs(e["size"] / H[0]["size"] - 1) < 0.2]
        H = [e for e in H if not any(e is q for q in g)]
        if len(g) < 3:
            continue
        use = {}
        for e in g:
            use[e["face"]] = use.get(e["face"], 0.0) + len(e["text"]) * max(0.1, e["score"])
        dom = max(use, key=use.get)
        size = float(np.median([e["size"] for e in g if e["face"] is dom]))
        if sum(e["face"] is dom for e in g) < 0.5 * len(g) or len(use) < 2:
            continue
        for e in g:
            if e["face"] is dom:
                continue
            r = e["fit"].fine(dom)
            if r is not None and r["score"] > e["score"] - 0.2 and abs(r["size"] / size - 1) < 0.2:
                e.update(face=dom, size=r["size"], x=r["x"], y=r["y"], wsp=r["wsp"], score=r["score"])
                e["fit"].result = r
                a += 1
    for e in texts:                                       # 따로 선 ① 바로 아래의 이어지는 줄에 ①이 한 번 더 붙은 것('① 칸 수를 센다')
        m = re.match(r"([①-⑳])\s*(?=[가-힣A-Za-z])", e["text"])
        f = e.get("fit")
        if not m or f is None or f.result is None or f.text != e["text"] or e.get("wrap"):
            continue
        if any(q["text"].strip() == m.group(1) and 0.5 * e["size"] < e["y"] - q["y"] < 3 * e["size"] and 0 < e["x"] - q["x"] < 4 * e["size"] for q in texts):
            old, r0 = list(f.words), f.result
            f.set_words(e["text"][m.end():].split(" "))
            r = f.fine(e["face"])
            if r is not None and r["score"] > e["score"] - 0.02:
                _put(e, f, r)
                e["text"] = f.text
                a += 1
            else:
                f.set_words(old)
                f.result = r0
    deg = [(e, re.fullmatch(r"([+\-−]?) ?(\d{1,3}(?:\.\d+)?)([°*˚º]?)", e["text"].strip())) for e in texts]
    deg = [(e, m) for e, m in deg if m and not e.get("wrap")]
    for e, m in deg:                                      # 한 줄로 선 눈금 '+50° +400 +30°', 한 열의 '+38.8* +45.3°': 도 기호가 0이나 *로 읽혔다
        col = [q for q, k in deg if q is not e and abs(q["size"] / e["size"] - 1) < 0.15 and (abs(q["x"] - e["x"]) < 0.4 * e["size"] or abs(edit._right(q) - edit._right(e)) < 0.4 * e["size"])]
        yes = [q for q in col if q["text"].strip().endswith("°")]
        t = None
        if m.group(3) and m.group(3) != "°" and yes:
            t = m.group(1) + m.group(2) + "°"
        elif not m.group(3) and m.group(1) and m.group(2).endswith("0") and "." not in m.group(2) and len(yes) >= 3 and len(yes) >= 0.7 * len(col) \
                and len(m.group(2)) == max(len(re.sub(r"\D", "", q["text"])) for q in yes) + 1:
            t = m.group(1) + m.group(2)[:-1] + "°"
        elif m.group(3) == "°" and m.group(1) and " " in e["text"].strip() and any(" " not in q["text"].strip() for q in yes):
            t = m.group(1) + m.group(2) + "°"
        if t and e["face"].supports("°"):
            r0 = edit._right(e)
            e["text"], e["wsp"] = t, 0.0
            if abs(q_ := r0 - edit._right(e)) < 0.4 * e["size"]:      # 오른쪽 끝은 그대로
                e["x"] += q_
            b += 1
    good = [m.group(1) for e in texts for m in re.finditer(r"\d( ?)°C", e["text"])]
    if len(good) >= 3:
        gap = " " if sum(q == " " for q in good) * 2 >= len(good) else ""
        for e in texts:
            t = re.sub(r"(?<=\d)\s*[°˚º]?\s*C(?=[가-힣,.)~\s]|$)", gap + "°C", e["text"])
            if t != e["text"] and t.replace(" ", "") != e["text"].replace(" ", ""):
                r0, old = edit._right(e), (e["text"], e["wsp"])
                e["text"], e["wsp"] = t, 0.0
                n = t.count(" ")
                e["wsp"] = (r0 - edit._right(e)) / n if n else old[1]
                if n and not -0.2 * e["size"] < e["wsp"] < 0.35 * e["size"]:
                    e["text"], e["wsp"] = old
                    continue
                b += 1
    bars = [e for e in shapes if e["type"] == "rect" and not e.get("angle") and e["w"] > 0.8 * u and e["h"] > 0.8 * u]
    while bars:
        z = bars[0]
        g = [e for e in bars if abs(e["w"] - z["w"]) < 0.06 * z["w"] and abs(e["y"] + e["h"] - z["y"] - z["h"]) < 0.25 * u]
        bars = [e for e in bars if not any(e is q for q in g)]
        if len(g) >= 3:
            r = float(np.percentile([e.get("rx", 0.0) for e in g], 25))     # 모서리가 번져 둥글어 보인 것이 섞인다: 거의 다 둥글 때만 둥글다
            for e in g:
                if abs(e.get("rx", 0.0) - r) > 1.5:
                    e["rx"] = r
                    c += 1
    rounds = [e for e in shapes if e["type"] == "ellipse" and e.get("stroke") is not None and e.get("sw") and abs(e["rx"] - e["ry"]) < 0.08 * e["rx"] and e["rx"] > 0.5 * u]
    while rounds:                                         # 크기가 같은 동그라미들: 하나만 테두리가 두꺼운 것(색 칠과 붙어 재졌다)
        z = rounds[0]
        g = [e for e in rounds if abs(e["rx"] + e["sw"] / 2 - z["rx"] - z["sw"] / 2) < 0.1 * z["rx"]]
        rounds = [e for e in rounds if not any(e is q for q in g)]
        if len(g) >= 3:
            sw, r = float(np.median([e["sw"] for e in g])), float(np.median([e["rx"] for e in g]))
            for e in g:
                if e["sw"] > 1.6 * sw:
                    e.update(sw=sw, rx=r, ry=r)
                    c += 1
    return a, b, c


def close(texts, pools, W, H, S):
    """글로서 말이 되게 마무리한다(사용자: "괄호를 열었으면 닫는다. 문장 뒤에는 마침표가 온다").
    괄호: 짝이 없는 괄호와 같은 줄에 가는 세로 조각이 도형·못 읽은 글자로 남아 있으면('이름 (      |') 그것이 짝이다 → 같은 글꼴의 괄호로.
    마침표: 이 쪽의 문장들이 마침표로 끝나는데 하나만 빠졌으면 채운다. (괄호 수, 마침표 수)를 돌려준다"""
    import edit
    n = m = 0
    done = set()
    for el in sorted(texts, key=lambda e: e["x"]):
        if id(el) in done:
            continue
        row = sorted((e for e in texts if abs(e["y"] - el["y"]) < 0.4 * max(e["size"], el["size"])), key=lambda e: e["x"])
        done |= {id(e) for e in row}
        open_, lone = [], []
        for e in row:
            xs = edit.char_layout(e)[0]
            for i, c in enumerate(e["text"]):
                if c == "(":
                    open_.append((e, xs[i]))
                elif c == ")":
                    if open_:
                        open_.pop()
                    elif not re.match(r"\s*(\d{1,2}|[가-하])\)", e["text"]):
                        lone.append((e, xs[i]))
        for (e, at), ch in [(q, ")") for q in open_] + [(q, "(") for q in lone]:
            z, best = e["size"], None
            other = [x for r in row for x, c in zip(edit.char_layout(r)[0], r["text"]) if c.strip() and x is not at]
            lo = at[1] if ch == ")" else max([x[1] for x in other if x[1] <= at[0] + 1] + [0.0]) - 0.1 * z
            hi = at[0] if ch == "(" else min([x[0] for x in other if x[0] >= at[1] - 1] + [float(W)]) + 0.1 * z
            if ch == "(":                                 # 여는 괄호는 앞 글자 바로 뒤에 온다
                hi = min(hi, at[0])
            for pool in pools:
                for g in pool:
                    for q in ([g] + (g["items"] if g["type"] == "group" and "table" not in g else [])):
                        if q["type"] not in ("path", "line", "group", "rect") or "table" in q:
                            continue
                        b = edit.bbox(q, W, H)
                        w, h, cy = b[2] - b[0], b[3] - b[1], 0.5 * (b[1] + b[3])
                        if w < 0.42 * z and 0.6 * z < h < 1.35 * z and abs(cy - (e["y"] - 0.33 * z)) < 0.3 * z and lo - 2 <= b[0] and b[2] <= hi + 2:
                            d = b[0] - at[1] if ch == ")" else at[0] - b[2]
                            if best is None or d < best[0]:
                                best = (d, pool, g, q, b)
            if best is None:
                continue
            _, pool, g, q, b = best
            if q is g:
                pool[:] = [v for v in pool if v is not g]
            else:
                g["items"] = [v for v in g["items"] if v is not q]
                if not g["items"]:
                    pool[:] = [v for v in pool if v is not g]
            new = dict(e, text=ch, wsp=0.0, ctx=[], alts=[])
            new.pop("fit", None)
            new["x"] = 0.0
            x = edit.char_layout(new)[0][0]
            new["x"] = 0.5 * (b[0] + b[2]) - 0.5 * (x[0] + x[1])
            texts.append(new)
            n += 1
    ends = [e for e in texts if re.search(r"[가-힣]{2}(다|시오|세요)[.]?$", e["text"])]
    full = [e for e in ends if e["text"].endswith(".")]
    if len(full) >= 3 and len(full) >= 0.7 * len(ends):
        z = float(np.median([e["size"] for e in full]))
        for e in ends:
            right = edit._right(e)
            alone = not any(q is not e and abs(q["y"] - e["y"]) < 0.4 * z and 0 <= q["x"] - right < 1.2 * z for q in texts)
            if not e["text"].endswith(".") and alone and abs(e["size"] / z - 1) < 0.12 and len(e["text"]) > 5:
                e["text"] += "."
                m += 1
    return n, m


def faded(texts, raw, u, W, H):
    """나란히 줄지은 같은 크기의 글이 회색과 검정으로 갈렸는데 스캔에서 잰 진하기는 비슷하면 → 한 색으로(신문 목차, 1061).
    사용자: "색 차이가 규칙적이고 크면 인정해야지" — 스캔에서도 뚜렷이 옅으면 원래 다른 색이다. 바꾼 줄 수"""
    import edit
    g = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)
    L = []
    for e in texts:
        c = np.asarray(e["bgr"], float)
        if e.get("rot") or len(e["text"].strip()) < 2 or c.max() - c.min() > 26 or c.mean() > 215:
            continue
        b = edit.bbox(e, W, H)
        z = g[max(0, int(b[1])):int(b[3]) + 1, max(0, int(b[0])):int(b[2]) + 1]
        if z.size > 40:                                   # 글자 획의 한가운데쯤: 진한 스무 점 중 하나
            L.append((e, b, float(np.percentile(z, 5)), float(c.mean())))
    n, seen = 0, set()
    L.sort(key=lambda t: t[1][1])
    for i, a in enumerate(L):
        if i in seen:
            continue
        G = [i]
        for j in range(i + 1, len(L)):
            p, q = L[G[-1]], L[j]
            if j not in seen and abs(q[1][0] - a[1][0]) < 0.6 * a[0]["size"] and abs(q[0]["size"] / a[0]["size"] - 1) < 0.15 and 0 < q[0]["y"] - p[0]["y"] < 4.2 * a[0]["size"]:
                G.append(j)
        seen |= set(G)
        if len(G) < 2:
            continue
        lo = min(L[k][3] for k in G)
        dark, pale = [k for k in G if L[k][3] < lo + 30], [k for k in G if L[k][3] >= lo + 45]
        if not pale or not dark:
            continue
        ref = float(np.median([L[k][2] for k in dark]))
        col = np.median([L[k][0]["bgr"] for k in dark], 0).astype(np.uint8)
        for k in pale:
            if L[k][2] - ref < 0.3 * (L[k][3] - lo):
                L[k][0]["bgr"] = col.copy()
                n += 1
    return n
