"""글꼴의 마지막 판정(1061). 우리 프린트를 원본과 맞대어 보니 틀린 글꼴은 거의 두 갈래였다:
 ① 짧은 이름표·눈금이 닮은 고딕으로(Noto Sans → 스포카·나눔스퀘어) ② 굵은 글이 가운데 굵기로(700 → 500, 인쇄가 가늘게 나와서).
한 쪽은 몇 안 되는 글꼴의 보통·굵게로 이루어진다 → 쪽에서 많이 쓰는 가족의 보통·굵게와 다시 견주고, 비기면 그쪽으로 본다.
굵기는 이 쪽 본문이 실제보다 얼마나 가늘게·굵게 찍혔는지를 먼저 재어 그만큼 감안한다."""
import math
import re

import numpy as np

import edit
import variables

ROOT = {"Wanted Sans": "Pretendard", "SUIT": "Pretendard", "Spoqa Han Sans Neo": "Noto Sans KR", "Gothic A1": "Noto Sans KR", "NanumGothicCoding": "NanumGothic"}


def root(k):
    return next((r for t, r in ROOT.items() if t.replace(" ", "") in k.replace(" ", "")), None)


DEPTH, BLUR, LIM, NAMES = [0.0], 0.5, 0.3, 0.2


WALL = []           # 옆에 붙은 식·글의 상자들: 줄 끝을 찾아 넓힐 때 여기를 넘지 않는다('dx의 값은?'의 dx까지 글로 보고 '의'를 dx 위에 얹었다)


def _fit(e, gray, S):
    """요소 자리의 스캔 잉크로 만든 LineFit. 못 만들면 None"""
    t = e["text"].strip()
    if not t or e.get("rot") or e.get("rise") or e.get("_rev"):
        return None
    X, s = edit.char_layout(e)[0], e["size"]
    x0, x1 = min(q[0] for q in X), max(q[1] for q in X)
    x0, y0, x1, y1 = max(0, int(x0 - 0.1 * s)), max(0, int(e["y"] - 0.98 * s)), min(gray.shape[1], int(x1 + 0.1 * s) + 1), min(gray.shape[0], int(e["y"] + 0.32 * s) + 1)
    if len(t) >= 8 and np.mean(e["bgr"]) <= 170 and y1 - y0 > 6:    # 크기가 작게 잡힌 줄은 끝 글자가 잘린다('… to fly'): 획이 걸쳐 있으면 빈 자리가 나올 때까지 넓힌다
        k_, far = max(2, int(0.1 * s)), int(1.3 * s)
        dark = lambda a, b: a < b and (gray[int(e["y"] - 0.7 * s):int(e["y"]), a:b] < 150).any()
        a, b = x0, x1
        mid = e["y"] - 0.35 * s
        near = [q for q in WALL if q[1] < mid < q[3]]
        far0 = max([q[2] for q in near if q[2] < x0 + 0.5 * s], default=-1)
        far1 = min([q[0] for q in near if q[0] > x1 - 0.5 * s], default=1e9)
        while b < min(gray.shape[1] - k_, far1 - k_) and b - x1 < far and dark(b - k_, b):
            b += k_
        while a > max(k_, far0 + k_) and x0 - a < far and dark(a, a + k_):
            a -= k_
        x0, x1 = a if x0 - a < far else x0, b if b - x1 < far else x1
        x0, x1 = max(x0, int(min(far0, x0 + 0.12 * s))), min(x1, int(max(far1, x1 - 0.12 * s)))
    z = gray[y0:y1, x0:x1].astype(np.float32)
    if min(z.shape) < 6:
        return None
    if np.mean(e["bgr"]) > 170:                            # 어두운 띠 위의 흰 글
        z = 255 - z + (float(np.percentile(z, 10)))
    paper, dark = float(np.percentile(z, 90)), float(np.percentile(z, 1.5))
    if paper < 190 or paper - dark < 60:
        return None
    DEPTH[0] = paper - 6 - dark
    k = np.clip((paper - 6 - z) / (paper - 6 - dark), 0, 1)
    ys, xs = np.nonzero(k > 0.3)
    if len(xs) < 12:
        return None
    a, b, c, d = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
    if a == 0 or b == k.shape[0] and b - a > 1.2 * s:       # 위의 선·윗줄에 붙었다
        return None
    f = S.LineFit(t, t.split(" "), k[a:b, c:d], x0 + c, y0 + a)
    f.amp_free = False
    return f


def _mass(f, r):
    """그린 잉크 ÷ 스캔 잉크의 로그"""
    q = f.ref(r["face"], cuts=False)
    ink = float(f.mat.sum())
    return math.log(max(1e-3, float(q[0].sum()) * r["s"] ** 2 / ink)) if q and ink > 1 else 0.0


def run(texts, faces, gray, S):
    """바꾼 글 목록 [(글, 앞 글꼴, 새 글꼴)]"""
    letters = lambda t: max(1, len(re.sub(r"\s", "", t)))
    T, lost = [], []
    for e in texts:
        f = _fit(e, gray, S)
        if f is None and not e.get("rot") and not e["face"].italic:
            lost.append(e)
        if f is not None and re.search(r"[0-9A-Za-z가-힣]", e["text"]):      # 동그라미 숫자 하나로는 글꼴을 가릴 수 없다
            T.append(dict(e=e, f=f, n=letters(e["text"]), v={}, dep=DEPTH[0]))
    if len(T) < 4:
        return []
    usual_size = float(np.median([t["e"]["size"] for t in T]))
    # 잉크는 그 줄의 가장 진한 점을 1로 놓고 잰다. 초점이 흐려 옅어진 줄은 잉크가 많아 보여 굵은 글이 되었다(시험지 오른쪽 단) → 옅어진 만큼을 절반 돌려준다
    mid = float(np.median([t["dep"] for t in T]))
    tint = [t for t in T if t["n"] <= 6 and 70 < np.mean(t["e"]["bgr"]) < 165]
    for t in T:
        # 회색 이름표가 여럿이면(성도) 정말 회색으로 인쇄된 것이라 흐려서 옅은 것이 아니다. 한둘뿐인 회색은 작은 글이 옅게 찍힌 것일 때가 많다('Figure 1. …')
        t["dim"] = 0.0 if len(tint) >= 6 and any(q is t for q in tint) else BLUR * math.log(t["dep"] / mid)

    def val(t, fc):
        """(맞춘 결과, 잉크 차이) 또는 None"""
        if fc is None:
            return None
        if fc.label not in t["v"]:
            r = t["f"].fine(fc) if all(fc.supports(c) for c in t["e"]["text"] if not c.isspace()) else None
            t["v"][fc.label] = None if r is None else (r, _mass(t["f"], r) - t["dim"])
        return t["v"][fc.label]
    use = {}
    for t in T:
        fc = t["e"]["face"]
        if not fc.italic:
            use[fc.family] = use.get(fc.family, 0) + t["n"]
        k = t["e"].get("first")                            # 통일하며 사라진 글꼴도 후보로(본문 명조에 끌려간 고딕 이름표)
        if k and k != fc.family:
            use[k] = use.get(k, 0) + 1.5 * t["n"]
    for k in list(use):                                    # 갈라져 나와 모양이 거의 같은 글꼴의 표는 원래 글꼴에
        r = root(k)
        if r and any(fc.family == r for fc in faces):
            use[r] = use.get(r, 0) + use.pop(k)
    pair = {}                                              # 가족 → (보통, 굵게)
    for fc in faces:
        if not fc.italic and fc.weight in (400, 700) and fc.family in use:
            pair.setdefault(fc.family, [None, None])[fc.weight == 700] = fc
    tot = sum(use.values()) or 1
    fam = [k for k, v in sorted(use.items(), key=lambda q: -q[1]) if v > 0.05 * tot and pair.get(k, [None])[0] is not None][:4]
    if not fam:
        return []
    for kind in (True, False):                             # 본문이 명조인 쪽의 고딕(문제 번호·제목)은 글자 수가 적어도 후보다
        if not any(S.is_serif(pair[k][0]) == kind for k in fam):
            few = [k for k, v in sorted(use.items(), key=lambda q: -q[1]) if pair.get(k, [None])[0] is not None and S.is_serif(pair[k][0]) == kind and pair[k][0].supports("가")]
            fam += few[:1]
    # 굵은 글이 섞인 쪽의 으뜸 글꼴은 굵은 판도 있는 가족이다: 굵은 판이 없는 나눔휴먼으로 통일되어 신문의 제목·'우수상'이 모두 보통 굵기가 됐다
    bolds = sum(t["e"]["face"].weight >= 600 for t in T) >= max(3, 0.03 * len(T))
    single = lambda k: 0.03 if bolds and pair[k][1] is None else 0.0
    # 명조끼리·고딕끼리는 서로 닮아 줄마다 다르게 골라진다(함초롬바탕 ↔ 고운바탕) → 갈래마다 하나. 다른 하나는 제 줄에서 뚜렷이 나을 때만
    for kind in (True, False):
        K = [k for k in fam if S.is_serif(pair[k][0]) == kind]
        if len(K) < 2:
            continue
        mine = sorted((t for t in T if S.is_serif(t["e"]["face"]) == kind), key=lambda t: -t["n"])[:20]
        top = lambda t, k: max([q[0]["score"] for q in (val(t, fc) for fc in pair[k]) if q] or [0])
        if not mine:
            continue
        w = sum(math.sqrt(t["n"]) for t in mine)
        M = {k: sum(math.sqrt(t["n"]) * top(t, k) for t in mine) / w + 0.01 * use[k] / tot - single(k) for k in K}
        win = max(M, key=M.get)
        for k in K:
            own = [t for t in mine if t["e"]["face"].family == k]
            if k != win and (sum(t["n"] for t in own) < 40 or np.mean([top(t, k) - top(t, win) for t in own]) < 0.02):
                fam.remove(k)
    # 쪽의 으뜸 글꼴: 긴 줄들을 가족마다 그려 보아 합이 가장 좋은 것
    long, tally = sorted(T, key=lambda t: -t["n"])[:16], {}
    for k in fam:
        v = [(math.sqrt(t["n"]), max([q[0]["score"] for q in (val(t, fc) for fc in pair[k]) if q] or [0])) for t in long]
        tally[k] = sum(a * b for a, b in v) / sum(a for a, _ in v) + 0.02 * use[k] / tot - single(k)
    lead = max(tally, key=tally.get)
    # 표·그림의 이름표에는 본문과 다른 갈래를 쓰기도 한다(시험지: 본문 명조, 이름표 고딕): 이름표들만 따로 모아 으뜸을 정한다
    S_ = [t for t in T if isinstance(t["e"].get("role"), tuple) and t["e"]["role"][0] != "본문" and np.mean(t["e"]["bgr"]) <= 170]
    tags = lead
    if len(S_) >= 6 and len(fam) > 1:
        tally = {}
        for k in fam:
            v = [(min(3, math.sqrt(t["n"])), max([q[0]["score"] for q in (val(t, fc) for fc in pair[k]) if q] or [0])) for t in S_[:60]]
            tally[k] = sum(a * b for a, b in v) / sum(a for a, _ in v) - single(k)
        tags = max(tally, key=tally.get)
    # 그 자리의 인쇄·사진이 얼마나 가늘게·굵게 나왔나: 둘레 줄들을 보통 굵기로 그렸을 때의 잉크 차이(한쪽 단만 진하게 찍히기도 한다)
    P = []
    for t in T:
        v = [q for q in (val(t, pair[k][0]) for k in fam) if q] if t["n"] >= 3 else []
        if v:
            r, m = max(v, key=lambda q: q[0]["score"])
            if r["score"] > 0.55:
                P.append((t["f"].x0 + t["f"].W / 2, t["f"].y0 + t["f"].H / 2, m, min(20, t["n"])))
    P = np.array(P, float).reshape(-1, 4)

    def around(t):
        if len(P) < 5:
            return 0.0
        d = np.hypot((P[:, 0] - t["f"].x0 - t["f"].W / 2) * 0.8, P[:, 1] - t["f"].y0 - t["f"].H / 2)
        o = np.argsort(d)[:9]
        o = o[np.argsort(-P[o, 2])]                        # 굵은 글이 섞여도 보통 굵기 쪽의 가운데를 본다
        c = np.cumsum(P[o, 3])
        return float(np.clip(P[o[int(np.searchsorted(c, 0.42 * c[-1]))], 2], -0.5, 0.35))

    def heavy(t, k):
        """굵은 글이라는 증거: 보통으로 그리면 둘레보다 잉크가 모자란 정도 + 굵게가 더 잘 겹치는 정도.
        프린트 세 장의 글 187개에서 보통 -0.3~0.17, 굵게 0.2~0.6 (1061)"""
        a, b = val(t, pair[k][0]), val(t, pair[k][1])
        if a is None or b is None:
            return None
        return t["bias"] - a[1] + 3 * float(np.clip(b[0]["score"] - a[0]["score"], -0.1, 0.1))
    for t in T:
        t["bias"] = around(t)
        t["z"] = {k: heavy(t, k) for k in fam}
        t["white"] = np.mean(t["e"]["bgr"]) > 170
        r = t["e"].get("role")
        t["tag"] = isinstance(r, tuple) and r[0] != "본문"
        t["head"], t["num"] = False, re.fullmatch(r"\d{1,2}\.", t["e"]["text"].strip()) is not None
    # 작은 글 덩어리의 첫 줄이 뒤따르는 줄보다 크면 그 덩어리의 제목이다(교과서 날개의 '공전 궤도면'). 쪽의 그런 제목들은 한 굵기
    for t in T:
        e = t["e"]
        if t["tag"] or t["n"] > 16:
            continue
        low = [q["e"] for q in T if q is not t and 0.9 * e["size"] < q["e"]["y"] - e["y"] < 2.3 * e["size"] and abs(q["e"]["x"] - e["x"]) < 0.6 * e["size"]]
        up = [q["e"] for q in T if q is not t and 0.9 * e["size"] < e["y"] - q["e"]["y"] < 2.0 * e["size"] and abs(q["e"]["x"] - e["x"]) < 0.6 * e["size"]]
        t["head"] = bool(low) and not up and 1.045 < e["size"] / low[0]["size"] < 1.6
    kin = {}
    for t in T:
        if t["e"].get("blk") is not None:
            kin[t["e"]["blk"]] = kin.get(t["e"]["blk"], 0) + 1
    # 같은 크기·같은 글꼴로 맞춰져 있던 것끼리 한 무리: 짧은 글 하나하나는 흔들린다
    G = {}
    for t in T:
        e = t["e"]
        G.setdefault(("번호",) if t["num"] else ("제목", round(math.log(e["size"]) / 0.15)) if t["head"] else (e["role"], round(math.log(e["size"]) / 0.15), S.is_serif(e["face"])) if t["tag"] else
                     # 한 문단의 줄은 앞에서 글꼴이 갈렸어도 함께 고른다: 따로 견주면 흐린 줄만 고딕으로 남아 줄마다 글꼴이 섞였다(달 43쪽, 1066)
                     ("문단" if e.get("blk") is not None and t["n"] >= 8 else e["face"].family, e["face"].weight >= 600, round(math.log(e["size"]) / (0.16 if e.get("blk") is not None and t["n"] >= 8 else 0.09)), e.get("blk")), []).append(t)
    # 획이 가는 글꼴(함초롬바탕)은 번지면 보통 굵기도 굵어 보인다: 이 쪽 글들의 가운데값만큼 문턱을 올린다
    usual = {}
    for k in fam:
        v = sorted((t["z"][k], min(6, t["n"])) for t in T if t["z"][k] is not None and not t["white"] and S.is_serif(t["e"]["face"]) == S.is_serif(pair[k][0]))
        c = np.cumsum([w for _, w in v]) if v else [0]
        usual[k] = float(np.clip(v[int(np.searchsorted(c, c[-1] / 2))][0], 0, 0.2)) if len(v) >= 8 and k == lead else 0.0
    # 같은 부류의 이름표('백조자리·독수리자리', 'M11·M27')는 굵기도 같다: 잉크를 함께 잰다
    B = {}
    for t in T:
        s_ = t["e"]["text"].strip()
        key = "M" if re.fullmatch(r"[A-Z]\d{1,3}", s_) else s_[-2:] if re.fullmatch("[가-힣]{3,6}", s_) else None
        if key and t["tag"] and not t["white"]:
            B.setdefault(key, []).append(t)
    for g in B.values():
        size = float(np.median([t["e"]["size"] for t in g]))
        g = [t for t in g if abs(t["e"]["size"] / size - 1) < 0.16]
        for k in fam:
            v = [(math.sqrt(t["n"]), t["z"][k]) for t in g if t["z"][k] is not None]
            if len(v) >= 3:
                m = sum(a * b for a, b in v) / sum(a for a, _ in v)
                for t in g:
                    t["z"][k] = m if t["z"][k] is not None else None
                    t["kin"] = True
    # 한 그림에 흩어진 같은 크기·같은 색의 한글 이름표(데네브·견우성·직녀성·알비레오)도 굵기가 같다
    names = [t for t in T if t["tag"] and not t["white"] and not t.get("kin") and re.fullmatch("[가-힣]{2,6}", t["e"]["text"].strip())]
    alone_ = lambda e: not any(q["e"] is not e and abs(q["e"]["y"] - e["y"]) < 0.22 * e["size"] and abs(q["e"]["x"] - e["x"]) < 30 * e["size"] for q in T)
    names = [t for t in names if alone_(t["e"])]           # 표의 칸처럼 옆에 나란한 글이 있으면 아니다
    while names:
        a = names.pop(0)
        g, more = [a], True
        while more:
            more = [t for t in names if abs(t["e"]["size"] / a["e"]["size"] - 1) < 0.07 and abs(float(np.mean(t["e"]["bgr"])) - float(np.mean(a["e"]["bgr"]))) < 25
                    and any(math.hypot(t["e"]["x"] - q["e"]["x"], t["e"]["y"] - q["e"]["y"]) < 26 * a["e"]["size"] for q in g)]
            g += more
            names = [t for t in names if not any(t is q for q in more)]
        for k in fam:
            v = [(math.sqrt(t["n"]), t["z"][k]) for t in g if t["z"][k] is not None]
            if len(v) >= 3:
                m = sum(p * q for p, q in v) / sum(p for p, _ in v)
                if math.sqrt(sum(p * (q - m) ** 2 for p, q in v) / sum(p for p, _ in v)) < NAMES:
                    for t in g:
                        t["z"][k] = m if t["z"][k] is not None else None
                        t["kin"] = True
    # 네모 안의 '서답형 1'은 문항 번호와 같은 구실이다: 번호들과 비슷하게 짙으면 한 굵기로 본다(0.28과 문턱 0.3 사이에서 보통 굵기로 떨어졌다, 1062)
    for t in T:
        if not re.fullmatch(r"\[?(서답형|서술형|논술형|단답형)\s?\d*\]?[.)]?", t["e"]["text"].strip()):
            continue
        for k in fam:
            v = [q["z"][k] for q in T if q["num"] and q["z"][k] is not None]
            m = float(np.mean(v)) if len(v) >= 3 else None
            if m is not None and t["z"][k] is not None and abs(t["z"][k] - m) < 0.16:
                t["z"][k], t["kin"] = m, True
    # 이름표의 굵기 문턱: 이 쪽의 이름표가 두 무리로 갈리면 그 가운데
    cut = {}
    for k in fam:
        v = np.array(sorted(t["z"][k] for t in T if t["tag"] and not t["white"] and t["z"][k] is not None))
        if len(v) < 12:
            continue
        j = max(range(4, len(v) - 3), key=lambda i: i * (len(v) - i) * (v[i:].mean() - v[:i].mean()) ** 2)
        a, b = float(v[:j].mean()), float(v[j:].mean())
        if b - a > 0.38 and b > 0.3:
            cut[k] = float(np.clip((a + b) / 2, 0.17, LIM))
    out = []
    for g in G.values():
        for k in fam:                                      # 굵기부터
            v = [(math.sqrt(t["n"]), t["z"][k]) for t in g if t["z"][k] is not None]
            m = sum(a * b for a, b in v) / sum(a for a, _ in v) if v else 0.0
            for t in g:
                z = t["z"][k]
                if t.get("kin"):
                    pass
                elif z is not None and (t["head"] or t["num"] or not t["tag"] and abs(z - m) < 0.16):
                    z = m
                elif z is not None and t["tag"] and len(v) >= 3 and max(abs(q - m) for _, q in v) < 0.35:
                    z = 0.5 * (z + m)                      # 같은 구실의 이름표들은 서로 도와 정한다
                # 여러 줄로 된 본문의 한 줄만 굵은 일은 드물다. 흰 글은 인쇄가 번져 굵기를 잴 수 없어 앞의 판정대로
                lim = 0.12 if t["head"] else 0.32 if t["n"] >= 8 and not t["tag"] and kin.get(t["e"].get("blk"), 0) >= 3 else cut.get(k, LIM) if t["tag"] and t["n"] < 12 else LIM
                if t["tag"]:                               # 초점이 많이 나간 자리의 짧은 이름표는 번져서 굵어 보인다
                    lim += 0.7 * max(0.0, -t["dim"] - 0.1)
                lim += usual[k] - 0.05 * (t["e"]["face"].weight >= 600 and not t["head"]) + (0.1 if len(re.findall(r"[^\w\s.]", t["e"]["text"])) >= t["n"] / 2 else 0) + (0.12 if t["n"] <= 3 and re.search(r"[()/]", t["e"]["text"]) else 0)      # 괄호가 반인 글(')번')은 획이 적어 흔들린다
                if t["e"]["size"] > 1.5 * usual_size and t["e"]["face"].weight >= 600:      # 큰 글은 획이 굵어 번짐·인쇄의 영향이 작다: 본문 둘레와 견준 값보다 제 모양을 믿는다(1065)
                    lim -= 0.2
                t.setdefault("c", {})[k] = None if z is None else pair[k][int(t["e"]["face"].weight >= 600 if t["white"] else z > lim)]

        def score(t, k):
            q = val(t, t["c"].get(k) or pair[k][0])
            ws = {(t["c"].get(j) or pair[j][0]).weight >= 600 for j in fam}
            if q is not None and len(ws) == 2 and t["n"] >= 8 and not t["white"]:
                # 번진 글은 어느 글꼴이든 굵은 판이 더 맞는다: 굵은 명조와 보통 고딕을 견주면 명조가 이긴다(신문 2면의 고딕 본문, 1065) → 가족은 가장 잘 맞는 굵기끼리 견준다
                q = max((v for v in (val(t, fc) for fc in pair[k]) if v), key=lambda v: v[0]["score"])
            return None if q is None else q[0]["score"] - (0.0 if k == (tags if t["tag"] else lead) else 0.012 + 0.02 / math.sqrt(t["n"]))
        for t in g:
            t["s"] = {k: v for k, v in ((k, score(t, k)) for k in fam) if v is not None}
        sums = {}
        for k in fam:
            v = [(math.sqrt(t["n"]), t["s"][k]) for t in g if k in t["s"]]
            if len(v) == len(g):
                sums[k] = sum(a * b for a, b in v) / sum(a for a, _ in v)
        best = max(sums, key=sums.get) if sums else None
        for t in g:
            t["best"] = best
    # 한 그림·한 표의 이름표는 갈래(명조·고딕)가 같다: 짧은 이름표는 둘레 이름표들의 점수 차를 함께 본다
    serif = {k: S.is_serif(pair[k][0]) for k in fam}
    if len(set(serif.values())) == 2:
        for t in T:
            up = {k: t["c"].get(k) is not None and t["c"][k].weight >= 600 for k in t["s"]}
            if len(set(up.values())) == 2 and t["n"] <= 6:      # 한쪽은 굵게 그려야만 맞는다면 보통으로 맞는 쪽이 그럴듯하다
                t["s"] = {k: v - 0.02 * up[k] for k, v in t["s"].items()}
            a, b = ([v for k, v in t["s"].items() if serif[k] == q] for q in (True, False))
            t["d"] = float(np.clip(max(a) - max(b), -0.12, 0.12)) if a and b else 0.0
        def alone(t):
            """본문 줄의 한 토막이 아니라 따로 선 짧은 글인가"""
            e, c = t["e"], t["f"]
            return not any(q is not t and q["n"] > 6 and abs(q["e"]["y"] - e["y"]) < 0.5 * e["size"] and q["f"].x0 - 1.5 * e["size"] < c.x0 + c.W and c.x0 < q["f"].x0 + q["f"].W + 1.5 * e["size"] for q in T)
        S_ = [t for t in T if t["n"] <= 6 and not t["white"] and not t["num"] and alone(t)]
        for t in S_:
            c, w = t["f"], math.sqrt(t["n"])
            N = [q for q in S_ if q is not t and abs(math.log(q["e"]["size"] / t["e"]["size"])) < 0.3 and abs(q["f"].x0 - c.x0) < 15 * t["e"]["size"] and abs(q["f"].y0 - c.y0) < 9 * t["e"]["size"]]
            if len(N) < 2:
                continue
            sum_ = t["d"] * w + 0.6 * sum(q["d"] * math.sqrt(q["n"]) for q in N)      # 점수 차의 합: 하나하나는 흔들려도 모으면 갈린다
            clear = 0.12 if t["n"] >= 4 and sum_ * t["d"] < 0 and re.search("[가-힣]{2}", t["e"]["text"]) else 0.2      # 한글 네 글자면 제 모양이 말해 준다(회색 고딕 '풀이 과정'이 명조 숫자들에 끌려가 굵은 명조가 됐다, 1062)
            if abs(sum_) > 0.08 and abs(t["d"]) < clear / w:
                t["pull"] = 0.4 if sum_ > 0 else -0.4
    for g in G.values():
        for t in g:
            e, s, best = t["e"], t["s"], t["best"]
            if t.get("pull"):
                s = {k: v + (t["pull"] / 2 if serif[k] else -t["pull"] / 2) for k, v in s.items()}
                best = max(s, key=s.get)
            if not s:
                continue
            one = max(s, key=s.get)
            k = best if best in s and s[best] > s[one] - (0.03 + 0.1 / math.sqrt(t["n"])) else one
            fc, own = t["c"].get(k) or pair[k][0], e["face"]
            if fc.label == own.label:
                continue
            q, r = val(t, own), val(t, fc)[0]
            if own.italic and q and q[0]["score"] > r["score"] + 0.03:
                continue                                   # 정말 기울임꼴인 줄(영어 부제목)
            big = e["size"] > 1.5 * usual_size
            # 쪽에 하나뿐인 글꼴(꾸민 제목·손글씨)이 뚜렷이 더 맞으면 그대로. 큰 제목은 글자 수가 적어도 모양이 또렷하다(고딕 '수학 II'가 명조로, 1065)
            if own.family not in fam and (big or not root(own.family)) and q and q[0]["score"] > s[k] + 0.03 + 0.14 / math.sqrt(t["n"]) * (usual_size / e["size"] if big else 1.0):
                up = next((f for f in faces if f.family == root(own.family) and f.weight == own.weight and not f.italic), None)
                v = val(t, up)                             # 갈라져 나온 글꼴이면 원래 글꼴로
                if v is None or v[0]["score"] < q[0]["score"] - 0.04:
                    continue
                fc, r = up, v[0]
            a, b = variables.tight(own, e["text"]), variables.tight(fc, e["text"])      # 글꼴마다 네모 안의 글자 키가 다르다 → 크기가 아니라 키로 견준다
            if a and b and abs(r["size"] * (b[3] - b[1]) / (e["size"] * max(1, a[3] - a[1])) - 1) > 0.2:
                continue
            e.update(face=r["face"], size=r["size"], x=r["x"], y=r["y"], wsp=r["wsp"], score=r["score"])
            out.append((e["text"], own.label, fc.label))
    # 보기 번호(①)처럼 기호뿐인 글: 옆에 붙은 글들이 가장 많이 쓰는 글꼴 하나로
    marks = []
    for e in texts:
        if re.search(r"[0-9A-Za-z가-힣]", e["text"]) or not e["text"].strip() or e.get("rot") or e.get("rise") or e.get("_rev") or np.mean(e["bgr"]) > 170:
            continue
        side = [t["e"] for t in T if abs(t["e"]["y"] - e["y"]) < 0.35 * e["size"] and 0 < t["e"]["x"] - e["x"] < 4 * e["size"] and not t["e"]["face"].italic]
        by = min(side, key=lambda q: q["x"], default=None)
        k = by["face"].family if by is not None and by["face"].family in fam else lead
        marks.append((e, pair[k][int(by is not None and by["face"].weight >= 600)] or pair[k][0]))
    votes = {}
    for _, fc in marks:
        votes[fc.label] = votes.get(fc.label, 0) + 1
    for e, fc in marks:
        if len(marks) >= 6 and votes[fc.label] < 0.35 * len(marks):
            fc = next(q for _, q in marks if votes[q.label] == max(votes.values()))
        if fc.label == e["face"].label or not all(fc.supports(c) for c in e["text"] if not c.isspace()):
            continue
        f = _fit(e, gray, S)
        r = f.fine(fc) if f is not None else None
        if r is None or abs(r["size"] / e["size"] - 1) >= 0.3:       # 따로 잴 수 없으면 키를 지키며 글꼴만
            a, b = variables.tight(e["face"], e["text"]), variables.tight(fc, e["text"])
            if a and b and b[3] > b[1]:
                k = (a[3] - a[1]) / (b[3] - b[1])
                out.append((e["text"], e["face"].label, fc.label))
                e.update(face=fc, y=e["y"] + (a[3] - b[3] * k) / 200 * e["size"], size=e["size"] * k, fit=None)
        else:
            out.append((e["text"], e["face"].label, fc.label))
            e.update(face=r["face"], size=r["size"], x=r["x"], y=r["y"], wsp=r["wsp"], score=r["score"])
    out += lean(T, faces, val)
    even(T)
    # 선·그림에 겹쳐 따로 잴 수 없는 글: 드문 글꼴이면 으뜸 글꼴로(키와 자리는 그대로)
    for e in lost:
        own = e["face"]
        if own.family in fam or tot < 60:
            continue
        like = [k for k in fam if S.is_serif(pair[k][0]) == S.is_serif(own)]      # 고딕이면 고딕으로(큰 제목 '수학 II'가 명조가 됐다, 1065)
        if not like and e["size"] > 1.5 * usual_size:
            continue
        to = lead if not like or lead in like else like[0]
        fc = pair[to][int(own.weight >= 600)] or pair[to][0]
        a, b = variables.tight(own, e["text"]), variables.tight(fc, e["text"])
        if not a or not b or not all(fc.supports(c) for c in e["text"] if not c.isspace()):
            continue
        c, base = (e["x"] + edit._right(e)) / 2, e["y"] + a[3] / 200 * e["size"]
        near = sorted(t["e"]["size"] for t in T if t["e"]["face"].family == to)
        size = e["size"] * (a[3] - a[1]) / max(1, b[3] - b[1])
        size = min([v for v in near if abs(math.log(v / size)) < 0.08], key=lambda v: abs(math.log(v / size)), default=size)      # 멀면 억지로 맞추지 않는다(제목이 0.72배로 줄었다)
        e.update(face=fc, size=size)
        e["x"] += c - (e["x"] + edit._right(e)) / 2
        e["y"] = base - b[3] / 200 * size
        out.append((e["text"], own.label, fc.label))
    return out


def lean(T, faces, val):
    """로마자 줄 전체가 기울임꼴인데 곧은 글꼴로 남은 것(영어 지문의 부제목) → 같은 가족의 기울임꼴이 뚜렷이 더 맞으면"""
    out = []
    for t in T:
        e, own = t["e"], t["e"]["face"]
        if t["white"] or own.italic or t["n"] < 8 or len(re.findall("[A-Za-z]", e["text"])) < 0.8 * t["n"]:
            continue
        C = [f for f in faces if f.italic and f.family == own.family and abs(f.weight - own.weight) <= 200]
        if not C:
            continue
        fc = min(C, key=lambda f: abs(f.weight - own.weight))
        a, b = val(t, own), val(t, fc)
        if b and b[0]["score"] > (a[0]["score"] if a else e["score"]) + 0.05:
            r = b[0]
            e.update(face=r["face"], size=r["size"], x=r["x"], y=r["y"], wsp=r["wsp"], score=r["score"])
            out.append((e["text"], own.label, fc.label))
    return out


def even(T):
    """같은 구실(항목 제목, 표의 칸, 축의 눈금)에 같은 글꼴이면 크기도 하나: 짧은 글은 크기를 줄이고 띄어쓰기를 벌려도 비슷하게 겹친다. 고친 수"""
    G, n = {}, 0
    for t in T:
        r = t["e"].get("role")
        if isinstance(r, tuple) and r[0] != "본문":
            G.setdefault((t["e"]["face"].label, r), []).append(t)
    for g in G.values():
        g.sort(key=lambda t: t["e"]["size"])
        parts = []
        for t in g:
            if parts and t["e"]["size"] < 1.16 * parts[-1][-1]["e"]["size"] and t["e"]["size"] < 1.25 * parts[-1][0]["e"]["size"]:
                parts[-1].append(t)
            else:
                parts.append([t])
        for p in parts:
            if len(p) < 3:
                continue
            c = np.cumsum([min(8, t["n"]) * max(0.1, t["e"]["score"]) for t in p])
            med = p[int(np.searchsorted(c, c[-1] / 2))]["e"]["size"]
            for t in p:
                e, f = t["e"], t["f"]
                if abs(e["size"] / med - 1) < 0.004:
                    continue
                s = med * f.fine(e["face"])["s"] / f.fine(e["face"])["size"] if f.fine(e["face"]) else None
                r = f.refit(e["face"], s, f.implied_delta(e["face"], s) if f.nsp else 0.0) if s else None
                if r is not None and r["score"] >= e["score"] - (0.03 + 0.16 / math.sqrt(t["n"])):
                    e.update(size=r["size"], x=r["x"], y=r["y"], wsp=r["wsp"], score=r["score"])
                    n += 1
    return n
