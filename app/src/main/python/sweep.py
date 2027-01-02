"""마지막 훑기(1061): 스캔에는 있는데 우리 글·수식에는 없는 잉크 가운데 글자 크기인 것을 모아 다시 읽는다.
사용자: "최소한 네가 만든 프린트에 대한 스캔은 완벽히" → 원본과 맞대어 보니 그림 속 이름표('포도당', X, Y), 줄 앞의 ⑤·ㄷ, 표의 ㉡·−1, 분수가
획·도형으로 흩어져 있었다. 읽은 글자를 쪽에서 쓰는 글꼴로 그려 스캔과 겹칠 때만 받아들인다."""
import re

import cv2
import numpy as np

import edit
import formula
import korean_lm
import leftovers
import ppocr
import ranked
import variables

ONE = "0123456789ABCDEFGHKLMNPQRSTUVXYZabcdefghkmnpqrstuvxyzㄱㄴㄷㄹㅁㅂㅅ①②③④⑤⑥㉠㉡㉢㉣+="
GOOD = re.compile(r"[가-힣ㄱ-ㅎA-Za-z0-9α-ωΑ-Ω①-⑳㉠-㉭.,?!:;()<>\[\]~%°′″·…+=×÷/→←↑↓−\- ]+")


OURS = {"key": None}


def _ours(texts, maths, W, H, S):
    """글·수식이 덮은 자리. 한 쪽을 다 그리는 데 5초가 넘어, 앞서 그린 것에 새로 생긴 글만 더한다"""
    E = list(texts) + list(maths)
    key = {(id(e), e.get("text"), round(e.get("x", e.get("tx", 0)), 2), round(e.get("y", e.get("ty", 0)), 2), round(e.get("size", e.get("s", 0)), 3), id(e.get("face"))): e for e in E}
    old = OURS["key"]
    if old is None or OURS["at"] != (W, H) or not old <= set(key):
        OURS.update(at=(W, H), m=S.render(E, W, H).min(2) < 215)
    else:
        new = [e for k, e in key.items() if k not in old]
        if new:
            OURS["m"] = OURS["m"] | (S.render(new, W, H).min(2) < 215)
    OURS["key"] = set(key)
    return OURS["m"]


def _residue(texts, maths, images, gray, u, W, H, S):
    """글·수식으로 덮이지 않은 잉크의 덩어리: [(x0, y0, x1, y1, 넓이)]"""
    ours = _ours(texts, maths, W, H, S)
    k = max(3, int(round(5 * u))) | 1
    ours = cv2.dilate(ours.astype(np.uint8), np.ones((k, k), np.uint8))
    ink = (gray < 178).astype(np.uint8)
    # 밑줄 위에 얹힌 번호('___(1)___')는 밑줄과 한 덩어리가 된다: 길고 가는 가로선은 빼고 본다
    far = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, int(75 * u)), np.uint8))
    thick = cv2.morphologyEx(far, cv2.MORPH_OPEN, np.ones((max(4, int(7 * u)), 1), np.uint8))
    line = cv2.dilate(far & (1 - thick), np.ones((3, 1), np.uint8))
    n, cc, st, _ = cv2.connectedComponentsWithStats(line, connectivity=8)
    for i in range(1, n):                                  # 위아래 양쪽으로 잉크가 붙은 선은 밑줄이 아니라 화살대다(화살촉이 두 조각 나 '4'로 읽혔다)
        x, y, w, h = (int(v) for v in st[i][:4])
        k = max(2, int(3 * u))
        if y < k + 1 or y + h + k >= H:
            continue
        up, dn = ink[y - k:y, x:x + w].all(0), ink[y + h:y + h + k, x:x + w].all(0)
        if (up & dn).sum() >= 4 * u:
            line[cc == i] = 0
    ink[line > 0] = 0
    for e in images:
        b = [int(v) for v in edit.bbox(e, W, H)]
        ink[max(0, b[1]):b[3] + 1, max(0, b[0]):b[2] + 1] = 0
    n, cc, st, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    hit = np.bincount(cc.ravel(), weights=ours.ravel(), minlength=n)
    out = []
    for i in range(1, n):
        x, y, w, h, a = (int(v) for v in st[i])
        if hit[i] >= 0.35 * a:
            continue
        out.append((x, y, x + w, y + h, a))
    return out


def _nodots(C, gray, s):
    """글자 옆의 속이 찬 큰 점(범례의 ● 1)은 빼고 묶는다: 함께 읽으면 숫자까지 못 읽었다"""
    out = []
    for c in C:
        w, h = c[2] - c[0], c[3] - c[1]
        if min(w, h) > 0.27 * s and 0.75 < w / h < 1.33 and c[4] > 0.68 * w * h and _plain(gray, c):
            continue
        out.append(c)
    return out


def _nodash(C, s):
    """점선 테두리의 토막들을 뺀다: 한 줄로 같은 간격에 여덟 개 넘게 놓인 작은 조각. 두면 바로 옆 글('풀이 과정')과 한 덩어리가 되어 글을 못 읽는다"""
    drop = set()
    for a, b in ((0, 1), (1, 0)):                          # 가로 점선, 세로 점선
        Z = [(i, (c[a] + c[a + 2]) / 2, (c[b] + c[b + 2]) / 2) for i, c in enumerate(C) if c[a + 2] - c[a] < 0.6 * s and c[b + 2] - c[b] < 0.24 * s]
        rows = {}
        for q in Z:
            rows.setdefault(int(q[2] // (0.2 * s)), []).append(q)
        for k in list(rows):
            run = []
            for q in sorted(rows[k] + rows.get(k + 1, []), key=lambda q: q[1]) + [(None, 1e9, 0)]:
                if run and q[1] - run[-1][1] > 0.75 * s:
                    if len(run) >= 8:
                        d = np.diff([r[1] for r in run])
                        if np.mean(abs(d / np.median(d) - 1) < 0.3) > 0.6 and run[-1][1] - run[0][1] > 2.5 * s:
                            drop |= {r[0] for r in run}
                    run = []
                if not run or abs(q[2] - run[-1][2]) < 0.12 * s:
                    run.append(q)
    return [c for i, c in enumerate(C) if i not in drop]


def _groups(C, s):
    """글자 크기의 덩어리를 한 낱말·한 줄로"""
    C = [c for c in C if c[3] - c[1] < 1.35 * s and c[2] - c[0] < 1.9 * s and c[4] >= 5]
    par = list(range(len(C)))

    def top(i):
        while par[i] != i:
            par[i] = par[par[i]]
            i = par[i]
        return i
    C.sort()
    for i, a in enumerate(C):
        for j in range(i + 1, len(C)):
            b = C[j]
            if b[0] - a[2] > 0.62 * s:
                if b[0] - a[0] > 2.6 * s:
                    break
                continue
            ov, ha, hb = min(a[3], b[3]) - max(a[1], b[1]), a[3] - a[1], b[3] - b[1]
            tall = max(a[3], b[3]) - min(a[1], b[1])
            side = ov > 0.45 * min(ha, hb) and tall < 1.4 * s
            stack = min(a[2], b[2]) - max(a[0], b[0]) > 0 and -ov < 0.22 * s and tall < 1.2 * s
            if side or stack:
                par[top(i)] = top(j)
    G = {}
    for i, c in enumerate(C):
        G.setdefault(top(i), []).append(c)
    return [((min(c[0] for c in g), min(c[1] for c in g), max(c[2] for c in g), max(c[3] for c in g)), g) for g in G.values()]


def _grow(gray, b, s):
    """옅은 획까지 넣어 상자를 다시 잡는다(가는 ㄷ·+는 진한 토막만 잡혀 작아졌다)"""
    m = int(0.45 * s)
    x0, y0, x1, y1 = max(0, b[0] - m), max(0, b[1] - m), min(gray.shape[1], b[2] + m), min(gray.shape[0], b[3] + m)
    n, cc, st, _ = cv2.connectedComponentsWithStats((gray[y0:y1, x0:x1] < 222).astype(np.uint8), connectivity=8)
    on = [i for i in set(cc[b[1] - y0:b[3] - y0, b[0] - x0:b[2] - x0].ravel()) - {0} if st[i][2] < b[2] - b[0] + 0.8 * s and st[i][3] < b[3] - b[1] + 0.6 * s
          and st[i][0] > 0 and st[i][1] > 0 and st[i][0] + st[i][2] < x1 - x0 and st[i][1] + st[i][3] < y1 - y0]
    return (min([b[0]] + [x0 + int(st[i][0]) for i in on]), min([b[1]] + [y0 + int(st[i][1]) for i in on]),
            max([b[2]] + [x0 + int(st[i][0] + st[i][2]) for i in on]), max([b[3]] + [y0 + int(st[i][1] + st[i][3]) for i in on]))


NUDGE = ((0, 0, 0, 0), (-3, -2, 3, 2), (2, 0, 1, 0), (-2, 2, -1, -1), (1, 1, 3, 3), (0, -3, 2, 0), (-4, 1, 0, 2))


def poll(gray, b, read):
    """초점이 나간 낱말을 조금씩 다르게 오려 일곱 번 읽고 투표한다. 확실하면 그 글, 아니면 None.
    사전에 있는 말이 다섯 번 넘게 나오고 겨룰 만한 다른 말이 없을 때, 또는 여럿 가운데 사전에 있는 말이 하나뿐일 때(때기를·때가를·대기를 → 대기를).
    실제 흐린 쪽에서 재 보니 이렇게 고른 것은 틀린 것이 없었다(1061).
    사전에 없는 말(사람·행사 이름)도 다섯 번 넘게 같고 글자마다 믿음이 높으면 받는다: 합성해서 흐린 낱말 53개에서 이렇게 고른 것은 틀린 것이 없었다(1065).
    그림을 또렷하게 되살려 읽는 것(위너 필터)은 오히려 덜 맞았다"""
    L, V, C, D = korean_lm.lexicon(), {}, {}, {}
    H, W = gray.shape
    for i, d in enumerate(NUDGE):
        q = tuple(min(max(4, int(v + k)), (W, H)[j % 2] - 4) for j, (v, k) in enumerate(zip(b, d)))
        t, conf, low = _read(gray, q, read)
        t = re.sub(r"\s+", " ", t).strip(" ·‧•~∙'`’|/-−—")
        if t:
            V[t] = V.get(t, 0) + 1
            C.setdefault(t, []).append(conf)
            D[t] = min(D.get(t, 1.0), low)
        if i == 3 and max(V.values(), default=0) < 2:      # 네 번 다 다르게 읽히면 더 볼 것 없다
            return None
    if not V or not all(re.fullmatch("[가-힣 .,?!]+", t) for t in V if V[t] > 1):
        return None

    def known(t):
        w = [w for _, _, w in korean_lm.words_of(t)]
        return bool(w) and all(L.count(k) > 0 or L.backed(k) for k in w)
    top = max(V, key=lambda t: (V[t], np.mean(C[t])))
    ok = [t for t in V if known(t)]
    if len(re.findall("[가-힣]", top)) < 2:
        return top if V[top] >= 6 and np.mean(C[top]) >= 95 and known(top) else None
    if top in ok:
        rival = max([V[t] for t in ok if t != top and len(t) == len(top)], default=0)
        return top if V[top] >= (5 if not rival else 6) and np.mean(C[top]) >= 75 else None
    same = [t for t in ok if len(t) == len(top) and sum(p != q for p, q in zip(t, top)) == 1]
    if same:
        return same[0] if len(same) == 1 and V[top] + V[same[0]] >= 5 and np.mean(C[top]) >= 75 else None
    return top if V[top] >= 5 and np.mean(C[top]) >= 85 and D[top] >= 0.7 and re.fullmatch("[가-힣 ]+[.,?!]?", top) else None


def regain(b, texts, gray, soft, s, W, H, read):
    """글줄에 이어진 흐린 조각을 낱말로 나눠 투표로 읽는다. (끝내 사진으로 둘 상자들, 살린 글)"""
    lines = [e for e in texts if not e.get("rot") and abs(e["y"] - 0.33 * e["size"] - (b[1] + b[3]) / 2) < 0.4 * e["size"] and edit._right(e) - e["x"] > 2.5 * s and np.mean(e["bgr"]) < 170]
    if not lines:
        return [b], []
    k = min(lines, key=lambda e: max(e["x"] - b[2], b[0] - edit._right(e), 0))
    y0, y1 = max(4, int(k["y"] - 0.9 * k["size"])), min(H - 4, int(k["y"] + 0.24 * k["size"]))
    z = soft[y0:y1, b[0]:b[2]].astype(np.float32)
    on = (z < np.percentile(z, 92) - 13).sum(0) >= 2 if z.size > 50 else np.zeros(0, bool)
    part, x, gap = [], 0, max(3, int(0.2 * s))
    while x < len(on):
        if on[x]:
            a = x
            while x < len(on) and on[x:x + gap].any():
                x += 1
            part.append([b[0] + a, b[0] + x])
        x += 1
    if not 1 <= len(part) <= 9:
        return [b], []
    left, got = [], []
    for a, c in part:
        if c - a < 0.25 * s and any(-0.2 * s < a - edit._right(e) < 0.3 * s for e in lines):      # 바로 앞 글자의 번진 끝
            continue
        t = poll(gray, (a - 1, y0, c + 1, y1), read) if c - a > 0.4 * s else None
        e = None
        if t:
            e = {q: v for q, v in k.items() if q not in ("id", "ul", "st", "hl", "alts", "ctx")}
            e.update(text=t, fit=None, x=float(a), score=0.7)
            q = edit.bbox(e, W, H)
            e["x"] -= float(q[0]) - a
            if not 0.8 < (q[2] - q[0]) / (c - a) < 1.22:       # 그 글꼴로 그 말을 쓰면 그 너비가 되어야 한다
                e = None
        if e:
            got.append(e)
        elif left and not got or left and a - left[-1][2] < 1.2 * s and not any(left[-1][2] < g["x"] < a for g in got):
            left[-1][2] = c
        else:
            left.append([a, b[1], c, b[3]])
    return left if got else [b], got


def _odd(w, L):
    """사전에 없는 말이거나 한글에 엉뚱한 글자가 섞인 말('θ하차는', 'A근')인가"""
    c = w.strip(" ,.?!'\"‘’“”()[]·:;")
    if not c or not re.search("[가-힣]", c):
        return bool(re.fullmatch("[θφΦσλ※←→↑↓◎◇◆]+", c))
    if re.fullmatch("[가-힣]+", c):
        return len(c) > 1 and not (L.known(c) or L.backed(c))
    if re.search("[θφΦσλ←→↑↓]", c):
        return True
    k = "".join(re.findall("[가-힣]", c))
    return bool(re.fullmatch("[A-Za-z][가-힣]", c)) or len(k) > 1 and not re.search(r"[\d()·/~-]", c) and not (L.known(k) or L.backed(k))


def unsure(texts, gray, W, H):
    """줄 속의 흐린 낱말이 사전에 없는 말로 읽혔으면('길은'이 '결온') 그 낱말만 줄에서 빼어 스캔으로 남긴다. 뺀 자리들.
    한 줄에 여럿이면 모두, 그 사이에 낀 짧은 말('9리')도 함께 뺀다(신문의 흐린 단에서 '파크게 θ하차는 시대에 9리 아가'가 남았다)"""
    L, out = korean_lm.lexicon(), []
    for e in list(texts):
        t = e["text"]
        if e.get("rot") or len(t) < 8 or not re.search("[가-힣]", t):
            continue
        T = [[m.start(), m.end(), False] for m in re.finditer(r"\S+", t)]
        odd = [_odd(t[a:b], L) for a, b, _ in T]
        if not any(odd):
            continue
        b = edit.bbox(e, W, H)
        wide = lambda s_: edit._right(dict(e, text=s_, fit=None)) - e["x"]
        box = lambda a, c: (int(e["x"] + (wide(t[:a].rstrip()) + 0.12 * e["size"] if a else 0)), int(b[1]), int(e["x"] + wide(t[:c]) + 0.08 * e["size"]) + 1, int(b[3]) + 1)

        def soft_(q, any_=False):
            """초점이 나갔나: 획이 퍼져 가장 진한 곳도 옅다. 글자가 작은 신문은 또렷해도 선명도 값이 낮아(사람 이름이 다 빠졌다) 진하기까지 본다"""
            if q[0] < 4 or q[2] > W - 4 or q[2] - q[0] <= 6 or ppocr.sharpness(_soft(gray, q)) >= 0.33:
                return False
            return any_ or float(np.percentile(gray[max(0, q[1]):q[3], q[0]:q[2]], 3)) >= 125
        for k, w in enumerate(T):
            w[2] = odd[k] and soft_(box(w[0], w[1]), bool(re.search("[θφΦσλ←→↑↓]", t[w[0]:w[1]])))
        bad = [w[2] for w in T]
        if not any(bad):
            continue
        for k, w in enumerate(T):                      # 못 믿을 말 사이에 끼거나 그 뒤에 홀로 남은 짧은 흐린 말
            if not bad[k] and w[1] - w[0] <= 3 and k and bad[k - 1] and (k == len(T) - 1 or bad[k + 1] or sum(bad) >= 2) and soft_(box(w[0], w[1])):
                w[2] = True
        runs = []
        for w in T:
            if runs and runs[-1][2] == w[2]:
                runs[-1][1] = w[1]
            else:
                runs.append(list(w))
        keep = []
        for a, c, off in runs:
            if off:
                out.append(list(box(a, c)))
            else:
                k = {q: v for q, v in e.items() if q not in ("id", "ul", "st", "hl", "alts", "ctx")} if keep else e
                keep.append((k, t[a:c], e["x"] + (wide(t[:c]) - edit._right(dict(e, text=t[a:c], fit=None)) + e["x"] if a else 0)))
        i = next(i for i, z in enumerate(texts) if z is e)
        texts[i:i + 1] = [k for k, _, _ in keep]
        for k, s_, x in keep:
            k.update(text=s_, x=x, fit=None)
    return out


def _unruled(soft, s):
    """글줄보다 훨씬 긴 세로선(표·칸의 테두리)을 지운 것: 조금 기운 테두리의 한 토막이 '글줄 앞의 흐린 낱말'로 오려졌다(시험지의 이름 칸)"""
    bg = cv2.medianBlur(cv2.resize(soft, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA), 21)
    bg = cv2.resize(bg, soft.shape[::-1], interpolation=cv2.INTER_LINEAR)
    on = cv2.dilate((soft.astype(np.int16) < bg.astype(np.int16) - 25).astype(np.uint8), np.ones((1, 3), np.uint8))
    line = cv2.morphologyEx(on, cv2.MORPH_OPEN, np.ones((int(2.4 * s) | 1, 1), np.uint8))
    wide = cv2.morphologyEx(line, cv2.MORPH_OPEN, np.ones((1, int(0.5 * s) | 1), np.uint8))      # 굵은 칠은 선이 아니다
    line = cv2.dilate(line & (1 - wide), np.ones((1, 7), np.uint8)) > 0
    out = soft.copy()
    out[line] = bg[line]
    return out


def _inkless(gray, b, s):
    """낱말이 아닌 자리인가: 빈칸의 밑줄뿐이거나(옆 글자의 끄트머리는 셈에서 뺀다) 색칠한 칸의 속이다.
    사진으로 두면 진짜 밑줄·칸 위에 겹쳐 보인다(1064 사용자 영상: '(2)' 밑줄에 괄호 조각이 섞인 사진 두 장, 배지 'B' 위에 한 장)"""
    z = gray[b[1]:b[3], b[0]:b[2]]
    if min(z.shape) < 4:
        return True
    p = float(np.percentile(z, 92))
    on = (z < min(222.0, p - 13)).astype(np.uint8)
    k = max(3, int(0.4 * s))
    if gray[max(0, b[1] - k):b[3] + k, b[0]:b[2]].size and cv2.morphologyEx((gray[max(0, b[1] - k):b[3] + k, max(0, b[0] - k):b[2] + k] < 168).astype(np.uint8), cv2.MORPH_OPEN, np.ones((k, k), np.uint8)).mean() > 0.3:
        return True                                        # 글자만 한 네모가 꽉 차게 어둡다 = 색칠한 칸
    line = cv2.morphologyEx(cv2.morphologyEx(on, cv2.MORPH_CLOSE, np.ones((1, 5), np.uint8)), cv2.MORPH_OPEN, np.ones((1, max(9, int(min(1.2 * s, 0.6 * on.shape[1])))), np.uint8))
    if not line.any():
        return False
    line = cv2.dilate(line, np.ones((5, 7), np.uint8))
    on[line > 0] = 0
    m = max(4, int(0.22 * s))                              # 양 끝에 걸친 옆 글자
    n, cc, st, _ = cv2.connectedComponentsWithStats(on, connectivity=8)
    for i in range(1, n):
        x, _, w, _, a = st[i]
        if a < 6 or (x <= 3 or x + w >= on.shape[1] - 3) and w <= m:
            on[cc == i] = 0
    return float(on.mean()) < 0.012


def undot(texts, images, gray, s, W, H):
    """사진으로 남긴 흐린 낱말 바로 앞의 글 끝에 붙은 마침표('달보다. 훨씬'): 그 자리에 점의 잉크가 없으면 뗀다. 뗀 수"""
    n, soft = 0, cv2.GaussianBlur(gray, (0, 0), 0.04 * s)
    I = [edit.bbox(im, W, H) for im in images]
    for e in texts:
        t, z = e["text"].rstrip(), e["size"]
        if e.get("rot") or len(t) < 3 or t[-1] not in ".," or t[-2] in ".,)" or not any(-0.4 * z < b[0] - edit._right(e) < 1.3 * z and b[1] < e["y"] - 0.3 * z < b[3] for b in I):
            continue
        x0, x1 = edit.char_layout(e)[0][len(t) - 1]
        y0, y1 = int(e["y"] - 0.22 * z), int(e["y"] + 0.12 * z)
        a = soft[y0:y1, max(0, int(x0 - 0.05 * z)):int(x1 + 0.15 * z)]
        L = soft[int(e["y"] - 0.8 * z):y1, int(max(e["x"], x0 - 4 * z)):int(x0 - 0.1 * z)]
        if a.size < 6 or L.size < 50:
            continue
        paper, ink = float(np.percentile(L, 92)), float(np.percentile(L, 8))
        if paper - float(a.min()) < 0.4 * (paper - ink):
            e.update(text=t[:-1], fit=None)
            n += 1
    return n


def faint(texts, maths, images, pools, gray, s, W, H):
    """쪽 끝에 홀로 선 흐린 글자(쪽 번호 '43')가 옅은 획 토막 하나로만 남은 것: 토막을 걷고 그 자리의 스캔을 둔다. 넣은 수"""
    soft, n = cv2.GaussianBlur(gray, (0, 0), 0.05 * s), 0
    T = [edit.bbox(e, W, H) for e in list(texts) + list(maths) + list(images)]
    for e in [e for z in pools for e in z if e.get("type") in ("group", "path") and "table" not in e]:
        b = edit.bbox(e, W, H)
        w, h = b[2] - b[0], b[3] - b[1]
        a = [int(max(0, b[0] - 1.6 * s)), int(max(0, b[1] - 0.9 * s)), int(min(W, b[2] + 1.6 * s)), int(min(H, b[3] + 0.9 * s))]
        if max(w, h) > 1.4 * s or min(w, h) < 2 or not (b[1] > 0.88 * H or b[3] < 0.1 * H) or a[0] < 4 or a[2] > W - 4 or a[3] > H - 4 or a[1] < 4 \
                or any(min(q[2], a[2]) > max(q[0], a[0]) and min(q[3], a[3]) > max(q[1], a[1]) for q in T):
            continue
        z = soft[a[1]:a[3], a[0]:a[2]].astype(np.float32)
        p = float(np.percentile(z, 90))
        if p - z.min() < 25 or p - z.min() > 110:          # 또렷한 획은 그대로
            continue
        on = cv2.morphologyEx((z < p - 10).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((max(3, int(0.3 * s)),) * 2, np.uint8))
        k, cc, st, _ = cv2.connectedComponentsWithStats(on, connectivity=8)
        ids = np.unique(cc[max(0, int(b[1]) - a[1]):int(b[3]) - a[1] + 1, max(0, int(b[0]) - a[0]):int(b[2]) - a[0] + 1])
        ids = [i for i in ids if i]
        if not ids:
            continue
        x0, y0 = min(st[i][0] for i in ids), min(st[i][1] for i in ids)
        x1, y1 = max(st[i][0] + st[i][2] for i in ids), max(st[i][1] + st[i][3] for i in ids)
        if not 0.5 * s < y1 - y0 < 1.4 * s or not 0.3 * s < x1 - x0 < 3 * s or ppocr.sharpness(_soft(gray, (a[0] + x0, a[1] + y0, a[0] + x1, a[1] + y1))) >= 0.3:
            continue
        x0, y0, x1, y1 = a[0] + x0 - 4, a[1] + y0 - 4, a[0] + x1 + 4, a[1] + y1 + 4
        q = np.clip(gray[y0:y1, x0:x1].astype(np.float32) * 255.0 / max(60.0, p - 6), 0, 255).astype(np.uint8)
        images.append(dict(type="image", id=f"photo-{len(images) + 1}", x=int(x0), y=int(y0), bgr=cv2.merge([q] * 3), alpha=np.full(q.shape, 255, np.uint8)))
        T.append((x0, y0, x1, y1))
        _drop(pools, (x0 - 2, y0 - 2, x1 + 2, y1 + 2), W, H)
        n += 1
    return n


def _sliver(texts, b, s):
    """비스듬히 찍힌 긴 줄의 끄트머리인가: 글은 반듯하게 놓여 글자의 머리나 발만 얇은 띠로 남는다. 그 띠를 사진으로 두면 글이 겹쳐 보인다"""
    for e in texts:
        k = e["size"]
        if not e.get("rot") and b[3] - b[1] < 0.75 * k and e["y"] - 1.5 * k < (b[1] + b[3]) / 2 < e["y"] + 0.75 * k and b[0] > e["x"] - 0.4 * k:
            r = edit._right(e)
            if r - e["x"] > 10 * k and b[2] < r + 0.4 * k:
                return True
    return False


def patches(texts, maths, images, pools, gray, u, W, H, read, S):
    """초점이 나가 끝내 못 읽은 낱말: 뭉개진 얼룩으로 따라 그리지 않고 그 자리의 스캔을 그대로 둔다(사용자: "안 될 것 같으면 그냥 그 사진을"). 넣은 수"""
    e0 = leftovers._body(texts)
    if e0 is None:
        return 0
    s, T = e0["size"], [edit.bbox(e, W, H) for e in texts if not e.get("rot")]
    got, held = unsure(texts, gray, W, H), [im for im in images if im.get("_blur")]
    T = [edit.bbox(e, W, H) for e in texts if not e.get("rot")]
    images[:] = [im for im in images if not im.get("_blur")]
    for im in held:                                        # 이미 오려 둔 흐린 낱말은 획이 잡힌 만큼뿐이라 위아래가 잘렸다 → 그 줄의 높이로 다시 오린다
        b = [int(v) for v in edit.bbox(im, W, H)]
        k = min((e for e in texts if not e.get("rot") and abs(e["y"] - 0.33 * e["size"] - (b[1] + b[3]) / 2) < 0.4 * e["size"] and edit._right(e) - e["x"] > 3 * s),
                key=lambda e: max(e["x"] - b[2], b[0] - edit._right(e), 0), default=None)
        if k is not None:
            b[1], b[3] = min(b[1], int(k["y"] - 0.86 * k["size"])), max(b[3], int(k["y"] + 0.2 * k["size"]))
        got.append(b)
    for b, g in _groups(_nodots(_residue(texts, maths, images, gray, u, W, H, S), gray, s), s):
        if b[3] - b[1] < 0.2 * s or b[2] - b[0] < 0.2 * s or len(g) == 1 and _plain(gray, b):
            continue
        b = _grow(gray, b, s)
        w, h, cy = b[2] - b[0], b[3] - b[1], (b[1] + b[3]) / 2
        if not 0.3 * s < h < 1.5 * s or b[0] < 4 or b[1] < 4 or b[2] > W - 4 or b[3] > H - 4 or ppocr.sharpness(_soft(gray, b)) >= 0.3:
            continue
        if any(q[0] - 2 < (b[0] + b[2]) / 2 < q[2] + 2 and q[1] - 0.1 * s < cy < q[3] + 0.1 * s for q in T):
            continue
        got.append(list(b))
    # 글줄의 앞뒤·틈: 너무 흐려 획으로도 잡히지 않은 낱말은 옅은 그늘로만 남는다 → 줄 높이의 띠에서 글이 덮지 않은 그늘을 찾는다
    soft = _unruled(cv2.GaussianBlur(gray, (0, 0), 0.05 * s), s)
    busy = np.zeros((H, W), bool)
    for q in [edit.bbox(e, W, H) for e in list(texts) + list(maths) + list(images)]:
        busy[max(0, int(q[1])):int(q[3]) + 1, max(0, int(q[0]) - 2):int(q[2]) + 3] = True

    def shade(y0, y1, x0, x1):
        """띠 안에서 이어진 그늘들 [(왼쪽, 오른쪽)]"""
        z = soft[y0:y1, x0:x1].astype(np.float32)
        if z.size < 50:
            return []
        c = (z < np.percentile(z, 92) - 13).sum(0) * 1.0
        c[busy[(y0 + y1) // 2, x0:x1]] = -1
        on, out, k = c >= 2, [], int(0.75 * s)
        i = 0
        while i < len(on):
            if on[i]:
                j = i
                while j + 1 < len(on) and on[j + 1:j + 1 + k].any() and not (c[j + 1:j + 1 + k] < 0).any():
                    j += 1 + int(np.argmax(on[j + 1:j + 1 + k]))
                out.append((x0 + i, x0 + j + 1))
                i = j + 1
            else:
                i += 1
        return out
    lone = [e for e in texts if not e.get("rot") and edit._right(e) - e["x"] > 9 * s and 0.85 < e["size"] / s < 1.2]
    left, right = (min([e["x"] for e in lone], default=0), max([edit._right(e) for e in lone] + [b[2] for b in got if b[0] > 0.6 * W], default=0))
    for e in lone:                                         # 본문 줄마다 본문의 너비 안에서
        y0, y1 = int(e["y"] - 0.86 * e["size"]), int(e["y"] + 0.2 * e["size"])
        if y0 < 4 or y1 > H - 4 or len(lone) < 5:
            continue
        for a, b in shade(y0, y1, max(4, int(left - 0.3 * s)), min(W - 4, int(right + 0.3 * s))):
            q = (a, y0, b, y1)
            if b - a > 0.45 * s and not (soft[y0 - int(0.35 * s):y0, a:b] < np.percentile(soft[y0:y1, a:b], 92) - 13).any(0).mean() > 0.5 and ppocr.sharpness(_soft(gray, q)) < 0.33:
                got.append(list(q))
    for b in got:                                          # 잡힌 낱말도 옆으로 이어진 그늘 끝까지
        part = shade(b[1], b[3], max(4, int(b[0] - 14 * s)), min(W - 4, int(b[2] + 14 * s)))
        for a, c in part + part[::-1]:                     # 가운뎃점 너머('밤 · 달은')까지
            z = busy[(b[1] + b[3]) // 2, int(min(c, b[2])):int(max(a, b[0])) + 1]
            if a < b[2] + 1.1 * s and c > b[0] - 1.1 * s and not z.any():
                b[0], b[2] = min(a, b[0]), max(c, b[2])
    got.sort()
    row = lambda a, b: abs((a[1] + a[3]) - (b[1] + b[3])) / 2 < 0.45 * s
    out = []
    for b in got:                                          # 한 줄에 이어진 낱말들은 한 조각으로
        p = next((k for k in out if row(k, b) and b[0] - k[2] < 1.2 * s and k[0] - b[2] < 1.2 * s), None)
        if p:
            p[:] = [p[0], min(p[1], b[1]), max(p[2], b[2]), max(p[3], b[3])]
        else:
            out.append(b)
    n = 0
    for b in out:
        # 낱말의 앞 글자만 읽힌 것('도' + 흐린 '는'): 그 낱말까지 함께 스캔으로
        q = next((e for e in texts if not e.get("rot") and " " in e["text"].strip() and row(edit.bbox(e, W, H), b) and -0.3 * s < b[0] - edit._right(e) < 0.26 * s and b[0] > e["x"]), None)
        if q is not None:
            a, t = edit._right(q), q["text"].rstrip()
            q.update(text=t[:t.rindex(" ")].rstrip(), fit=None)
            c = int(edit._right(q) + 0.12 * s)
            z = soft[max(0, int(q["y"] - 0.86 * q["size"])):int(q["y"] + 0.2 * q["size"]), int(a):int(a + 0.7 * s)].astype(np.float32)
            z = z < np.percentile(z, 92) - 13 if z.size > 50 else np.zeros((1, 1), bool)
            i = np.nonzero(~z.any(0))[0]                   # 글 끝에 바로 붙은 잉크가 획의 번짐뿐이고 그 뒤에 낱말 사이의 틈이 있으면 딴 낱말이다
            i = next((int(k) for k in i if k < 0.35 * s and not z[:, k:k + max(2, int(0.14 * s))].any()), None)
            if i is not None:
                q["text"], b[0] = t, max(b[0], int(a) + i)
            elif ppocr.sharpness(_soft(gray, (c, b[1], int(a), b[3]))) < 0.33:
                b[0] = c
                T[:] = [edit.bbox(e, W, H) for e in texts if not e.get("rot")]
            else:
                q["text"] = t
        area = lambda q: max(0, min(q[2], b[2]) - max(q[0], b[0])) * max(0, min(q[3], b[3]) - max(q[1], b[1]))
        if any(area(q) > 0.15 * min((b[2] - b[0]) * (b[3] - b[1]), (q[2] - q[0]) * (q[3] - q[1])) for q in T):      # 이미 읽은 글을 덮지 않는다
            continue
        side = any(row(q, b) and max(q[0] - b[2], b[0] - q[2]) < 2.5 * s and q[2] - q[0] > 2 * s for q in T)      # 글줄에 이어진 낱말
        if not side:                                       # 홀로 선 것은 글로 보이는 줄만(쪽 머리말·쪽 번호)
            t, conf, _ = _read(gray, b, read)
            if (len(re.findall("[가-힣A-Za-z0-9]", t)) < 2 or conf < 45 or b[2] - b[0] < 0.8 * s) and not any(area(edit.bbox(im, W, H)) > 200 for im in held):
                continue
        if _inkless(gray, [max(0, int(v)) for v in b], s):
            continue
        keep, got_ = regain(b, texts, gray, soft, s, W, H, read) if side else ([b], [])
        texts += got_
        BACK.extend(e["text"] for e in got_)
        T += [edit.bbox(e, W, H) for e in got_]
        for c in keep:
            x0, y0, x1, y1 = c[0] - 3, c[1] - 3, c[2] + 3, c[3] + 3
            z = gray[y0:y1, x0:x1].astype(np.float32)
            z = np.clip(z * 255.0 / max(60.0, float(np.percentile(z, 90)) - 8), 0, 255).astype(np.uint8)
            if _sliver(texts, c, s):
                continue
            if (z < 222).mean() < 0.012:                   # 글씨가 없는 빈 종이다(밑줄 위의 빈칸)
                continue
            images.append(dict(type="image", id=f"photo-{len(images) + 1}", x=int(x0), y=int(y0), bgr=cv2.merge([z] * 3), alpha=np.full(z.shape, 255, np.uint8)))
        _drop(pools, (b[0] - 0.12 * s, b[1] - 0.2 * s, b[2] + 0.12 * s, b[3] + 0.2 * s), W, H)
        n += 1
    n += faint(texts, maths, images, pools, gray, s, W, H)
    undot(texts, images, gray, s, W, H)
    for im in held:                                        # 다시 오리지 못한 것은 처음 것 그대로
        b = edit.bbox(im, W, H)
        if any(q[0] - 3 <= (b[0] + b[2]) / 2 <= q[2] + 3 and q[1] <= (b[1] + b[3]) / 2 <= q[3] for q in T):
            continue
        if not any(k["x"] <= (b[0] + b[2]) / 2 <= k["x"] + k["bgr"].shape[1] and k["y"] <= (b[1] + b[3]) / 2 <= k["y"] + k["bgr"].shape[0] for k in images):
            images.append(im)
    return n


def spots(texts, pools, gray, W, H):
    """글자로 읽힌 까만 점(성도의 별 '①.', 큰 별 속의 흰 'e') → 둥근 점으로. 바꾼 수"""
    n, body = 0, (leftovers._body(texts) or {}).get("size")
    flat = []

    def look(z):
        for q in z:
            look(q["items"]) if q.get("type") == "group" else flat.append(q)
    for z in pools:
        look(z)
    for e in list(texts):
        c = e["text"].replace(" ", "")
        white = np.mean(e["bgr"]) > 170
        if not 0 < len(c) <= 2 or re.search("[가-힣]", c) or e.get("rot") or not body or not white and e["size"] > 0.75 * body:
            continue
        b = [int(v) for v in edit.bbox(e, W, H)]
        cx, cy = min(W - 1, (b[0] + b[2]) // 2), min(H - 1, (b[1] + b[3]) // 2)
        m = int(1.3 * body)
        x0, y0 = max(0, cx - m), max(0, cy - m)
        z = gray[y0:cy + m, x0:cx + m]
        on = (z < (float(np.percentile(z, 90)) + float(z.min())) / 2).astype(np.uint8)
        on = cv2.morphologyEx(on, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        k, cc, st, ct = cv2.connectedComponentsWithStats(on, connectivity=8)
        i = int(cc[cy - y0, cx - x0])
        if not i:
            continue
        x, y, w, h, a = [int(v) for v in st[i]]
        if not (0.75 < w / h < 1.33 and a > 0.72 * w * h and w < 1.6 * body and x > 0 and y > 0 and x + w < z.shape[1] and y + h < z.shape[0]):
            continue
        if not white and max(b[2] - b[0], b[3] - b[1]) > 1.6 * max(w, h):
            continue
        texts[:] = [k_ for k_ in texts if k_ is not e]
        X, Y = float(ct[i][0] + x0 + 0.5), float(ct[i][1] + y0 + 0.5)
        r = float(np.sqrt(a / np.pi))
        if not any(q.get("type") == "ellipse" and q.get("bgr") is not None and abs(q["cx"] - X) < 0.5 * r and abs(q["cy"] - Y) < 0.5 * r and max(q["rx"], q["ry"]) > 0.6 * r for q in flat):
            v = int(np.percentile(z[cc == i], 30))
            v = 0 if v < 70 else v
            pools[0].append(dict(type="ellipse", cx=X, cy=Y, rx=r, ry=r, bgr=np.array([v] * 3, np.uint8)))
        n += 1
    return n


def junk(texts, gray, W, H):
    """잘못 읽은 짧은 글('− 1 −'의 앞을 'φ−'로): 그린 모양이 스캔과 딴판이면 지우고 다시 읽게 한다. 지운 글"""
    out, body = [], (leftovers._body(texts) or {}).get("size")
    for e in list(texts):
        c = e["text"].replace(" ", "")
        if not 0 < len(c) <= 3 or re.search("[가-힣]", c) or e.get("rot") or e.get("rise") or np.mean(e["bgr"]) > 170:
            continue
        if body and e["size"] < 0.34 * body:                 # 본문의 1/3도 안 되는 낱글자는 얼룩이다
            texts[:] = [k for k in texts if k is not e]
            out.append(e["text"])
            continue
        b = [int(v) for v in edit.bbox(e, W, H)]
        r = variables._scan(gray, b[0], b[2], b[1] - 3, b[3] + 3, 2)
        q = variables.tight(e["face"], e["text"])
        if r is None or not q or q[3] <= q[1]:
            continue
        if len(c) >= 3 and re.fullmatch("[A-Z][0-9]+", c) and e.get("score", 0) >= 0.72:      # 'M71': 옆을 지나는 선이 붙어 모양이 달라 보일 뿐이다
            continue
        h, w = (q[3] - q[1]) / 200 * e["size"], (q[2] - q[0]) / 200 * e["size"]
        a = r[0].shape
        if variables._match(r[0], e["face"], e["text"]) < 0.5 and (abs(np.log(a[0] / h)) > 0.35 or abs(np.log(a[1] / w)) > 0.35):
            # 줄 맞추기가 옆으로 밀어 놓은 글('③ 0'이 11px)은 잘못 읽은 것이 아니다: 바로 옆에 같은 모양이 있으면 그 자리로(1066)
            near = []
            for d in (-0.5, -0.25, 0.25, 0.5):
                z = variables._scan(gray, b[0] + d * e["size"], b[2] + d * e["size"], b[1] - 3, b[3] + 3, 2)
                if z is not None and abs(np.log(z[0].shape[0] / h)) < 0.2 and abs(np.log(z[0].shape[1] / w)) < 0.2:
                    near.append((variables._match(z[0], e["face"], e["text"]), z[1][0]))
            if near and max(near)[0] > 0.72:
                e["x"] = float(max(near)[1] - q[0] / 200 * e["size"])
                continue
            texts[:] = [k for k in texts if k is not e]
            out.append(e["text"])
    return out


def _soft(gray, b):
    z = gray[b[1]:b[3], b[0]:b[2]].astype(np.float32)
    dark = float(np.percentile(z, 3))
    return np.clip((244 - z) / max(40.0, 244 - dark), 0, 1)


def _plain(gray, b):
    """글자일 수 없는 획: 속이 찬 둥근 점(별), 곧고 가는 선 토막. 성도 한 쪽에 백 개가 넘어, 하나하나 읽어 보면 1분이 더 걸렸다"""
    z = gray[b[1]:b[3], b[0]:b[2]]
    if min(z.shape) < 3:
        return True
    on = z < (float(z.max()) + float(z.min())) / 2
    w, h = z.shape[1], z.shape[0]
    if 0.72 < w / h < 1.38 and on.mean() > (0.56 if max(w, h) < 14 else 0.66) and on[h // 2, w // 2] and not on[[0, 0, -1, -1], [0, -1, 0, -1]].any():
        return True
    ys, xs = np.nonzero(on)
    if len(xs) < 5:
        return True
    (_, (p, q), _) = cv2.minAreaRect(np.stack([xs, ys], 1).astype(np.float32))
    p, q = min(p, q) + 1, max(p, q) + 1
    c = max(cv2.findContours(on.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], key=cv2.contourArea)
    if min(w, h) > 7 and cv2.contourArea(c) > 0.83 * cv2.contourArea(cv2.convexHull(c)) and len(xs) > 0.9 * cv2.contourArea(c):
        return True                                        # 속이 찬 볼록한 모양: 화살촉·세모
    # 곧은 막대: 점선의 토막·이끎선. 비스듬한 것은 짧고 뭉툭해도 글자가 아니다
    slant = abs(np.corrcoef(xs, ys)[0, 1]) > 0.6 if np.ptp(xs) and np.ptp(ys) else False
    return p < 0.42 * q and len(xs) > 0.7 * p * q or p < 0.09 * q or slant and p < 0.5 * q and len(xs) > 0.5 * p * q


SEEN, BACK = {}, []


def _read(gray, b, read):
    key = tuple(int(v) for v in b)
    if key not in SEEN:
        SEEN[key] = _read3(gray, b, read)
    return SEEN[key]


def _read3(gray, b, read):
    best = None
    for m in (3, 6, 10):
        if best and (best[1] < 45 or best[1] > 98.5):       # 글이 아니거나 이미 또렷하다
            break
        ink, _ = ranked.gray_line(gray, (b[0] - m, b[1] - m, b[2] + m, b[3] + m))
        v = read(ink) if ink is not None else None
        if v and v["words"] and (best is None or v["conf"] > best[1]):
            best = (" ".join(v["words"]), v["conf"], min(list(v["probs"]) or [0]))
    return best or ("", 0, 0)


def _seat(ink, b, t, F, sizes, gap=True):
    """글 t를 쪽의 글꼴들로 그려 스캔 잉크와 가장 잘 겹치는 것: (닮음, 글꼴, 크기, 글상자, 낱말 사이)"""
    best = None
    c = t.replace(" ", "")
    for f in F:
        if not all(f.supports(k) for k in c):
            continue
        q = variables.tight(f, t)
        if not q or q[3] <= q[1] or q[2] <= q[0]:
            continue
        size = ink.shape[0] / ((q[3] - q[1]) / 200)
        if not t.count(" "):                               # 높이가 낮은 글(ㄷ, 가로획뿐인 글)은 1px에도 크기가 흔들린다: 폭도 함께
            size = 0.5 * (size + ink.shape[1] / ((q[2] - q[0]) / 200))
        if not 0.62 * sizes[0] < size < 1.35 * sizes[1]:
            continue
        wide, n = (q[2] - q[0]) / 200 * size, t.count(" ")
        if not wide - 0.35 * size * n - 0.09 * wide - 2.0 < ink.shape[1] < wide + 0.4 * size * n + 0.09 * wide + 2.0:
            continue
        m = variables._match(ink, f, t)
        if best is None or m > best[0] + 0.004:
            best = (m, f, size, q, (ink.shape[1] - wide) / n if n else 0.0)
    return best


def _drop(pools, b, W, H):
    """그 자리의 조각을 그림 묶음 속에서도 뺀다"""
    x0, y0, x1, y1 = b[0] - 2.5, b[1] - 2.5, b[2] + 2.5, b[3] + 2.5
    inside = lambda q: q[0] >= x0 and q[1] >= y0 and q[2] <= x1 and q[3] <= y1
    for z in pools:
        for g in list(z):
            if "table" in g or g.get("type") == "image":
                continue
            if inside(edit.bbox(g, W, H)):
                z[:] = [k for k in z if k is not g]
            elif g.get("type") == "group":
                keep = [i for i in g["items"] if not inside(edit.bbox(i, W, H))]
                if len(keep) < len(g["items"]):
                    g["items"][:] = keep
                    if not keep:
                        z[:] = [k for k in z if k is not g]


def _shaky(ink, t, low):
    """초점이 나간 자리에서 억지로 읽은 것인가: 낱글자, 글자마다 또렷하지 않은 낱말, 사전에 없는 말('고려로', '달어')은 스캔 그대로 두는 편이 낫다"""
    k = ppocr.sharpness(ink)
    # 눈금의 '0', 그림의 'X', 보기의 'ㄷ', 쪽 번호는 여기서 거르지 않는다: 낱자는 모양까지 따로 본다(_lone)
    if k >= 0.4 or re.fullmatch(r"[0-9A-Zㄱ-ㅎ+]|\d{1,2}[.)]|\(\d{1,2}\)|- ?\d{1,3} ?-|[+=−] ?[가-힣A-Z0-9]", t.strip()):
        return False
    L = korean_lm.lexicon()
    odd = any(len(w) >= 2 and not L.known(w) and not L.backed(w) for _, _, w in korean_lm.words_of(t))
    odd |= any(len(w) >= 2 and not L.count(w) and not L.backed(w) for _, _, w in korean_lm.words_of(t)) and k < 0.33
    return odd and low < 0.97 or k < 0.33 and (len(re.findall("[가-힣A-Za-z0-9]", t)) < 2 or low < 0.9)


def _lone(ink, b, t, F, sizes, texts):
    """낱글자: 모양으로 가장 닮은 글자와 읽은 글자가 같거나, 모양이 뚜렷이 하나일 때"""
    if ink.mean() > 0.62 or t in "0OoㅇQ" and ink.shape[1] > 0.88 * ink.shape[0]:      # 꽉 찬 점(별·꼭짓점)과 동그라미(천체 기호)는 글자가 아니다
        return None
    t = {"O": "0"}.get(t, t)
    P = []
    if t in ONE:                                          # 읽은 글자부터: 그 모양이 아니면 나머지를 다 그려 볼 것도 없다
        r = _seat(ink, b, t, F, sizes)
        if r is None or r[0] < 0.78:
            return None
        P.append((r[0], t, r))
    for c in ONE:
        r = _seat(ink, b, c, F[:3], sizes) if c != t else None
        if r:
            P.append((r[0], c, r))
    if not P:
        return None
    P.sort(key=lambda p: -p[0])
    m, c, r = P[0]
    said = next((p for p in P[:4] if p[1] == t or p[1].lower() == t.lower() and t.isalpha()), None)
    if said and said[0] > max(0.8, m - 0.05):
        return said[1], said[2]
    other = next((p[0] for p in P if p[1].lower() != c.lower() and {p[1], c} not in ({"0", "O"},)), 0)
    return (c, r) if m > 0.93 and m - other > 0.05 else None


def _dark25(gray, b):
    """상자 안 잉크의 진한 쪽 4분위"""
    v = gray[max(0, int(b[1])):int(b[3]) + 1, max(0, int(b[0])):int(b[2]) + 1]
    v = v[v < 190]
    return float(np.percentile(v, 25)) if v.size > 15 else None


def _tail(texts, b, c, whole, pools, W, H):
    """이름표에서 떨어져 나온 끝 글자('상현' + '달'): 붙여서 사전에 있는 말이 되면 그 글에 붙인다"""
    for e in texts:
        z, t = e["size"], e["text"].rstrip()
        w = t.replace(" ", "")
        if e.get("rot") or not re.fullmatch("[가-힣]{1,4}", w) or not -0.1 * z < b[0] - edit._right(e) < 0.8 * z or abs((b[1] + b[3]) / 2 - e["y"] + 0.35 * z) > 0.2 * z \
                or not 0.55 * z < b[3] - b[1] < 1.2 * z or not (korean_lm.lexicon().known(w + c) or korean_lm.lexicon().backed(w + c)):
            continue
        q = dict(e, text=t + (" " if len(t) == 2 * len(w) - 1 > 1 else "") + c, fit=None)
        k = q["text"].count(" ")
        if k:
            q["wsp"] = float(q.get("wsp") or 0) + (b[2] + 0.03 * z - edit._right(q)) / k
        elif abs(edit._right(q) - b[2]) > 0.35 * z:
            continue
        e.update(q)
        _drop(pools, whole, W, H)
        return True
    return False


CODE = re.compile(r"[A-Z]{1,3}\d{1,4}|\d{1,3}°")


def relabel(texts, maths, pools, gray, W, H, read):
    """그림 속 이름표를 스캔에서 그대로 한 번 더 읽는다(1062): 격자선을 떼며 획까지 떨어져 '견우성'을 '겨으서'로, 'M57'을 '45'와 조각으로 읽었다.
    아는 말이 아닌 이름표와 옆에 글자 키의 조각이 남은 이름표만, 새로 읽은 것이 또렷하고(98%) 아는 말이거나 'M57' 꼴이고 스캔에 더 잘 겹칠 때 바꾼다"""
    L, said = korean_lm.lexicon(), []
    known = lambda w: bool(re.fullmatch("[가-힣]{2,7}", w)) and (L.known(w) or L.backed(w) or re.fullmatch("[가-힣]{1,5}(성|자리|별)", w) is not None)
    use = {}
    for e in texts:
        if not e["face"].italic and e["face"].weight in (400, 500, 600, 700):
            use.setdefault(id(e["face"]), [e["face"], 0])[1] += len(e["text"])
    F = [f for f, _ in sorted(use.values(), key=lambda v: -v[1])[:6]]
    sizes = np.percentile([e["size"] for e in texts] or [20], [5, 95])
    for e in list(texts):
        t, s = e["text"].strip(), e["size"]
        if e.get("rot") or e.get("rise") or e.get("_rev") or " " in t or not re.fullmatch("[가-힣]{2,6}|[0-9A-Za-z]{1,4}", t) or known(t) or np.mean(e["bgr"]) > 170:
            continue
        x0, x1, y0, y1 = e["x"], edit._right(e), e["y"] - 0.85 * s, e["y"] + 0.16 * s
        if any(q is not e and abs(q["y"] - e["y"]) < 0.4 * s and q["x"] < x1 + 1.2 * s and edit._right(q) > x0 - 1.2 * s for q in texts if not q.get("rot")):
            continue                                       # 줄의 한 토막이다
        P = []                                             # 옆에 남은 글자 키의 조각(별자리 선 묶음 속에 든 것도)
        for z in pools[1:]:
            for g in z:
                for v in g["items"] if g.get("type") == "group" and "table" not in g else [g]:
                    if v.get("type") in ("group", "path", "line", "polyline"):
                        q = edit.bbox(v, W, H)
                        if q[2] - q[0] < 1.6 * s and 0.45 * s < q[3] - q[1] < 1.15 * s and min(q[3], y1) - max(q[1], y0) > 0.7 * (q[3] - q[1]) and q[2] > x0 - 2.5 * s and q[0] < x1 + 2.5 * s:
                            P.append(q)
        ends = []
        for side in (-1, 1):                               # 가까운 것부터 하나씩 늘려 본 왼쪽 끝·오른쪽 끝
            at = [x0 if side < 0 else x1]
            for q in sorted(P, key=lambda q: side * (q[0] + q[2])):
                if side < 0 and x0 - 2.5 * s < q[0] < at[-1] - 0.1 * s and q[2] > at[-1] - 0.4 * s:
                    at.append(q[0])
                if side > 0 and x1 + 2.5 * s > q[2] > at[-1] + 0.1 * s and q[0] < at[-1] + 0.4 * s:
                    at.append(q[2])
            ends.append(at[:3])
        best = None
        for x0 in ends[0]:
            for x1 in ends[1]:
                if not re.search("[가-힣]", t) and len(ends[0]) == len(ends[1]) == 1:
                    continue
                b = (int(x0 - 0.06 * s), int(y0), int(x1 + 0.06 * s) + 1, int(y1) + 1)
                if b[0] < 4 or b[1] < 4 or b[2] > W - 4 or b[3] > H - 4:
                    continue
                w, conf, low = _read3(gray, b, read)
                w = re.sub(r"[\s,.|/\\'·-]+$|^[\s,.|/\\'·-]+", "", w).replace(" ", "")
                if w == t or conf < 98 or low < 0.95 or not (known(w) or CODE.fullmatch(w)) or re.search("[가-힣]", t) and abs(len(w) - len(t)) > 1:
                    continue
                z = gray[b[1]:b[3], b[0]:b[2]]
                dark = z < 0.5 * (float(np.percentile(z, 90)) + float(np.percentile(z, 2)))
                ys, xs = np.nonzero(dark.sum(1) > 1)[0], np.nonzero(dark.sum(0) > 1)[0]
                if len(ys) < 5 or len(xs) < 5:
                    continue
                k = (b[0] + int(xs[0]), b[1] + int(ys[0]), b[0] + int(xs[-1]) + 1, b[1] + int(ys[-1]) + 1)
                mate = [q for q in texts if q is not e and CODE.fullmatch(q["text"].strip(" .,·")) and CODE.fullmatch(w)]
                if len(mate) >= 2 and conf > 99.5 and low > 0.98:       # 'M57'은 'M56'·'M29'와 한 벌이다: 그 글꼴·크기로 폭이 맞으면 된다(위에 별이 걸쳐 겹침은 낮다)
                    f = max((q["face"] for q in mate), key=lambda c: sum(c is q["face"] for q in mate))
                    m_ = [q for q in mate if q["face"] is f]
                    size, q = float(np.median([v["size"] for v in m_])), variables.tight(f, w)
                    off = abs(np.log((q[2] - q[0]) / 200 * size / (k[2] - k[0]))) if q else 1
                    if off < 0.15 and (best is None or 1 - off > best[0][0]):
                        best = (1 - off, f, size, q, m_[0]["bgr"]), k, w, b
                    continue
                r, old = _seat(_soft(gray, k), k, w, F, sizes), _seat(_soft(gray, k), k, t, F, sizes)
                if r is None or r[0] < 0.62 or old is not None and r[0] < old[0] + 0.02:
                    continue
                if best is None or r[0] > best[0][0]:
                    best = r, k, w, b
        if best is None:
            continue
        (m, f, size, q, _), k, w, b = best
        if isinstance(_, np.ndarray):
            e["bgr"] = np.array(_).copy()
        e.update(text=w, face=f, size=float(size), fit=None, wsp=0.0, score=float(m), x=float((k[0] + k[2]) / 2 - (q[0] + q[2]) / 400 * size), y=float(k[3] - q[3] / 200 * size))
        _drop(pools[1:], b, W, H)
        said.append(f"{t} → {w}")
    return said + _wide(texts, pools, gray, W, H, read, F, sizes, known)


def _wide(texts, pools, gray, W, H, read, F, sizes, known):
    """글자 사이를 넓게 벌린 이름표('은 하 수')가 조각으로 남은 것: 한 줄에 놓인 조각들을 함께 읽어 아는 말이면 벌린 채로 놓는다"""
    s, said = float(np.median([e["size"] for e in texts] or [20])), []
    T = [edit.bbox(e, W, H) for e in texts if not e.get("rot")]
    P = []
    for z in (pools[1], pools[3]) if len(pools) > 3 else ():
        for g in z:
            q = edit.bbox(g, W, H) if g.get("type") in ("group", "path") and "table" not in g else None
            if q and 0.3 * s < q[2] - q[0] < 8 * s and 0.2 * s < q[3] - q[1] < 1.3 * s:
                P.append(q)
    P.sort(key=lambda q: -(q[3] - q[1]))
    while P:
        c, more = list(P.pop(0)), True
        n = 1
        while more:
            more = [q for q in P if min(q[3], c[3]) - max(q[1], c[1]) > 0.6 * min(q[3] - q[1], c[3] - c[1]) and q[0] < c[2] + 1.6 * s and q[2] > c[0] - 1.6 * s]
            P = [q for q in P if not any(q is v for v in more)]
            for q in more:
                c, n = [min(c[0], q[0]), min(c[1], q[1]), max(c[2], q[2]), max(c[3], q[3])], n + 1
        b = (int(c[0]) - 1, int(c[1]) - 1, int(c[2]) + 2, int(c[3]) + 2)
        if c[3] - c[1] < 0.6 * s or not 2.2 * s < c[2] - c[0] < 12 * s or b[0] < 4 or b[1] < 4 or b[2] > W - 4 or b[3] > H - 4 or any(q[0] < c[2] and q[2] > c[0] and q[1] < c[3] and q[3] > c[1] for q in T):
            continue
        w, conf, low = _read3(gray, b, read)
        w = w.replace(" ", "")
        if conf < 98 or low < 0.95 or not re.fullmatch("[가-힣]{2,5}", w) or not known(w) or c[2] - c[0] < 1.25 * len(w) * (c[3] - c[1]):
            continue
        t = " ".join(w)
        r = _seat(_soft(gray, b), b, t, F, sizes)
        if r is None or r[0] < 0.5:
            continue
        m, f, size, q, ws = r
        e0 = min(texts, key=lambda e: abs(e["y"] - b[3]) + abs(e["x"] - b[0]))
        d = _dark25(gray, b)
        e = dict(e0, text=t, size=float(size), face=f, fit=None, score=float(m), wsp=float(ws), x=float(b[0] - q[0] / 200 * size), y=float(b[3] - q[3] / 200 * size))
        for k in ("id", "blk", "role", "ul", "st", "hl", "alts", "ctx", "rot", "rise"):
            e.pop(k, None)
        e["bgr"] = np.array([int(np.clip((d or 0) - 40, 0, 140))] * 3, np.uint8)
        texts.append(e)
        _drop(pools[1:], b, W, H)
        said.append(t)
    return said


def _slid(texts, b, c, gray, F, small):
    """줄이 제자리보다 오른쪽에 놓여 첫 글자의 잉크가 삐져나온 것인가: 그 글자를 또 넣으면 '++50°', '22차 지필평가'가 된다(1063).
    그 글자부터 줄 끝까지의 잉크에 줄을 다시 맞춘다. 맞춘 줄의 글 또는 None"""
    H, W = gray.shape
    for e in texts:
        t, z = e["text"].strip(), e["size"]
        if e.get("rot") or len(t) < 2 or not (c == t[0] or c in "+" and t[0] in "-−·") or abs((b[1] + b[3]) / 2 - e["y"] + 0.35 * z) > 0.35 * z \
                or not (b[0] + 0.1 * z < e["x"] < b[2] + 0.3 * z):
            continue
        y0, y1, x1 = int(max(0, e["y"] - 0.95 * z)), int(min(H, e["y"] + 0.25 * z)), int(min(W, edit._right(e) + 0.7 * z))
        on = (gray[y0:y1, b[0]:x1] < 178)
        col, x, last = on.any(0), 0, 0
        while x < len(col) and x - last < max(0.5 * z, 4):
            last = x if col[x] else last
            x += 1
        rows = np.flatnonzero(on[:, :last + 1].any(1))
        if not len(rows):
            continue
        q = (b[0], y0 + int(rows[0]), b[0] + last + 1, y0 + int(rows[-1]) + 1)
        ink = _soft(gray, q)
        one = _seat(ink, q, c + t[1:], [e["face"]], small)
        if one is None or one[0] < 0.55:                   # 굵기는 바꾸지 않는다
            one = _seat(ink, q, c + t[1:], [f for f in F if f.weight == e["face"].weight], small)
        two = _seat(ink, q, c + t, [e["face"]], small)
        if one is None or one[0] < 0.55 or two is not None and two[0] > one[0]:
            continue
        m, f, size, g, ws = one
        e.update(text=c + t[1:], x=float(q[0] - g[0] / 200 * size), y=float(q[3] - g[3] / 200 * size), size=float(size), face=f, wsp=float(ws), fit=None)
        return e["text"]
    return None


def _again(texts, b, c, s):
    """비스듬한 줄의 낱말: 글은 반듯하게 놓여 끝의 낱말이 제 자리에서 조금 벗어난다. 그 남은 획을 또 읽어 '미분하고'가 겹쳐 찍혔다"""
    for e in texts:
        t = e["text"].replace(" ", "")
        if len(c) < 2 or c not in t or e.get("rot") or min(abs(e["y"] - b[3]), abs(e["y"] - 0.8 * e["size"] - b[1])) > 0.8 * s:
            continue
        xs = [q for q, k in zip(edit.char_layout(e)[0], e["text"]) if k != " "]
        for i in range(len(t) - len(c) + 1):
            if t[i:i + len(c)] == c and i + len(c) <= len(xs) and abs(xs[i][0] - b[0]) < 0.6 * s and abs(xs[i + len(c) - 1][1] - b[2]) < 0.6 * s:
                return True
    return False


def words(texts, maths, images, pools, gray, u, W, H, read, S):
    """놓은 글 목록"""
    e0 = leftovers._body(texts)
    if e0 is None:
        return []
    s, use = e0["size"], {}
    for e in texts:
        if not e["face"].italic:
            use.setdefault(id(e["face"]), [e["face"], 0])[1] += len(e["text"])
    F = [f for f, _ in sorted(use.values(), key=lambda v: -v[1])[:6]]
    small = np.percentile([e["size"] for e in texts], [5, 95])
    said, T = [], [edit.bbox(e, W, H) for e in list(texts) + list(maths) if not e.get("rot")]
    for b, g in _groups(_nodash(_nodots(_residue(texts, maths, images, gray, u, W, H, S), gray, s), s), s):
        if b[3] - b[1] < 0.16 * s or b[2] - b[0] < 0.12 * s:
            continue
        b = whole = _grow(gray, b, s)
        w, h, cx, cy = b[2] - b[0], b[3] - b[1], (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        if any(q[0] - 2 < cx < q[2] + 2 and q[1] - 0.1 * s < cy < q[3] + 0.1 * s for q in T):      # 이미 글이 있는 자리(조금 비켜 놓인 낱말의 획)
            continue
        if not 0.3 * s < h < 1.4 * s or w < 0.2 * s or b[0] < 3 or b[1] < 3 or b[2] > W - 3 or b[3] > H - 3:
            continue
        if len(g) == 1 and _plain(gray, b):
            continue
        ink = _soft(gray, b)
        t, conf, low = _read(gray, b, read)
        t = re.sub(r"\s+", " ", t).strip()
        m = re.fullmatch(r"([A-Za-z가-힣0-9°]{2,})\s*[/|\\]", t) or re.fullmatch(r"[/|\\]\s*([A-Za-z가-힣0-9°]{2,})", t)
        if m and len(g) > 2:                               # 'M57 /': 끝에 딸려 온 그림의 선은 뗀다
            g = sorted(g)
            g = g[:-1] if t.startswith(m[1]) else g[1:]
            t, b = m[1], (min(q[0] for q in g), min(q[1] for q in g), max(q[2] for q in g), max(q[3] for q in g))
            ink = _soft(gray, b)
        if re.match("[·•‧][가-힣]{2}", t) and len(g) > 1 and conf < 99.5:      # '─ 온도계': 이끎선의 끝을 가운뎃점으로 읽었다
            k = sorted(g)
            while len(k) > 1 and k[0][3] - k[0][1] < 0.3 * (b[3] - b[1]):
                k = k[1:]
            t, b = t[1:], (min(q[0] for q in k), min(q[1] for q in k), max(q[2] for q in k), max(q[3] for q in k))
            ink = _soft(gray, b)
        if len(t) == 1 and t in "①②③④⑤⑥⑦⑧⑨" and len(g) >= 3:       # 괄호와 숫자가 따로 떨어져 있으면 동그라미가 아니라 '(1)'이다
            k = sorted(g)
            if all(p[2] <= q[0] + 1 for p, q in zip(k, k[1:])):
                t = "(%d)" % ("①②③④⑤⑥⑦⑧⑨".index(t) + 1)
        c = t.replace(" ", "")
        if _again(texts, b, c.strip(",."), s):
            _drop(pools, whole, W, H)
            continue
        if not c or _shaky(ink, t, low):
            continue
        if low >= 0.9 and re.fullmatch("[가-힣]", c) and _tail(texts, b, c, whole, pools, W, H):
            said.append(c)
            continue
        if len(c) == 1:
            k = _slid(texts, b, c, gray, F, small)
            if k:
                said.append("제자리로 " + k)
                _drop(pools, whole, W, H)
                continue
        if len(c) == 1 or w < 1.15 * s and len(c) < 3 and conf < 90:
            r = _lone(ink, b, c, F, small, texts)
            if r is None and len(g) > 1 and len(c) == 1:   # 옆의 테두리 부스러기가 함께 묶였다: 가장 큰 덩어리만
                k = max(g, key=lambda q: q[4])
                if k[4] > 0.7 * sum(q[4] for q in g):
                    b = tuple(k[:4])
                    ink = _soft(gray, b)
                    r = _lone(ink, b, c, F, small, texts)
            if r is None:
                continue
            t, r = r
        else:
            page_ = re.fullmatch(r"[-−–](\d{1,3})[-−–]", c) if b[1] > 0.9 * H and abs(cx - W / 2) < 0.1 * W else None
            if page_:                                        # 쪽 번호 '- 1 -'
                t, conf, low = "- %s -" % page_[1], max(conf, 90 if conf > 70 else 0), 1
            t = re.sub(r"^[-—–](?=\d)", "−", t)
            if conf < 90 or low < 0.6 or not GOOD.fullmatch(t) or not re.search(r"[가-힣ㄱ-ㅎA-Za-z0-9①-⑳㉠-㉭]", t):
                continue
            r = _seat(ink, b, t, F, small)
            if r is None or r[0] < (0.6 if len(c) > 3 else 0.68):
                continue
        m, f, size, q, ws = r
        if len(c) <= 2 and size < 0.8 * small[0]:            # 이 쪽의 가장 작은 글보다도 훨씬 작은 한두 글자는 칠한 무늬의 얼룩이다(막대 속의 'B')
            continue
        near = min((e for e in texts if e["face"] is f and "_rev" not in e and np.mean(e["bgr"]) < 170), key=lambda e: abs(np.log(e["size"] / size)) + 0.0006 * (abs(e["y"] - b[3]) + 0.3 * abs(e["x"] - b[0])), default=e0)
        if abs(near["size"] / size - 1) < 0.07:
            size = near["size"]
        e = dict(near, text=t, size=float(size), face=f, fit=None, score=float(m), wsp=float(ws), x=float(b[0] - q[0] / 200 * size), y=float(b[3] - q[3] / 200 * size))
        for k in ("id", "blk", "role", "ul", "st", "hl", "alts", "ctx"):
            e.pop(k, None)
        d = _dark25(gray, b)                               # 회색으로 찍힌 빈칸 번호 '(1)': 둘레의 검은 글보다 뚜렷이 옅으면 회색으로
        d0 = [v for v in (_dark25(gray, edit.bbox(k, W, H)) for k in sorted((k for k in texts if len(k["text"]) > 4 and max(k["bgr"]) < 40), key=lambda k: abs(k["y"] - e["y"]) + 0.3 * abs(k["x"] - e["x"]))[:3]) if v]
        if d and len(d0) == 3 and d - float(np.median(d0)) > 38 and max(e["bgr"]) < 40:
            e["bgr"] = np.array([int(np.clip(d - 58, 60, 130))] * 3, np.uint8)
        # 바로 뒤에 이어지는 줄의 앞토막('ㄷ' + '. B와 C로')이면 그 줄에 붙인다
        n_ = next((q_ for q_ in texts if abs(q_["y"] - e["y"]) < 0.16 * s and -0.12 * s < q_["x"] - edit._right(e) < 0.2 * s and all(q_["face"].supports(k) for k in t if k != " ")), None)
        if n_ is not None and abs(n_["size"] / size - 1) < 0.15:
            right = edit._right(n_)
            n_["text"] = t + n_["text"]
            n_["x"] = right - (edit._right(n_) - n_["x"])
        else:
            texts.append(e)
        _drop(pools, whole, W, H)
        said.append(t)
    return said


def blurs(texts, maths, images, gray, W, H, read, S):
    """흐려서 스캔 조각으로 남긴 글을 옆 토막과 함께 통째로 읽는다('자석'은 사진, '젓개'는 옅은 글로 갈라져 있었다). 넣은 글 목록"""
    e0 = leftovers._body(texts)
    if e0 is None:
        return []
    use, said = {}, []
    for e in texts:
        if not e["face"].italic and e["face"].weight in (400, 700):
            use.setdefault(id(e["face"]), [e["face"], 0])[1] += len(e["text"])
    F = [f for f, _ in sorted(use.values(), key=lambda v: -v[1])[:5]]
    small = np.percentile([e["size"] for e in texts], [5, 95])
    for im in [k for k in images if k.get("_blur")]:
        b = [int(v) for v in edit.bbox(im, W, H)]
        h, J = b[3] - b[1], []
        for _ in range(3):
            for e in texts:
                q = edit.bbox(e, W, H)
                if not e.get("rot") and not any(e is k for k in J) and min(q[3], b[3]) - max(q[1], b[1]) > 0.6 * min(h, q[3] - q[1]) and max(q[0] - b[2], b[0] - q[2]) < 0.6 * h and q[3] - q[1] < 1.5 * h \
                        and (np.mean(e["bgr"]) > 70 or e["score"] < 0.7) and len(e["text"].replace(" ", "")) <= 8:
                    J.append(e)
                    b = [int(min(b[0], q[0])), int(min(b[1], q[1])), int(max(b[2], q[2])), int(max(b[3], q[3]))]
        # 이름표 앞의 이끎선('─ 자석 젓개')과 그 앞의 그림은 글이 아니다
        z = gray[b[1]:b[3], b[0]:b[2]] < 0.5 * (int(np.percentile(gray[b[1]:b[3], b[0]:b[2]], 95)) + int(np.percentile(gray[b[1]:b[3], b[0]:b[2]], 2))) + 20
        on, part, x = z.any(0), [], 0
        while x < len(on):
            if on[x]:
                a = x
                while x < len(on) and on[x:x + max(2, int(0.16 * h))].any():
                    x += 1
                ys = np.nonzero(z[:, a:x].any(1))[0]
                part.append((a, x, int(ys.max() - ys.min() + 1)))
            x += 1
        line = [i for i, p in enumerate(part) if p[2] < 0.2 * h and p[1] - p[0] > 0.25 * h or z[:, max(p[0], p[1] - int(0.3 * h)):p[1]].any(1).sum() < 0.2 * h]
        cutx = b[0] + part[line[-1]][1] + 1 if line and line[-1] < len(part) - 1 else b[0]
        rest = (cutx - int(im["x"])) if cutx > b[0] else 0
        k = z[:, cutx - b[0]:]                             # 잉크에 딱 맞게: 이끎선의 끝이 '·'로 읽혀 표가 갈렸다
        ys, xs = np.nonzero(k)
        if len(xs) > 20:
            b = [cutx + int(xs.min()) - 1, b[1] + int(ys.min()) - 1, cutx + int(xs.max()) + 2, b[1] + int(ys.max()) + 2]
        b[0] = max(b[0], cutx)
        if len(J) > 3 or b[0] < 12 or b[1] < 12 or b[2] > W - 12 or b[3] > H - 12:
            continue
        t, conf, low = _read(gray, b, read)
        t = re.sub(r"\s+", " ", t).strip()
        sure = poll(gray, b, read) if conf < 88 or low < 0.9 else None
        if sure:
            t, conf, low = sure, 95, 0.95
        if len(re.sub(r"\s", "", t)) < sum(len(re.sub(r"\s", "", j["text"])) for j in J):      # 긴 줄에 붙은 조각을 읽다 줄의 앞을 놓쳤다(한 줄이 통째로 사라졌다)
            continue
        if conf < 88 or low < 0.55 or len(re.findall("[가-힣A-Za-z0-9]", t)) < 2 or not GOOD.fullmatch(t) or not sure and _shaky(_soft(gray, b), t, low):
            continue
        g = gray[b[1]:b[3], b[0]:b[2]]                      # 여백을 뺀 잉크의 상자
        ys, xs = np.nonzero(g < 0.5 * (int(np.percentile(g, 95)) + int(np.percentile(g, 2))) + 12)
        if len(xs) < 10:
            continue
        k = (b[0] + int(xs.min()), b[1] + int(ys.min()), b[0] + int(xs.max()) + 1, b[1] + int(ys.max()) + 1)
        r = _seat(_soft(gray, k), k, t, [j["face"] for j in J][:1] or F, small)      # 옆 토막이 있으면 그 글꼴·그 색
        if r is None or r[0] < 0.42:
            continue
        m, f, size, q, ws = r
        near = min((e for e in texts if e["face"] is f and "_rev" not in e and np.mean(e["bgr"]) < 170 and not any(e is j for j in J)), key=lambda e: abs(np.log(e["size"] / size)), default=e0)
        if abs(near["size"] / size - 1) < 0.08:
            size = near["size"]
        e = dict(near, text=t, size=float(size), face=f, fit=None, score=float(m), wsp=float(ws), bgr=(J[0] if J else e0)["bgr"], x=float(k[0] - q[0] / 200 * size), y=float(k[3] - q[3] / 200 * size))
        for z in ("id", "blk", "role", "ul", "st", "hl", "alts", "ctx"):
            e.pop(z, None)
        texts[:] = [z for z in texts if not any(z is j for j in J)] + [e]
        if rest > 4:
            im.update(bgr=im["bgr"][:, :rest], alpha=im["alpha"][:, :rest])
            im.pop("_blur", None)
        else:
            images[:] = [z for z in images if z is not im]
        said.append(t)
    return said


def fractions(texts, maths, images, pools, gray, u, W, H, font, read, S):
    """획으로 남은 분수: 짧은 가로줄 위아래에 숫자·글자가 하나씩. 넣은 식 목록"""
    e0 = leftovers._body(texts)
    if e0 is None or font is None:
        return []
    s, said = e0["size"], []
    C = [c for c in _residue(texts, maths, images, gray, u, W, H, S) if c[2] - c[0] < 5 * s and c[3] - c[1] < 1.4 * s]
    for bar in C:
        w, h = bar[2] - bar[0], bar[3] - bar[1]
        if not (0.35 * s < w and h <= max(3, 0.16 * s) and w > 3 * h):
            continue
        part = []
        for up in (True, False):
            P = [c for c in C if c is not bar and c[0] > bar[0] - 0.25 * s and c[2] < bar[2] + 0.25 * s and (0 <= bar[1] - c[3] < 0.5 * s if up else 0 <= c[1] - bar[3] < 0.5 * s) and c[3] - c[1] > 0.3 * s]
            if P:
                part.append((min(c[0] for c in P), min(c[1] for c in P), max(c[2] for c in P), max(c[3] for c in P)))
        if len(part) < 2 or abs((part[0][0] + part[0][2]) - (part[1][0] + part[1][2])) > 0.5 * s:
            continue
        out = []
        for b in part:
            t, conf, _ = _read(gray, b, read)
            t = t.replace(" ", "").strip(".,'′")
            m = re.fullmatch(r"\d{1,3}|[a-z]", t)
            if not m:                                        # 숫자 하나는 읽기가 흔들린다: 모양으로
                up = variables._find([font] if False else S_FACES(texts, S), ("stixtwotext-regular",))
                ink = _soft(gray, b)
                P = sorted(((variables._match(ink, up, c), c) for c in "0123456789"), reverse=True) if up else []
                t = P[0][1] if P and P[0][0] > 0.86 and P[0][0] - P[1][0] > 0.03 else ""
            out.append(t)
        if not all(out):
            continue
        x0, y0, x1, y1 = min(bar[0], part[0][0], part[1][0]), part[0][1], max(bar[2], part[0][2], part[1][2]), part[1][3]
        k = formula.make(r"\frac{%s}{%s}" % tuple(out), x0, 0.0, s, font, e0["bgr"], S)
        if not k:
            continue
        m = k[0]
        b = edit.bbox(m, W, H)
        z = (y1 - y0) / max(1e-3, b[3] - b[1])
        if not 0.6 < z < 1.6:
            continue
        m["s"] *= z
        b = edit.bbox(m, W, H)
        m["tx"] += (x0 + x1 - b[0] - b[2]) / 2
        m["ty"] += (y0 + y1 - b[1] - b[3]) / 2
        maths.append(m)
        _drop(pools, (x0, y0, x1, y1), W, H)
        said.append("%s/%s" % tuple(out))
    return said


def trio(texts, maths, gray, u, W, H, font, S):
    """옅은 ⋯: 같은 줄에 다른 ⋯가 있는 표에서, 같은 크기의 점 셋이 같은 틈으로 놓이고 둘레가 비었을 때. 넣은 수"""
    D = [(m, edit.bbox(m, W, H)) for m in maths if "cdots" in (m.get("latex") or "")]
    n = 0
    for m, b in list(D):
        y, w, h = (b[1] + b[3]) / 2, b[2] - b[0], max(3.0, b[3] - b[1])
        y0, y1 = int(y - 5 * h), int(y + 5 * h)
        if y0 < 0 or y1 > H or w < 4:
            continue
        z = gray[y0:y1, :]
        _, _, st, ct = cv2.connectedComponentsWithStats((z < 205).astype(np.uint8), connectivity=8)
        C = sorted((float(c[0]), float(c[1] + y0), int(q[2]), int(q[3]), int(q[4])) for q, c in list(zip(st, ct))[1:])
        P = [c for c in C if max(c[2], c[3]) < 2.2 * h and c[4] >= 2 and abs(c[1] - y) < 1.2 * h]
        for i in range(len(P) - 2):
            a, e, c = P[i:i + 3]
            if not (0.8 * w < c[0] - a[0] + h < 1.25 * w and abs((e[0] - a[0]) - (c[0] - e[0])) < 0.2 * (c[0] - a[0]) / 2 + 1):
                continue
            mid = (a[0] + c[0]) / 2
            if any(q[1][0] - w < mid < q[1][2] + w and abs((q[1][1] + q[1][3]) / 2 - y) < 3 * h for q in D):
                continue
            if any(abs(q[0] - mid) - q[2] / 2 < 1.3 * w and not any(q is k for k in (a, e, c)) for q in C if q[3] < 9 * h):
                continue
            if any((lambda q: q[0] < c[0] + 2 and q[2] > a[0] - 2 and q[1] < y + 2 and q[3] > y - 2)(edit.bbox(t, W, H)) for t in list(texts) + maths):
                continue
            k = dict(m, tx=m["tx"] + mid - (b[0] + b[2]) / 2)
            k.pop("id", None)
            maths.append(k)
            D.append((k, edit.bbox(k, W, H)))
            n += 1
    return n


def S_FACES(texts, S):
    return list({id(e["face"]): e["face"] for e in texts}.values()) + list(EXTRA)


EXTRA = []


def brackets(texts, maths, pools, gray, W, H):
    """'이름 (          )': 멀리 벌어진 빈 괄호가 획으로 남았으면 글자로. 같은 줄의 글 오른쪽에 놓인, 배가 바깥으로 부른 획 한 쌍만"""
    out, L = 0, []

    def look(z, g=None):
        for e in z:
            if "table" in e or e.get("type") in ("image", "text"):
                continue
            b = edit.bbox(e, W, H)
            w, h = b[2] - b[0], b[3] - b[1]
            if 14 < h < 80 and 0.14 * h < w < 0.5 * h and b[0] > 2 and b[1] > 2 and b[2] < W - 2 and b[3] < H - 2:
                z_ = cv2.GaussianBlur(gray[int(b[1]):int(b[3]) + 1, int(b[0]) - 1:int(b[2]) + 2], (0, 0), 0.7).astype(np.float32)
                k = np.clip(np.percentile(z_, 90) - z_ - 15, 0, None)
                if k.sum() < 1 or (k.sum(1) > 0).mean() < 0.85:
                    continue
                c = (k * np.arange(k.shape[1])).sum(1) / np.maximum(k.sum(1), 1e-6)
                n = len(c)
                ends, mid = (np.median(c[:max(2, n // 6)]) + np.median(c[-max(2, n // 6):])) / 2, np.median(c[n // 3:2 * n // 3 + 1])
                L.append((b, "(" if ends - mid > 0.09 * h else ")" if mid - ends > 0.09 * h else ""))
            elif e.get("type") == "group":
                look(e["items"])
    for z in pools:
        look(z)
    L = [q for i, q in enumerate(L) if q[1] and not any(np.allclose(q[0], p[0]) for p in L[:i])]
    busy = lambda x0, x1, y: any(min(x1, q[2]) > max(x0, q[0]) and q[1] < y < q[3] for q in (edit.bbox(e, W, H) for e in list(texts) + list(maths)))
    for a, s in sorted(L, key=lambda q: q[0][0]):
        if s != "(":
            continue
        h, y = a[3] - a[1], (a[1] + a[3]) / 2
        b = next((q for q, c in sorted(L, key=lambda q: q[0][0]) if c == ")" and q[0] > a[2] + 0.8 * h and abs((q[1] + q[3]) / 2 - y) < 0.25 * h and 0.75 < (q[3] - q[1]) / h < 1.33), None)
        if b is None or busy(a[2] + 1, b[0] - 1, y):
            continue
        e = max((e for e in texts if not e.get("rot") and 0.6 < h / e["size"] < 1.35 and abs(e["y"] - 0.35 * e["size"] - y) < 0.3 * h and -0.3 * h < a[0] - edit._right(e) < 1.6 * h), key=edit._right, default=None)
        if e is None or not e["face"].supports("("):
            continue
        for q, c in ((a, "("), (b, ")")):
            p = variables.tight(e["face"], c)
            r = {k: v for k, v in e.items() if k not in ("id", "ctx", "alts", "ul", "st", "hl", "blk")}
            r.update(text=c, wsp=0.0, fit=None, bgr=np.array(e["bgr"]).copy(), x=float((q[0] + q[2]) / 2 - (p[0] + p[2]) / 400 * e["size"]))
            texts.append(r)
            _drop(pools, (q[0] - 1, q[1] - 1, q[2] + 1, q[3] + 1), W, H)
        out += 1
    return out


def apart(texts, maths, pools, gray, W, H, read):
    """글자 사이를 벌려 쓴 낱말('은 하 수'): 한 글자만 읽히고 나머지가 조각으로 남았으면, 같은 간격으로 선 글자를 마저 읽어 한 낱말로"""
    L, out = korean_lm.lexicon(), []
    for e in list(texts):
        t, s, y = e["text"].strip(), e["size"], e["y"]
        if e.get("rot") or not re.fullmatch("[가-힣]", t) or not any(q is e for q in texts):
            continue
        own = edit.bbox(e, W, H)
        y0, y1, x0, x1 = int(y - 0.95 * s), int(y + 0.2 * s), max(0, int(own[0] - 9 * s)), min(W, int(own[2] + 9 * s))
        if y0 < 0 or y1 > H:
            continue
        z = cv2.GaussianBlur(gray[y0:y1, x0:x1], (0, 0), 0.6).astype(np.float32)
        paper, dark = float(np.percentile(z, 85)), float(np.percentile(z, 1))
        if paper - dark < 40:
            continue
        busy = [edit.bbox(q, W, H) for q in list(texts) + list(maths) if q is not e and not re.fullmatch(r"\s*[가-힣]\s*", q.get("text") or "")]
        on = (z < paper - 0.3 * (paper - dark))
        on[:, on.mean(0) > 0.93] = False                   # 지나가는 격자선
        n, cc, st, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(on.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((max(3, int(0.36 * s)), max(3, int(0.3 * s))), np.uint8)), connectivity=8)
        B = [[x0 + q[0], y0 + q[1], x0 + q[0] + q[2], y0 + q[1] + q[3]] for q in st[1:] if 0.5 * s < q[2] < 1.25 * s and 0.5 * s < q[3] < 1.2 * s]
        B = [b for b in B if not any(min(b[2], q[2]) > max(b[0], q[0]) and min(b[3], q[3]) > max(b[1], q[1]) for q in busy) and min(b[2], own[2]) <= max(b[0], own[0])]
        if not B:
            continue
        mid = lambda b: (b[0] + b[2]) / 2
        got = {0: (own, t)}
        for pitch in sorted({round(abs(mid(b) - mid(own)), 1) for b in B}):
            if not 1.25 * s < pitch < 4.5 * s:
                continue
            got = {0: (own, t)}
            for d in (-1, 1):
                for k in range(1, 5):
                    b = next((b for b in B if abs(mid(b) - mid(own) - d * k * pitch) < 0.16 * s * (1 + 0.5 * k)), None)
                    if b is None:
                        break
                    r = _read(gray, tuple(int(v) for v in (b[0] - 0.12 * s, b[1] - 0.1 * s, b[2] + 0.12 * s, b[3] + 0.1 * s)), read)
                    if not re.fullmatch("[가-힣]", (r[0] or "").strip()) or r[2] < 0.9:
                        break
                    got[d * k] = (b, r[0].strip())
            w = "".join(got[k][1] for k in sorted(got))
            if len(got) > 1 and (L.known(w) or L.backed(w)):
                break
            got = {0: (own, t)}
        if len(got) < 2:
            continue
        S_ = [got[k][0] for k in sorted(got)]
        w = " ".join(got[k][1] for k in sorted(got))
        for q in [q for q in texts if q is not e and re.fullmatch(r"\s*[가-힣]\s*", q["text"]) and any(b[0] - 3 < mid(edit.bbox(q, W, H)) < b[2] + 3 and abs(q["y"] - y) < 0.3 * s for b in S_)]:
            texts[:] = [z_ for z_ in texts if z_ is not q]
        for b in S_:
            _drop(pools, (b[0] - 2, b[1] - 2, b[2] + 2, b[3] + 2), W, H)
        q = dict(e, text=w, wsp=0.0, fit=None)
        X = edit.char_layout(q)[0]
        step = (mid(S_[-1]) - mid(S_[0])) / (len(S_) - 1)
        q["wsp"] = step - ((X[2][0] + X[2][1]) - (X[0][0] + X[0][1])) / 2
        q["x"] += mid(S_[0]) - (X[0][0] + X[0][1]) / 2
        deep = float(np.median([np.percentile(gray[b[1]:b[3], b[0]:b[2]], 4) for b in ([int(v) for v in b] for b in S_)]))
        if deep > 80 and max(e["bgr"]) < 60:               # 옅게 찍힌 이름
            q.update(bgr=np.array([int(min(150, deep))] * 3, np.uint8), _pale=True)
        e.update(q)
        for k in ("id", "ctx", "alts"):
            e.pop(k, None)
        out.append(w)
    return out


def run(texts, maths, images, pools, gray, u, W, H, font, read, faces, S):
    EXTRA[:] = faces or []
    SEEN.clear()
    for e in texts:                                        # '견우성°': 한글 뒤의 °는 옆의 별(점)을 읽은 것이다
        t = re.sub(r"(?<=[가-힣])\s?[°˚º]$", "", e["text"].rstrip())
        if len(t) > 1 and t != e["text"].rstrip():
            e.update(text=t, fit=None)
    OURS["key"] = None
    spots(texts, pools, gray, W, H)
    junk(texts, gray, W, H)
    a = fractions(texts, maths, images, pools, gray, u, W, H, font, read, S)
    a += ["⋯"] * trio(texts, maths, gray, u, W, H, font, S)
    a += blurs(texts, maths, images, gray, W, H, read, S) + words(texts, maths, images, pools, gray, u, W, H, read, S)
    a += apart(texts, maths, pools, gray, W, H, read)
    a += ["(   )"] * brackets(texts, maths, pools, gray, W, H)
    BACK.clear()
    n = patches(texts, maths, images, pools, gray, u, W, H, read, S)
    return a + ["투표: " + t for t in BACK] + ["(사진 조각 %d)" % n] * bool(n)
