"""손글씨 찾기 모델(작은 U-Net)을 합성 자료로 학습해 ONNX로 낸다. CI(.github/workflows/hand.yml)에서 돌린다.

재료: 인쇄 쪽 = 앱에 넣는 무료 글꼴(OFL)로 그린 글·표·선·그래프, 손글씨 = 손글씨 글꼴(OFL)을 글자마다 비틀고 흔든 것 + 직접 그린 획
(동그라미, 밑줄, 체크, 화살표, 풀이 낙서). 둘을 따로 만들어 두고 배울 때마다 새로 겹친다. 실제 사람의 답안지는 배우는 데 쓰지 않고
점수를 재는 데만 쓴다(--real 폴더: im/*.jpg, gt/*.png).

사용: python train_hand.py --print-fonts <폴더> --hand-fonts <폴더> --out <폴더> [--minutes 90] [--real <폴더>]"""
import argparse
import glob
import math
import os
import random
import time
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H = 1000, 1400          # 모델이 보는 배율의 A4 한 쪽(긴 변 1400px)
KO = ("다음 그림은 물체의 운동을 나타낸 것이다 이에 대한 설명으로 옳은 것만을 있는 대로 고른 것은 함수 미분계수 극한값 도함수 접선의 방정식 "
      "세포 호흡 광합성 엽록체 염기 서열 전기 음성도 산화 환원 반응 표준 편차 확률 변수 정적분 속력 가속도 질량 전하 파동의 간섭 지구 자전 별의 "
      "밝기 온도 압력 조건을 만족시키는 자연수 구하시오 서술하시오 빈칸에 들어갈 알맞은 말을 쓰시오 학년 반 번 이름 실험 결과 가설 결론 자료 "
      "시대 문학 화자 갈래 표현 문단 주제 밑줄 친 부분 문맥상 의미 가장 적절한 것은 보기 참고하여 물음에 답하시오").split()
EN = ("the of and to in is that for it was on are as with his they be at one have this from which according passage following answer blank "
      "underlined best sentence author purpose because however students experiment energy light system change during between figure value").split()
ZH = "的一是不了在人有我他这个们中来上大为和国地到以说时要就出会可也你对生能而子那得于着下自之年过发后作里用道行所然家种事成方多经么去法学如都同现当没动面起看定天分还进好小部其些主样理心她本前开但因只从想实"
def _table(enc, r0, r1):
    return "".join(bytes((a, b)).decode(enc, "ignore") for a in range(r0, r1) for b in range(0xA1, 0xFF))


KO_ALL, ZH_ALL = _table("euc_kr", 0xB0, 0xC9), _table("gb2312", 0xB0, 0xD8)   # 한글 2350자, 한자 3755자: 낱말 몇 개만 배우면 처음 보는 인쇄 글자를 손글씨로 안다
CELL = "①②③④⑤⑥⑦⑧⑨⑩㉠㉡㉢+-−×÷=<>≤≥∞→○●△□◎※▲"
SYM = "0123456789+-=×÷()<>/.,xyabcnmkπθ√∫∑²³"


def fonts_in(d, bad=()):
    out = []
    for p in sorted(glob.glob(os.path.join(d, "**", "*.[to]tf"), recursive=True)):
        if any(b in os.path.basename(p).lower() for b in bad):
            continue
        out.append(p)
    return out


HAND_NAMES = ("gaegu", "nanumpen", "nanumbrush", "himelody", "gamja", "eastsea", "cutefont", "dokdo", "blackandwhite", "barunpen", "poorstory",
              "singleday", "yeonsung", "dongle", "kirang", "jua", "bagel", "gugi", "blackhan", "stylish", "sunflower", "dohyeon", "diphylleia",
              "grandiflora", "moirai", "orbit", "songmyung")
_F = {}


def font(path, size):
    k = (path, size)
    if k not in _F:
        if len(_F) > 300:
            _F.clear()
        _F[k] = ImageFont.truetype(path, size)
    return _F[k]


_COV = {}


def covers(path, s):
    """그 글꼴에 글자가 있나(없는 글자는 네모로 그려진다)"""
    if path not in _COV:
        from fontTools.ttLib import TTFont
        try:
            _COV[path] = set(TTFont(path, lazy=True).getBestCmap())
        except Exception:
            _COV[path] = set()
    return all(ord(c) in _COV[path] for c in s if c != " ")


def words(r, path, n):
    kinds = [k for k, probe in (("ko", "가학편"), ("en", "aQz"), ("zh", "的学中")) if covers(path, probe)]
    if not kinds:
        return None
    k = "ko" if "ko" in kinds and r.random() < .5 else r.choice(kinds)
    if k == "ko":
        out = [r.choice(KO) if r.random() < .4 else "".join(r.choice(KO_ALL) for _ in range(r.randint(1, 5))) + r.choice(("", "", "", ".", ",")) if r.random() < .85 else "".join(r.choice("①②③④⑤ㄱㄴㄷ()0123456789") for _ in range(r.randint(1, 3))) for _ in range(n)]
    elif k == "en":
        out = [r.choice(EN) if r.random() < .5 else "".join(r.choice("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ") for _ in range(r.randint(1, 9))) if r.random() < .7 else "".join(r.choice("0123456789ABCDE().") for _ in range(r.randint(1, 4))) for _ in range(n)]
    else:
        out = ["".join(r.choice(ZH if r.random() < .2 else ZH_ALL) for _ in range(r.randint(2, 6))) for _ in range(n)]
    return ["".join(c for c in w if covers(path, c)) or "1" for w in out]


# ───────────── 인쇄 쪽: 회색조 잉크 0..1 + 색 ─────────────
def curve_pts(r, x0, y0, x1, y1):
    k = r.choice(("sin", "quad", "cub", "exp"))
    t = np.linspace(-1, 1, 80)
    v = dict(sin=np.sin(t * r.uniform(2, 7) + r.random() * 6), quad=t * t * r.uniform(-1, 1), cub=t ** 3 - t * r.uniform(0, 1), exp=np.exp(t * 2) / 7.4)[k]
    v = (v - v.min()) / max(1e-6, np.ptp(v))
    return np.stack([x0 + (t + 1) / 2 * (x1 - x0), y1 - v * (y1 - y0)], 1)


def by_lang(pf):
    g = dict(ko=[], zh=[], en=[])
    for p in pf:
        g["ko" if covers(p, "가학편") else "zh" if covers(p, "的学中") else "en"].append(p)
    return g


def expr(r, n):
    return "".join(r.choice("abcdfghkmnpqrstuvxyzABCFIPQRSTVαβγδθλμπρσφωΔΣ0123456789") + (r.choice("+-−=<>×·,") if r.random() < .5 else "") for _ in range(n))


def math_line(d, r, xx, y, xmax, path, it, size, col):
    """기울임 글자·첨자·lim·분수·큰 괄호가 섞인 수식 한 줄"""
    ok = lambda p, t: "".join(c for c in t if covers(p, c)) or "x"
    f, small = {}, max(7, int(size * r.uniform(.55, .75)))
    put = lambda x, y_, t, q, a="lm", p=None: (d.text((x, y_), t, font=font(p or it, q), fill=col, anchor=a), d.textlength(t, font=font(p or it, q)))[1]
    while xx < xmax - size * 3:
        k = r.random()
        if k < .3:
            xx += put(xx, y, ok(it, expr(r, r.randint(1, 3))), size)
            if r.random() < .6:      # 위·아래 첨자
                xx += put(xx, y + size * r.choice((-.38, .32)), ok(it, expr(r, r.randint(1, 2))), small)
        elif k < .42:                # lim, ∑ 밑에 작은 글
            t, u = r.choice(("lim", "max", "log", "Σ")), ok(path, r.choice("xknhtab") + r.choice("→=") + r.choice("0123ab∞+-"))
            w1 = put(xx, y, ok(path, t), size, p=path)
            put(xx + w1 / 2, y + size * .85, u, small, "mm", path)
            xx += w1 + size * .3
        elif k < .7:                 # 분수
            a, b = ok(it, expr(r, r.randint(1, 5))), ok(it, expr(r, r.randint(1, 5)))
            q = r.choice((size, small))
            w_ = max(d.textlength(a, font=font(it, q)), d.textlength(b, font=font(it, q))) + 4
            put(xx + w_ / 2, y - q * .68, a, q, "mm"); put(xx + w_ / 2, y + q * .75, b, q, "mm")
            d.line([xx, y, xx + w_, y], fill=col, width=1)
            xx += w_ + size * .25
        elif k < .8:
            xx += put(xx, y, r.choice("()[]{}|"), int(size * r.uniform(1.4, 2.2)), p=path)
        else:
            xx += put(xx, y, ok(path, r.choice(CELL)), size, p=path) + size * .3


def grain(im, r, box):
    """자글자글한 그림: 스캔한 옛 삽화처럼 점으로 채운 도형·흙·구름, 거칠게 이진화된 선"""
    x0, y0, w_, h_ = [int(v) for v in box]
    if w_ < 20 or h_ < 20:
        return
    rs = np.random.RandomState(r.randint(0, 10 ** 6))
    m = np.zeros((h_, w_), np.uint8)
    for _ in range(r.randint(1, 4)):
        n = r.randint(3, 8)
        cv2.fillPoly(m, [np.int32([(r.random() * w_, r.random() * h_) for _ in range(n)])], 255) if r.random() < .6 else \
            cv2.rectangle(m, (int(r.random() * w_ * .5), int(r.random() * h_ * .5)), (int(w_ * r.uniform(.5, 1)), int(h_ * r.uniform(.5, 1))), 255, -1)
    nz = cv2.GaussianBlur(rs.randn(h_, w_).astype(np.float32), (0, 0), r.uniform(.5, 1.6))
    v = np.where((m > 0) & (nz > np.quantile(nz, r.uniform(.3, .85))), r.randint(0, 130), 255).astype(np.uint8)
    e = cv2.morphologyEx(m, cv2.MORPH_GRADIENT, np.ones((r.randint(2, 4),) * 2, np.uint8)) > 0
    if r.random() < .7:
        v[e] = r.randint(0, 60)
    for _ in range(r.randint(0, 5)):     # 치수선·화살표
        a, b = (int(r.random() * w_), int(r.random() * h_)), int(r.random() * w_)
        cv2.arrowedLine(v, a, (b, a[1]) if r.random() < .6 else (a[0], int(r.random() * h_)), r.randint(0, 60), r.randint(1, 4), tipLength=.15)
    base = np.asarray(im.crop((x0, y0, x0 + w_, y0 + h_))).copy()
    im.paste(Image.fromarray(np.minimum(base, v[..., None])), (x0, y0))


def printed(seed, pf):
    """(인쇄 쪽 그림, 답 쓰는 자리 [(가운데 x, 가운데 y, 글자 크기, 폭)])"""
    r = random.Random(seed)
    slots = []
    im = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(im)
    if "lang" not in _G:
        _G["lang"] = by_lang(pf)
        _G["ital"] = [p for p in pf if "italic" in os.path.basename(p).lower()] or pf
    L, main_ = _G["lang"], r.choices(("ko", "en", "zh"), (6, 2, 2))[0]
    body = [r.choice(L[main_] or pf) for _ in range(5)] + [r.choice(L["en"] or pf), r.choice(pf)]
    it = r.choice(_G["ital"])
    cols = r.choice((1, 1, 2, 2, 3))
    m, gap = r.randint(20, 80), r.randint(16, 50)
    cw = (W - 2 * m - gap * (cols - 1)) / cols
    size0 = r.randint(11, 24)
    dark = r.randint(0, 70)
    for c in range(cols):
        x0, y = m + c * (cw + gap), r.randint(10, 90)
        while y < H - 40:
            k = r.random() if r.random() < .8 else r.uniform(.62, .9)      # 표·그림·수식을 더 자주
            col = (dark,) * 3 if r.random() < .85 else r.choice([(200, 30, 30), (20, 60, 170), (0, 120, 80), (110, 110, 110), (150, 60, 0)])
            path = r.choice(body)
            size = max(9, int(size0 * r.choice((1, 1, 1, 1, .85, 1.3, 1.8))))
            f = font(path, size)
            if k < .62:      # 글
                lh = size * r.uniform(1.25, 2.1)
                if r.random() < .08:
                    d.rectangle([x0 - 6, y - 4, x0 + cw, y + lh * 3], fill=tuple(r.randint(205, 248) for _ in range(3)))
                for _ in range(r.randint(1, 6)):
                    ws = words(r, path, 14)
                    if ws is None:
                        break
                    s, lim = "", cw * r.choice((1, 1, 1, .6, .3))
                    for w in ws:
                        if d.textlength(s + w + " ", font=f) > lim:
                            break
                        s += w + " "
                    d.text((x0, y), s, font=f, fill=col)
                    if r.random() < .3 and s:    # 괄호 빈칸 ( ) 과 그 뒤의 글
                        a, g = x0 + d.textlength(s, font=f), size * r.uniform(1.5, 5)
                        d.text((a, y), "(", font=f, fill=col)
                        d.text((a + g, y), r.choice((")", ").", ") " + (words(r, path, 1) or [""])[0])), font=f, fill=col)
                        slots.append((a + g * .55, y + size * .6, size, g * .8))
                        s = ""
                    if r.random() < .15 and s:   # 답 쓸 빈칸·밑줄
                        a = x0 + d.textlength(s, font=f)
                        b = min(x0 + cw, a + r.randint(40, 200))
                        d.line([a, y + size * 1.1, b, y + size * 1.1], fill=col, width=r.choice((1, 1, 2)))
                        slots.append(((a + b) / 2, y + size * .5, size, b - a))
                    y += lh
            elif k < .72:    # 표
                nr, nc, rh = r.randint(2, 6), r.randint(2, 6), size * r.uniform(1.6, 3)
                w_ = cw * r.uniform(.5, 1)
                lw = r.choice((1, 1, 2, 3))
                for i in range(nr + 1):
                    d.line([x0, y + i * rh, x0 + w_, y + i * rh], fill=col, width=lw)
                for j in range(nc + 1):
                    d.line([x0 + w_ * j / nc, y, x0 + w_ * j / nc, y + nr * rh], fill=col, width=lw)
                for i in range(nr):
                    for j in range(nc):
                        ws = words(r, path, 1) if r.random() < .6 else [r.choice([c for c in CELL if covers(path, c)] or ["1"])]
                        if ws and r.random() < .75 and d.textlength(ws[0], font=f) < w_ / nc - 4:
                            d.text((x0 + w_ * (j + .5) / nc, y + rh * (i + .5)), ws[0], font=f, fill=col, anchor="mm")
                        else:
                            slots.append((x0 + w_ * (j + .5) / nc, y + rh * (i + .5), size, w_ / nc * .9))
                y += nr * rh + 12
            elif k < .84:    # 그래프·도형
                w_, h_ = r.uniform(80, min(330, cw)), r.uniform(70, 240)
                ox = x0 + r.uniform(0, max(0, cw - w_))
                lw = r.choice((1, 2, 2, 3))
                g = r.random()
                if g < .45:
                    d.line([ox, y + h_, ox + w_, y + h_], fill=col, width=lw)
                    d.line([ox + w_ * r.choice((0, .5)), y, ox + w_ * r.choice((0, .5)), y + h_], fill=col, width=lw)
                    if r.random() < .5:
                        st, g_, dash = r.randint(6, 30), (r.randint(60, 200),) * 3, r.choice((0, 0, 3, 5))
                        seg = lambda a, b: [(t, min(t + dash, b)) for t in range(int(a), int(b), dash * 2)] if dash else [(a, b)]
                        for q in range(0, int(w_), st):
                            for t0_, t1_ in seg(y, y + h_):
                                d.line([ox + q, t0_, ox + q, t1_], fill=g_)
                        for q in range(0, int(h_), st):
                            for t0_, t1_ in seg(ox, ox + w_):
                                d.line([t0_, y + q, t1_, y + q], fill=g_)
                    if r.random() < .4:      # 꺾은선 + 점
                        n_ = r.randint(3, 8)
                        q_ = [(ox + w_ * i / n_, y + h_ * r.random()) for i in range(n_ + 1)]
                        d.line(q_, fill=col, width=lw)
                        for a_, b_ in q_:
                            d.ellipse([a_ - 3, b_ - 3, a_ + 3, b_ + 3], fill=col)
                            if r.random() < .5:
                                d.text((a_, b_ - size), str(r.randint(0, 99)), font=f, fill=col)
                    d.line([tuple(p) for p in curve_pts(r, ox, y, ox + w_, y + h_)], fill=col, width=lw, joint="curve")
                elif g < .7:
                    pts = [(ox + r.random() * w_, y + r.random() * h_) for _ in range(r.randint(3, 6))]
                    d.polygon(pts, outline=col, fill=None if r.random() < .7 else tuple(r.randint(120, 240) for _ in range(3)), width=lw)
                    for p in pts:
                        d.text(p, r.choice("ABCDPQxy"), font=f, fill=col)
                elif g < .76:
                    grain(im, r, (ox, y, w_, h_))
                elif g < .8:      # 삽화: 매끈한 닫힌 곡선을 겹친 그림(인쇄된 만화·기호)
                    cx, cy, R = ox + w_ / 2, y + h_ / 2, min(w_, h_) / 2
                    for q in range(r.randint(2, 7)):
                        k_, e_, f_ = r.uniform(.15, 1), r.randint(2, 5), r.random() * 6
                        px, py = cx + r.uniform(-.5, .5) * R * (1 - k_), cy + r.uniform(-.5, .5) * R * (1 - k_)
                        pts = [(px + R * k_ * (1 + .22 * math.sin(e_ * t + f_)) * math.cos(t), py + R * k_ * (1 + .18 * math.cos(e_ * t)) * math.sin(t))
                               for t in np.linspace(0, 6.283, 50)]
                        d.polygon(pts, outline=col, width=lw, fill=None if r.random() < .5 else r.choice([(255,) * 3, (dark,) * 3, tuple(r.randint(100, 250) for _ in range(3))]))
                elif g < .88:
                    d.ellipse([ox, y, ox + min(w_, h_), y + min(w_, h_)], outline=col, width=lw)
                    d.line([ox, y + h_ / 2, ox + w_, y + h_ * r.random()], fill=col, width=lw)
                else:        # 사진·음영 그림
                    n = np.random.RandomState(r.randint(0, 10 ** 6)).rand(r.randint(3, 14), r.randint(3, 14), 3) * 255
                    t = cv2.resize(n.astype(np.float32), (int(w_), int(h_)), interpolation=cv2.INTER_CUBIC).clip(0, 255).astype(np.uint8)
                    im.paste(Image.fromarray(t), (int(ox), int(y)))
                y += h_ + 16
            elif k < .9 and r.random() < .75:
                math_line(d, r, x0, y + size * 1.5, x0 + cw * r.uniform(.3, 1), path, it, size, col)
                y += size * 3.4
            elif k < .9:     # 수식 꼴
                xx = x0
                for _ in range(r.randint(2, 7)):
                    s = "".join(r.choice(SYM) for _ in range(r.randint(1, 4)))
                    if not covers(path, s):
                        s = str(r.randint(0, 99))
                    if r.random() < .4:
                        w_ = d.textlength(s, font=f) + 6
                        d.text((xx + w_ / 2, y - size * .1), s, font=f, fill=col, anchor="mm")
                        d.line([xx, y + size * .6, xx + w_, y + size * .6], fill=col, width=1)
                        d.text((xx + w_ / 2, y + size * 1.3), str(r.randint(2, 30)), font=f, fill=col, anchor="mm")
                        xx += w_ + 6
                    else:
                        d.text((xx, y + size * .6), s, font=f, fill=col, anchor="lm")
                        xx += d.textlength(s, font=f) + 8
                y += size * 2.6
            elif k < .95:    # 답 쓰는 줄
                for _ in range(r.randint(1, 5)):
                    d.line([x0, y, x0 + cw, y], fill=(r.randint(0, 190),) * 3, width=1)
                    y += r.randint(24, 48)
                    slots.append((x0 + cw * r.uniform(.2, .5), y - 12, size, cw * .4))
            y += r.uniform(4, size0 * 3)
            if r.random() < .12:
                y += r.uniform(60, 300)
    a = np.asarray(im)
    if r.random() < .3:      # 조금 비뚤게
        M = cv2.getRotationMatrix2D((W / 2, H / 2), r.uniform(-1.2, 1.2), 1)
        a = cv2.warpAffine(a, M, (W, H), borderValue=(255, 255, 255))
        slots = [(*(M @ (x, y, 1)), s, w) for x, y, s, w in slots]
    return a, slots


# ───────────── 손글씨 층: 잉크 0..1 (색은 겹칠 때 정한다) ─────────────
def smooth(pts, n=60):
    pts = np.float32(pts)
    if len(pts) < 3:
        return np.stack([np.linspace(pts[0][k], pts[-1][k], n) for k in (0, 1)], 1)
    p = np.vstack([2 * pts[0] - pts[1], pts, 2 * pts[-1] - pts[-2]])
    out = []
    for i in range(1, len(p) - 2):
        t = np.linspace(0, 1, max(4, n // (len(p) - 3)))[:, None]
        out.append(.5 * (2 * p[i] + (p[i + 1] - p[i - 1]) * t + (2 * p[i - 1] - 5 * p[i] + 4 * p[i + 1] - p[i + 2]) * t ** 2
                         + (3 * p[i] - p[i - 1] - 3 * p[i + 1] + p[i + 2]) * t ** 3))
    return np.vstack(out)


def stroke(a, pts, w, r):
    """폭이 조금씩 변하고 떨리는 획"""
    p = smooth(pts)
    n = len(p)
    p = p + cv2.GaussianBlur(np.float32([[r.gauss(0, 1), r.gauss(0, 1)] for _ in range(n)]), (1, 9), 3) * r.uniform(.3, 1.6)
    v = w * (1 + .35 * np.sin(np.linspace(0, r.uniform(2, 9), n) + r.random() * 6))
    for i in range(n - 1):
        cv2.line(a, tuple(int(q * 16) for q in p[i]), tuple(int(q * 16) for q in p[i + 1]), 255, max(1, int(round(v[i]))), cv2.LINE_AA, 4)


def scribble(a, x, y, s, w, r):
    k = r.choice(("circle", "circle", "under", "check", "check", "arrow", "slash", "cross", "strike", "box", "brace", "squig", "axis", "frac", "join"))
    j = lambda q: q + r.uniform(-.08, .08) * s
    if k == "circle":
        t0, rx, ry = r.random() * 6, s * r.uniform(.4, 1.8), s * r.uniform(.4, .9)
        stroke(a, [(x + rx * math.cos(t0 + t) * (1 + .05 * t / 6), y + ry * math.sin(t0 + t)) for t in np.linspace(0, 6.6, 12)], w, r)
    elif k == "under":
        n = r.uniform(1, 8)
        for q in range(r.choice((1, 1, 2))):
            stroke(a, [(x, j(y + q * 5)), (x + s * n / 2, j(y + q * 5)), (x + s * n, j(y + q * 5))], w, r)
    elif k == "check":
        stroke(a, [(x, y), (j(x + .3 * s), j(y + .4 * s)), (j(x + s), j(y - .7 * s))], w, r)
    elif k == "arrow":
        e = (x + s * r.uniform(-3, 3), y + s * r.uniform(-2, 2))
        stroke(a, [(x, y), (j((x + e[0]) / 2 + s * .3), j((y + e[1]) / 2)), e], w, r)
        t = math.atan2(e[1] - y, e[0] - x)
        for q in (2.6, -2.6):
            stroke(a, [e, (e[0] + .4 * s * math.cos(t + q), e[1] + .4 * s * math.sin(t + q))], w, r)
    elif k == "slash":
        stroke(a, [(x, y), (x + s * r.uniform(.4, 1.5), y - s * r.uniform(.6, 2))], w, r)
    elif k == "cross":
        stroke(a, [(x, y), (j(x + s), j(y + s))], w, r)
        stroke(a, [(j(x + s), y), (x, j(y + s))], w, r)
    elif k == "strike":
        n = r.uniform(1, 4)
        for q in range(r.randint(1, 4)):
            stroke(a, [(j(x), j(y)), (j(x + n * s), j(y + r.uniform(-.2, .2) * s))], w, r)
    elif k == "box":
        n = r.uniform(.8, 4)
        stroke(a, [(x, y), (j(x + n * s), j(y))], w, r); stroke(a, [(x + n * s, y), (j(x + n * s), j(y + s))], w, r)
        stroke(a, [(x + n * s, y + s), (j(x), j(y + s))], w, r); stroke(a, [(x, y + s), (j(x), j(y))], w, r)
    elif k == "brace":
        stroke(a, [(x + .4 * s, y - s), (x, y - .5 * s), (x - .2 * s, y), (x, y + .5 * s), (x + .4 * s, y + s)], w, r)
    elif k == "squig":
        stroke(a, [(x + q * .25 * s, y + (.22 if q % 2 else -.22) * s * r.uniform(.4, 1.3)) for q in range(r.randint(4, 18))], w, r)
    elif k == "axis":
        n = r.uniform(1.5, 5) * s
        stroke(a, [(x, y), (x + n, j(y))], w, r); stroke(a, [(x + n / 2, y - n / 2), (j(x + n / 2), y + n / 3)], w, r)
        stroke(a, [(x + n * t, y - n * (.45 - 1.6 * (t - .5) ** 2) * r.uniform(.9, 1.1)) for t in np.linspace(.05, .95, 7)], w, r)
    elif k == "join":       # 짝 잇기 선·긴 화살표
        for q in range(r.randint(1, 4)):
            y2 = y + q * s * r.uniform(1, 2)
            stroke(a, [(x, y2), (x + r.uniform(60, 420), y2 + r.uniform(-160, 160))], w, r)
    else:
        stroke(a, [(x, y), (x + s * r.uniform(.6, 2.5), j(y))], w, r)


def hand_word(a, s, path, size, x, y, r, slant):
    """글자마다 크기·기울기·높이를 흔들어 찍는다. 돌려주는 값: 다음 x"""
    for ch in s:
        if ch == " ":
            x += size * r.uniform(.25, .6)
            continue
        q = max(8, int(size * r.uniform(.82, 1.2)))
        f = font(path, q)
        n = int(q * 2.2)
        g = Image.new("L", (n, n), 0)
        ImageDraw.Draw(g).text((n / 2, n / 2), ch, font=f, fill=255, anchor="mm")
        g = np.asarray(g)
        M = cv2.getRotationMatrix2D((n / 2, n / 2), r.uniform(-9, 9), 1)
        M[0, 1] += slant + r.uniform(-.1, .1)
        M[0, 2] -= slant * n / 2
        M[0] *= r.uniform(.85, 1.15)
        g = cv2.warpAffine(g, M, (n, n))
        t = r.random()
        if t < .12 and size > 20:
            g = cv2.erode(g, np.ones((2, 2), np.uint8))
        elif t > .85:
            g = cv2.dilate(g, np.ones((2, 2), np.uint8))
        xs = np.where(g.max(0) > 60)[0]
        if len(xs) == 0:
            continue
        g = g[:, xs[0]:xs[-1] + 1]
        yy, xx = int(y - n / 2 + r.uniform(-.09, .09) * size), int(x)
        h_, w_ = g.shape
        y0, y1, x0, x1 = max(0, yy), min(a.shape[0], yy + h_), max(0, xx), min(a.shape[1], xx + w_)
        if y1 > y0 and x1 > x0:
            a[y0:y1, x0:x1] = np.maximum(a[y0:y1, x0:x1], g[y0 - yy:y1 - yy, x0 - xx:x1 - xx])
        x += w_ + size * r.uniform(-.06, .16)
    return x


def handwriting(seed, hf):
    r = random.Random(seed * 7 + 3)
    a = np.zeros((H, W), np.uint8)
    amount = r.choice((3, 6, 12, 22, 40))
    paths = [r.choice(hf) for _ in range(r.choice((1, 1, 2)))]
    size, w, slant = r.choice((r.randint(14, 30), r.randint(16, 46), r.randint(30, 72))), r.choice((1, 1, 1, 2, 2, 3, 4)), r.uniform(-.35, .15)
    for _ in range(amount):
        x, y, path = r.uniform(5, W * .9), r.uniform(20, H - 20), r.choice(paths)
        if r.random() < .6:
            for ln in range(r.choice((1, 1, 1, 2, 4))):   # 답 한마디 또는 여러 줄 풀이
                t = r.random()
                if t < .45:
                    s = "".join(r.choice(SYM if t < .3 else "0123456789ABCD") for _ in range(r.randint(1, 12)))
                    s = "".join(c for c in s if covers(path, c))
                else:
                    s = " ".join(words(r, path, r.randint(1, 5)) or ["3"])
                e = hand_word(a, s, path, size, x, y, r, slant)
                if r.random() < .12:
                    stroke(a, [(x, y + size * .6), ((x + e) / 2, y + size * r.uniform(.55, .7)), (e, y + size * .6)], w, r)
                y += size * r.uniform(1, 1.6)
        else:
            scribble(a, x, y, size, w, r)
    # 손의 흔들림: 부드러운 휨을 크고 작게 두 번
    for g, amp in ((9, r.uniform(1, 7)), (40, r.uniform(.4, 1.9))):
        rs = np.random.RandomState(r.randint(0, 10 ** 6))
        dx, dy = [cv2.resize(rs.randn(int(g * H / W), g).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC) * amp for _ in range(2)]
        gx, gy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
        a = cv2.remap(a, gx + dx, gy + dy, cv2.INTER_LINEAR)
    return a


_G = {}


def _init(pf, hf):
    cv2.setNumThreads(1)
    _G.update(pf=pf, hf=hf)


def _mk(job):
    k, seed = job
    try:
        return printed(seed, _G["pf"]) if k == "p" else handwriting(seed, _G["hf"])
    except Exception as e:
        return repr(e)


# ───────────── 겹치기 + 사진처럼 망가뜨리기 ─────────────
ANS = ("A", "B", "C", "D", "E", "O", "X", "1", "2", "3", "4", "5", "√", "×", "ㄱ", "ㄴ", "ㄷ", "ㄱ,ㄴ", "①", "③")


def fill_slots(a, slots, ox, oy, m, r):
    """인쇄 쪽의 답 자리에 답을 써 넣는다(괄호 안의 A, 표 칸의 숫자…)"""
    hf = _G["hf"]
    path, w, slant = r.choice(hf), r.choice((1, 2, 2, 3)), r.uniform(-.3, .15)
    big = r.uniform(.9, 2)
    for x, y, size, wd in slots:
        x, y = x - ox, y - oy
        if not (10 < x < m - 10 and 10 < y < m - 10) or r.random() < .25:
            continue
        q = max(12, int(size * big * r.uniform(.9, 1.1)))
        t = r.random()
        if t < .5:
            s = r.choice(ANS)
        elif t < .8:
            s = "".join(r.choice("0123456789.-") for _ in range(r.randint(1, 4)))
        else:
            s = (words(r, path, 1) or ["7"])[0]
        s = "".join(c for c in s if covers(path, c))
        if not s or r.random() < .08:
            scribble(a, x, y, q, w, r)
            continue
        hand_word(a, s, path, q, x - min(wd / 2, q * .35 * len(s)), y, r, slant)


def compose(P, A, r, n):
    """인쇄 쪽 P와 손글씨 층 A의 아무 자리나 n×n으로 잘라 겹친다 → (그림 RGB float 0..1, 손글씨 마스크)"""
    P, slots = P
    z = r.uniform(.62, 1.8) if r.random() < .5 else r.uniform(.85, 1.3)
    m = int(n / z)
    y, x = r.randint(0, H - m), r.randint(0, W - m)
    p = P[y:y + m, x:x + m].astype(np.float32)
    ox, oy = x, y
    y, x = r.randint(0, H - m), r.randint(0, W - m)
    a = A[y:y + m, x:x + m]
    if r.random() < .1:
        a = np.zeros_like(a)
    elif r.random() < .65:
        b = np.zeros_like(a)
        fill_slots(b, slots, ox, oy, m, r)
        rs = np.random.RandomState(r.randint(0, 10 ** 6))
        g, q = max(4, m // 28), r.uniform(.6, 2.6)
        dx, dy = [cv2.resize(rs.randn(g, g).astype(np.float32), (m, m), interpolation=cv2.INTER_CUBIC) * q for _ in range(2)]
        gx, gy = np.meshgrid(np.arange(m, dtype=np.float32), np.arange(m, dtype=np.float32))
        b = cv2.remap(b, gx + dx, gy + dy, cv2.INTER_LINEAR)
        a = np.maximum(a, b) if r.random() < .5 else b
    kind = r.random()
    if kind < .4:      # 연필
        ink, al = np.float32([r.randint(40, 120)] * 3), r.uniform(.4, .95)
    elif kind < .62:   # 검정 펜
        ink, al = np.float32([r.randint(0, 50) for _ in range(3)]), r.uniform(.85, 1)
    elif kind < .82:   # 파랑
        ink, al = np.float32([r.randint(10, 70), r.randint(30, 110), r.randint(120, 220)]), r.uniform(.7, 1)
    else:              # 빨강 등
        ink, al = np.float32(r.choice([(210, 30, 40), (220, 60, 90), (20, 130, 70), (150, 40, 160), (230, 110, 20)])), r.uniform(.7, 1)
    rs = np.random.RandomState(r.randint(0, 2 ** 31 - 1))
    if r.random() < .12:    # 뒷면이 비침
        q = r.randint(0, H - m)
        p = np.minimum(p, 255 - (255 - P[q:q + m, W - m:][:, ::-1].astype(np.float32)) * r.uniform(.05, .25))
    k = a.astype(np.float32) / 255 * al
    if kind < .4:
        k *= np.clip(1 - cv2.GaussianBlur(np.abs(rs.randn(m, m)).astype(np.float32), (0, 0), .7) * r.uniform(0, .7), .25, 1)
    im = p * (1 - k[..., None]) + np.minimum(ink, p) * k[..., None]
    im = cv2.resize(im, (n, n), interpolation=cv2.INTER_AREA if z < 1 else cv2.INTER_LINEAR)
    mk = cv2.resize(a, (n, n), interpolation=cv2.INTER_AREA if z < 1 else cv2.INTER_LINEAR) > 85
    # 손글씨가 지나간 인쇄 글자는 인쇄로 친다: 지운 뒤에도 문제 글자가 읽혀야 한다
    mk &= cv2.resize((p @ np.float32([.3, .59, .11]) < 140).astype(np.float32), (n, n), interpolation=cv2.INTER_AREA if z < 1 else cv2.INTER_LINEAR) < .5
    # 종이 색·그늘·흐림·잡음·대비·JPEG
    im = im * np.float32([r.uniform(.86, 1) for _ in range(3)] if r.random() < .4 else [1, 1, 1])
    if r.random() < .5:
        g = cv2.resize(rs.rand(3, 3).astype(np.float32), (n, n), interpolation=cv2.INTER_CUBIC)
        im *= (1 - r.uniform(0, .35) * g)[..., None]
    if r.random() < .75:
        im = cv2.GaussianBlur(im, (0, 0), r.uniform(.35, 1.25))
    if r.random() < .5:
        im = (im - 255) * r.uniform(.65, 1.6) + 255
    if r.random() < .14:    # 흑백 복사처럼 딱딱하게
        t = r.uniform(120, 200)
        im = 255 / (1 + np.exp(-(im - t) / r.uniform(6, 25)))
    if r.random() < .12:    # 티끌
        q = rs.rand(n, n) < r.uniform(.0003, .004)
        q = cv2.dilate(q.astype(np.uint8), np.ones((r.randint(1, 2), r.randint(1, 3)), np.uint8)) > 0
        im[q] = r.randint(0, 170)
    im = im + rs.randn(n, n, 1) * r.uniform(0, 7) + rs.randn(n, n, 3) * r.uniform(0, 3)
    im = im.clip(0, 255).astype(np.uint8)
    if r.random() < .6:
        im = cv2.imdecode(cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, r.randint(35, 92)])[1], 1)
    if r.random() < .25:
        im = np.repeat(cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)[..., None], 3, 2)
    return im.astype(np.float32) / 255, mk


def build_net():
    import torch.nn as nn
    import torch
    import torch.nn.functional as F

    def cb(i, o, s=1, d=1):
        return nn.Sequential(nn.Conv2d(i, i, 3, s, d, d, groups=i, bias=False), nn.BatchNorm2d(i), nn.ReLU(True),
                             nn.Conv2d(i, o, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True))

    class Net(nn.Module):
        def __init__(self, c=(16, 32, 64, 112, 160)):
            super().__init__()
            self.a0 = nn.Sequential(nn.Conv2d(3, c[0], 3, 1, 1, bias=False), nn.BatchNorm2d(c[0]), nn.ReLU(True), cb(c[0], c[0]))
            self.a1 = nn.Sequential(cb(c[0], c[1], 2), cb(c[1], c[1]))
            self.a2 = nn.Sequential(cb(c[1], c[2], 2), cb(c[2], c[2]), cb(c[2], c[2]))
            self.a3 = nn.Sequential(cb(c[2], c[3], 2), cb(c[3], c[3]), cb(c[3], c[3]))
            self.a4 = nn.Sequential(cb(c[3], c[4], 2), cb(c[4], c[4], d=2), cb(c[4], c[4], d=4), cb(c[4], c[4], d=2))
            self.b3 = cb(c[4] + c[3], c[3]); self.b2 = cb(c[3] + c[2], c[2])
            self.b1 = cb(c[2] + c[1], c[1]); self.b0 = cb(c[1] + c[0], c[0])
            self.out = nn.Conv2d(c[0], 1, 1)

        def forward(self, x):
            x0 = self.a0(x * 2 - 1); x1 = self.a1(x0); x2 = self.a2(x1); x3 = self.a3(x2); y = self.a4(x3)
            up = lambda t: F.interpolate(t, scale_factor=2, mode="nearest")
            y = self.b3(torch.cat([up(y), x3], 1)); y = self.b2(torch.cat([up(y), x2], 1))
            y = self.b1(torch.cat([up(y), x1], 1)); y = self.b0(torch.cat([up(y), x0], 1))
            return torch.sigmoid(self.out(y))
    return Net()


def build_net2(c=(24, 48, 80, 112)):
    """반 배율에서 보통 합성곱(CPU에서 학습이 빠르다): 2×2 화소를 묶어 넣고(PixelUnshuffle) 끝에서 다시 편다"""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    def cb(i, o, s=1, d=1):
        return nn.Sequential(nn.Conv2d(i, o, 3, s, d, d, bias=False), nn.BatchNorm2d(o), nn.ReLU(True))

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.down, self.up = nn.PixelUnshuffle(2), nn.PixelShuffle(2)
            self.a0 = nn.Sequential(cb(12, c[0]), cb(c[0], c[0]))
            self.a1 = nn.Sequential(cb(c[0], c[1], 2), cb(c[1], c[1]))
            self.a2 = nn.Sequential(cb(c[1], c[2], 2), cb(c[2], c[2]), cb(c[2], c[2], d=2))
            self.a3 = nn.Sequential(cb(c[2], c[3], 2), cb(c[3], c[3], d=2), cb(c[3], c[3], d=4), cb(c[3], c[3], d=2))
            self.b2 = cb(c[3] + c[2], c[2]); self.b1 = cb(c[2] + c[1], c[1]); self.b0 = cb(c[1] + c[0], c[0])
            self.out = nn.Conv2d(c[0], 4, 1)

        def forward(self, x):
            x0 = self.a0(self.down(x * 2 - 1)); x1 = self.a1(x0); x2 = self.a2(x1); y = self.a3(x2)
            up = lambda t: F.interpolate(t, scale_factor=2, mode="nearest")
            y = self.b2(torch.cat([up(y), x2], 1)); y = self.b1(torch.cat([up(y), x1], 1)); y = self.b0(torch.cat([up(y), x0], 1))
            return torch.sigmoid(self.up(self.out(y)))
    return Net()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--print-fonts"); ap.add_argument("--hand-fonts"); ap.add_argument("--out", default="out")
    ap.add_argument("--minutes", type=float, default=90); ap.add_argument("--pool", type=int, default=420); ap.add_argument("--real")
    ap.add_argument("--init", help="이어서 배울 때: 지난 net.pt"); ap.add_argument("--lr", type=float, default=2.5e-3)
    o = ap.parse_args()
    cv2.setNumThreads(0)   # 여러 갈래로 돈 뒤 fork하면 DataLoader 작업자가 영영 멈춘다(run 1이 3시간 멈춤)
    os.makedirs(o.out, exist_ok=True)
    pf, hf = fonts_in(o.print_fonts, HAND_NAMES), fonts_in(o.hand_fonts)
    _G.update(pf=pf, hf=hf)
    print("인쇄 글꼴", len(pf), "손글씨 글꼴", len(hf), flush=True)
    t0, nc = time.time(), os.cpu_count() or 2
    with ProcessPoolExecutor(nc, initializer=_init, initargs=(pf, hf)) as ex:
        Ps = list(ex.map(_mk, [("p", i) for i in range(o.pool)], chunksize=4))
        As = list(ex.map(_mk, [("h", i) for i in range(o.pool)], chunksize=4))
    err = [x for x in Ps + As if isinstance(x, str)]
    Ps, As = [x for x in Ps if not isinstance(x, str)], [x for x in As if not isinstance(x, str)]
    print(f"재료 {len(Ps)}+{len(As)}쪽 {time.time() - t0:.0f}s, 실패 {len(err)} {err[:2]}", flush=True)

    r = random.Random(5)
    rows = [np.hstack([(im * 255).astype(np.uint8), np.repeat((mk * 255).astype(np.uint8)[..., None], 3, 2)])
            for im, mk in (compose(r.choice(Ps), r.choice(As), r, 448) for _ in range(6))]
    cv2.imwrite(os.path.join(o.out, "samples.jpg"), np.vstack([np.hstack(rows[i:i + 2]) for i in (0, 2, 4)])[..., ::-1], [1, 80])
    if o.minutes <= 0:
        return

    import torch
    from torch.utils.data import DataLoader, Dataset
    N, B = 320, 8
    end = time.time() + o.minutes * 60

    class DS(Dataset):
        def __len__(self): return 10 ** 7
        def __getitem__(self, i):
            q = random.Random(i * 1000003 + 17)
            im, mk = compose(q.choice(Ps), q.choice(As), q, N)
            return torch.from_numpy(im.transpose(2, 0, 1).copy()), torch.from_numpy(mk[None].astype(np.float32))
    torch.set_num_threads(max(1, nc - 1))
    torch.set_flush_denormal(True)
    net = build_net2()
    if o.init:
        net.load_state_dict(torch.load(o.init))
    net = net.to(memory_format=torch.channels_last)
    print("가중치", sum(p.numel() for p in net.parameters()), flush=True)
    opt = torch.optim.AdamW(net.parameters(), o.lr, weight_decay=1e-4)
    dl = DataLoader(DS(), B, num_workers=2, shuffle=False, timeout=180, worker_init_fn=lambda _: cv2.setNumThreads(1))
    t1, log = time.time(), []
    ema = {k: v.detach().clone() for k, v in net.state_dict().items()}
    for it, (x, y) in enumerate(dl):
        frac = 1 - (end - time.time()) / (o.minutes * 60)
        if frac >= 1:
            break
        for g in opt.param_groups:
            g["lr"] = o.lr * min(1, (it + 1) / 200) * (.5 + .5 * math.cos(math.pi * frac)) + 1e-5
        x = x.to(memory_format=torch.channels_last)
        p = net(x).clamp(1e-5, 1 - 1e-5)
        bce = -(3 * y * p.log() + (1 - y) * (1 - p).log())
        # 어려운 자리에 더 무게
        loss = (bce * (torch.abs(p.detach() - y) + .2)).mean() * 4 + 1 - (2 * (p * y).sum() + 1) / ((p + y).sum() + 1)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2)
        opt.step()
        for k, v in net.state_dict().items():
            ema[k] = v.clone() if not v.is_floating_point() else ema[k].mul_(.998).add_(v, alpha=.002)
        log.append(float(loss.detach()))
        if it % 500 == 0 or it == 20:
            print(f"{it} {time.time() - t1:.0f}s loss {np.mean(log[-500:]):.4f}", flush=True)
    print(f"끝 {it}걸음 loss {np.mean(log[-500:]):.4f}", flush=True)
    net.load_state_dict(ema); net = net.to(memory_format=torch.contiguous_format).eval()
    torch.save(net.state_dict(), os.path.join(o.out, "net.pt"))
    onnx_p = os.path.join(o.out, "hand.onnx")
    kw = dict(input_names=["x"], output_names=["y"], opset_version=17, dynamic_axes={"x": {2: "h", 3: "w"}, "y": {2: "h", 3: "w"}})
    try:
        torch.onnx.export(net, torch.zeros(1, 3, 640, 480), onnx_p, dynamo=False, **kw)
    except TypeError:
        torch.onnx.export(net, torch.zeros(1, 3, 640, 480), onnx_p, **kw)
    print("onnx", os.path.getsize(onnx_p), flush=True)
    if o.real:
        import eval_hand
        eval_hand.main(onnx_p, o.real)


if __name__ == "__main__":
    main()
