"""긴 수식을 덩이마다 맞추기(mathfit): 간격만 다른 같은 식은 붙고, 루트를 빠뜨리거나 다르게 읽은 식은 떨어져야 한다.
원본은 다른 수식 글꼴로 그리고 덩이 사이를 조금씩 벌려 만든다(합성)."""
import os
import re
import sys

import numpy as np

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "app", "src", "main")
sys.path.insert(0, os.path.join(R, "python"))
import math_ocr
import mathfit
import scan2svg as S

F = math_ocr.math_font([os.path.join(R, "assets", "fonts"), os.path.join(R, "assets", "models")])
L = math_ocr.light_font(F) or F
bad = 0


def shapes(tex, font):
    r = math_ocr.latex_svg(tex, 100, font)
    return S._math_shapes(re.sub(r"^.*?<svg[^>]*>|</svg>\s*$", "", r[0], flags=re.S).replace(' fill="black"', ""))


def page(tex, w=480, extra=0.16):
    """전체 길이는 그대로인데 가운데 덩이들이 옆으로 밀린 원본의 잉크(교과서의 루트는 좁고 글자 사이는 넓다)"""
    P = [p.copy() for p in shapes(tex, L)]
    C, bars = mathfit.chunks(P)
    h = np.ptp(np.vstack(P)[:, 1])
    left = [min(P[i][:, 0].min() for i in c) for c in C]
    for k, c in enumerate(C):
        for i in c:
            P[i][:, 0] += extra * h * np.sin(np.pi * k / max(1, len(C) - 1))
    for i in bars:
        k = max([k for k, a in enumerate(left) if a <= P[i][:, 0].min() + 1], default=0)
        P[i][:, 0] += extra * h * np.sin(np.pi * k / max(1, len(C) - 1))
    a, b = np.vstack(P).min(0), np.vstack(P).max(0)
    s = w / (b[0] - a[0])
    H, W = int((b[1] - a[1]) * s) + 24, w + 24
    return S._math_raster(P, s, 12 - a[0] * s, 12 - a[1] * s, W, H) > 0.45


def score(tex, ink):
    P = shapes(tex, F)
    a, b = np.vstack(P).min(0), np.vstack(P).max(0)
    ys, xs = np.nonzero(ink)
    s = (xs.max() + 1 - xs.min()) / (b[0] - a[0])
    return mathfit.elastic(P, s, (xs.min() + xs.max() + 1) / 2 - (a[0] + b[0]) / 2 * s, (ys.min() + ys.max() + 1) / 2 - (a[1] + b[1]) / 2 * s, ink, 1.0)


for true, wrong in ((r"=\sqrt{a^2+b^2}(\cos\alpha\sin\theta+\sin\alpha\cos\theta)",
                     (r"=a^2+b^2(\cos\alpha\sin\theta+\sin\alpha\cos\theta)", r"=\sqrt{a^2+b^2}(\cos\alpha+\sin\alpha\cos\theta)", r"=\sqrt{a+b}(\sin\theta-\cos\theta)")),
                    (r"=\sqrt{a^2+b^2}\sin(\theta+\alpha)", (r"=a^2+b^2\sin(\theta+\alpha)", r"=\sqrt{a^2+b^2}\sin\theta", r"=\sqrt{a+b}\sin(\theta+\alpha)"))):
    ink = page(true, 480 if len(true) > 40 else 290)
    for t in (true, *wrong):
        d, m = score(t, ink)
        good = (d >= 0.86 and m >= 0.42) == (t is true)
        bad += not good
        print("맞음" if good else "틀림", "같은 식" if t is true else "다른 식", round(d, 3), round(m, 3), t)
print("모두 맞음" if not bad else f"틀린 것 {bad}")
sys.exit(bool(bad))
