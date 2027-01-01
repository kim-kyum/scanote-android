"""긴 루트의 지붕과 긴 분수선은 표의 선으로 떨어져 나가지 않고 수식에 남는지, 밑줄·표의 선·머리 선은 그대로 선인지(1064). 가짜 쪽을 그려서 본다."""
import os
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "app", "src", "main")
sys.path.insert(0, os.path.join(ROOT, "python"))
import math_ocr
import mathbars
import scan2svg as S

font = math_ocr.math_font([os.path.join(ROOT, "assets", "fonts"), os.path.join(ROOT, "assets", "models")])
F = S.load_fonts([os.path.join(ROOT, "assets", "fonts")])
ko = next(f for f in F if f.label == "HCR Batang Regular")
bad = 0


def check(name, ok, more=""):
    global bad
    bad += not ok
    print("맞음" if ok else "틀림", name, more if not ok else "")


W, H = 1654, 1100
ink = np.zeros((H, W), np.float32)


def math(tex, x, y, size):
    """수식을 그리고 그 상자를 돌려준다"""
    import re
    r = math_ocr.latex_svg(tex, size, font)
    polys = S._math_shapes(re.sub(r"^.*?<svg[^>]*>|</svg>\s*$", "", r[0], flags=re.S).replace(' fill="black"', ""))
    P = np.vstack(polys)
    (a, b), (c, d) = P.min(0), P.max(0)
    ink[:] = np.maximum(ink, S._math_raster(polys, 1.0, x - a, y - b, W, H))
    return (x, y, x + c - a, y + d - b, 0.9, "f")


B = [math(r"\sqrt{a^2+b^2+c^2+d^2}\sin(\theta+\alpha)", 300, 100, 40),
     math(r"\cos^2\frac{\theta}{2}=\frac{1+\cos\theta+\sin\theta}{2}", 300, 220, 40),
     math(r"\frac{a+b+c+d}{\sqrt{a^2+b^2+c^2}}", 300, 370, 40)]
im = Image.fromarray((255 - 225 * np.clip(ink, 0, 1)).astype(np.uint8))
d = ImageDraw.Draw(im)
d.text((300, 590), "밑줄 친 이 말의 뜻", fill=30, font=ko.pil(32), anchor="ls")
d.line((300, 600, 560, 600), fill=30, width=3)
d.text((300, 640), "아래 줄에도 글이 있다", fill=30, font=ko.pil(32), anchor="ls")
for k in range(4):                                         # 표
    d.line((300, 720 + 60 * k, 700, 720 + 60 * k), fill=30, width=3)
for k in range(5):
    d.line((300 + 100 * k, 720, 300 + 100 * k, 900), fill=30, width=3)
for k in range(12):
    d.text((335 + 100 * (k % 4), 762 + 60 * (k // 4)), str(k), fill=30, font=ko.pil(30), anchor="ls")
d.line((100, 50, 1550, 50), fill=30, width=3)
flat = cv2.cvtColor(np.asarray(im), cv2.COLOR_GRAY2BGR)
rules, work = S.extract_rules(flat, 1.0)
n0 = len(rules)
inside = lambda r, b: r["type"] == "line" and b[0] - 9 < min(r["x1"], r["x2"]) and max(r["x1"], r["x2"]) < b[2] + 9 and b[1] - 9 < r["y1"] < b[3] + 9
lost = sum(inside(r, b) for r in rules for b in B)
check("시험이 되는 그림인가(수식의 줄이 표의 선으로 떨어진다)", lost >= 3, lost)
held = mathbars.hold(rules, flat, work, B, 1.0)
check("수식의 줄을 모두 되돌린다", len(held) == lost and not any(inside(r, b) for r in rules for b in B), (len(held), lost))
for b in B:
    s = (slice(int(b[1]) - 4, int(b[3]) + 4), slice(int(b[0]) - 4, int(b[2]) + 4))
    off = np.abs(work[s].astype(int) - flat[s]).max()
    check("수식의 그림이 온전하다", off < 30, off)
check("밑줄·표·머리 선은 그대로 선", len(rules) == n0 - lost and any(r["type"] == "line" and abs(r["y1"] - 600) < 5 for r in rules), len(rules))
lab = (cv2.cvtColor(flat, cv2.COLOR_BGR2GRAY) < 140).astype(np.int32)
n = mathbars.settle(held, [1, 2], rules, lab, lambda m: B[m])  # 첫 수식은 채택되지 않았다
check("수식이 되지 못한 줄은 다시 선으로", n == sum(inside(r, B[0]) for r in rules) and n >= 1 and len(rules) == n0 - lost + n, n)
r = next(r for r in rules if inside(r, B[0]))
check("선으로 되돌린 자리는 글자 그림에서 비운다", lab[int(r["y1"]), int(r["x1"]) + 10:int(r["x2"]) - 10].mean() < 0.2, lab[int(r["y1"]), int(r["x1"]) + 10:int(r["x2"]) - 10].mean())
print("모두 맞음" if not bad else f"틀림 {bad}개")
sys.exit(bool(bad))
