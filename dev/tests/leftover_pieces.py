"""조각으로 남은 것 되살리기(leftovers), 축에 스치는 곡선(tangent), 글상자 크기(onebox) 시험. 가짜 그림만(약 15초)."""
import os
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "app", "src", "main")
sys.path.insert(0, os.path.join(ROOT, "python"))
import drawing
import edit
import leftovers as L
import math_ocr
import onebox
import scan2svg as S
import tangent

FD = [os.path.join(ROOT, "assets", "fonts")]
F, font = S.load_fonts(FD), math_ocr.math_font(FD)
ko = next(f for f in F if f.label == "HCR Batang Regular")
W, H, bad = 1000, 700, 0
black = np.zeros(3, np.uint8)


def check(name, ok, more=""):
    global bad
    bad += not ok
    print("맞음" if ok else "틀림", name, more if not ok else "")


def text(t, x, y, size=28.0, **k):
    return dict(type="text", text=t, x=float(x), y=float(y), size=size, face=ko, bgr=black, wsp=0.0, lang=None, score=0.9, **k)


def paper(T=()):
    im = Image.new("L", (W, H), 252)
    d = ImageDraw.Draw(im)
    for e in T:
        d.text((e["x"], e["y"]), e["text"], fill=30, font=ko.pil(e["size"]), anchor="ls")
    return np.array(im)


body = [text("이 실수 전체의 집합에서 연속일 때, 상수의", 60, y) for y in (60, 110, 160, 210)]

# 점 셋
g = paper(body)
for x in (300, 309, 318):
    cv2.circle(g, (x, 400), 2, 60, -1)
for x in range(500, 590, 9):
    cv2.circle(g, (x, 400), 2, 60, -1)
dot = lambda x: dict(type="ellipse", cx=float(x), cy=400.0, rx=2.0, ry=2.0, bgr=black)
sh, M = [dot(300), dot(318)] + [dot(x) for x in range(500, 590, 9)], []
check("점 셋은 ⋯ 하나로, 점선은 그대로", L.dots(M, body, (sh, [], []), g, 1.0, W, H, font, S) == 1 and len(sh) == 10 and M[0]["latex"] == r"\cdots", (len(sh), len(M)))

# 화살표
for tex, a, b in (("↗", (300, 420), (318, 402)), ("↘", (300, 402), (318, 420)), ("↙", (318, 402), (300, 420))):
    g = paper(body)
    cv2.arrowedLine(g, a, b, 40, 1, cv2.LINE_AA, 0, 0.4)
    z, M = [dict(type="group", items=[dict(type="rect", x=299, y=401, w=20, h=20, bgr=black)])], []
    r = L.arrows(M, body, ([], z, []), g, 1.0, W, H, font, S)
    check("화살표 " + tex, r == [tex] and not z, r)
g = paper(body)
cv2.line(g, (300, 420), (318, 402), 40, 1, cv2.LINE_AA)
z = [dict(type="group", items=[dict(type="rect", x=299, y=401, w=20, h=20, bgr=black)])]
check("촉이 없는 빗금은 그대로", not L.arrows([], body, ([], z, []), g, 1.0, W, H, font, S) and z)

# 네모: 어긋나고 연한 테두리
g = paper(body)
cv2.rectangle(g, (103, 401), (243, 455), 30, 2)
R = dict(type="rect", x=101.0, y=402.0, w=139.0, h=52.0, rx=0.0, sw=2.0, stroke=1, bgr=np.uint8([173, 173, 173]))
L.frames([R], [], g, 1.0, W, H, body)
check("테두리를 스캔의 선 위로", abs(R["x"] - 103) < 1.2 and abs(R["x"] + R["w"] - 243) < 1.2, (R["x"], R["x"] + R["w"]))
check("연하게 잡힌 색은 검정으로", int(R["bgr"].max()) == 0)
g = paper(body)
cv2.rectangle(g, (103, 401), (243, 455), 170, 2)
R = dict(type="rect", x=103.0, y=401.0, w=140.0, h=54.0, rx=0.0, sw=2.0, stroke=1, bgr=np.uint8([173, 173, 173]))
L.frames([R], [], g, 1.0, W, H, body)
check("진짜 회색 테두리는 회색", int(R["bgr"].min()) > 150)

# 점선 상자
g = paper(body)
for x in range(100, 600, 10):
    cv2.line(g, (x, 350), (x + 4, 350), 120, 2)
    cv2.line(g, (x, 520), (x + 4, 520), 120, 2)
for y in range(350, 520, 10):
    cv2.line(g, (100, y), (100, y + 4), 120, 2)
    cv2.line(g, (600, y), (600, y + 4), 120, 2)
ln = lambda x0, y0, x1, y1: dict(type="line", x1=x0, y1=y0, x2=x1, y2=y1, sw=2.0, stroke=1, dash=(5.0, 5.0), bgr=np.uint8([120] * 3))
sh = [ln(100, 370, 100, 515), ln(600, 355, 600, 515), ln(110, 350, 420, 350), ln(430, 350, 595, 350)]
n = L.dashed((sh, [], []), g, 1.0, W, H)
check("조각난 점선 상자는 네모 하나", n == 1 and len(sh) == 1 and sh[0]["type"] == "rect" and abs(sh[0]["y"] + sh[0]["h"] - 520) < 3, (n, len(sh)))
check("점선 네모의 그림과 SVG", "stroke-dasharray" in S.svg_shape(sh[0]) if hasattr(S, "svg_shape") else True)

# 축에 스치는 포물선
g = paper()
f = lambda x: 500 - (x - 400) ** 2 / 180
X = np.arange(320, 561)
cv2.line(g, (250, 502), (650, 502), 30, 3)
cv2.polylines(g, [np.int32(np.c_[X, f(X)] * 16)], False, 30, 3, cv2.LINE_AA, 4)
Y = np.arange(440, 561, 4)
arc = dict(type="path", subpaths=drawing.band(np.vstack([[432, 500], np.c_[Y, f(Y)]]), 3.0), bgr=black, arc=True)
axis = dict(type="line", x1=250.0, y1=502.0, x2=650.0, y2=502.0, sw=3.0, stroke=1, bgr=black)
stub = dict(type="line", x1=320.0, y1=float(f(320)), x2=372.0, y2=499.0, sw=3.0, stroke=1, bgr=black)
extra = dict(type="line", x1=300.0, y1=300.0, x2=300.0, y2=600.0, sw=3.0, stroke=1, bgr=black)
G = [dict(type="group", items=[axis, stub, arc, extra])]
n = tangent.join(G, g, 1.0, drawing.band)
P = tangent.centre(arc)
ok = n == 1 and stub not in G[0]["items"] and P is not None and max(abs(y - f(x)) for x, y in P[0]) < 2.5
check("축에 닿는 포물선을 한 곡선으로", ok, (n, P is not None and round(max(abs(y - f(x)) for x, y in P[0]), 2)))

# 한 글상자 한 크기
real = body + [text("값은? [4점]", 60, 260), text("작은 글씨로 쓴 단서", 60, 600, 20.0)]
g = paper(real)
T = [dict(e) for e in real]
T[-2].update(size=24.0)
onebox.sizes(T, g)
check("이어지는 짧은 줄은 본문 크기로", abs(T[-2]["size"] - 28) < 0.01, T[-2]["size"])
check("정말 작은 글은 그대로", T[-1]["size"] == 20.0, T[-1]["size"])
T = [text("<보", 300, 300, 25.0), text("기>", 390, 300, 24.0)] + body
check("<보 기>는 한 글로", L.bogi(T) == 1 and T[0]["text"] == "<보 기>")
sys.exit(bad)
