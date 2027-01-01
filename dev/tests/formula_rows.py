"""수식 상자를 한 줄 전체로 고치기(math_rows)와 비스듬한 줄의 크기 정하기 시험. 가짜 쪽을 그려서 본다(약 15초)."""
import os
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "app", "src", "main")
sys.path.insert(0, os.path.join(ROOT, "python"))
import math_rows
import scan2svg as S

F = S.load_fonts([os.path.join(ROOT, "assets", "fonts")])
ko = next(f for f in F if f.label == "HCR Batang Regular")
up = next(f for f in F if os.path.basename(str(f.path)).lower().startswith("stixtwotext-regular"))
bad = 0


def check(name, ok, more=""):
    global bad
    bad += not ok
    print("맞음" if ok else "틀림", name, more if not ok else "")


im = Image.new("L", (1654, 900), 255)
d = ImageDraw.Draw(im)
han, sym = [], []


def put(x, y, t):
    """글을 그리고 글자 자리를 남긴다. → (x0, x1)"""
    x0 = x
    for c in t:
        f = (ko if S._is_hangul(c) else up).pil(32)
        d.text((x, y), c, fill=20, font=f, anchor="ls")
        w = f.getlength(c)
        if c != " ":
            (han if S._is_hangul(c) else sym).append((x, x + w, y - 11) if S._is_hangul(c) else (x + w / 2, y - 11, c))
        x += w
    return x0, x


a = put(300, 100, "cos(A-B)=cosAcosB+sinAsinB")
b = put(300, 200, "x=a+b")
c = put(300, 250, "=c+d-e")
e = put(300, 400, "이제 x=a+b일 때")
g = put(300, 500, "(1) y=a+bc")
h = put(300, 600, "a=b+c-d")
ink = np.asarray(im) < 140
B = [(300, 76, 430, 106, 0.8, "f"), (295, 170, 420, 262, 0.8, "f"), (380, 376, 440, 404, 0.8, "f"), (g[0] + 60, 476, g[1], 506, 0.7, "f")]
N, n = math_rows.fix(B, ink, han, sym, 1.0)
near = lambda p, q, y: abs(p[0] - q[0]) < 8 and abs(p[2] - q[1]) < 8 and p[1] < y < p[3]
check("중간에서 끊긴 상자를 줄 끝까지", any(near(p, a, 90) for p in N[:n]), N[:n])
check("두 줄짜리는 줄마다", any(near(p, b, 190) for p in N[:n]) and any(near(p, c, 240) for p in N[:n]), N[:n])
i = next(p for p in N if 380 < (p[1] + p[3]) / 2 < 404)
check("한글 앞에서 멈춘다", i[2] < han[-2][0] + 3 and i[0] > e[0] + 50, i)
i = [p for p in N if 480 < (p[1] + p[3]) / 2 < 500]
check("문항 번호 (1)은 식이 아니다", all(p[0] > g[0] + 30 for p in i), i)
check("찾기 모델이 놓친 식도 등호로", any(near(p, h, 590) for p in N[:n]), N[:n])
check("원래 상자는 예비로 남는다", N[n:] == B)

# 비스듬히 찍힌 줄: 잉크의 높이가 글자보다 크다 → 글자 크기는 폭으로
t = "내가 듣고 싶은 음악에만 집중하는 것이 가능할까"
im = Image.new("L", (900, 120), 255)
ImageDraw.Draw(im).text((20, 70), t, fill=0, font=ko.pil(32), anchor="ls")
z = 1 - np.asarray(im).astype(np.float32) / 255
z = cv2.warpAffine(z, np.float32([[1, 0, 0], [-0.03, 1, 12]]), (900, 120))
ys, xs = np.nonzero(z > 0.3)
z = z[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
r = S.LineFit(t, t.split(" "), z, 0, 0).fine(ko)
check("비스듬한 줄의 글자 크기", abs(r["size"] / 32 - 1) < 0.08, r["size"])

# 식 앞의 글머리와 적분 뒤의 '의'
k = np.zeros((60, 300), bool)
k[10:50, 0:20] = k[10:50, 40:200] = k[15:45, 210:238] = True
t, q = math_rows.trim(r"\\int ( x ) \\, d x ^ { \\O } ]".replace("\\\\", "\\"), k, 1.0)
check("dx 뒤의 '의'를 뗀다", t.endswith("d x") and np.nonzero(q.any(0))[0][-1] == 199, t)
t, q = math_rows.trim(r"\\odot \\sin ( x )".replace("\\\\", "\\"), k, 1.0)
check("식 앞의 그림 글머리를 뗀다", t.startswith("\\sin") and np.nonzero(q.any(0))[0][0] == 40, t)
t, q = math_rows.trim(r"\\int x d x".replace("\\\\", "\\"), k, 1.0)
check("멀쩡한 적분은 그대로", t.endswith("x d x") and q.sum() == k.sum(), t)

# 글·식 위에 얹힌 것(overlay)
import overlay

page = np.full((300, 900, 3), 255, np.uint8)
page[100:140, 100:684] = (236, 228, 251)
im = Image.fromarray(page)
ImageDraw.Draw(im).text((110, 130), "cos(A+B)=cosAcosB", fill=(0, 0, 0), font=up.pil(36), anchor="ls")
page = np.asarray(im).copy()
box = lambda x0, y0, x1, y1, c: dict(type="rect", x=float(x0), y=float(y0), w=float(x1 - x0), h=float(y1 - y0), rx=0.0, bgr=np.uint8(c))
mk = lambda c: dict(type="math", polys=[np.float32([[0, 0], [560, 0], [560, 30], [0, 30]])], s=1.0, tx=110.0, ty=104.0, bgr=np.uint8(c))
m = mk((0, 0, 0))
shapes = [box(120 + 90 * i, 108, 150 + 90 * i, 130, (236, 228, 251)) for i in range(5)] + [box(400, 200, 500, 250, (236, 228, 251))]
n = overlay.marker([shapes, []], [], [m], page, 0.55, 900, 300)
b = shapes[0]
check("쪼개진 형광을 띠 하나로", n == 1 and len(shapes) == 2 and abs(b["x"] - 100) < 4 and abs(b["w"] - 584) < 8 and abs(b["h"] - 40) < 4, shapes)
pics = [dict(type="image", x=200, y=106, bgr=np.zeros((24, 60, 3), np.uint8)), dict(type="image", x=200, y=120, bgr=np.zeros((90, 60, 3), np.uint8))]
check("식 위에 남은 사진 조각만 지운다", overlay.scraps(pics, [m], 900, 300) == 1 and len(pics) == 1)
im = Image.new("L", (1000, 300), 255)
d = ImageDraw.Draw(im)
han, sym = [], []
put(100, 150, "(2)cos")                                       # cos 5/4 π: 찾기 모델이 놓치고, 분수는 한글 '우'로 읽혔다
d.line((188, 140, 214, 140), fill=20, width=2)
f = up.pil(28)
d.text((194, 132), "5", fill=20, font=f, anchor="ls")
d.text((194, 166), "4", fill=20, font=f, anchor="ls")
d.text((218, 150), "π", fill=20, font=up.pil(32), anchor="ls")
han.append((188, 214, 140))
put(600, 150, "(3)tanA")
sym = [q for q in sym if q[2] != "(" or q[0] < 500]           # 번호의 앞 괄호를 못 읽었다
N, n = math_rows.fix([(600, 120, 720, 160, 0.84, "f")], np.asarray(im) < 128, han, sym, 1.0)
e = next((q for q in N[:n] if q[0] < 400), None)
check("놓친 'cos 5/4 π'를 분수까지 찾는다", e is not None and 135 < e[0] < 155 and e[1] < 116 and e[2] > 226 and e[3] > 164, N)
e = next((q for q in N[:n] if q[0] > 500), None)
check("반만 읽힌 번호 '3)'도 식에서 뗀다", e is not None and e[0] > 630, N)
scan = np.full((500, 900, 3), 250, np.uint8)
scan[100:300, 300:500] = 90
fig = dict(type="image", x=300, y=100, bgr=np.zeros((200, 200, 3), np.uint8), alpha=np.full((200, 200), 255, np.uint8))
lab = lambda t, x, y: dict(type="text", text=t, x=float(x), y=float(y), size=24, face=ko, bgr=np.uint8([0, 0, 0]))
T3 = [lab("P", 285, 120), lab("Q", 505, 130), lab("ya", 390, 96), lab("오른쪽 그림과 같이 놓인 점", 20, 400)]
pen = [box(310, 105, 320, 115, (0, 0, 0))]
k = overlay.whole([fig], T3, [], [pen], scan, 0.55, 900, 500)
check("사진으로 남긴 그래프는 이름표까지 원본 그대로", k == 1 and len(T3) == 1 and not pen and fig["bgr"].shape[1] > 220 and fig["bgr"].max() == 250, [e["text"] for e in T3])
T3 = [lab("1", 285, 120)]
check("옆에 숫자 하나뿐인 그림은 두고 본다", overlay.whole([dict(fig, x=300, y=100, bgr=np.zeros((200, 200, 3), np.uint8))], T3, [], [[]], scan, 0.55, 900, 500) == 0)
m = mk((160, 156, 153))
w = dict(type="text", text="함수", x=680.0, y=130.0, size=32, face=ko, bgr=np.uint8([0, 0, 0]))
check("혼자 흐린 식은 줄의 색으로", overlay.tone([m], [w], 900, 300) == 1 and int(m["bgr"].max()) == 0, m["bgr"])
m = mk((160, 156, 153))
w["bgr"] = np.uint8([150, 150, 150])
check("줄 전체가 회색이면 그대로", overlay.tone([m], [w], 900, 300) == 0)
import math_ocr  # noqa: E402
check("같은 말을 되풀이하면 첫 번만 남기고 멈춘다", math_ocr.looping([0, 5, 6, 7] + [9] * 12) == 5 and math_ocr.looping([0, 5, 6] + [1, 2, 3] * 6) == 6)
check("보통 식은 자르지 않는다", math_ocr.looping([0] + [4, 5] * 7) == 0 and math_ocr.looping([0] + list(range(50))) == 0)
sys.exit(bad)
