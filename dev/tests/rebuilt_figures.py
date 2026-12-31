"""1061: 점을 이은 그림 다시 세우기, 둥근 상자의 귀, 사진에서 글자만 지우기, 옆 막대 본뜨기, 표로 읽힌 그림, 쌍점·갈린 낱말, 같은 부류의 이름표."""
import os
import sys

import cv2
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "app", "src", "main", "python"))
import edit
import joints
import lastlook
import nodes
import onebox
import scan2svg as S

W, H, bad = 1654, 1200, []


def ok(name, v):
    print("통과" if v else "실패", name)
    if not v:
        bad.append(name)


def page(k=1.0):
    return np.full((int(H * k), int(W * k), 3), 255, np.uint8)


# 1) 별자리: 점 아홉과 선 여덟, 고리 하나. 점 하나는 따라 그린 것에서 빠져 있고 선은 토막 나 있다
im = page()
P = [(200, 200), (330, 260), (470, 230), (600, 330), (560, 470), (420, 520), (290, 450), (700, 560), (860, 610)]
for a, b in zip(P, P[1:]):
    cv2.line(im, a, b, (120, 115, 110), 2, cv2.LINE_AA)
for q in P:
    cv2.circle(im, q, 7, (60, 55, 50), -1, cv2.LINE_AA)
cv2.circle(im, (800, 300), 9, (120, 115, 110), 2, cv2.LINE_AA)
gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
c = lambda v: np.array([v] * 3, np.uint8)
shapes = [dict(type="ellipse", cx=x, cy=y, rx=7, ry=7, bgr=c(0)) for x, y in P[:-1]]
for i, (a, b) in enumerate(zip(P, P[1:])):
    m = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
    shapes.append(dict(type="line", x1=a[0], y1=a[1], x2=m[0], y2=m[1], sw=2, stroke=True, bgr=c(0 if i % 3 == 0 else 116)))
out = nodes.run([], [shapes, [], []], gray, 1.0, W, H, S)
L = [e for e in shapes if e["type"] == "line"]
if os.environ.get("SHOW"):
    print(out, len(L), [[round(e[k]) for k in ("x1", "y1", "x2", "y2")] + [int(e["bgr"][0])] for e in L])
ok("점과 선을 다시 세움", out and out[0] == 9 and out[1] == 8 and len(L) == 8 and len({tuple(e["bgr"]) for e in L}) == 1)
ok("빠진 점을 채움", sum(e["type"] == "ellipse" and not e.get("stroke") for e in shapes) == 9)
ok("점이 몇 없는 그래프는 그대로", nodes.run([], [[dict(type="ellipse", cx=200, cy=200, rx=7, ry=7, bgr=c(0))], [], []], cv2.cvtColor(page(), 6), 1.0, W, H, S) is None)

# 2) 둥근 상자와 각진 상자
im = page()
r = 16
x0, y0, x1, y1 = 100, 100, 700, 400
for a, b in (((x0 + r, y0), (x1 - r, y0)), ((x0 + r, y1), (x1 - r, y1)), ((x0, y0 + r), (x0, y1 - r)), ((x1, y0 + r), (x1, y1 - r))):
    cv2.line(im, a, b, (150, 150, 150), 2, cv2.LINE_AA)
for (cx, cy), t in (((x0 + r, y0 + r), 180), ((x1 - r, y0 + r), 270), ((x1 - r, y1 - r), 0), ((x0 + r, y1 - r), 90)):
    cv2.ellipse(im, (cx, cy), (r, r), t, 0, 90, (150, 150, 150), 2, cv2.LINE_AA)
cv2.rectangle(im, (800, 100), (1300, 400), (60, 60, 60), 2)
R = [dict(type="rect", x=100, y=100, w=600, h=300, rx=0.0, sw=2, stroke=1, bgr=c(150)), dict(type="rect", x=800, y=100, w=500, h=300, rx=0.0, sw=2, stroke=1, bgr=c(60))]
n = joints.corners([R], cv2.cvtColor(im, 6), 1.0)
ok("둥근 귀", n == 1 and abs(R[0]["rx"] - r) < 5)
ok("각진 상자는 그대로", R[1]["rx"] == 0.0)

# 3) 사진에서 글자만 지운다: 글자를 스치고 지나가는 선은 남는다
im = page()[:200, :400].copy()
cv2.putText(im, "AB", (120, 110), 0, 1.0, (0, 0, 0), 2, cv2.LINE_AA)
cv2.line(im, (20, 75), (380, 90), (90, 90, 90), 2, cv2.LINE_AA)
lastlook._wipe(im, 112, 78, 170, 116, 1.0)
ok("글자는 지워짐", im[100:112, 122:160].min() > 200)
ok("지나가는 선은 남음", im[70:95, 60:100].min() < 130 and im[76:88, 200:300].min() < 130)
im = np.full((200, 400, 3), 210, np.uint8)
cv2.putText(im, "AB", (120, 110), 0, 1.0, (0, 0, 0), 2, cv2.LINE_AA)
lastlook._wipe(im, 112, 78, 170, 116, 1.0)
ok("칠 위의 글자는 칠 색으로", abs(int(im[80:115, 115:168].min()) - 210) < 6)

# 4) 사진으로 남은 막대는 옆 막대처럼
B = [dict(type="rect", x=x, y=y, w=80.0, h=900.0 - y, rx=0.0, bgr=c(200)) for x, y in ((100, 300), (250, 500))]
B += [dict(e, stroke=1, sw=2, bgr=c(30)) for e in B]
crop = np.full((202, 84, 3), 165, np.uint8)
cv2.rectangle(crop, (1, 1), (82, 200), (40, 40, 40), 2)
I = [dict(type="image", x=400, y=699, bgr=crop, alpha=np.full((202, 84), 255, np.uint8))]
n = lastlook.flat_bar(I, B, [], 1.0, W, H)
ok("막대로 바꿈", n == 1 and not I and abs(B[-2]["y"] + B[-2]["h"] - 900) < 1 and abs(int(B[-2]["bgr"][0]) - 165) < 6 and B[-1].get("stroke"))

# 5) 표로 읽힌 그림은 풀고, 글이 든 표는 그대로
t = lambda: dict(type="group", _table=1, table=dict(rows=[100, 200, 300], cols=[100, 300, 500]), items=[dict(type="line", x1=100, y1=100, x2=500, y2=100, sw=2, bgr=c(0))])
own = [dict(type="ellipse", cx=200, cy=150, rx=9, ry=9, bgr=c(0)), dict(type="ellipse", cx=400, cy=250, rx=9, ry=9, bgr=c(0))]
g = t()
ok("표로 읽힌 그림을 풂", lastlook.not_tables([], [], [g] + own, [], [], [], [], W, H) == 1 and "table" not in g)
F = S.load_fonts([os.path.join(ROOT, "app", "src", "main", "assets", "fonts")])
face = next(f for f in F if f.family == "Pretendard" and f.weight == 400)
T = lambda s, x, y, z=30.0, col=0, role=None: dict(type="text", text=s, x=float(x), y=float(y), size=z, bgr=c(col), face=face, wsp=0.0, score=0.9, role=role)
g = t()
ok("글이 든 표는 그대로", lastlook.not_tables([T("가나", 120, 160)], [], [g] + own, [], [], [], [], W, H) == 0 and "table" in g)

# 6) 쌍점, 갈린 낱말, 같은 부류의 이름표
draw = lambda E: cv2.cvtColor(S.render(E, W, H)[..., :3], cv2.COLOR_BGR2GRAY)
e = [T("distance: the longer", 100, 200), T("the end. A new", 100, 300)]
g = draw(e)
e[0]["text"] = "distance. the longer"
onebox.colons(e, g)
ok("쌍점", e[0]["text"] == "distance: the longer" and e[1]["text"] == "the end. A new")
e = [T("distance: the longer", 100, 200), T("flowers, she does not", 100, 300)]
g = draw(e)
r_ = edit._right(e[0])
e[0]["text"] = "distance the longer"
e[0]["wsp"] = (r_ - edit._right(e[0])) / 2               # 다시 읽은 줄은 폭을 띄어쓰기가 떠안는다
k_ = edit.char_layout(e[1])[0][11]                       # 흐린 'e'의 오른쪽이 끊겨 두 점만 남은 모습
g[int(300 - 0.62 * 30):304, int(k_[1] - 0.25 * (k_[1] - k_[0])):int(k_[1]) + 1] = 255
for y_ in (284, 297):
    g[y_:y_ + 4, int(k_[1]) - 5:int(k_[1]) - 1] = 0
onebox.dots(e, g)
ok("점 두 개라도 글자 조각이면 쌍점이 아님", ":" in e[0]["text"] and ":" not in e[1]["text"])
e = [T("direction", 100, 200), T("in one place", 100, 300)]
g = draw(e)
e[0].update(text="dir ection", wsp=-3.0)
onebox.glue(e, g)
ok("갈린 낱말", e[0]["text"] == "direction" and e[1]["text"] == "in one place")
e = [T("백조자리", 100, 200, 30, 110, ("이름표",)), T("거문고자리", 500, 200, 31, 110, ("이름표",)), T("독수리자리", 900, 200, 30, 110, ("이름표",))]
g = draw(e)
e[1]["bgr"] = c(0)
onebox.alike(e, g)
ok("같은 부류의 이름표", len({tuple(q["bgr"]) for q in e}) == 1 and e[1]["bgr"][0] == 110 and len({q["size"] for q in e}) == 1)

# 7) 한 줄 상자의 낱말, 막대 위의 값
bold = next(f for f in F if f.family == "Pretendard" and f.weight == 700)
lora = next(f for f in F if f.family == "Lora" and f.weight == 400 and not f.italic)
e = [dict(T(s, x, 200, 28), face=lora) for s, x in (("angle", 200), ("distance", 400), ("direction", 700))] + [T("dark", 600, 202, 27)]
onebox.row(e, [dict(type="rect", x=100, y=165, w=900, h=50, stroke=1, sw=2, bgr=c(90))], W, H)
ok("한 줄 상자", len({(q["face"].label, q["size"], q["y"]) for q in e}) == 1)
R = [dict(type="rect", x=x, y=y, w=80.0, h=900.0 - y, rx=0.0, bgr=c(200)) for x, y in ((100, 300), (250, 500), (400, 700))]
e = [dict(T(s, x, y, 24), face=bold) for s, x, y in (("181", 118, 294), ("122", 268, 494))] + [T("44", 425, 694, 22)]
onebox.tops(e, [R], W, H)
ok("막대 위의 값", e[2]["face"] is bold and e[2]["size"] == 24)

# 8) 어두운 칸 속의 흰 글자
import bands
im = page()
cv2.rectangle(im, (100, 100), (155, 138), (110, 110, 110), -1)
from PIL import Image, ImageDraw
p = Image.fromarray(im)
ImageDraw.Draw(p).text((117, 130), "A", fill=(255, 255, 255), font=bold.pil(30), anchor="ls")
e = [dict(T("본문에서 찾으시오.", 175, 130, 28), face=bold)]
said = bands.badges(e, [[], []], cv2.cvtColor(np.asarray(p), 6), 1.0, W, H, lambda im: dict(words=["A"], conf=96, chars="A", probs=[0.96]), S)
ok("칸 속의 흰 글자", said == ["A"] and e[-1]["text"] == "A" and abs(e[-1]["size"] - 30) < 4 and e[-1]["bgr"][0] == 255)
print("모두 통과" if not bad else f"실패 {len(bad)}: {bad}")
sys.exit(bool(bad))
