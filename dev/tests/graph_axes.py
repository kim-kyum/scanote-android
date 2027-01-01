"""그래프의 축을 종류대로 알아보고, 축이 아닌 선(표·밑줄·글 상자·단 나눔 선·힘의 화살표)에는 붙이지 않는지"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "app", "src", "main", "python"))
import numpy as np

import axes

K = np.zeros(3, np.uint8)


class P:
    def __init__(self):
        self.E, self.T, self.n = [], [], 0

    def _id(self, e, L):
        self.n += 1
        e["id"] = f"e{self.n}"
        L.append(e)
        return e["id"]

    def line(self, x1, y1, x2, y2, **k):
        return self._id(dict(type="line", x1=x1, y1=y1, x2=x2, y2=y2, sw=3, stroke=1, bgr=K, **k), self.E)

    def head(self, x, y, d):
        dx, dy = d
        q = [(x + 12 * dx, y + 12 * dy), (x - 5 * dy, y + 5 * dx), (x + 5 * dy, y - 5 * dx)]
        return self._id(dict(type="path", subpaths=[[q[0], ("L", q[1]), ("L", q[2])]], bgr=K), self.E)

    def curve(self, x0, y0, x1, y1):
        return self._id(dict(type="path", subpaths=[[(x0, y0), ("L", (x1, y1)), ("L", (x1, y1 + 4)), ("L", ((x0 + x1) / 2, y0 + 3)), ("L", (x0, y0 + 4))]], bgr=K), self.E)

    def rect(self, x, y, w, h):
        return self._id(dict(type="rect", x=x, y=y, w=w, h=h, sw=3, stroke=1, bgr=K), self.E)

    def text(self, t, x, y):
        return self._id(dict(type="text", text=t, bb=(x - 7 * len(t), y - 13, x + 7 * len(t), y + 13)), self.T)

    def find(self, boxes=()):
        items = []
        for L in (self.E, self.T):
            for e in L:
                b = e["bb"] if e["type"] == "text" else (min(e["x1"], e["x2"]) - 1.5, min(e["y1"], e["y2"]) - 1.5, max(e["x1"], e["x2"]) + 1.5, max(e["y1"], e["y2"]) + 1.5) \
                    if e["type"] == "line" else (e["x"], e["y"], e["x"] + e["w"], e["y"] + e["h"]) if e["type"] == "rect" else None
                if b is None:
                    q = np.array([e["subpaths"][0][0]] + [s[1] for s in e["subpaths"][0][1:]])
                    b = (*q.min(0), *q.max(0))
                items.append(dict(id=e["id"], bbox=list(b)))
        return axes.find(dict(W=1654, H=2339, layers=[("shapes", "", self.E), ("text", "", self.T)]), items, boxes), {i["id"]: i for i in items}


bad = 0


def ok(name, cond, got=""):
    global bad
    bad += not cond
    print("맞음" if cond else "실패", name, "" if cond else got)


def kinds(f):
    return [q["kind"] for q in f]


p = P()   # 십자: 화살표, x·y·O
x = [p.line(300, 600, 700, 600), p.head(700, 600, (1, 0))]
y = [p.line(450, 300, 450, 800), p.head(450, 300, (0, -1))]
c = p.curve(320, 500, 640, 700)
p.text("x", 735, 600), p.text("y", 475, 290), p.text("O", 430, 625)
f, by = p.find()
ok("십자", kinds(f) == ["cross"] and set(f[0]["parts"]["x"]) == set(x) and set(f[0]["parts"]["y"]) == set(y) and len(f[0]["labels"]) == 3, f)
ok("곡선은 축이 아니다", "axis" not in by[c] and by[x[1]]["axis"] == "x")

p = P()   # 십자인데 화살촉이 없고 가로축이 곡선에서 끊겼다
a, b = p.line(300, 600, 446, 600), p.line(452, 600, 700, 600)
p.line(450, 300, 450, 800), p.curve(320, 500, 640, 700)
p.text("x", 735, 600), p.text("y", 475, 290), p.text("O", 430, 625)
f, by = p.find()
ok("끊긴 십자", kinds(f) == ["cross"] and {a, b} <= set(f[0]["parts"]["x"]), f)

p = P()   # ㄴ자: 눈금과 수, 화살표 없음
p.line(300, 800, 800, 800), p.line(300, 400, 300, 800), p.curve(300, 780, 700, 500)
t = [p.line(380 + 100 * k, 792, 380 + 100 * k, 800) for k in range(4)]
for k in range(4):
    p.text(str(10 * k + 10), 380 + 100 * k, 822), p.text(str(5 * k + 5), 270, 720 - 80 * k)
f, by = p.find()
ok("ㄴ자와 눈금", kinds(f) == ["corner"] and set(t) <= set(f[0]["parts"]["x"]) and len(f[0]["labels"]) == 8, f)
for k in range(4):   # 오른쪽에도 세로축
    p.text(str(100 * k + 100), 840, 720 - 80 * k)
r = p.line(800, 400, 800, 800)
f, by = p.find()
ok("세로축 둘", kinds(f) == ["double"] and by[r].get("axis") == "y2", f)

p = P()   # 깊이 그래프: 가로축이 위, 세로축은 아래로(화살촉·수)
p.line(300, 400, 800, 400), p.head(800, 400, (1, 0)), p.curve(310, 420, 700, 780)
y = [p.line(300, 400, 300, 820), p.head(300, 820, (0, 1))]
p.text("수온(℃)", 800, 365), p.text("깊이(m)", 300, 855)
for k in range(4):
    p.text(str(10 * k), 320 + 130 * k, 380), p.text(str(1000 * k), 262, 410 + 110 * k)
f, by = p.find()
ok("아래로 뻗는 세로축", kinds(f) == ["down"] and set(y) <= set(f[0]["parts"]["y"]) and f[0]["dir"] == dict(x="right", y="down"), f)

p = P()   # 화살촉 없이 수만 있는 깊이 그래프
p.line(300, 400, 800, 400), p.line(300, 400, 300, 820), p.curve(310, 420, 700, 780)
for k in range(4):
    p.text(str(k), 320 + 130 * k, 380), p.text(str(100 * k), 262, 410 + 110 * k)
ok("수만 있는 깊이 그래프", kinds(p.find()[0]) == ["down"], p.find()[0])

p = P()   # H-R도: 가로축은 왼쪽으로 갈수록 뜨겁고, 세로축의 등급은 아래로 갈수록 크다
p.line(300, 800, 800, 800), p.line(300, 400, 300, 800), p.curve(320, 420, 780, 780)
for k, (a, b) in enumerate([("30000", "-10"), ("10000", "0"), ("6000", "10"), ("3000", "20")]):
    p.text(a, 330 + 140 * k, 822), p.text(b, 262, 420 + 110 * k)
f, by = p.find()
ok("H-R도의 거꾸로 된 축", kinds(f) == ["corner"] and f[0]["dir"] == dict(x="left", y="down"), f)

p = P()   # 네모 틀
p.rect(300, 400, 500, 400), p.curve(310, 780, 700, 500)
for k in range(4):
    p.text(str(10 * k), 320 + 150 * k, 822), p.text(str(5 * k), 270, 780 - 110 * k)
ok("네모 틀", kinds(p.find()[0]) == ["box"], p.find()[0])

p = P()   # 입체
p.line(500, 700, 900, 700), p.head(900, 700, (1, 0)), p.line(500, 300, 500, 700), p.head(500, 300, (0, -1))
z = p.line(500, 700, 340, 860)
p.head(340, 860, (-0.7, 0.7)), p.text("y", 935, 700), p.text("z", 480, 285), p.text("x", 318, 880)
f, by = p.find()
ok("입체", kinds(f) == ["space"] and by[z].get("axis") == "z", f)

p = P()   # 수직선
p.line(300, 600, 900, 600), p.head(900, 600, (1, 0))
for k in range(5):
    p.line(380 + 100 * k, 590, 380 + 100 * k, 610), p.text(str(k - 2), 380 + 100 * k, 630)
ok("수직선", kinds(p.find()[0]) == ["number"], p.find()[0])

p = P()   # 막대그래프의 밑선
p.line(300, 800, 900, 800)
for k in range(4):
    p.rect(340 + 140 * k, 800 - 100 - 40 * k, 60, 100 + 40 * k)
ok("막대의 밑선", kinds(p.find()[0]) == ["bars"], p.find()[0])

# 축이 아닌 것
p = P()   # 표
for k in range(5):
    p.line(300, 400 + 60 * k, 900, 400 + 60 * k), p.line(300 + 150 * k, 400, 300 + 150 * k, 640)
for k in range(12):
    p.text(str(k), 375 + 150 * (k % 4), 430 + 60 * (k // 4))
ok("표", not p.find([(300, 400, 900, 640)])[0], p.find([(300, 400, 900, 640)])[0])
p = P()   # 머리 선과 단 나눔 선, 밑줄
p.line(100, 200, 1550, 200), p.line(827, 200, 827, 2200), p.line(200, 500, 420, 500), p.text("1", 815, 2215), p.text("이름", 310, 480)
ok("단 나눔 선·밑줄", not p.find()[0], p.find()[0])
p = P()   # 글 상자
p.rect(200, 900, 600, 200), p.text("보기", 500, 900), p.text("ㄱ", 230, 950)
ok("글 상자", not p.find()[0], p.find()[0])
p = P()   # 상자에 작용하는 힘(화살표 둘이 만나지만 이름이 x·y가 아니고 눈금도 없다): 좌표축과 모양이 같아 가려낼 수 없는 것은 아래로 향한 힘뿐이다
p.line(500, 700, 700, 700), p.head(700, 700, (1, 0)), p.line(500, 700, 500, 900), p.head(500, 900, (0, 1))
p.text("F", 735, 700), p.text("mg", 500, 935)
ok("아래로 향한 힘", not p.find()[0], p.find()[0])
p = P()   # 분수선과 등호
p.line(300, 500, 380, 500), p.line(400, 495, 420, 495), p.text("2", 340, 520), p.text("3", 340, 480)
ok("분수선", not p.find()[0], p.find()[0])
# 뭉개진 화살촉은 다른 축의 것과 같게, 화살촉이 없던 축에는 지어내지 않는다
for blob in (True, False):
    p = P()
    p.line(300, 600, 700, 600), p.line(450, 300, 450, 800), p.head(450, 300, (0, -1)), p.curve(320, 500, 640, 700)
    if blob:
        p._id(dict(type="ellipse", cx=690, cy=600, rx=6, ry=6, bgr=K), p.E)
    k = len(p.E)
    n = axes.heads(dict(W=1654, H=2339, layers=[("shapes", "", p.E)]))
    q = [e for e in p.E if e["type"] == "path" and len(e["subpaths"][0]) == 3]
    ok("뭉개진 화살촉" if blob else "없던 화살촉은 그대로", (n, len(p.E), len(q)) == ((1, k, 2) if blob else (0, k, 1)), (n, len(p.E), k, len(q)))
print("모두 맞음" if not bad else f"실패 {bad}개")
sys.exit(bool(bad))
