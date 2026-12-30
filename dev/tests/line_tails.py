"""줄에서 떨어진 뒷토막 잇기·끝만 남은 화살표(tails) + 사라진 중괄호(lost_brace) 시험. 가짜 그림만, 읽기는 흉내만 낸다(약 10초)."""
import glob
import os
import sys

import cv2
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "app", "src", "main")
sys.path.insert(0, os.path.join(ROOT, "python"))
import edit
import scan2svg as S
import tails

W, H = 900, 500
faces = S.load_faces([os.path.join(ROOT, "assets", "fonts")]) if hasattr(S, "load_faces") else None
bad = 0


def check(name, ok, more=""):
    global bad
    bad += not ok
    print("맞음" if ok else "틀림", name, more if not ok else "")


class Face:                      # 글자 폭이 모두 0.6em인 가짜 글꼴
    label, path = "f", "f"

    def supports(self, c):
        return True


def layout(e):
    x, out, s = e["x"], [], e["size"]
    for c in e["text"]:
        w = (0.3 * s + e.get("wsp", 0)) if c == " " else 0.6 * s
        out.append((x, x + w))
        x += w
    return out, e["y"] - s, e["y"] + 0.2 * s


edit.char_layout = layout
old = edit.bbox
edit.bbox = lambda e, *_: e["box"] if "box" in e else (layout(e)[0][0][0], e["y"] - 0.8 * e["size"], layout(e)[0][-1][1], e["y"] + 0.1 * e["size"])
gray = np.full((H, W), 250, np.uint8)
gray[80:110, 100:330] = 40


def go(text, said, conf=98):
    T = [dict(type="text", text=text, x=100.0, y=110.0, size=30.0, face=Face(), bgr=np.zeros(3, np.uint8))]
    r = layout(T[0])[0][-1][1]
    P = [dict(type="group", ocr="", items=[1], box=(r + 12, 85, r + 30, 110)), dict(type="group", ocr="", items=[1], box=(r + 36, 85, r + 52, 110))]
    read = lambda ink: dict(words=said.split(), conf=conf, probs=[conf / 100] * 5)
    n = tails.rest(T, (P,), gray, 1.0, W, H, read)
    return n, T[0]["text"], len(P)


check("앞이 같고 확신이 높으면 잇는다", go("⑤ ㄱ,", "⑤ ㄱ, ㄴ")[1:] == ("⑤ ㄱ, ㄴ", 0), go("⑤ ㄱ,", "⑤ ㄱ, ㄴ"))
check("앞이 다르면 두지 않는다", go("⑤ ㄱ,", "③ ㄱ, ㄴ")[1:] == ("⑤ ㄱ,", 2))
check("확신이 낮으면 그대로", go("⑤ ㄱ,", "⑤ ㄱ, ㄴ", 70)[1:] == ("⑤ ㄱ,", 2))
check("따로 선 문항 번호에는 붙이지 않는다", go("3.", "3. 세별")[1:] == ("3.", 2))

# 화살표: 옅은 자루 + 진한 촉
g = np.full((H, W), 250, np.uint8)
cv2.line(g, (300, 300), (322, 318), 200, 1, cv2.LINE_AA)
cv2.fillConvexPoly(g, np.int32([[326, 322], [316, 320], [324, 311]]), 60, cv2.LINE_AA)
dot = lambda x0, y0, x1, y1: dict(type="ellipse", box=(x0, y0, x1, y1), bgr=np.uint8([120, 120, 120]), id="s1")
Z = [dot(316, 311, 327, 323)]
check("화살촉만 남은 것을 자루까지", tails.stubs(Z, g, 1.0, W, H, S) == 1 and Z[0]["type"] == "path")
g2 = np.full((H, W), 250, np.uint8)
cv2.circle(g2, (320, 316), 5, 40, -1, cv2.LINE_AA)
Z = [dot(315, 311, 326, 322)]
check("진짜 점은 그대로", tails.stubs(Z, g2, 1.0, W, H, S) == 0 and Z[0]["type"] == "ellipse")

# 중괄호: 두 줄 식 앞의 길고 가는 획
f = np.full((110, 360), 250, np.uint8)
ink = np.zeros(f.shape, bool)
for x, y in ((20, 45), (60, 45), (140, 15), (180, 15), (140, 70), (180, 70)):
    f[y:y + 22, x:x + 18] = 40
    ink[y:y + 22, x:x + 18] = True
TEX = r"f(x) = \begin{array} { c } a \\ b \end{array}"
check("중괄호가 없으면 그대로", S.lost_brace(TEX, f, ink) is None)
f[12:95, 118:121] = 60
r = S.lost_brace(TEX, f, ink)
check("중괄호를 넣는다", bool(r) and r[0].startswith(r"f(x) = \left\{ ") and "{l}" in r[0], r and r[0])
check("이미 괄호가 있으면 그대로", S.lost_brace(TEX.replace(r"\begin", r"\left[ \begin"), f, ink) is None)
sys.exit(bad)
