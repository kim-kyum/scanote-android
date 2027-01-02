"""벡터 식 찾기(1065): 글자 위의 화살표로 식의 자리를 찾는다. 그린 그림(가짜)으로만 본다.
python dev/tests/vector_find.py"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "app", "src", "main", "python"))
import vectors as V  # noqa: E402

bad = 0


def check(name, ok, got=""):
    global bad
    bad += not ok
    print(("통과 " if ok else "실패 ") + name, "" if ok else got)


def letter(m, x, y, w=14, h=18):
    cv2.ellipse(m, (x + w // 2, y + h // 2), (w // 2 - 1, h // 2 - 1), 0, 0, 360, 1, 2)


def arrow(m, x, y, w):
    cv2.line(m, (x, y), (x + w - 4, y), 1, 2)
    cv2.fillPoly(m, [np.array([(x + w - 7, y - 4), (x + w, y), (x + w - 7, y + 4)], np.int32)], 1)


def bar(m, x, y, w=14):
    cv2.line(m, (x, y), (x + w, y), 1, 2)


def plus(m, x, y):
    bar(m, x, y)
    cv2.line(m, (x + 7, y - 7), (x + 7, y + 7), 1, 2)


m = np.zeros((300, 600), np.uint8)
cv2.circle(m, (30, 50), 12, 1, -1)                       # ❶
for k, x in enumerate((60, 105, 150)):                   # a + b + c, 모두 화살표
    letter(m, x, 42)
    arrow(m, x - 2, 33, 20)
    if k < 2:
        plus(m, x + 22, 51)
b = V.boxes(m, 20)
check("화살표 셋", len(b) == 3, b)
f = V.find(m, [], 20)
check("식 하나로 묶기", len(f) == 1 and f[0][4] == 3, f)
check("번호 ❶은 떼기", f and f[0][0] >= 55, f)
m2 = m.copy()
letter(m2, 176, 42, 20, 20)                              # 바로 뒤의 한글
f = V.find(m2, [(174, 198, 52)], 20)
check("한글에서 멈추기", f and f[0][2] <= 172, f)
m3 = np.zeros((300, 600), np.uint8)
for x in (60, 105):                                      # 윗줄(촉이 없다)·분수의 가로줄·빼기
    letter(m3, x, 42)
    bar(m3, x - 2, 33, 18)
bar(m3, 82, 51)
check("윗줄과 빼기는 화살표가 아니다", not V.boxes(m3, 20), V.boxes(m3, 20))
m4 = np.zeros((300, 600), np.uint8)
arrow(m4, 60, 100, 60)
letter(m4, 20, 91)
letter(m4, 130, 91)
check("글자 사이의 화살표(→)는 벡터가 아니다", not V.boxes(m4, 20), V.boxes(m4, 20))
got, n = V.merge([(60, 30, 170, 62, 3)], [(60, 40, 75, 62, 0.9, "embedding"), (150, 40, 170, 62, 0.9, "embedding")], 20)
check("멀리 떨어진 여러 식은 모델을 따르기", n == 0 and len(got) == 2, got)
got, n = V.merge([(60, 30, 170, 62, 3)], [(25, 30, 172, 62, 0.7, "embedding")], 20)
check("번호까지 문 상자는 바꾸기", n == 1 and len(got) == 1 and got[0][0] == 60, got)
check("한 줄 array 벗기기", V.plain(r"\begin{array} { c } { { \vec { a } + b } } \end{array}") == r"\vec { a } + b")
check("여러 줄은 그대로", "begin" in V.plain(r"\begin{array}{c} a \\ b \end{array}"))
g = np.full((70, 300, 3), 255, np.uint8)                 # 식 앞의 '풀이' 배지(1065)
g[18:48, 10:60] = (200, 110, 90)
cv2.line(g, (22, 24), (22, 42), (255, 255, 255), 3)
for x in (90, 130, 170):
    cv2.line(g, (x, 22), (x + 12, 44), (20, 20, 20), 3)
t = r"\fbox { \mathrm { C E } } \ \overrightarrow { \mathrm { A B } } = \vec { b }"
check("배지의 오른쪽 끝", 58 <= V.badge(t, g) <= 62, V.badge(t, g))
check("배지가 없으면 그대로", V.badge(r"\vec { a } = \vec { b }", g) == 0)
g[18:48, 10:60] = 255
check("테두리로 잘못 읽은 글자는 자르지 않기", V.badge(t, g) == 0, V.badge(t, g))
thin = np.full((300, 600), 255, np.uint8)                # 대는 가늘고 연하며, 촉만 진한 화살표
for x in (60, 105):
    k = np.zeros((300, 600), np.uint8); letter(k, x, 42); thin[k > 0] = 30
    k = np.zeros((300, 600), np.uint8); arrow(k, x - 2, 33, 20); thin[k > 0] = 165
    thin[30:37, x + 12:x + 15] = np.minimum(thin[30:37, x + 12:x + 15], 60)
two = r"\vec { a } + \vec { b }"
check("한 기준으로는 못 세는 연한 화살표", not V.sure(two, thin < 128))
check("기준을 바꿔 세기", V.sure(two, thin < 128, thin), [len(V.boxes(thin < q)) for q in (150, 170, 190, 210)])
print("모두 통과" if not bad else f"실패 {bad}개")
sys.exit(bad > 0)
