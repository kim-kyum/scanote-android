"""한글 글 속 변수를 수식 글꼴로(variables.slant) 시험. 가짜 줄을 그려서 본다(약 20초)."""
import os
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "app", "src", "main")
sys.path.insert(0, os.path.join(ROOT, "python"))
import edit
import scan2svg as S
import variables

F = S.load_fonts([os.path.join(ROOT, "assets", "fonts")])
face = lambda key: next(f for f in F if os.path.basename(str(f.path)).lower().startswith(key))
it, ko = face("stixtwotext-italic"), next(f for f in F if f.label == "HCR Batang Regular")
bad = 0


def check(name, ok, more=""):
    global bad
    bad += not ok
    print("맞음" if ok else "틀림", name, more if not ok else "")


def page(rows):
    """rows: [(읽은 글, 실제로 기운 글자의 자리들, 실제 글)]"""
    im = Image.new("L", (900, 90 * len(rows) + 60), 250)
    d, T = ImageDraw.Draw(im), []
    for k, (said, slanted, real) in enumerate(rows):
        e = dict(type="text", text=said, x=60.0, y=90.0 * k + 80, size=30.0, face=ko, bgr=np.zeros(3, np.uint8), wsp=0.0, lang=None, id=f"t{k}")
        for i, ((a, b), c) in enumerate(zip(edit.char_layout(e)[0], real)):
            f = (it if i in slanted else ko).pil(30)
            if c != " ":
                d.text(((a + b) / 2 - f.getlength(c) / 2 if i in slanted else a, e["y"]), c, fill=40, font=f, anchor="ls")
        T.append(e)
    return T, cv2.GaussianBlur(np.asarray(im), (0, 0), 0.9)


for key, want in (("stixtwotext-italic", False), ("lmroman10-italic", True)):      # 쪽의 수식 글꼴 고르기(1063)
    keep, it = it, face(key)
    T, g = page([("상수 a의 값은", {3}, "상수 a의 값은"), ("함수 y의 값과 x의 값", {3, 9}, "함수 y의 값과 x의 값"), ("두 상수 b에 대하여", {5}, "두 상수 b에 대하여")])
    it = keep
    check(f"{key}로 찍힌 변수를 알아봄", variables.rounded(T, F, g) is want)
check("변수가 없으면 흔히 쓰이는 둥근 꼴", variables.rounded([], F, g) is True)

import math_ocr
font = math_ocr.math_font([os.path.join(ROOT, "assets", "fonts")])
T, g = page([("상수 a의 값은", {3}, "상수 a의 값은"), ("함수 f(x)의 값", {3, 5}, "함수 f(x)의 값"), ("두 상수 α, b에 대하여", {5, 8}, "두 상수 a, b에 대하여"), ("점 P의 시각 t에서", {8}, "점 P의 시각 t에서")])
M = []
r = variables.slant(T, M, F, g, font, S)
check("기운 변수만 식으로, 식이 되는 데까지 묶어서", sorted(r) == sorted(["a", "f(x)", "a", "b", "t"]), r)
row = sorted((e for e in T if e["y"] == 80), key=lambda e: e["x"])
check("한 줄이 말 둘과 식 하나", [e["text"] for e in row] == ["상수", "의 값은"], [e["text"] for e in row])
m = min(M, key=lambda m: m["ty"])
p = np.vstack(m["polys"]) * m["s"] + [m["tx"], m["ty"]]
check("식은 두 말 사이에", edit._right(row[0]) < p[:, 0].min() and p[:, 0].max() < row[1]["x"] + 3, (p[:, 0].min(), p[:, 0].max(), row[1]["x"]))
check("이름표는 하나만 물려받는다", sum("id" in e for e in row) == 1)
T, g = page([("물질 X와 Y는", set(), "물질 X와 Y는"), ("속력 m/s의 값", set(), "속력 m/s의 값"), ("점 a와 b를", set(), "점 a와 b를")])
r = variables.slant(T, [], F, g, font, S)
check("곧은 글자는 그대로", not r and len(T) == 3, r)
import formula
check("음수 부호·제곱", formula.latex("x = −1") == "x={-}1" and formula.latex("y=x²") == "y=x^{2}", (formula.latex("x = −1"), formula.latex("y=x²")))
sys.exit(bad)
