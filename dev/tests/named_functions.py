"""글 속의 sin·cos·tan·log를 수식으로(1063, 사용자: "sin, cos, tan이 개별적으로 나왔을 때에도 수식인 것을 확인하도록"). 만든 글만 쓴다."""
import os
import sys

import numpy as np
from PIL import Image, ImageDraw

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "app", "src", "main")
sys.path.insert(0, os.path.join(ROOT, "python"))
import edit
import formula
import math_ocr
import scan2svg as S
import variables

FD = [os.path.join(ROOT, "assets", "fonts")]
faces = S.load_fonts(FD)
serif = next(f for f in faces if "HCR Batang" in f.family and f.weight == 400)
font = math_ocr.math_font(FD)
bad = 0


def check(name, ok, more=""):
    global bad
    bad += not ok
    print("맞음" if ok else "틀림", name, more if not ok else "")


def found(t):
    return [m.group() for m in formula.FUNC.finditer(t)]


for t, want in [
        ("(1) sin 2α", ["sin 2α"]), ("sin 2α, cos 2α의 값", ["sin 2α", "cos 2α"]), ("sin(α+β)=sin α cos β+cos α sin β이다", ["sin(α+β)=sin α cos β+cos α sin β"]),
        ("sin² x+cos² x=1임을", ["sin² x+cos² x=1"]), ("tan 45°의 값", ["tan 45°"]), ("삼각함수 sin, cos, tan의 그래프", ["sin", "cos", "tan"]),
        ("P(cos α, sin α)", ["cos α", "sin α"]), ("함수 y = 2sin x의 최댓값", ["y = 2sin x"]), ("log 3 + log 2의 값은 [3점]", ["log 3 + log 2"]),
        ("cosα이고", ["cosα"]), ("single cost tank logic", []), ("using a tangent", [])]:
    check(t, found(t) == want, found(t))
for t, want in [("sin² α", r"\sin ^{2}\alpha "), ("2 sin θ cos θ", r"2\sin \theta \cos \theta "), ("Cos 30°", r"\cos 30^{\circ}"), ("tan", r"\tan ")]:
    check("LaTeX " + t, formula.latex(t) == want, formula.latex(t))
check("영어 글의 tan·sin은 낱말", not variables.funcs("The tan skin is a sin", []) and not variables.funcs("It is a sin to lie", []))


def page(lines, size=44):
    im = Image.new("L", (1700, 200 + 120 * len(lines)), 255)
    d, out = ImageDraw.Draw(im), []
    for k, t in enumerate(lines):
        y = 200 + 120 * k
        d.text((150, y), t, fill=20, font=serif.pil(size), anchor="ls")
        out.append(dict(type="text", id=f"t{k}", text=t, x=150.0, y=float(y), size=float(size), face=serif, bgr=np.zeros(3, np.uint8), wsp=0.0))
    return np.asarray(im), out


g, T = page(["삼각함수 sin, cos, tan의 값을 구하시오.", "(1) sin 2α", "The quick brown fox jumps over"])
ends = [edit._right(e) for e in T]
M = []
variables.slant(T, M, faces, g, font, S, False)
check("셋이 홀로 나와도 수식", sum(m["latex"].strip() in (r"\sin", r"\cos", r"\tan") for m in M) == 3, [m["latex"] for m in M])
check("sin 2α도 수식", any("sin 2" in m["latex"] for m in M), [m["latex"] for m in M])
text = " ".join(e["text"] for e in T)
check("글에는 남지 않는다", not any(w in text for w in ("sin", "cos", "tan")) and "삼각함수" in text and "의 값을 구하시오." in text, text)
check("영어 줄은 그대로", "The quick brown fox jumps over" in text, text)
check("뒤따르는 말의 자리가 그대로", abs(max(edit._right(e) for e in T if "구하시오" in e["text"]) - ends[0]) < 15, (max(edit._right(e) for e in T if "구하시오" in e["text"]), ends[0]))
xs = sorted((m["tx"], m["tx"] + max(p[:, 0].max() for p in m["polys"]) * m["s"]) for m in M if m["ty"] < 260)
check("서로 겹치지 않는다", all(a[1] < b[0] for a, b in zip(xs, xs[1:])), xs)
check("β와 나란한 Ω는 α", variables.alpha("두 각 Ω, β를") == "두 각 α, β를" and variables.alpha("저항 4Ω, β") == "저항 4Ω, β" and variables.alpha("β, Ω의") == "β, α의")

# 프라임이 붙은 글자(사용자, 1064: "일반 글씨에 프라임이 붙으면 찌그러진다"): 수학 글꼴로 찍힌 것을 한글 글로 읽은 줄
pr = lambda t: [t[a:b] for a, b in formula.primes(t)]
for t, want in [("점 P'의 좌표", ["P'"]), ("점 A′(x′, y′)", ["A′", "x′", "y′"]), ("선분 A'B'과 AB'", ["A'B'", "AB'"]), ("함수 f'(x)=2이고", ["f'(x)=2"]), ("α'과 β'", ["α'", "β'"]),
                ("‘행렬 A’의", []), ("'점 A'는", []), ("'A'와 'B'", []), ("students' books", []), ("it's Tom's", []), ("don't", [])]:
    check("프라임 " + t, pr(t) == want, pr(t))
up, it = variables._find(faces, ("stixtwotext-regular",)), variables._find(faces, ("stixtwotext-italic",))


def mixed(parts, text, size=44):
    im = Image.new("L", (1700, 320), 255)
    d, x = ImageDraw.Draw(im), 150.0
    for t, f in parts:
        d.text((x, 200), t, fill=20, font=f.pil(size), anchor="ls")
        x += f.pil(size).getlength(t)
    w = serif.pil(size).getlength(text)
    return np.asarray(im), [dict(type="text", id="p", text=text, x=150.0, y=200.0, size=float(size), face=serif, bgr=np.zeros(3, np.uint8), wsp=(x - 150 - w) / max(1, text.count(" ")))], x


for name, cap, want in (("곧은 P′", up, r"\mathrm{P}"), ("기운 P′", it, "P'")):
    g, T, end = mixed([("점 ", serif), ("P", cap), ("′", up), ("의 좌표와 변 ", serif), ("A", cap), ("′", up), ("B", cap), ("′", up), ("의 길이", serif)], "점 P'의 좌표와 변 A'B'의 길이")
    M = []
    variables.slant(T, M, faces, g, font, S, False)
    text = " ".join(e["text"] for e in sorted(T, key=lambda e: e["x"]))
    check(name + "도 수식", len(M) == 2 and any(m["latex"].startswith(want) for m in M), [m["latex"] for m in M])
    check(name + ": 글에는 남지 않는다", "P" not in text and "'" not in text and "좌표와 변" in text, text)
    check(name + ": 줄 끝이 그대로", abs(max(edit._right(e) for e in T) - end) < 12, (max(edit._right(e) for e in T), end))
    m = min(M, key=lambda m: m["tx"])
    q = np.vstack(m["polys"]) * m["s"]
    ink = np.nonzero((g[150:202, 205:] < 128).any(0))[0]
    check(name + ": 글자 크기가 스캔과 같다", abs((q[:, 1].max() - q[:, 1].min()) / 44 - 0.7) < 0.12, (q[:, 1].max() - q[:, 1].min()) / 44)

print("틀린 것", bad)
sys.exit(1 if bad else 0)
