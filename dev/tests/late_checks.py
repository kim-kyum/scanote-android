"""마지막 단계들(1061)을 만든 글로 확인: 굵은 낱말·취소선(emphasis), 배점 크기(onebox.points), 그림 검사(figures), 낱말 경계. 저장소 어디서나: python late_checks.py"""
import os, sys
import cv2, numpy as np
from PIL import Image, ImageDraw
HERE = os.path.dirname(os.path.abspath(__file__))
PY = os.path.join(HERE, "..", "..", "app", "src", "main")
sys.path.insert(0, os.path.join(PY, "python"))
import math
import scan2svg as S, dashes, drawing, emphasis, onebox, lastlook, edit
F = S.load_fonts([os.path.join(PY, "assets", "fonts")])
face = lambda fam, w: next(f for f in F if f.family == fam and f.weight == w and not f.italic)
R, B = face("Noto Sans KR", 400), face("Noto Sans KR", 700)
bad = 0


def check(name, ok, note=""):
    global bad
    bad += not ok
    print("통과" if ok else "실패", name, "" if ok else note)


def page(parts, H=700, W=1000):
    """[(글, x, y, 크기, 글꼴)]을 찍은 쪽(조금 뭉개고 옅게)"""
    im = Image.new("L", (W, H), 255); d = ImageDraw.Draw(im)
    for t, x, y, s, f in parts:
        d.text((x, y), t, fill=25, font=f.pil(s), anchor="ls")
    return cv2.GaussianBlur(np.asarray(im), (0, 0), 0.7)


el = lambda t, x, y, s, f, **k: dict(dict(type="text", text=t, x=float(x), y=float(y), size=float(s), face=f, wsp=0.0, bgr=np.uint8([20, 20, 20]), score=0.9, fit=None), **k)
w = lambda t, s, f: f.pil(s).getlength(t)

# 1) 줄 안의 굵은 낱말: 조사 앞에서 끝난다
a, b, c = "물이 얼면 ", "부피", "가 커지고 밀도가 작아진다."
x1 = 60 + w(a, 30, R); x2 = x1 + w(b, 30, B)
g = page([(a, 60, 100, 30, R), (b, x1, 100, 30, B), (c, x2, 100, 30, R), ("모두 보통 굵기로 쓴 줄은 그대로 둔다.", 60, 200, 30, R)])
T = [el(a + b + c, 60, 100, 30, R), el("모두 보통 굵기로 쓴 줄은 그대로 둔다.", 60, 200, 30, R)]
n = emphasis.bold(T, F, g)
check("굵은 낱말만 나눔", n == ["부피"] and [e["text"] for e in T][:3] == [a.strip(), b, c] and T[1]["face"] is B, (n, [e["text"] for e in T]))
check("강조가 끝날 수 있는 자리", emphasis.ends("부피가") == [3, 2] and emphasis.ends("모으기") == [3], (emphasis.ends("부피가"), emphasis.ends("모으기")))

# 2) 취소선
g = page([("지운 글자는 이렇게 보인다", 60, 100, 30, R), ("ㅡ 획이 긴 그 으뜸 글", 60, 200, 30, R)])
cv2.line(g, (58, 90), (int(62 + w("지운 글자는 이렇게 보인다", 30, R)), 90), 25, 2)
T = [el("지운 글자는 이렇게 보인다", 60, 100, 30, R), el("ㅡ 획이 긴 그 으뜸 글", 60, 200, 30, R)]
n = emphasis.strike(T, g, 0.6)
check("취소선은 줄이 지나는 글만", n == ["지운 글자는 이렇게 보인다"] and T[0].get("st") and not T[1].get("st"), n)

# 3) 배점은 모두 같은 크기로, 줄 끝에 붙은 것은 떼어서
L = ["이에 대한 설명으로 옳은 것을 고르면?", "다음 그림에서 넓이가 가장 큰 것은?", "두 직선이 만나는 점의 좌표를 구하면?", "주어진 식의 값으로 알맞은 것은?"]
P, T = [], []
for i, t in enumerate(L):
    y = 80 + 90 * i; x = 60 + w(t + " ", 30, R)
    P += [(t, 60, y, 30, R), ("[4점]", x, y, 26, R)]
    T.append(el(t, 60, y, 30, R)) if i % 2 else T.append(el(t + " [4점]", 60, y, 30, R))
    if i % 2:
        T.append(el("[4점]", x, y, 30, R))
for i, t in enumerate(("이 줄은 배점이 없는 보통 문장이다.", "크기를 견줄 본문 줄이 셋은 있어야 한다.", "그래서 세 줄을 아래에 더 적어 둔다.")):
    P.append((t, 60, 450 + 60 * i, 30, R)); T.append(el(t, 60, 450 + 60 * i, 30, R))
onebox.points(T, page(P))
z = [e["size"] for e in T if e["text"] == "[4점]"]
check("배점 크기 하나로", len(z) == 4 and max(z) - min(z) < 0.1 and abs(z[0] - 26) < 1.2, z)

# 4) 스캔과 다르게 그려진 그림은 사진으로, 맞게 그려진 그림은 그대로
def fig(cut):
    s = [dict(type="line", x1=300., y1=300., x2=600., y2=300., sw=4., stroke=1, bgr=np.uint8([20] * 3)), dict(type="line", x1=300., y1=300., x2=300., y2=550., sw=4., stroke=1, bgr=np.uint8([20] * 3)),
         dict(type="line", x1=300., y1=550., x2=600., y2=300., sw=4., stroke=1, bgr=np.uint8([20] * 3))]
    full = S.render(s, 1000, 700)[..., :3].copy()
    sh = s[:2] if cut else s
    im = []
    r = lastlook.run([], [], im, sh, [], [], [], full, 0.6, S)
    return r, im, sh
r, im, sh = fig(False)
check("맞게 그린 그림은 그대로", not r and len(sh) == 3, r)
r, im, sh = fig(True)
check("선이 빠진 그림은 사진으로", len(r) == 1 and len(im) == 1 and not sh, (r, len(sh)))

# 5) 비스듬한 점선은 하나로, 꼭짓점의 점은 그대로
def strokes(pts, on, off, w, im):
    """pts를 따라 on·off 토막"""
    P = np.asarray(pts, float); s = np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]; out = []
    for a in np.arange(0, s[-1], on + off):
        t = np.linspace(a, min(a + on, s[-1]), 5)
        q = np.stack([np.interp(t, s, P[:, 0]), np.interp(t, s, P[:, 1])], 1)
        cv2.polylines(im, [np.int32(np.round(q * 16))], False, (70, 70, 70), w, cv2.LINE_AA, 4); out.append(q)
    return out
im = np.full((1400, 1654, 3), 255, np.uint8)
q = strokes([(200, 200), (1300, 420)], 14, 10, 2, im); cv2.circle(im, (200, 200), 12, (70, 70, 70), -1, cv2.LINE_AA)
sh = [dict(type="ellipse", cx=float(m[:, 0].mean()), cy=float(m[:, 1].mean()), rx=1.7, ry=7.0, angle=math.degrees(math.atan2(220, 1100)) + 90, bgr=np.uint8([0] * 3)) for m in q]
sh.append(dict(type="ellipse", cx=200., cy=200., rx=12., ry=12., bgr=np.uint8([70] * 3)))
r = dashes.run([sh, [], []], cv2.GaussianBlur(im, (0, 0), 0.6), 1.0)
ds = [e for e in sh if e.get("dash")]
check("비스듬한 점선은 하나로", len(r) == 1 and len(ds) == 1 and len(sh) == 2 and abs(ds[0]["dash"][0] + ds[0]["dash"][1] - 24) < 0.4 and abs(math.hypot(ds[0]["x2"] - ds[0]["x1"], ds[0]["y2"] - ds[0]["y1"]) - 1122) < 30, (r, ds, len(sh)))
im = np.full((1400, 1654, 3), 255, np.uint8)
t = np.linspace(0, 2 * np.pi, 720)
strokes(np.stack([800 + 400 * np.cos(t), 700 + 140 * np.sin(t)], 1), 12, 8, 2, im); cv2.circle(im, (400, 700), 40, (90, 90, 90), -1); cv2.circle(im, (800, 560), 40, (90, 90, 90), -1)
r = drawing.dashed_ellipse(cv2.GaussianBlur(im, (0, 0), 0.8), 1.0)[0]
check("점선 궤도는 타원 하나로", len(r) == 1 and len(r[0]["items"]) > 60, [len(e["items"]) for e in r])

# 6) 왼쪽 끝 나란히: 조금 다른 것만, 들여쓰기는 그대로
T = [el("지구는 태양 둘레를", 100 + dx, 100 + 40 * i, 25, R) for i, dx in enumerate((3, -7, 0, 2, 30))]
n = onebox.edges(T)
check("왼쪽 끝 나란히", len({e["x"] for e in T[:4]}) == 1 and T[4]["x"] == 130, [e["x"] for e in T])

# 7) 줄 끝의 물음표: 바로 뒤에 '[4점]'이 따로 있어도 그대로(1062는 '['을 재고 '!'로 바꿨다)
import evenly, slips
a = el("값은?", 100, 200, 30, R)
b = el("[4점]", edit._right(a) + 8, 200, 27, R)
g = page([(e["text"], e["x"], e["y"], e["size"], R) for e in (a, b)], 300, 600)
check("물음표는 그대로", not evenly.bangs([a, b], g) and a["text"] == "값은?", a["text"])
a["text"] = "값은!"
check("느낌표로 잘못 읽은 물음표", evenly.bangs([a, b], g) and a["text"] == "값은?", a["text"])

# 8) 수만 있는 선지에 홀로 낀 글자
for t, w in (("① −2 ② −1 ③ 0 ④ t ⑤ 2", "④ 1"), ("① a ② b ③ 0 ④ t ⑤ 2", "④ t"), ("① 1 ② 2 ③ 3 ④ t ⑤ 5", "④ t")):
    a = el(t, 100, 200, 30, R)
    slips.picks([a], [])
    check("선지의 수 " + t[:6], w in a["text"], a["text"])

# 9) 갈라진 식: 't =' | '0에서', 'f ′(x)', 식이 있는 쪽의 '(0, 1)'
import formula, math_ocr
a = el("점 P가 일 때, t =", 100, 200, 30, R)
b = el("0에서 멈춘다.", edit._right(a) + 8, 200, 30, R)
c = el("f ′(x)", 100, 300, 30, R)
d = el("(0, 1)", 100, 400, 30, R)
T, M = [a, b, c, d, el("본문의 크기를 알려 주는 긴 줄이다.", 100, 500, 30, R)], [formula.make("x", 0.0, 600.0, 32.0, None, np.uint8([0, 0, 0]), S)[0] for _ in range(4)]
slips.run(T, M, None, S)
check("갈라진 t = 0", a["text"].replace(" ", "").endswith("t=0") and b["text"].startswith("에서"), (a["text"], b["text"]))
check("f ′(x)의 빈칸", c["text"] == "f′(x)", c["text"])
check("순서쌍은 수식으로", d not in T and len(M) == 5, [m["latex"] for m in M])

# 10) 보기의 'ㄴ.'이 식에 딸려 'L·'로 읽힌 것, 기운 f를 두 번 읽은 'jf(x)'(1065)
import numpy as np
def line(t, y):
    return el(t, 100, y, 30, R)
m = formula.make("L \\cdot f(0)f(1)", 100.0, 250.0, 32.0, None, np.uint8([0, 0, 0]), S)[0]
m["latex"] = "L \\cdot f ( 0 ) f ( 1 )"
T = [line("ㄱ. 첫째 설명이다", 200), line("ㄷ. 셋째 설명이다", 300)]
slips.heads(T, [m], None, S)
check("식 앞의 ㄴ.", any(e["text"] == "ㄴ." for e in T) and "L" not in m["latex"], ([e["text"] for e in T], m["latex"]))
m2 = formula.make("L = 3", 100.0, 250.0, 32.0, None, np.uint8([0, 0, 0]), S)[0]
m2["latex"] = "L = 3"
T = [line("ㄱ. 첫째 설명이다", 200), line("ㄷ. 셋째 설명이다", 300)]
slips.heads(T, [m2], None, S)
check("길이 L은 그대로", len(T) == 2 and m2["latex"] == "L = 3", m2["latex"])
T = [line("함수 jf(x)가 열린구간에서", 200)]
slips.run(T, [], None, S)
check("jf(x)", T[0]["text"].startswith("함수 f(x)가"), T[0]["text"])
sys.exit(bad)
