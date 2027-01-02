"""마지막 손질(1065, finish.py)을 만든 글로 확인: 획으로 남은 'ㄱ.', 식 뒤의 조사, 짝 잃은 괄호, 물결로 읽힌 빼기표, 옅게 잡힌 색, 축의 x. python last_touch.py"""
import os, sys
import cv2, numpy as np
from PIL import Image, ImageDraw
HERE = os.path.dirname(os.path.abspath(__file__))
PY = os.path.join(HERE, "..", "..", "app", "src", "main")
sys.path.insert(0, os.path.join(PY, "python"))
import scan2svg as S, finish, formula, leftovers, edit, variables
F = S.load_fonts([os.path.join(PY, "assets", "fonts")])
R = next(f for f in F if f.family == "Noto Sans KR" and f.weight == 400 and not f.italic)
IT = variables._find(F, ("stixtwotext-italic",))
bad = 0


def check(name, ok, note=""):
    global bad
    bad += not ok
    print("통과" if ok else "실패", name, "" if ok else note)


def page(parts, W=1000, H=700, blur=1.0):
    im = Image.new("L", (W, H), 255); d = ImageDraw.Draw(im)
    for t, x, y, s, f, *c in parts:
        d.text((x, y), t, fill=c[0] if c else 25, font=f.pil(s), anchor="ls")
    g = cv2.GaussianBlur(np.asarray(im), (0, 0), blur)
    return g, cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)


el = lambda t, x, y, s=30, f=R, c=0: dict(type="text", text=t, x=float(x), y=float(y), size=float(s), face=f, wsp=0.0, bgr=np.uint8([c] * 3), score=0.9, fit=None)
body = lambda: [el(t, 130, 520 + 50 * i) for i, t in enumerate(("본문의 크기를 알려 주는 긴 줄이다.", "여기에도 본문이 한 줄 더 있다.", "마지막 줄도 같은 크기의 글이다."))]
BP = [(e["text"], e["x"], e["y"], 30, R) for e in body()]


def scrap(x0, y0, x1, y1):
    P = [(float(x0), float(y0)), (float(x1), float(y0)), (float(x1), float(y1)), (float(x0), float(y1))]
    return dict(type="group", items=[dict(type="path", subpaths=[[P[0]] + [("L", p) for p in P[1:]]], bgr=np.uint8([0, 0, 0]))])


def ink(g, x0, y0, x1, y1, lim=150):
    ys, xs = np.nonzero(g[y0:y1, x0:x1] < lim)
    return x0 + xs.min(), y0 + ys.min(), x0 + xs.max() + 1, y0 + ys.max() + 1


# 1) 'ㄴ.'과 'ㄷ.' 위의 'ㄱ.'이 획으로 남았다
for c, want in (("ㄱ.", ["ㄱ."]), ("ㅎ.", []), ("★", [])):
    g, b = page([(c, 100, 100, 30, R), ("첫째 설명", 150, 100, 30, R), ("ㄴ. 둘째 설명", 100, 160, 30, R), ("ㄷ. 셋째 설명", 100, 220, 30, R)] + BP)
    k = ink(g, 95, 70, 122, 106)
    T, U = [el("첫째 설명", 150, 100), el("ㄴ. 둘째 설명", 100, 160), el("ㄷ. 셋째 설명", 100, 220)] + body(), [scrap(*k)]
    n = finish.markers(T, [], (U,), g, 1000, 700)
    check(f"보기 위의 {c}", n == want and len(U) == (0 if want else 1) and (not want or abs(T[-1]["x"] - 100) < 2 and abs(T[-1]["y"] - 100) < 2), (n, len(U), T[-1]["text"], T[-1]["x"], T[-1]["y"]))

# 2) 식 바로 뒤의 조사
for c, want in (("로", ["로"]), ("를", ["를"]), ("뷁", [])):
    m = formula.make("y=-x^2+2x", 100.0, 200.0, 30.0, None, np.uint8([0, 0, 0]), S)
    x = m[1] + 4
    g, b = page([(c, x, 200, 30, R), ("둘러싸인 부분의 넓이는?", 130, 260, 30, R)] + BP)
    g = np.minimum(g, 255 - 230 * (S._math_raster(m[0]["polys"], m[0]["s"], m[0]["tx"], m[0]["ty"], 1000, 700) > 0.5).astype(np.uint8))
    T, U = [el("둘러싸인 부분의 넓이는?", 130, 260)] + body(), [scrap(*ink(g, int(x), 165, int(x) + 34, 210))]
    n = finish.josa(T, [m[0]], (U,), g, 1000, 700)
    check(f"식 뒤의 {c}", n == want and len(U) == (0 if want else 1), (n, len(U)))

# 3) '이름 (      )'
for c, want in ((")", [")"]), ("|", [])):
    g, b = page([("이름 (", 100, 100, 30, R), (c, 400, 100, 30, R)] + BP)
    T, U = [el("이름 (", 100, 100)] + body(), [scrap(*ink(g, 395, 60, 425, 115))]
    n = finish.brackets(T, (U,), g, 1000, 700)
    check(f"짝 잃은 괄호 {c}", n == want, n)

# 4) '~ 1'
for c, want in (("−1", ["−1"]), ("~ 1", [])):
    g, b = page([(c, 100, 100, 30, R)] + BP)
    T = [el("~ 1", 100, 100)] + body()
    n = finish.minus(T, g)
    check(f"물결과 빼기표 {c}", n == want and T[0]["text"] == (want or ["~ 1"])[0], (n, T[0]["text"]))

# 5) 옅게 잡힌 글: 스캔이 진하면 검정, 정말 회색이면 그대로
g, b = page([("⑤ 5", 100, 100, 30, R, 25), ("회색 말", 400, 100, 30, R, 140), ("④ 4", 250, 100, 30, R), ("③ 3", 700, 100, 30, R)] + BP)
T = [el("⑤ 5", 100, 100, c=200), el("회색 말", 400, 100, c=140), el("④ 4", 250, 100), el("③ 3", 700, 100)] + [dict(e, y=e["y"]) for e in body()]
n = finish.faded(T, [], b, 1000, 700)
check("옅게 잡힌 글만 검정으로", n == 1 and T[0]["bgr"].max() == 0 and T[1]["bgr"].max() == 140, (n, [int(e["bgr"].max()) for e in T[:2]]))

# 7) 표 머리에 두 번 놓인 x, 혼자 작은 1
g, b = page([(t, x, 100, 30, R) for t, x in (("0", 100), ("2", 200), ("1", 300), ("3", 400), ("4", 500))] + BP)
T = [el("0", 100, 100), el("2", 200, 100), el("1", 304, 96, 21), el("3", 400, 100), el("4", 500, 100)] + body()
n = finish.cells(T, g)
check("나란한 수의 크기", n == 1 and T[2]["size"] == 30 and abs(T[2]["y"] - 100) < 1.5, (n, T[2]["size"], T[2]["y"]))
M = [formula.make("x", 600.0 + d, 300.0, 30.0, None, np.uint8([0, 0, 0]), S)[0] for d in (0, 1, 200)]
check("두 번 놓인 식", finish.twins(M, 1000, 700) == 1 and len(M) == 2)

# 6) 그래프 축의 x: 흐려서 조금 크게 보여도
g, b = page([("x", 600, 300, 30, IT)] + BP, blur=2.2)
U, T, M = [scrap(*ink(g, 590, 270, 630, 312, 205))], body(), []
n = leftovers.letters(M, T, U, F, g, 1.0, 1000, 700, None, S)
check("흐린 축의 x", n == ["x"] and not U, n)

# 8) 부호 표의 −: 같은 행에 +가 있을 때만
tab = dict(type="group", items=[], table=dict(rows=[60, 120, 180], cols=[100, 200, 300], cells=[[100, 60, 200, 120], [200, 60, 300, 120], [100, 120, 200, 180], [200, 120, 300, 180]]))
bar = lambda y: dict(type="rect", x=240.0, y=float(y), w=18.0, h=2.0, rx=0.0, bgr=np.uint8([114, 105, 97]))
T, U = [el("+", 140, 100), el("0", 140, 160)] + body(), [tab, bar(89), bar(149)]
n = finish.dashes(T, (U,), 1000, 700)
m_ = edit.bbox(T[-1], 1000, 700)
check("표의 빼기표", n == 1 and T[-1]["text"] == "−" and len(U) == 2 and abs((m_[0] + m_[2]) / 2 - 249) < 1, (n, len(U), m_))

# 9) 글자 위에 남은 세로획과 뒤의 점
for t, want in (("일 때", "일 때,"), ("이다", "이다."), ("함수", "함수")):
    T = [el(t, 100, 100)] + body()
    r = edit.bbox(T[0], 1000, 700)[2]
    U = [dict(type="line", x1=r - 5, x2=r - 5, y1=75, y2=102, sw=2.8, stroke=1), dict(type="ellipse", cx=r + 6, cy=99.0, rx=2.0, ry=2.5), dict(type="line", x1=r + 60, x2=r + 60, y1=75, y2=102, sw=2.8, stroke=1)]
    n = finish.crumbs(T, (U,), 1000, 700)
    check(f"남은 획과 점 {t}", T[0]["text"] == want and n[0] == 1 and len(U) == (1 if want != t else 2), (T[0]["text"], n, len(U)))

# 10) 명조 본문 쪽의 큰 고딕 제목: 글자 수가 적어도 고딕으로
import facefix
pick = lambda fam, w: next(f for f in F if f.family == fam and f.weight == w and not f.italic)
HB, NB = pick("HCR Batang", 400), pick("Noto Sans KR", 700)
L = ["다음은 함수의 증가와 감소를 표로 나타낸 것이다.", "곡선 위의 점에서의 접선의 방정식을 구하여라.", "그림과 같이 두 곡선으로 둘러싸인 부분의 넓이는?", "이 실수 전체의 집합에서 연속일 때 상수의 값은?", "수직선 위를 움직이는 점의 시각에서의 속도가", "가 움직인 거리를 구하고 그 과정을 서술하시오.", "옳은 것만을 보기에서 있는 대로 고른 것은?", "열린구간에서 적어도 하나의 실근을 갖는다."]
num = [(f"{i + 1}.", 60, 250 + 50 * i, 30, pick("NanumGothic", 700)) for i in range(8)]
for f_, name in ((NB, "Noto Sans KR"), (pick("HCR Batang", 700), "HCR Batang")):
    g, b = page([("수학 Ⅱ", 400, 120, 58, f_)] + num + [(t, 110, 250 + 50 * i, 30, HB) for i, t in enumerate(L)])
    T = [el("수학 Ⅱ", 400, 120, 58, pick("Gothic A1", 700) if f_ is NB else f_)] + [el(t, x, y, 30, k) for t, x, y, _, k in num] + [el(t, 110, 250 + 50 * i, 30, HB) for i, t in enumerate(L)]
    facefix.run(T, F, g, S)
    check(f"큰 제목의 글꼴 {name}", T[0]["face"].family == name and T[0]["face"].weight == 700 and T[9]["face"].family == "HCR Batang", (T[0]["face"].label, T[9]["face"].label))
fit_ = facefix._fit                                      # 바로 밑의 줄에 붙어 잴 수 없는 제목도 고딕은 고딕으로
facefix._fit = lambda e, *a: None if "수학" in e["text"] else fit_(e, *a)
T = [el("수학 Ⅱ", 400, 120, 58, pick("Gothic A1", 700))] + [el(t, x, y, 30, k) for t, x, y, _, k in num] + [el(t, 110, 250 + 50 * i, 30, HB) for i, t in enumerate(L)]
facefix.run(T, F, g, S)
facefix._fit = fit_
check("잴 수 없는 큰 제목", not S.is_serif(T[0]["face"]) and T[0]["face"].weight >= 600, T[0]["face"].label)
sys.exit(bad)
