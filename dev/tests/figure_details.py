"""그림·표의 잔손질(1061)을 만든 그림으로 확인: 점과 선(joints), 옅은 눈금선·칠(lastlook), 상자 모서리·같은 색(ranked·emphasis), 점을 글자로 읽은 것(sweep), 흐린 줄 섞어 읽기(ppocr).
저장소 뿌리에서: python dev/tests/figure_details.py"""
import os, sys, math
import cv2, numpy as np
from PIL import Image, ImageDraw
HERE = os.path.dirname(os.path.abspath(__file__))
PY = os.path.join(HERE, "..", "..", "app", "src", "main")
sys.path.insert(0, os.path.join(PY, "python"))
import scan2svg as S, edit, joints, lastlook, ranked, emphasis, sweep, ppocr, rejoin, salvage
F = S.load_fonts([os.path.join(PY, "assets", "fonts")])
face = lambda fam, w: next(f for f in F if f.family == fam and f.weight == w and not f.italic)
R, B = face("Noto Sans KR", 400), face("Noto Sans KR", 700)
bad = 0


def check(name, ok, note=""):
    global bad
    bad += not ok
    print("통과" if ok else "실패", name, "" if ok else note)


gray3 = lambda v: np.uint8([v] * 3)
line = lambda x1, y1, x2, y2, sw=3., v=20, **k: dict(dict(type="line", x1=float(x1), y1=float(y1), x2=float(x2), y2=float(y2), sw=float(sw), stroke=True, bgr=gray3(v)), **k)
el = lambda t, x, y, s, f, v=20, **k: dict(dict(type="text", text=t, x=float(x), y=float(y), size=float(s), face=f, wsp=0.0, bgr=gray3(v), score=0.9, fit=None), **k)
draw = lambda E, W=1000, H=700: S.render(E, W, H)[..., :3].copy()

# 1) 겹친 점선 둘은 하나로, 비스듬히 다른 점선은 그대로
D = lambda a: dict(line(*a), dash=[12, 8])
P = [[D((100, 100, 600, 400)), D((560, 377, 800, 520)), D((100, 600, 800, 560))]]
n = joints.dashed(P, 1.0)
check("겹친 점선 합치기", n == 1 and len(P[0]) == 2 and max(P[0][0]["x1"], P[0][0]["x2"]) == 800, (n, P[0]))

# 2) 점 앞에서 끊긴 선의 끝이 점에 닿는다
dot = dict(type="ellipse", cx=300., cy=300., rx=10., ry=10., bgr=gray3(0))
L = [dot, line(308, 306.5 + 1, 500, 440, 3, 130)]
L[1].update(x1=314., y1=310.)
joints.touch(L, 1.0)
check("선 끝이 점에 닿음", abs(math.hypot(L[1]["x1"] - 300, L[1]["y1"] - 300) - 10) < 0.6, L[1])

# 3) 옅은 눈금선: 빠진 선은 되살리고, 있는 선·칠 가장자리는 건드리지 않는다
G = [line(200, y, 800, y, 2, 205) for y in (150, 250, 350, 450)] + [line(200, 100, 200, 550, 3, 60), line(200, 550, 800, 550, 3, 60)]
scan = cv2.GaussianBlur(draw(G), (0, 0), 0.8)
sh = [G[0], G[2], G[4], G[5]]
rules = []
n = lastlook.mend([], [], [], sh, [], [], rules, scan, 0.6, S)
ys = sorted(round(e["y1"]) for e in rules)
check("빠진 눈금선 되살림", n == 2 and all(abs(a - b) < 3 for a, b in zip(ys, (250, 450))) and all(abs(min(e["x1"], e["x2"]) - 200) < 4 and abs(max(e["x1"], e["x2"]) - 800) < 4 for e in rules), (n, ys))
rules = []
check("다 있는 그래프는 그대로", lastlook.mend([], [], [], list(G), [], [], rules, scan, 0.6, S) == 0 and not rules, rules)

# 4) 중간 회색 원을 까맣게 칠했으면 사진으로
disc = lambda v: dict(type="ellipse", cx=500., cy=300., rx=80., ry=80., bgr=gray3(v))
scan = draw([disc(140), line(380, 300, 620, 300, 4)])
for v, want in ((0, 1), (140, 0)):
    im = []
    n = lastlook.run([], [], im, [disc(v), line(380, 300, 620, 300, 4)], [], [], [], scan, 0.6, S)
    check(f"칠 진하기 검사({v})", len(im) == want, n)

# 5) 모서리: 살짝 둥근 상자만 둥글게
im = Image.new("L", (2000, 1400), 255); d = ImageDraw.Draw(im)
d.rounded_rectangle((200, 200, 800, 460), 24, outline=30, width=6); d.rectangle((1000, 200, 1600, 460), outline=30, width=6)
flat = cv2.cvtColor(cv2.GaussianBlur(cv2.resize(np.asarray(im), (1000, 700), interpolation=cv2.INTER_AREA), (0, 0), 0.7), cv2.COLOR_GRAY2BGR)
box = lambda x: dict(type="rect", x=float(x), y=101.5, w=297., h=127., rx=0.0, stroke=1, sw=3., bgr=gray3(0))
Q = [box(101.5), box(501.5)]
ranked.corners(Q, flat, 0.6)
check("둥근 모서리", 8 < Q[0]["rx"] < 16 and Q[1]["rx"] == 0, [q["rx"] for q in Q])

check("아는 말을 모르는 말로 바꾸지 않음", all(rejoin.strange(a) > rejoin.strange(b) for a, b in (
    ("점식암구는 수기적으로 변하는", "삼각함수는 주기적으로 변하는"), ("미준아고 식문하는 방법은", "미분하고 적분하는 방법은"), ("시 암구의 노함수를", "지 함수의 도함수를"))))
Z = dict(el("삼각함수는 주기적으로", 100, 300, 28, R), fit=type("F", (), dict(y0=262, H=46))())
check("휘어진 줄은 머리까지 담아 읽음", rejoin._tilted([Z], [Z], 300, 28)[0] == 261 and rejoin._tilted([Z], [Z, el("윗줄의 글이 이만큼 길다", 100, 262, 28, R)], 300, 28)[0] == 269)
Z = el("미분하고 적분하는 방법은", 100, 300, 28, R)
q = edit.char_layout(Z)[0]
check("벗어난 낱말을 두 번 찍지 않음", sweep._again([Z], (int(q[0][0]), 262, int(q[3][1]), 288), "미분하고", 28) and not sweep._again([Z], (500, 262, 600, 288), "미분하고", 28)
      and not sweep._again([Z], (int(q[0][0]), 212, int(q[3][1]), 238), "미분하고", 28))
Z = el("내가 듣고 싶은 음악에만 집중하는 것이 가능할까? 모든 소리는", 100, 300, 28, R)
check("비스듬한 줄의 끄트머리는 사진으로 두지 않음", sweep._sliver([Z], (102, 302, 400, 316), 28) and not sweep._sliver([Z], (102, 278, 400, 306), 28)
      and not sweep._sliver([Z], (102, 330, 400, 344), 28) and not sweep._sliver([Z], (900, 302, 990, 316), 28))
W4, f_ = "비행기 소음과 사람들의 말소리 등".split(), R.pil(200)
at = lambda n: 100 + f_.getlength(" ".join(W4[:n]) + " ") / 200 * 28 * (n > 0) + 2 * n
row = [dict(x=at(n), y=300 - 0.03 * at(n), score=0.9) for n in range(5)]
q = salvage.tilted(W4, row, R, 28.0)
check("비스듬한 줄은 낱말로 쪼개지 않음", q is not None and abs(q["wsp"] - 2) < 0.1 and abs(q["x"] - 100) < 1 and 285 < q["y"] < 297, q)
row[2]["y"] += 9
check("들쭉날쭉한 낱말은 한 줄로 묶지 않음", salvage.tilted(W4, row, R, 28.0) is None)
check("화학식은 다시 잇지 않음", "₀-₉" in open(rejoin.__file__, encoding="utf-8").read())

# 7) 까만 점을 글자로 읽은 것 → 점
g = draw([dict(type="ellipse", cx=500., cy=300., rx=9., ry=9., bgr=gray3(20))])
body = [el(t, 60, 60 + 50 * i, 28, R) for i, t in enumerate(("본문 줄이 여럿 있어야 크기를 안다.", "그래서 세 줄을 넣어 둔다.", "이 줄이 셋째 줄이다."))]
T, P = body + [el("①.", 490, 308, 14, R)], [[], [], []]
n = sweep.spots(T, P, cv2.cvtColor(g, cv2.COLOR_BGR2GRAY), 1000, 700)
check("점을 글자로 읽은 것", n == 1 and len(T) == 3 and len(P[0]) == 1 and abs(P[0][0]["rx"] - 9) < 1.5, (n, P[0]))
g = draw(body + [el("①", 490, 308, 28, R)])
T, P = body + [el("①", 490, 308, 28, R)], [[], [], []]
check("진짜 ①은 그대로", sweep.spots(T, P, cv2.cvtColor(g, cv2.COLOR_BGR2GRAY), 1000, 700) == 0, P)

# 8) 끝말이 같은 이름표는 같은 회색
names = [("백조자리", 95), ("독수리자리", 95), ("화살자리", 95), ("데네브", 20), ("직녀성", 20), ("견우성", 20), ("알비레오", 20), ("북극성", 20), ("시리우스", 20), ("안타레스", 20), ("스피카", 20), ("아크투루스", 20)]
at = lambda i: (80 + 300 * (i % 3), 120 + 130 * (i // 3))
g = cv2.cvtColor(cv2.GaussianBlur(draw([el(t, *at(i), 28, B, v) for i, (t, v) in enumerate(names)]), (0, 0), 0.8), cv2.COLOR_BGR2GRAY)
T = [el(t, *at(i), 28, B, 95 if i == 0 else 0) for i, (t, v) in enumerate(names)]
n = [e["text"] for e in emphasis._figure(T, g, 1000, 700)]
check("같은 부류는 같은 색", n == ["독수리자리", "화살자리"], n)

# 9) 흐린 줄 섞어 읽기: 한글만, 자리가 맞는 곳만
mk = lambda t, A: dict(words=[t], conf=90.0, chars=[(c, i, i + 1) for i, c in enumerate(t)], probs=[a[0][1] for a in A], alts=A)
v = mk("좁은3", [[("좁", .5), ("줄", .4)], [("은", .9)], [("3", .9)]])
k = mk("줄은8", [[("줄", .9), ("좁", .05)], [("은", .9)], [("8", .9)]])
check("흐린 줄 섞어 읽기", ppocr.blend(v, k)["words"] == ["줄은3"], v["words"])

print("모두 통과" if not bad else f"{bad}개 실패")
sys.exit(bool(bad))
