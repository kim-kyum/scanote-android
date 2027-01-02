"""1061: 흐린 낱말의 투표, 끊긴 줄 잇기, 쪽 끝의 줄, 격자선, 밀려 놓인 글, 회색 차례 번호, 못 읽은 흰 글 띠, 화살촉"""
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
import onebox
import scan2svg as S
import sweep

W, H, bad = 1654, 1200, []
c = lambda v: np.array([v] * 3, np.uint8)
F = S.load_fonts([os.path.join(ROOT, "app", "src", "main", "assets", "fonts")])
face = next(f for f in F if f.family == "Pretendard" and f.weight == 400)
T = lambda s, x, y, z=30.0, col=0: dict(type="text", text=s, x=float(x), y=float(y), size=float(z), bgr=c(col), face=face, wsp=0.0, score=0.9, role=None)
draw = lambda E: cv2.cvtColor(S.render(E, W, H)[..., :3], cv2.COLOR_BGR2GRAY)
copy = lambda E: [dict(e) for e in E]


def ok(name, v):
    print("통과" if v else "실패", name)
    if not v:
        bad.append(name)


# 1) 투표
def votes(*z):
    i = iter(z)
    old, sweep._read = sweep._read, lambda gray, b, read: next(i)
    try:
        return sweep.poll(np.full((H, W), 255, np.uint8), (100, 100, 200, 140), None)
    finally:
        sweep._read = old


v = lambda t, n, k=90: [(t, k, 0.8)] * n
ok("사전에 있는 말이 다섯 번", votes(*v("아래를", 5), *v("애래를", 1), *v("아라를", 1)) == "아래를")
ok("여럿 가운데 사전에 있는 말 하나", votes(*v("때기를", 5), *v("대기를", 1), *v("때가를", 1)) == "대기를")
ok("겨루는 말이 있으면 사진으로", votes(*v("고려로", 5), *v("고리로", 2)) is None)
ok("다 다르게 읽히면 사진으로", votes(*[(t, 60, 0.3) for t in ("힐씬", "휠씬", "활씬", "훨쎈")]) is None)
ok("낱글자는 아주 또렷할 때만", votes(*v("때", 7, 60)) is None and votes(*v("한", 7, 100)) == "한")
ok("사전에 없는 이름도 거듭 같고 글자마다 확실하면", votes(*[("송련제에서", 92, 0.8)] * 6, ("승련제에서", 80, 0.4)) == "송련제에서")
ok("사전에 없고 글자 하나가 못 미더우면 그대로 둔다", votes(*[("페이사외", 92, 0.3)] * 7) is None)

# 2) 줄 속의 모르는 낱말만 빼기
e = [T("달이 도는 결온 지구가 도는 길을 따라", 100, 300)]
g = cv2.GaussianBlur(draw(e), (0, 0), 4.5)
out = sweep.unsure(e, g, W, H)
ok("흐린 모르는 낱말만 스캔으로", len(out) == 1 and [q["text"] for q in e] == ["달이 도는", "지구가 도는 길을 따라"])
e = [T("달이 도는 결온 지구가 도는 길을 따라", 100, 300)]
ok("또렷하면 그대로", not sweep.unsure(e, draw(e), W, H) and len(e) == 1)

# 3) 화살촉은 글자가 아니다
g = np.full((H, W), 255, np.uint8)
cv2.line(g, (300, 400), (460, 400), 60, 3, cv2.LINE_AA)
cv2.fillPoly(g, [np.int32([(270, 400), (302, 388), (302, 412)])], 60, cv2.LINE_AA)
R = sweep._residue([], [], [], g, 1.0, W, H, S)
ok("화살촉이 화살대와 한 덩어리", all(b[2] - b[0] > 100 for b in R))

# 4) 끊긴 줄, 쪽 끝의 줄
g = np.full((H, W), 255, np.uint8)
cv2.line(g, (150, 200), (1500, 204), 235, 3)
cv2.line(g, (150, 500), (900, 500), 120, 3)
L = [dict(type="line", x1=150.0, y1=200.0, x2=1000.0, y2=202.5, sw=3, bgr=c(200)), dict(type="line", x1=150.0, y1=500.0, x2=900.0, y2=500.0, sw=3, bgr=c(120))]
n = joints.prolong([L], [], g, 1.0, W, H)
ok("끊긴 옅은 줄을 끝까지", n == 1 and 1480 < L[0]["x2"] < 1510 and L[1]["x2"] == 900.0)
Z = [dict(type="rect", x=300.0, y=5.0, w=400.0, h=3.0, bgr=c(90)), dict(type="rect", x=300.0, y=60.0, w=400.0, h=3.0, bgr=c(90))]
ok("쪽 끝에 걸린 줄만 지움", joints.rim([Z], 1.0, W, H) == 1 and Z[0]["y"] == 60.0)

# 5) 격자
g = np.full((H, W), 255, np.uint8)
X, Y = (300, 500, 700, 900), (200, 400, 600, 800)
L = []
for x in X:
    cv2.line(g, (x, 100), (x, 900), 212, 2)
    L += [dict(type="line", x1=float(x), y1=100.0, x2=float(x), y2=480.0, sw=2.0, bgr=c(205)), dict(type="line", x1=float(x), y1=490.0, x2=float(x), y2=900.0, sw=2.6, bgr=c(218))]
for y in Y:
    cv2.line(g, (200, y), (1000, y), 212, 2)
    L.append(dict(type="line", x1=200.0, y1=float(y), x2=1000.0, y2=float(y), sw=2.2, bgr=c(212)))
rows, lost = joints.grid(([], L, [], []), [], g, 1.0, W, H)
ok("격자선 잇기", rows == 8 and len(L) == 8 and len({tuple(int(v) for v in q["bgr"]) for q in L}) == 1 and len({q["sw"] for q in L}) == 1)

# 6) 밀려 놓인 글
E = [T("9월 23일경", 300, 300), T("가나다라 마바사", 300, 400), T("추분", 700, 300)]
g = draw(E)
e = copy(E)
e[0]["x"] += 8
e[1]["x"] += 2
out = onebox.settle(e, [], g, W, H)
ok("밀린 글만 제자리로", len(out) == 1 and abs(e[0]["x"] - 300) < 1.5 and e[1]["x"] == 302 and e[2]["x"] == 700)
e = copy(E)
e[0]["size"] = 36.0
x = e[0]["x"]
ok("크기가 다른 것은 옮기지 않음", not onebox.settle(e, [], g, W, H) and e[0]["x"] == x)

# 7) 회색으로 찍힌 차례 번호
E = [q for i, s in enumerate(("모눈종이를 편다", "칸 수를 센다")) for q in (T("①②"[i], 200, 300 + 60 * i, 30, 150), T(s, 240, 300 + 60 * i))]
g = draw(E)
e = [T("① 모눈종이를 편다", 200, 300), T("② 칸 수를 센다", 200, 360)]
ok("회색 번호를 뗌", onebox.marks(e, g) == 2 and len(e) == 4 and all(np.mean(q["bgr"]) > 60 for q in e if q["text"] in "①②"))
e = [T("① 모눈종이를 편다", 200, 300), T("② 칸 수를 센다", 200, 360)]
ok("검은 번호는 그대로", onebox.marks(e, draw(e)) == 0 and len(e) == 2)

# 8) 못 읽은 흰 글이 든 띠
im = np.full((H, W, 3), 255, np.uint8)
cv2.rectangle(im, (1580, 200), (1610, 460), (130, 130, 130), -1)
for i in range(5):
    cv2.putText(im, "E", (1586, 250 + 45 * i), 0, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
R = [dict(type="rect", x=1580.0, y=200.0, w=30.0, h=260.0, rx=0.0, bgr=c(130)), dict(type="rect", x=100.0, y=200.0, w=60.0, h=260.0, rx=0.0, bgr=c(130))]
cv2.rectangle(im, (100, 200), (160, 460), (130, 130, 130), -1)
pic = []
ok("흰 글이 든 띠만 스캔으로", len(lastlook.lost_white([], [], pic, (R, [], [], []), im, 1.0, W, H)) == 1 and len(pic) == 1 and len(R) == 1 and R[0]["x"] == 100.0)

# 9) 겹친 그림은 한 장으로, 쪽 가장자리의 덩어리는 따로
z = lastlook.kin([(300, 300, 600, 420, .05, 2000), (350, 300, 900, 480, .02, 3000), (0, 0, W, 460, .7, 9000)], [], [], W, H, 1.0)
ok("겹친 그림은 하나로", len(z) == 2 and any(tuple(q[:4]) == (300, 300, 900, 480) for q in z))
e = [dict(T("은 하 수", 300, 500, 24), wsp=40.0)]
g = draw(e)
X = edit.char_layout(e[0])[0]
e = [T("수", X[4][0], 500, 24)]
three = lambda gray, b, read: ("은하수"[min(range(3), key=lambda i: abs((X[2 * i][0] + X[2 * i][1]) / 2 - (b[0] + b[2]) / 2))], 99, 0.99)
old, sweep._read = sweep._read, three
try:
    out = sweep.apart(e, [], [[], [], [], []], g, W, H, None)
finally:
    sweep._read = old
ok("벌려 쓴 낱말", out == ["은 하 수"] and len(e) == 1 and abs(e[0]["x"] - 300) < 2 and abs(edit._right(e[0]) - X[4][1]) < 3)
import emphasis
hv = next(f for f in F if f.family == "Pretendard" and f.weight == 700)
Z, x = [], 100.0
for s, f in (("성도의 가로축은", face), ("적경,", hv), ("세로축은", face), ("적위", hv), ("이다. 별이 밝을수록 점을 크게 그렸다.", face)):
    Z.append(dict(T(s, x, 300), face=f))
    x = edit._right(Z[-1]) + (0 if s == "적위" else 8)
e = [T("성도의 가로축은 적경, 세로축은 적위이다. 별이 밝을수록 점을 크게 그렸다.", 100, 300)]
e[0]["wsp"] = (edit._right(Z[-1]) - edit._right(e[0])) / e[0]["text"].count(" ")
ok("줄 가운데의 굵은 낱말", emphasis.bold(e, F, draw(Z)) == ["적경,", "적위"])
import dashes
im = np.full((H, W, 3), 255, np.uint8)
for x in range(300, 1300, 11):
    cv2.rectangle(im, (x, 300), (x + 5, 302), (120,) * 3, -1)
    cv2.rectangle(im, (x, 500), (x + 5, 502), (120,) * 3, -1)
for y in range(300, 500, 11):
    cv2.rectangle(im, (300, y), (302, y + 5), (120,) * 3, -1)
    cv2.rectangle(im, (1300, y), (1302, y + 5), (120,) * 3, -1)
P = [[dict(type="rect", x=float(x), y=300.0, w=6.0, h=3.0, bgr=c(0)) for x in range(300, 1300, 11)] + [dict(type="rect", x=600.0, y=400.0, w=60.0, h=30.0, bgr=c(0))]]
got = dashes.frames(P, im, 1.0)
if os.environ.get("SHOW"):
    print(got, P)
ok("점선 상자 하나로", len(got) == 1 and len(P[0]) == 2 and P[0][1].get("dash") and abs(sum(P[0][1]["dash"]) - 11) < 0.4 and abs(P[0][1]["w"] - 1000) < 8)
C = [(300 + 11 * i, 300, 306 + 11 * i, 303, 18) for i in range(20)] + [(303, 310, 330, 336, 200), (334, 310, 350, 336, 150)]
ok("점선 토막은 글과 묶지 않음", len(sweep._nodash(C, 28)) == 2)
e = [T("이름", 300, 600), T("(", 370, 600), T(")", 600, 600)]
g = draw(e)
b = [edit.bbox(q, W, H) for q in e[1:]]
def ink(x0, x1):
    ys, xs = np.nonzero(g[560:620, x0:x1] < 128)
    return x0 + xs.min(), 560 + ys.min(), x0 + xs.max() + 1, 561 + ys.max()
B = [ink(365, 390), ink(595, 620)]
rect = lambda q: dict(type="rect", x=float(q[0]), y=float(q[1]), w=float(q[2] - q[0]), h=float(q[3] - q[1]), bgr=c(0))
P, t = [[dict(type="group", items=[rect(B[0])]), dict(type="group", items=[rect(B[1])])]], e[:1]
n = sweep.brackets(t, [], P, g, W, H)
ok("벌어진 빈 괄호를 글자로", n == 1 and [q["text"] for q in t] == ["이름", "(", ")"] and not P[0] and abs(t[1]["x"] - 370) < 2 and abs(t[2]["x"] - 600) < 2)
P = [[rect((320, 575, 324, 602)), rect((340, 640, 344, 660))]]
ok("짧은 이름에 겹친 획", onebox.ghosts([T("이름", 300, 600)], P, W, H) == 1 and len(P[0]) == 1)
ok("조금 틀린 그림도 사진으로", lastlook._bad((0, 0, 9, 9, 0.015, 99.6)) and not lastlook._bad((0, 0, 9, 9, 0.005, 24)))
import scan2svg
f = np.full((H, W, 3), 255, np.uint8)
cv2.circle(f, (500, 500), 24, (120, 118, 118), -1)
cv2.circle(f, (700, 500), 24, (60, 60, 60), 3)
E = [dict(T("⊕", 474, 520), size=60), dict(T("○", 674, 520), size=60)]
sh = []
n = lastlook.discs(E, [], sh, f, 1.0, W, H)
ok("꽉 찬 원을 기호로 읽지 않기", n == 1 and len(E) == 1 and E[0]["text"] == "○" and abs(sh[0]["cx"] - 500) < 1.5 and abs(sh[0]["rx"] - 24) < 1.5)
# 작은 a는 흐리게 보면 꽉 찬 원 같다('상수 a의', 1066)
it = next(q for q in F if q.family == "STIX Two Text" and q.italic)
f = cv2.cvtColor(cv2.GaussianBlur(draw([dict(T("a", 486, 520, 44), face=it)]), (0, 0), 1.5), cv2.COLOR_GRAY2BGR)
E, sh = [dict(T("o", 486, 520, 36))], []
ok("작은 a는 원이 아니다", lastlook.discs(E, [], sh, f, 1.0, W, H) == 0 and len(E) == 1 and not sh)
ser = next(q for q in F if "Batang" in q.family and q.weight == 400)
long_ = T("방정식이 대하여 본문의 길이", 150, 300)
g = draw([dict(T("③ 0", 407, 520), face=ser), dict(T("φ−", 800, 520), face=ser)])
E = [long_, dict(T("③ 0", 394, 520), face=ser), dict(T("WMW", 790, 520), face=ser)]
r_ = sweep.junk(E, g, W, H)
ok("옆으로 밀린 보기는 지우지 않고 제자리로", r_ == ["WMW"] and len(E) == 2 and abs(E[1]["x"] - 407) < 2)
keep_, edit.bbox = edit.bbox, lambda e, *z: (474.0, 474.0, 526.0, 526.0)
f = np.full((H, W, 3), 255, np.uint8)
cv2.circle(f, (500, 500), 24, (110, 110, 110), -1)
r_ = [lastlook.discs([], m, [], f, 1.0, W, H) for m in ([dict(latex="a")], [dict(latex="\\mathbf{a}")], [dict(latex="\\alpha")], [dict(latex="\\oplus")], [dict(latex="O")])]
edit.bbox = keep_
ok("글자로 읽은 식은 원으로 바꾸지 않기", r_ == [0, 0, 0, 1, 1])
f = np.full((H, W, 3), 255, np.uint8)
for y in (300, 360):
    cv2.line(f, (300, y), (400, y), (150, 150, 150), 2)
    cv2.line(f, (300, y), (316, y - 10), (150, 150, 150), 2)
    cv2.line(f, (300, y), (316, y + 10), (150, 150, 150), 2)
def seg(x1, y1, x2, y2):
    return dict(type="line", x1=float(x1), y1=float(y1), x2=float(x2), y2=float(y2), sw=2.0, bgr=c(150))
P = [[dict(type="group", items=[seg(300, 300, 400, 300), seg(300, 300, 316, 290), seg(300, 300, 316, 310)])], [seg(300, 360, 400, 360)], [], []]
hand = [seg(306, 356, 316, 350)]
R = [(300, 290, 401, 311, 0.0, 0.0), (300, 350, 401, 371, 0.3, 40.0)]
n = lastlook.twins(R, P + [hand], f, 1.0, W, H, scan2svg)
b = edit.bbox(P[1][0], W, H) if P[1] else (0,) * 4
ok("부서진 화살표를 옆 화살표처럼", n == 1 and all("bgr" in q for q in P[1][0]["items"]) and not hand and len(P[1]) == 1 and len(P[1][0]["items"]) == 3 and abs(b[1] - 349) < 3 and abs(b[3] - 371) < 3)
im = [dict(type="image", x=300, y=300, bgr=np.zeros((400, 400, 3), np.uint8), alpha=np.full((400, 400), 255, np.uint8))]
ok("사진에 붙은 조각", lastlook.beside((450, 230, 520, 295), im, 1.0, W, H) and not lastlook.beside((450, 100, 520, 170), im, 1.0, W, H))
import joints
P = [[rect((10, H - 26, 150, H - 17)), rect((300, H - 60, 340, H - 40))]]
ok("책상이 비스듬히 보인 자리", joints.rim(P, 1.0, W, H) == 1 and len(P[0]) == 1)
g = np.full((400, 400), 250, np.uint8)
cv2.line(g, (60, 20), (52, 380), 90, 3)
cv2.line(g, (200, 100), (200, 124), 60, 4)
z = sweep._unruled(g, 28)
ok("글줄 옆의 긴 테두리 지우기", z[:, 40:75].min() > 225 and z[112, 200] < 100)
g = draw([T("그림자는 달보다", 300, 600)])
e = T("그림자는 달보다.", 300, 600)
im = dict(type="image", x=int(edit._right(e)) + 4, y=575, bgr=np.full((34, 60, 3), 200, np.uint8), alpha=np.full((34, 60), 255, np.uint8))
E = [e]
n = sweep.undot(E, [im], g, 28, W, H)
q = T("그림자는 달보다.", 300, 600)
ok("없는 마침표 떼기", n == 1 and e["text"] == "그림자는 달보다" and sweep.undot([q], [im], draw([q]), 28, W, H) == 0)
g = np.full((H, W), 250, np.uint8)
cv2.putText(g, "43", (800, 1150), 0, 0.9, 120, 2, cv2.LINE_AA)
g = cv2.GaussianBlur(g, (0, 0), 3.5)
P, I = [[dict(type="group", items=[rect((806, 1138, 814, 1144))])]], []
ok("흐린 쪽 번호는 스캔 그대로", sweep.faint([], [], I, P, g, 28, W, H) == 1 and not P[0] and I[0]["x"] < 803 and I[0]["x"] + I[0]["bgr"].shape[1] > 830)
G = dict(type="group", items=[dict(type="group", items=[rect((1, 1, 2, 2)), dict(type="group", items=[rect((3, 3, 4, 4))])]), rect((5, 5, 6, 6))])
ok("묶음은 한 겹", scan2svg.single_groups([[G, T("가", 9, 9)]]) == 1 and [q["x"] for q in G["items"]] == [1, 3, 5])
B = [T("본문 글줄은 모두 같은 크기로 찍는다", 300, 200 + 60 * i) for i in range(5)] + [T("다른 문제의 값을 구하시오", 300, 520), T("[3점]", 700, 520)]
B[-1]["size"] = 24.5
q = dict(T("의 값은?", 300, 600)); r = dict(T("[3점]", 0, 600), size=24.5)
r["x"] = edit._right(q) + 7
g = draw(B + [q, r])
e = dict(T("의 값은? [3점]", 300, 600), size=24.5)
e["wsp"] = (edit._right(r) - edit._right(e)) / 2
Z = B + [e]
onebox.points(Z, g)
ok("배점과 한 크기로 잡힌 물음", e["text"] == "의 값은?" and abs(e["size"] / 30 - 1) < 0.01 and Z[-1]["text"] == "[3점]" and Z[-1]["size"] < 25.5 and edit._right(e) < Z[-1]["x"])
e, P = T("상현", 300, 600), [[rect((362, 575, 386, 602))]]
r = edit._right(e)
ok("떨어진 끝 글자 붙이기", sweep._tail([e], (r + 3, 575, r + 28, 602), "달", (r + 3, 575, r + 28, 602), P, W, H) and e["text"] == "상현달")
e = T("상현", 300, 600)
ok("사전에 없으면 붙이지 않기", not sweep._tail([e], (r + 3, 575, r + 28, 602), "믜", (r + 3, 575, r + 28, 602), P, W, H) and e["text"] == "상현")
E = [T(")번이름(", 300, 600), dict(T(")", 700, 600), size=34.0)]
ok("이름 칸", onebox.named(E) == 2 and E[0]["text"] == ")번 이름(" and E[1]["size"] == 30)
ok("큰 그림부터", [q[0] for q in lastlook._large([(1, 0, 5, 5, 0, 0), (2, 0, 90, 90, 0, 0)])] == [2, 1])
rows_, old_ = [], (S.OCR_BACKEND, S.SHEET_MAX)
def fake(img, single, lang):   # 길이가 한계를 넘으면 아무것도 못 읽는 엔진 흉내
    rows_.append(img.shape[0])
    if img.shape[0] > 5000:
        return [], []
    n = (img.shape[0] - 40) // 92
    return [dict(text=f"줄{i}", x=50, y=40 + 92 * i, w=60, h=48, conf=90.0) for i in range(n)], []
S.OCR_BACKEND = fake
got, _ = S.ocr_rows([np.ones((48, 200), np.float32)] * 249, "kor")
S.OCR_BACKEND, S.SHEET_MAX = old_
ok("긴 줄 모음 나눠 읽기", all(len(g) == 1 for g in got) and max(rows_) <= 10000 and min(rows_) < 5000)
import linetone
E = [dict(T("흐린 그림 설명 한 줄입니다", 300, 800), bgr=c(110)), dict(T("정말 옅게 찍은 글 한 줄", 300, 900), bgr=c(110))]
R = [T("검은 본문 한 줄입니다", 300, 200 + 100 * i) for i in range(6)]
g = draw([dict(E[0], bgr=c(0)), E[1]] + R)
f = cv2.merge([cv2.GaussianBlur(g, (0, 0), 2.2)] * 3)
n = linetone.black_text(E + R, f, scan2svg)
ok("흐려서 옅은 검은 글", n == 1 and E[0]["bgr"].max() == 0 and E[1]["bgr"].max() == 110)
import proof
e = T("NaCl", 300, 300)
g = draw([e])
end = edit._right(dict(e, text="NaC"))
ok("끝 글자의 잉크가 남아 있음", proof._left(g, end, end + 15, 300, 30) and not proof._left(g, edit._right(e), edit._right(e) + 15, 300, 30))
soft = np.full((40, 40), 255, np.uint8)
cv2.putText(soft, "o", (8, 28), 0, 0.8, 90, 2, cv2.LINE_AA)
soft = cv2.GaussianBlur(soft, (0, 0), 4)
ok("흐려도 낱자·쪽 번호는 모양으로 따로 봄", not any(sweep._shaky(soft, t, 0.7) for t in ("ㄷ", "X", "+", "- 1 -", "(2)", "+ 물", "1.")) and sweep._shaky(soft, "때", 0.7))
f = lambda x, y, w, h: dict(type="rect", x=float(x), y=float(y), w=float(w), h=float(h), rx=0.0, bgr=c(180))
R = [f(294, 293, 610, 3), f(294, 482, 610, 3), f(294, 293, 3, 190), f(902, 293, 3, 190)]
ok("바짝 두른 테두리까지", lastlook._hug((300, 300, 900, 480), (R,), W, H, 1.0) == (294, 293, 906, 486))
ok("선이 둘뿐이면 그대로", lastlook._hug((300, 300, 900, 480), (R[:2],), W, H, 1.0) == (300, 300, 900, 480))
print("모두 통과" if not bad else f"실패 {len(bad)}: {bad}")
sys.exit(bool(bad))
