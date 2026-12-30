"""쪽 전체를 고르게(evenly)·작은 네모 표시(pictures.marks)·흐린 말 되돌리기(1061 신문). 모두 직접 그린 가짜 쪽으로 본다"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "app", "src", "main", "python"))
import cv2
import numpy as np

import edit
import evenly
import korean_lm
import pictures
import scan2svg as S
import sweep

FD = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "app", "src", "main", "assets", "fonts")
F = {(f.family, f.weight): f for f in S.load_fonts([FD])}
SANS, BOLD, SERIF = F[("Noto Sans KR", 400)], F[("Noto Sans KR", 700)], F[("MaruBuri", 700)]
W, H, bad = 1700, 2400, 0
RED = np.array([59, 56, 110], np.uint8)


def ok(name, v):
    global bad
    bad += not v
    print("통과" if v else "실패", name)


def T(t, x, y, z=22.0, f=SANS, c=(0, 0, 0)):
    return dict(type="text", text=t, x=float(x), y=float(y), size=float(z), face=f, bgr=np.array(c, np.uint8), wsp=0.0)


def page(L):
    return cv2.GaussianBlur(S.render([dict(e) for e in L], W, H)[..., :3], (0, 0), 0.9)


# 색: 붉은 제목 하나가 검정으로 잡혔다
red = [T(f"제{i}회 전국 과학 대회", 100, 100 + 40 * i, 22, SERIF, RED) for i in range(1, 7)]
blk = [T(f"장려상 홍길동 지도교사 {i}번", 700, 100 + 40 * i) for i in range(1, 9)]
im = page(red + blk)
got = [dict(e) for e in red + blk]
got[2]["bgr"] = np.zeros(3, np.uint8)
got[9]["bgr"] = RED.copy()
ok("글자색 다시 재기", evenly.hues(got, im) == 2 and got[2]["bgr"].max() == 110 and got[9]["bgr"].max() == 0)
ok("맞는 색은 그대로", evenly.hues(got, im) == 0)
ok("색 글이 없는 쪽", evenly.hues([dict(e) for e in blk], im) == 0)

# 세로 막대
E = [T(f"홍길동(21기) {c} 지도교사", 100, 100 + 40 * i) for i, c in enumerate("ⅠI|1/l")] + [T("Ⅰ 지도교사", 100, 500)]
evenly.bars(E, im)
ok("세로 막대", all("|" in e["text"] and not set("ⅠI/l") & set(e["text"]) for e in E) and E[3]["text"] == "홍길동(21기) | 지도교사")
E = [T("Ⅰ 물질의 상태", 100, 100), T("1 과학의 역사", 100, 200), T("문제 1 번", 100, 300)]
ok("막대가 아닌 것", evenly.bars(E, im) == 0)

# 붉은 글이 하나도 안 잡힌 쪽: 스캔에서 색을 찾는다
got = [dict(e, bgr=np.zeros(3, np.uint8)) for e in red + blk]
n = evenly.hues(got, im)
ok("색을 스캔에서 찾기", n == 6 and all(int(e["bgr"][2]) - int(e["bgr"][0]) > 30 for e in got[:6]) and not any(e["bgr"].any() for e in got[6:]))
blue = np.clip(page(blk).astype(int) + (9, 2, 0), 0, 255).astype(np.uint8)
ok("푸르게 찍힌 검은 글", evenly.hues([dict(e) for e in blk], blue) == 0)

# 스캔에 없는 동그라미 번호
E = [T("① 물의 상태가 변한다", 100, 100), T("연구 활동과 진로를 찾는다", 100, 200), T("② 얼음이 녹는다", 100, 300)]
g = cv2.cvtColor(page(E), cv2.COLOR_BGR2GRAY)
E[1].update(text="① 연구 활동과 진로를 찾는다", x=100.0, wsp=-4.0)
ok("없는 번호만 뺌", evenly.circled(E, g) == ["① 연구 활동과 진로를"[:12]] and [e["text"][0] for e in E] == ["①", "연", "②"] and abs(E[1]["x"] - 100) < 4)

# 좁게 놓인 제목의 두 끝
t = "제7회 전국 청소년 AI 창의 경진대회"
A, C = T(t, 200, 300, 26, SERIF), T("똑같이 놓인 줄은 그대로 둔다", 200, 500, 26)
g = cv2.cvtColor(page([A, C]), cv2.COLOR_BGR2GRAY)
E = [dict(A, x=212.0, size=25.0, wsp=-2.0), dict(C)]
n = evenly.ends(E, [], [], g, W, H)
ok("두 끝 맞추기", n == 1 and abs(E[0]["x"] - 200) < 4 and abs(edit._right(E[0]) - edit._right(A)) < 5 and E[1]["x"] == 200)
g[270:310, 180:192] = 60
E = [dict(C, y=300.0)]
g2 = cv2.cvtColor(page([dict(C, y=300.0)]), cv2.COLOR_BGR2GRAY)
g2[278:306, 184:192] = 60
bar = dict(type="path", _bb=[184, 278, 192, 306])
ok("제목 앞의 막대", evenly.ends(E, [], [[bar]], g2, W, H) == 0)

# 글꼴·굵기: 많은 쪽을 따른다
L = [T(f"가나다 라마바사 아자차 {i % 10}번", 100 + 480 * (i % 3), 100 + 40 * (i // 3)) for i in range(90)]
L += [T("우수상", 1540, 100 + 40 * i, 22, BOLD) for i in range(16)]
im2 = page(L)
G = [dict(e) for e in L]
for i in (4, 33, 61):
    G[i].update(face=SERIF)
G[95].update(face=SANS)
n = evenly.faces(G, im2, S)
ok("글꼴 고르게", n == 4 and all(G[i]["face"] is SANS for i in (4, 33, 61)) and G[95]["face"] is BOLD)
ok("짧은 쪽은 그대로", evenly.faces(G[:40], im2, S) == 0)

# 글자의 획을 줄로 본 것
e = T("지도교사 홍길동", 100, 300)
line = lambda x0, x1, y: dict(type="line", x1=float(x0), y1=float(y), x2=float(x1), y2=float(y), sw=2.0, stroke=1, bgr=np.zeros(3, np.uint8))
x0, x1 = 100 + 1.0 * 22 * 0.92, 100 + 3 * 22 * 0.92
P = [line(x0, x1, 300 - 0.02 * 22)]
many = [T("지도교사 아무개", 700, 100 + 40 * i) for i in range(6)]
ok("ㅛ·ㅗ를 밑줄로 본 것", evenly.strikes([e] + many, [P], W, H, S) == 1 and not P)
P = [line(100, 100 + 2 * 22 * 0.92, 300 + 0.14 * 22)]
ok("진짜 밑줄", evenly.strikes([T("않은 것은", 100, 300)], [P], W, H, S) == 0 and len(P) == 1)

# 작은 네모 표시
im3 = page([T("가나다 라마바사 아자차카 타파하", 140, 100 + 40 * i) for i in range(30)] + [T("ㅁ", 300, 1400 + 40 * i) for i in range(5)])
at = [(100, 100 + 160 * i) for i in range(5)]
for x, y in at:
    im3[y:y + 24, x:x + 24] = (59, 56, 110)
    cv2.putText(im3, "Q", (x + 5, y + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    im3[y + 24:y + 160, x + 11:x + 13] = 190
im3 = cv2.GaussianBlur(im3, (0, 0), 0.8)
M = pictures.marks(im3, W / 1654)
if os.environ.get("SHOW"):
    print([m[:4] for m in M], at)
ok("작은 네모 표시", sorted((round(m[0] / 10), round(m[1] / 10)) for m in M) == sorted((round(x / 10), round(y / 10)) for x, y in at))

# 흐린 말 되돌리기: 옅게 퍼진 엉뚱한 말만 빼고, 또렷한 이름은 둔다
L_ = korean_lm.lexicon()
ok("엉뚱한 말", sweep._odd("θ하차는", L_) and sweep._odd("흑성봐", L_) and not sweep._odd("과학의", L_) and not sweep._odd("(21기)", L_))
E = [T("우리 학교 홍길순 학생은 과학을 좋아한다", 100, 300)]
g = cv2.cvtColor(page(E), cv2.COLOR_BGR2GRAY)
ok("또렷한 이름은 그대로", not sweep.unsure(E, g, W, H) and len(E) == 1)
E = [T("우리 학교는 흑성봐 과학을 좋아한다", 100, 300)]
a = 100 + edit._right(dict(E[0], text="우리 학교는 ", fit=None)) - 100
c = edit._right(dict(E[0], text="우리 학교는 흑성봐", fit=None))
g = cv2.cvtColor(page(E), cv2.COLOR_BGR2GRAY)
y0, y1, x0, x1 = 270, 320, int(a) - 2, int(c) + 4
g[y0:y1, x0:x1] = cv2.GaussianBlur(g[y0:y1, x0:x1], (0, 0), 3.2)
o = sweep.unsure(E, g, W, H)
ok("흐린 엉뚱한 말은 스캔으로", len(o) == 1 and [e["text"] for e in E] == ["우리 학교는", "과학을 좋아한다"])
# 느낌표·물음표
E = [T("새 회장을 소개합니다!", 100, 300), T("무엇이 궁금한가요?", 100, 400), T("함께 읽어 보세요!", 100, 500)]
g = cv2.cvtColor(page(E), cv2.COLOR_BGR2GRAY)
for e, c in zip(E, "?!!"):
    e["text"] = e["text"][:-1] + c
evenly.bangs(E, g)
ok("느낌표·물음표", [e["text"][-1] for e in E] == ["!", "?", "!"])

# AI를 'A'·'시'로 읽은 것
E = [T("최근 AI 기술과 AI 모델이 늘었다", 100, 300), T("이처럼 AI 기술의 영향이 크다", 100, 400), T("이러한 시 한 편을 읽었다", 100, 500), T("AI의 대중화는 빠르다", 100, 600), T("물질 A와 B를 섞는다", 100, 700)]
g = cv2.cvtColor(page(E), cv2.COLOR_BGR2GRAY)
E[1]["text"], E[3]["text"] = "이처럼 시 기술의 영향이 크다", "A의 대중화는 빠르다"
evenly.initials(E, g, S)
ok("AI 되찾기", [e["text"][:6] for e in E] == ["최근 AI ", "이처럼 AI", "이러한 시 ", "AI의 대중", "물질 A와 "])

import lastlook

# 손으로 그린 제호는 그림으로, 큰 제목은 글자로
E = [T(f"본문 줄이 이어진다 {i}번", 100, 900 + 40 * i) for i in range(12)] + [T("큰 제목은 글자로", 100, 700, 90, BOLD), T("소리소시", 100, 300, 120, BOLD)]
im5 = page(E)
for x in (130, 260, 370, 480):
    cv2.circle(im5, (x, 352), 24, (20, 20, 20), 12, cv2.LINE_AA)
pics = []
got = lastlook.logos(E, [], pics, [[]], im5, W / 1654, W, H, S)
ok("로고는 그림으로", got == ["소리소시"] and len(pics) == 1 and len(E) == 13)

# 로고의 글상자에 덮여 빠진 윗줄은 스캔 그대로 되살리고, 로고 그림에는 섞지 않는다
E = [T(f"본문 줄이 이어진다 {i}번", 100, 900 + 40 * i) for i in range(12)] + [T("소리소시", 100, 300, 120, BOLD)]
im7 = page(E + [T("과학고등학교", 110, 178, 22)])
for x in (130, 260, 370, 480):
    cv2.circle(im7, (x, 352), 24, (20, 20, 20), 12, cv2.LINE_AA)
pics = []
got = lastlook.logos(E, [], pics, [[]], im7, W / 1654, W, H, S)
ok("로고에 덮인 윗줄", got == ["소리소시"] and len(pics) >= 2 and pics[0]["y"] > 185 and all(p["y"] < 185 for p in pics[1:]) and
   min(p["x"] for p in pics[1:]) < 118 and max(p["x"] + p["bgr"].shape[1] for p in pics[1:]) > 225)

# 어두운 띠 속의 못 읽은 흰 글자: 밑에 사진이 깔려 있어도 스캔 그대로
im6 = np.full((H, W, 3), 255, np.uint8)
im6[500:560, 300:420] = (92, 87, 138)
for x in (320, 345, 370, 395):
    cv2.putText(im6, "E", (x - 8, 540), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 3)
rect = dict(type="rect", x=300.0, y=500.0, w=120.0, h=60.0, bgr=np.array([92, 87, 138], np.uint8), rx=0.0)
under = dict(type="image", id="i1", x=200, y=450, bgr=im6[450:700, 200:700].copy(), alpha=np.full((250, 500), 255, np.uint8))
Z, pics = [rect], [under]
ok("띠 속의 흰 글자", len(lastlook.lost_white([], [], pics, [Z], im6, W / 1654, W, H)) == 1 and not Z and len(pics) == 2)

# 사진 옆에 나란한 하얀 사진
rng = np.random.default_rng(3)
im7 = np.full((H, W, 3), 255, np.uint8)
a = cv2.GaussianBlur(rng.integers(0, 255, (400, 420, 3)).astype(np.float32), (0, 0), 9)
im7[1000:1400, 200:620] = np.clip((a - 127) * 9 + 120, 0, 255)
b = np.full((400, 420, 3), 238, np.uint8)
for k in range(9):
    cv2.rectangle(b, (int(rng.integers(0, 340)), 44 * k), (int(rng.integers(341, 420)), 44 * k + 30), tuple(int(v) for v in rng.integers(60, 220, 3)), -1)
b[:14], b[-14:], b[:, 380:392] = 150, (190, 160, 150), 170
im7[1000:1400, 640:1060] = b
only = im7.copy()
only[1000:1400, 640:1060] = page([T("가나다라 마바사 아자차", 650, 1030 + 40 * i) for i in range(10)])[1000:1400, 640:1060]
why = []
ok("사진 옆의 사진", len(pictures.find(im7, W / 1654, why)) == 2)
if os.environ.get("SHOW"):
    print(why)
ok("사진 옆의 글 단은 아니다", len(pictures.find(only, W / 1654)) == 1)
# 옆의 세로줄에 묶인 두 줄
import headline

comps, found = [(0, 0, 0, W, H, 0)], []


def row(x, y, n, z=22):
    k = [len(comps) + i for i in range(n)]
    comps.extend((1, x + i * (z + 2), y, z, z, 200) for i in range(n))
    return k


def line_of(k):
    c = np.array([comps[i] for i in k])
    return dict(ids=np.array(k), box=(int(c[:, 1].min()), int(c[:, 2].min()), int((c[:, 1] + c[:, 3]).max()), int((c[:, 2] + c[:, 4]).max())))


for i in range(8):
    found.append(line_of(row(200, 100 + 40 * i, 12)))
two = row(200, 500, 14) + row(200, 538, 6)
comps.append((2, 180, 500, 3, 62, 180))
found.append(line_of(two + [len(comps) - 1]))
frac = row(700, 500, 8) + row(700, 538, 8)                      # 세로줄이 없는 두 줄(분수 따위)은 건드리지 않는다
found.append(line_of(frac))
got, n = headline.unpole(found, np.array(comps), 1.3)
ok("세로줄에 묶인 두 줄", n == 1 and len(got) == 11 and sorted(len(l["ids"]) for l in got[8:]) == [6, 14, 16])
# 흰 종이 위의 흰 글, 띠 위의 흰 글
E = [T("흰 종이 위의 질문이다", 100, 300), T("띠 위의 흰 제목이다", 100, 500, c=(255, 255, 255))]
im8 = np.full((H, W, 3), 255, np.uint8)
im8[465:520, 80:420] = (92, 87, 138)
g = cv2.cvtColor(im8, cv2.COLOR_BGR2GRAY)
for e in E:
    m = S.render([dict(e, bgr=np.zeros(3, np.uint8))], W, H)[..., 0] < 128
    g[m] = 20 if e is E[0] else 255
E[0].update(bgr=np.full(3, 255, np.uint8), _rev=True)
ok("안 보이는 글", evenly.unseen(E, g, 1.3) == ["흰 종이 위의 질문이다"] and not E[0]["bgr"].any() and "_rev" not in E[0] and E[1]["bgr"].min() == 255)
# 한 줄로 선 굵은 이름표 몇 개만 보통으로 잡힌 것, 열두 줄 넘는 명조 제목은 고딕 본문에 끌려가지 않는다
L = [T(f"가나다 라마바사 아자차 {i % 10}번", 100 + 480 * (i % 3), 100 + 40 * (i // 3)) for i in range(90)]
L += [T(["우수상", "장려상", "동상", "금상"][i % 4], 1540, 100 + 40 * i, 22, BOLD) for i in range(16)]
L += [T(f"제{i}회 전국 탐구 대회", 100 + 480 * (i % 3), 1400 + 40 * (i // 3), 22, SERIF) for i in range(15)]
im9 = page(L)
G = [dict(e) for e in L]
for i in (91, 95, 98, 99, 104):
    G[i]["face"] = SANS
evenly.faces(G, im9, S)
ok("이름표 굵기", all(e["face"] is BOLD for e in G[90:106]) and all(e["face"] is SERIF for e in G[106:]) and all(e["face"] is SANS for e in G[:90]))
# 기울임: 비스듬히 찍힌 작은 제목만. &를 S로 읽은 것도 세워서 견준다
L = [T("학생회장&학년회장 인터뷰", 100, 200, 30), T("다른 그림 찾기", 100, 300, 30), T("곧게 찍힌 작은 제목", 100, 400, 30), T("제8회 과학 탐구 대회", 100, 500, 26)]
L[0]["sk"] = L[1]["sk"] = True
im10 = cv2.cvtColor(page(L), cv2.COLOR_BGR2GRAY)
G = [dict(e) for e in L]
for e in G:
    e.pop("sk", None)
G[0]["text"] = "학생회장S학년회장 인터뷰"
evenly.slanted(G, im10, S)
evenly.ands(G, im10, S)
ok("기울임꼴", [bool(e.get("sk")) for e in G] == [True, True, False, False] and abs(G[1]["x"] - 100) < 4)
ok("&", [e["text"] for e in G] == [e["text"] for e in L])
# 띠 제목의 둥근 모서리, 검정으로 잡힌 붉은 테두리, 종이 끝의 회색 토막, 따라 그리다 망가진 쪽 번호
import lastlook

box = lambda x, y, w, h, c, **k: dict(type="rect", x=float(x), y=float(y), w=float(w), h=float(h), bgr=np.array(c, np.uint8), **k)
bars_ = [box(100, 300 + 300 * i, 420, 52, RED, rx=10.0) for i in range(3)] + [box(900, 300 + 300 * i, 300, 44, (150, 90, 40), rx=0.0) for i in range(2)]
edge = box(900, 1000, 430, 54, RED, rx=0.0, stroke=1, sw=4.0)
dark = box(900, 1200, 430, 54, (40, 40, 40), rx=0.0, stroke=1, sw=4.0)
body = [T(f"본문 글이 이렇게 이어지는 줄 {i}번", 100 + 800 * (i % 2), 1400 + 40 * i) for i in range(16)]
num = T("3", 1500, 90, 44, SERIF, RED)
im11 = page(bars_ + [edge, dark, num] + body)
P1 = [dict(e) for e in bars_ + [edge, dark]]
P1[0]["rx"] = P1[1]["rx"] = 0.0
P1[5]["bgr"] = np.zeros(3, np.uint8)
P1.append(dict(type="line", x1=30.0, y1=300.0, x2=31.0, y2=380.0, sw=2.0, stroke=True, bgr=np.array([190, 190, 190], np.uint8)))
P2 = [dict(type="group", items=[dict(type="ellipse", cx=1512.0, cy=66.0, rx=9.0, ry=9.0, sw=3.0, stroke=1, bgr=RED.copy()), box(1502, 76, 22, 12, RED)])]
I2, B2 = [], [dict(e) for e in body]
ok("띠의 모서리", lastlook.corners([P1], im11, W, H, 1.0) == 2 and all(0.12 < e["rx"] / e["h"] < 0.27 for e in P1[:3]) and P1[3]["rx"] == P1[4]["rx"] == 0)
ok("붉은 테두리", lastlook.inks(B2, [P1], im11, W, H, S) == 1 and P1[5]["bgr"].tolist() == RED.tolist() and P1[6]["bgr"].max() < 60)
ok("종이 끝의 토막", lastlook.margins(B2, [P1, P2], W, H) == 1 and len(P1) == 7)
ok("쪽 번호는 스캔대로", lastlook.folio(B2, I2, [P1, P2], im11, 1.0, W, H, S) == 1 and len(I2) == 1 and not P2)
# 흐린 Q 네모를 ①로 읽은 것은 스캔 그대로(진짜 ①은 글로), 잿빛이 된 조각의 색, 두 줄 제목의 굵기, 800이 맞는 굵은 글
EXTRA = F[("NanumSquare", 800)]
sq = [T(f"붉은 질문이 이렇게 놓인 줄 {i}번", 200, 300 + 60 * i, 24, EXTRA, RED) for i in range(8)]
L = sq + [T("행동하는 경험으로", 200, 900, 70, BOLD), T("과학의 전통을 잇다", 200, 985, 70, BOLD), T("①", 1100, 330, 24), T("① 진짜 번호", 1100, 400, 24)] + [T(f"본문 글이 이어지는 줄 {i}", 200, 1200 + 40 * i) for i in range(12)]
im12 = page([e for e in L if e["text"] != "①"])
im12[308:332, 1100:1124] = RED
cv2.circle(im12, (1112, 320), 6, (230, 230, 240), 2, cv2.LINE_AA)
im12 = cv2.GaussianBlur(im12, (0, 0), 0.8)
G, I3 = [dict(e) for e in L], []
for e in G[:8]:
    e["face"] = F[("NanumSquare", 700)]
G[9]["face"] = SANS
g12 = cv2.cvtColor(im12, cv2.COLOR_BGR2GRAY)
evenly.circled(G, g12, I3)
ok("흐린 Q는 그림으로", len(I3) == 1 and [e["text"] for e in G if "①" in e["text"]] == ["① 진짜 번호"])
ok("조각의 색", lastlook.tinted(I3, im12) == 1 and np.ptp(I3[0]["bgr"].astype(int), axis=2).max() > 40 and lastlook.tinted(I3, im12) == 0)
ok("두 줄 제목", evenly.titles(G, list(F.values())) == 1 and G[9]["face"] is BOLD)
ok("더 굵은 글꼴", evenly.heavier(G, list(F.values()), g12, S) >= 8 and all(e["face"] is EXTRA for e in G[:8]) and G[9]["face"] is BOLD)
# 줄 끝에서 빠진 느낌표, 아래 첨자 L이 된 닫는 낫표
L = [T("다른 곳을 찾아보세요!", 100, 200, 28), T("여기는 그냥 끝나요", 100, 300, 28), T("이어서 물어볼까요?", 100, 400, 28), T("상을 받은 「자동 웹앱", 100, 500, 28)]
G = [dict(e) for e in L]
G[0]["text"], G[2]["text"] = "다른 곳을 찾아보세요", "이어서 물어볼까요"
M3 = [dict(type="math", latex=r"\mathrm { H A L O } _ { \mathrm { L } }", tx=edit._right(G[3]) + 9, ty=500.0)]
evenly.shouts(G, cv2.cvtColor(page(L), cv2.COLOR_BGR2GRAY))
evenly.closers(G, M3)
ok("느낌표·낫표", [e["text"] for e in G] == ["다른 곳을 찾아보세요!", "여기는 그냥 끝나요", "이어서 물어볼까요", "상을 받은 「자동 웹앱 HALO」"] and not M3)
# 붙여 읽은 낱말, 가로로 눌린 단, 0에 가까운 글자 크기
L = [T("미국 동부의 여러 도시를 둘러보는 여행", 100, 200, 34, SERIF), T("워싱턴 D.C. 등 미국 북쪽의 도시", 100, 300, 34, SERIF)]
G = [dict(e) for e in L]
for e, t in zip(G, ("미국 동부의여러도시를둘러보는 여행", "워싱턴 D.C. 등 미국북쪽의도시")):
    r = edit._right(e)
    e["text"] = t
    e["wsp"] = (r - edit._right(e)) / t.count(" ")
evenly.loose(G, cv2.cvtColor(page(L), cv2.COLOR_BGR2GRAY), S)
ok("붙은 낱말", [e["text"] for e in G] == [e["text"] for e in L])
body = ["추모하는 시간을 가졌다. 이후 학생들은", "둘러보는 유람선 투어에 참여하였다 모두", "따라 내려가며 강변의 도시 풍경을 보며", "배는 자유의 여신상이 위치한 섬 가까이를", "막 일정은 미술관 방문이었다 그리고 또", "다른 시대와 문화의 배경을 지닌 작품들", "하며 학생들은 예술의 폭넓은 세계를 본"]
for f_ in (0.9, 1.0):
    L = [T(t, 1100, 300 + 40 * i, 25 * f_) for i, t in enumerate(body)]
    G = [dict(e, size=25.0) for e in L]
    n = evenly.narrow(G, [], [], cv2.cvtColor(page(L), cv2.COLOR_BGR2GRAY), W, H)
    ok(f"눌린 단 {f_}", n == (7 if f_ < 1 else 0) and all(abs(edit._right(a) - edit._right(b)) < 9 for a, b in zip(G, L)))
ok("글자 크기 0", SANS.pil(0.004) is not None and SANS.pil(float("nan")) is not None)
# 한 단이 통째로 명조로 잡힌 고딕 본문, 정말 명조인 단, 한 단에서 혼자 큰 줄
words = ["학생들은 오늘 도서관을 둘러보며 책을 읽었다", "강의동 등 다양한 건물을 지나 광장에 닿았다", "오후에는 미술관에서 그림을 보고 쉬었다", "저녁에는 강가를 걸으며 이야기를 나누었다"]
FS = list(F.values())
gothic, myeong = SANS, F[("Noto Serif KR", 400)]
for real, name in ((gothic, "고딕을 명조로 잡은 단"), (myeong, "정말 명조인 단")):
    L = [T(words[i % 4], 100 + 760 * (i // 24), 300 + 44 * (i % 24), 26, gothic if i >= 14 else real) for i in range(48)]
    G = [dict(e, face=myeong if i < 14 else gothic) for i, e in enumerate(L)]
    for a, b in zip(G, L):                                 # 변환 중에는 줄의 너비가 스캔에 맞춰져 있다
        a["wsp"] = (edit._right(b) - edit._right(a)) / a["text"].count(" ")
    n = evenly.serifs(G, cv2.cvtColor(page(L), cv2.COLOR_BGR2GRAY), S, FS)
    ok(name, n == (14 if real is gothic else 0) and all(a["text"] == b["text"] and abs(edit._right(a) - edit._right(b)) < 8 for a, b in zip(G, L)))
L = [T(words[i % 4], 100, 300 + 44 * i, 26, gothic) for i in range(14)]
G = [dict(e) for e in L]
for e in (G[3], G[7]):
    r = edit._right(e)
    e["size"], e["wsp"] = 28.5, 0.0
    e["wsp"] = (r - edit._right(e)) / e["text"].count(" ")
n = evenly.sizes(G, cv2.cvtColor(page(L), cv2.COLOR_BGR2GRAY))
ok("혼자 큰 줄", n == 2 and all(abs(a["size"] - 26) < 0.4 and abs(edit._right(a) - edit._right(b)) < 5 for a, b in zip(G, L)))
# 짝은 모두 굵고 작은데 몇 개만 본문의 굵기·크기로 놓인 이름표. 정말 보통 굵기로 인쇄된 것은 그대로
names = ["우수상", "은상", "동상", "금상", "장려상", "우수상", "대상", "특상", "최우수상", "장려상"]
L = [T(t, 150, 300 + 60 * i, 26, BOLD if i != 7 else SANS) for i, t in enumerate(names)]
G = [dict(e) for e in L]
G[1].update(face=SANS, size=32.0, x=145.0)
got = evenly.labels(G, cv2.cvtColor(page(L), cv2.COLOR_BGR2GRAY), S)
ok("짝과 다른 이름표", got == ["은상"] and G[1]["face"].weight == 700 and abs(G[1]["size"] - 26) < 1 and abs(G[1]["x"] - 150) < 3 and G[7]["face"].weight == 400)
print("모두 통과" if not bad else f"{bad}개 실패")
sys.exit(bool(bad))
