"""문항을 한 글상자로·<보기>의 ㄱㄴㄷ·선지 같은 간격·닮은 도형 줄 맞추기·흔한 잘못 읽기(questions, stations, slips) 시험(1062). 만든 요소만 쓴다(약 20초)."""
import json
import os
import sys
import tempfile

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "app", "src", "main")
sys.path.insert(0, os.path.join(ROOT, "python"))
import edit
import formula
import math_ocr
import questions
import scan2svg as S
import slips
import stations

FD = [os.path.join(ROOT, "assets", "fonts")]
faces = S.load_fonts(FD)
serif = next(f for f in faces if "HCR Batang" in f.family and f.weight == 400)
bold = next(f for f in faces if "Noto Sans KR" in f.family and f.weight >= 700)
font = math_ocr.math_font(FD)
K = np.zeros(3, np.uint8)
bad, no = 0, [0]


def check(name, ok, more=""):
    global bad
    bad += not ok
    print("맞음" if ok else "틀림", name, more if not ok else "")


def T(text, x, y, size=30.0, face=serif):
    no[0] += 1
    return dict(type="text", id=f"t{no[0]}", text=text, x=float(x), y=float(y), size=size, face=face, bgr=K, wsp=0.0)


def F(tex, x, y, size=31.0):
    no[0] += 1
    e, end = formula.make(tex, x, y, size, font, K, S)
    return dict(e, id=f"m{no[0]}"), end


def page(text, math=(), shapes=()):
    return dict(W=1700, H=2400, layers=[("shapes", "도형", list(shapes)), ("illustrations", "그림", []), ("text", "글", list(text)), ("math", "수식", list(math))],
                blocks=[dict(id=f"b{i}", members=[e["id"]], frame=None, cell=None) for i, e in enumerate(text)])


def group(p):
    questions.choices(p)
    questions.gather(p)
    return p


def texts(p):
    out = {}
    for q in edit._paras_index(p):
        out.setdefault(q["block"], []).append(q["text"].replace(edit.OBJ, "◇"))
    return ["\n".join(v) for v in out.values()]


# 1. 번호 + 글 + 수식 + 글 + 점수, 그 아래 따로 놓인 수식과 이어지는 글(7번 꼴)
def seven():
    line = T("이 실수 전체의 집합에서 연속일 때, 상수", 150, 660)
    m1, end = F("a", edit._right(line) + 8, 660)
    big, _ = F(r"f(x)=x^{2}+ax-1", 330, 580)
    return page([T("7.", 100, 500, 31, bold), T("함수", 150, 500), line, T("의 값은?", 150, 710), T("[4점]", 300, 710, 26)], [big, m1])


p = group(seven())
t = texts(p)
check("7번이 한 글상자", len(t) == 1 and t[0].startswith("7. 함수") and "◇" in t[0] and t[0].endswith("[4점]"), t)
check("모양은 저마다", len({(id(e["face"]), e["size"]) for e in p["layers"][2][2]}) == 3)
b8, x8 = F("y=x^{2}", 260, 900)
p = group(page([T("8.", 100, 900, 31, bold), T("두 곡선", 150, 900), T("로 둘러싸인", x8 + 4, 900), T("부분의 넓이는? [4점]", 150, 950)], [b8]))
check("8번의 글과 수식이 한 글상자", len(texts(p)) == 1, texts(p))
# 옆 단의 글은 잇지 않는다
p = group(page([T("왼쪽 단의 신문 기사 한 줄입니다", 100, 300), T("오른쪽 단의 다른 기사입니다", 640, 300)]))
check("옆 단은 따로", len(texts(p)) == 2, texts(p))

# 2. 선지: 조금씩 어긋난 간격 → 똑같은 간격, 한 묶음
xs = [100, 232, 358, 493, 620]
L = [T(f"{c} {v}", x, 1000) for c, v, x in zip("①②③④⑤", "12345", xs)]
p = group(page(L))
gaps = np.diff([e["x"] for e in L])
check("선지 간격이 똑같다", np.ptp(gaps) < 0.01 and sum(1 for b in p["blocks"] if b.get("choices")) == 1, gaps)
P = edit._Page(p, faces, tempfile.gettempdir())
with tempfile.TemporaryDirectory() as d:
    edit.write_index(d, p)
    J = json.load(open(os.path.join(d, "elements.json"), encoding="utf-8"))
two = next(l for l in J["lines"] if l["text"].startswith("②"))
check("선지는 하나씩 고친다", two["text"] == "② 2", two["text"])
ok = P.apply(dict(op="line", ids=two["ids"], text="② 2222222222", right=two["right"]))
E = sorted((e for e in p["layers"][2][2] if not e.get("deleted")), key=lambda e: e["x"])
M = [e["x"] for e in E if e["text"][:1] in "①②③④⑤"]
check("길어지면 간격을 다시 똑같이", ok and len(M) == 5 and np.ptp(np.diff(M)) < 0.5 and np.diff(M)[0] > 200, M)

# 3. 글상자 끝에서 줄바꿈: 고친 문단이 오른쪽 끝을 넘지 않고, 번호 뒤 간격은 그대로
b8, x8 = F("y=x^{2}", 280, 900)
p = group(page([T("8.", 100, 900, 31, bold), T("두 곡선", 170, 900), T("로 둘러싸인", x8 + 4, 900), T("부분의 넓이는? [4점]", 170, 950)], [b8]))
q = edit._paras_index(p)[0]
P = edit._Page(p, faces, tempfile.gettempdir())
end0 = max(edit._right(e) for e in p["layers"][2][2])
ok = P.apply(dict(op="para", ids=q["ids"], text=q["text"].replace("두 곡선", "서로 다른 두 곡선")))
E = [e for e in p["layers"][2][2] if not e.get("deleted")]
check("줄이 저절로 바뀐다", ok and max(edit._right(e) for e in E) <= end0 + 1 and len({round(e["y"]) for e in E}) >= 3, [(e["text"], e["x"], e["y"]) for e in E])
row = sorted((e for e in E if abs(e["y"] - 900) < 9), key=lambda e: e["x"])
check("번호 뒤 간격은 그대로", abs(row[1]["x"] - 170) < 1.5 or row[0]["text"].startswith("8. "), [(e["text"], e["x"]) for e in row])

# 4. 닮은 네모·원
R = lambda x, y, w=60, h=60: dict(type="rect", id=f"r{x}", x=float(x), y=float(y), w=w, h=h, fill=(200, 200, 200), stroke=K, sw=2)
A = [R(100, 300), R(221, 302), R(338, 299), R(460, 301)]
lab = T("가", 236, 340)
p = page([lab], shapes=A)
was = lab["x"] - A[1]["x"]
stations.settle(p)
check("가로로 나란하고 간격이 같다", np.ptp([e["y"] for e in A]) < 1e-6 and np.ptp(np.diff([e["x"] for e in A])) < 1e-6, [(e["x"], e["y"]) for e in A])
check("안의 글도 함께", abs(lab["x"] - A[1]["x"] - was) < 1e-6)
A = [R(100, 300), R(221, 350), R(339, 401)]
stations.settle(page([], shapes=A))
check("계단도 등차수열", np.ptp(np.diff([e["x"] for e in A])) < 1e-6 and np.ptp(np.diff([e["y"] for e in A])) < 1e-6, [(e["x"], e["y"]) for e in A])
A = [R(100, 300), R(221, 300), R(400, 300), R(640, 300)]
was = [e["x"] for e in A]
stations.settle(page([], shapes=A))
check("간격이 정말 다르면 그대로", [e["x"] for e in A] == was)
C = [dict(type="ellipse", id=f"c{i}", cx=float(x), cy=float(y), rx=5, ry=5, fill=K, stroke=None) for i, (x, y) in enumerate([(100, 100), (150, 101), (199, 99)])]
stations.settle(page([], shapes=C))
check("별·자료점은 그대로", [(e["cx"], e["cy"]) for e in C] == [(100, 100), (150, 101), (199, 99)])

# 5. 흔한 잘못 읽기
L = [T("삼차함수 /(x)의 도함수", 100, 100), T("C 음은 함수", 160, 200), T("(단.", 100, 300), T("++50°", 100, 400), T("ㄴ.", 100, 500), T("· f(0)f(1) <", 145, 500),
     T("0이면 방정식", 290, 500), T("상수 α의 값", 100, 600), T("상수 a, b", 100, 700), T("속력 5 km/(h)", 100, 800), T("C 음은 낮은 소리다", 100, 900), T("표는 원소 A−C에 대한 자료이다", 100, 950), T("두 값의 차 A−C는 3이다", 100, 1000)]
slips.run(L, [])
got = [e["text"] for e in L]
check("잘못 읽은 글자", got[:9] == ["삼차함수 f(x)의 도함수", "다음은 함수", "(단,", "+50°", "ㄴ.", "f(0)f(1) < 0", "이면 방정식", "상수 a의 값", "상수 a, b"], got)
check("맞는 글은 그대로", got[9:11] == ["속력 5 km/(h)", "C 음은 낮은 소리다"] and got[12] == "두 값의 차 A−C는 3이다", got[9:])
check("A부터 C까지", got[11] == "표는 원소 A~C에 대한 자료이다", got[11])
m, _ = F("\\alpha", 300, 300)
slips.run([T("상수 a, b", 100, 700)], [m], font, S)
check("α로 읽은 a", m["latex"] == "a")
N = [T("1.", 100, 100, 31, bold), T("2.", 100, 300, 31, bold), T("3.", 100, 500, 30, serif), T("4.", 100, 700, 31, bold)]
check("문항 번호는 한 글꼴", slips.numbers(N) == 1 and N[2]["face"] is bold)

# 6. 번호 있는 글상자끼리 나란히, (가)·(나)는 한 모양
L = [T("1.", 100, 100, 31, bold), T("첫째 물음", 150, 100), T("이어지는 줄", 153, 150), T("2.", 106, 400, 31, bold), T("둘째 물음", 146, 400), T("9.", 900, 100, 31, bold), T("옆 단 물음", 950, 100)]
p = group(page(L))
questions.align(p)
check("번호끼리·본문끼리 나란하다", abs(L[0]["x"] - L[3]["x"]) < 1e-6 and L[1]["x"] == L[4]["x"] == L[2]["x"] and L[5]["x"] == 900, [e["x"] for e in L])
L = [T("(가)", 200, 500, 30, serif), T("(나)", 700, 503, 29, bold), T("본문은 바탕 글꼴로 길게 이어집니다", 100, 800)]
questions.pairs(page(L))
check("(가)·(나)는 한 모양·한 줄", L[1]["face"] is serif and L[0]["size"] == L[1]["size"] and L[0]["y"] == L[1]["y"], [(e["size"], e["y"]) for e in L])
L = [T("(가)", 200, 500, 30, serif), T("(나)", 700, 500, 44, bold)]
questions.pairs(page(L))
check("크기가 뚜렷이 다르면 그대로", L[1]["size"] == 44 and L[1]["face"] is bold)

L = [T("1.", 100, 100, 31, bold), T("첫째 물음입니다", 150, 100), T("2.", 100, 300, 31, bold), T("3. 셋째 물음의 첫 줄은", 100, 500, 31, bold), T("보통 바탕 글꼴로 이어지는 긴 줄입니다", 150, 550)]
p = group(page(L))
i_ = {e["text"]: e["id"] for e in p["layers"][2][2]}
p["blocks"] = [b for b in p["blocks"] if not {i_["3. 셋째 물음의 첫 줄은"], i_["보통 바탕 글꼴로 이어지는 긴 줄입니다"]} & set(b["members"])] + [dict(id="b9", members=[i_["3. 셋째 물음의 첫 줄은"], i_["보통 바탕 글꼴로 이어지는 긴 줄입니다"]], frame=None, cell=None)]
k = questions.unify(p)
E = {e["text"]: e for e in p["layers"][2][2]}
check("한 문항은 한 글꼴, 번호는 번호대로", k == 1 and E["3."]["face"] is bold and E["셋째 물음의 첫 줄은"]["face"] is serif, list(E))

# 7. 고친 줄부터만 다시 흐른다: 다른 줄은 자리도 빈칸도 그대로
def four():
    rows = ["하나 둘 셋 넷 다섯 여섯 일곱", "여덟 아홉 열 열하나 열둘 열셋", "열넷 열다섯 열여섯 열일곱", "마지막 줄은 짧다"]
    L = [T(t, 100, 100 + 50 * i) for i, t in enumerate(rows)]
    end = max(edit._right(e) for e in L)
    for e in L[:-1]:
        e["wsp"] = (end - edit._right(e)) / e["text"].count(" ")        # 양쪽 맞춤
    p = page(L)
    p["blocks"] = [dict(id="b0", members=[e["id"] for e in L], frame=None, cell=None)]
    return p, L, end


for name, a_, b_, keep in (("둘째 줄에 짧은 말", "아홉 열", "아홉과 열", (0,)), ("셋째 줄", "열다섯", "스물다섯", (0, 1)), ("마지막 줄", "짧다", "조금 더 짧다", (0, 1, 2))):
    p, L, end = four()
    q = edit._paras_index(p)[0]
    was = [(e["text"], e["x"], e["y"], e["wsp"]) for e in L]
    P = edit._Page(p, faces, tempfile.gettempdir())
    ok = P.apply(dict(op="para", ids=q["ids"], text=q["text"].replace(a_, b_)))
    E = [e for e in p["layers"][2][2] if not e.get("deleted")]
    now = {(e["text"], e["x"], e["y"], e["wsp"]) for e in E}
    said = " ".join(e["text"] for e in sorted(E, key=lambda e: (e["y"], e["x"])))
    check("고친 줄부터만 다시: " + name, ok and all(was[k] in now for k in keep) and said == q["text"].replace(a_, b_) and max(edit._right(e) for e in E) < end + 1,
          [(e["text"], round(e["x"], 1), e["y"], round(e["wsp"], 2)) for e in E])
p, L, end = four()
g = edit._paras_index(p)[0]["gaps"]
check("빈칸 너비를 앱에 알려 준다", len(g) == 16 and len({w for _, w in g[:6]}) == 1, g)

# 8. 줄이 새로 바뀌어도 옆으로 밀리지 않는다: 둘째 줄의 앞머리가 빠져 있어도 문단의 왼쪽 끝에서 시작하고, 낱말 사이도 벌어지지 않는다
L = [T("방정식이 하나 있을 때 두 상수에 대하여", 100, 100), T("뒤에 남은 글이다", 330, 150)]
p = page(L)
p["blocks"] = [dict(id="b0", members=[e["id"] for e in L], frame=None, cell=None)]
q = edit._paras_index(p)[0]
check("앞머리가 빠진 줄을 왼쪽 끝으로 보지 않는다", abs(q["x_rest"] - 100) < 1, q["x_rest"])
P = edit._Page(p, faces, tempfile.gettempdir())
ok = P.apply(dict(op="para", ids=q["ids"], text=q["text"].replace("하나", "하나qwertyuiopasdf")))
E = [e for e in p["layers"][2][2] if not e.get("deleted")]
R = {}
for e in E:
    R.setdefault(round(e["y"]), []).append(e)
check("새로 바뀐 줄의 시작 자리와 빈칸", ok and len(R) >= 2 and all(abs(min(e["x"] for e in r) - 100) < 1 for r in R.values()) and all(e["wsp"] < 0.45 * e["size"] for e in E),
      [(e["text"], round(e["x"]), round(e["wsp"], 1)) for e in E])
# 9. <보기> 상자가 있으면 ㄱㄴㄷ이다(사용자: "상자가 있으면 ㄱㄴㄷ일 확률이 높다")
def boxed(items, choices, title="<보기>"):
    e = [T(title, 350, 60)] if title else []
    e += [T(t, 120, 110 + 45 * k) for k, t in enumerate(items)]
    e += [T(t, 100 + 210 * (k % 3), 300 + 50 * (k // 3)) for k, t in enumerate(choices)]
    p = page(e)
    questions.jamo(p)
    return [q["text"] for q in e[len(e) - len(items) - len(choices):]]


ITEMS = ["ㄱ. 첫째 말이다.", "ㄴ. 둘째 말이다.", "ㄷ. 셋째 말이다."]
for name, items, got, want in (
        ("1·L을 ㄱ·ㄴ으로", ITEMS, ["① ㄱ", "② ㄷ", "③ 1, ㄴ", "④ L.,ㄷ", "⑤ ㄱ.ㅣ,ㄷ"], ["① ㄱ", "② ㄷ", "③ ㄱ, ㄴ", "④ ㄴ, ㄷ", "⑤ ㄱ, ㄴ, ㄷ"]),
        ("7·L·C를 ㄱ·ㄴ·ㄷ으로", ITEMS, ["① 7", "② L", "③ 7, C", "④ L, C", "⑤ ㄱ, L, C"], ["① ㄱ", "② ㄴ", "③ ㄱ, ㄷ", "④ ㄴ, ㄷ", "⑤ ㄱ, ㄴ, ㄷ"]),
        ("상자 안의 글머리도", ["1. 첫째 말이다.", "ㄴ. 둘째 말이다.", "C. 셋째 말이다."], ["① ㄱ", "② ㄴ", "③ ㄷ", "④ ㄱ, ㄴ", "⑤ ㄴ, ㄷ"], ["① ㄱ", "② ㄴ", "③ ㄷ", "④ ㄱ, ㄴ", "⑤ ㄴ, ㄷ"]),
        ("바른 것은 그대로", ITEMS, ["① ㄴ", "② ㄷ", "③ ㄱ, ㄴ", "④ ㄱ, ㄷ", "⑤ ㄴ, ㄷ"], ["① ㄴ", "② ㄷ", "③ ㄱ, ㄴ", "④ ㄱ, ㄷ", "⑤ ㄴ, ㄷ"]),
        ("숫자 선지는 그대로", ITEMS, ["① 1", "② 2", "③ 3", "④ 4", "⑤ 5"], ["① 1", "② 2", "③ 3", "④ 4", "⑤ 5"]),
        ("글 선지는 그대로", ITEMS, ["① 1개", "② ㄱ은 옳다", "③ L", "④ C", "⑤ 7"], ["① 1개", "② ㄱ은 옳다", "③ L", "④ C", "⑤ 7"])):
    r = boxed(items, got)
    check("<보기>: " + name, r == ITEMS + want, r)
r = boxed([], ["① ㄱ", "② 1", "③ L", "④ 7", "⑤ C"], None)
check("상자가 없으면 건드리지 않는다", r == ["① ㄱ", "② 1", "③ L", "④ 7", "⑤ C"], r)

e = [T("때, 상수 α의 값은?", 100, 100), T("일 때, 두 상수 α, b의", 100, 400)]
slips.run(e, [F("y = a x + b", 100, 300)[0]], font, S)
check("두 번 나온 '상수 α'도 a로", not any("α" in q["text"] for q in e), [q["text"] for q in e])
e = [T("두 근을 α, b라 할 때 α의 값", 100, 100)]
slips.run(e, [F("y = a x + b", 100, 300)[0]], font, S)
check("근으로 쓴 α는 그대로", e[0]["text"].count("α") == 2, e[0]["text"])

# 실험 과정 ①~⑤: ⑤ 글 속의 '①~④'는 번호를 말한 것이지 선지가 아니다(1063)
L = [T(t, 100, 300 + 58 * k, face=serif) for k, t in enumerate(["① 비커에 물을 넣는다.", "② 각설탕을 넣는다.", "③ 시간을 잰다.", "④ 세 번 되풀이한다.", "⑤ 온도를 바꾸어 ①~④를 되풀이한다."])]
g = texts(group(page(L)))
check("글 속에 번호가 든 ⑤도 같은 묶음", len(g) == 1, g)
check("선지가 여럿 든 줄은 나누어 보지 않는다", questions._several("① 1  ② 2") and not questions._several("⑤ 온도를 바꾸어 ①~④를 되풀이한다."))

L = [T("①", 100, 300), T("비커에 물을 넣는다.", 146, 300), T("② 각설탕을 넣는다.", 100, 358), T("③", 100, 416), T("시간을 잰다.", 146, 416), T("④ 세 번 되풀이한다.", 100, 474)]
r = [edit._right(e) for e in L]
p = group(page(L))
E = {e["text"]: e for e in p["layers"][2][2]}
check("번호 뒤 글의 왼쪽 끝이 같다", all(abs(E[t]["x"] - 146) < 0.5 for t in ("각설탕을 넣는다.", "세 번 되풀이한다.")) and abs(edit._right(E["세 번 되풀이한다."]) - r[5]) < 0.5 and len(texts(p)) == 1, [(t, e["x"]) for t, e in E.items()])

# 되살린 'ㄱ.'(글상자가 없는 글)도 <보기> 상자 속 ㄴ.·ㄷ.과 한 글상자(1063)
L = [T("ㄱ.", 120, 500), T("첫째 설명이다.", 165, 500), T("ㄴ. 둘째 설명이다.", 120, 555), T("ㄷ. 셋째 설명이다.", 120, 610)]
p = page(L)
p["blocks"] = [dict(id=f"b{i}", members=[L[i]["id"]], frame="s5", cell=None) for i in (1, 2, 3)]
g = texts(group(p))
check("되살린 ㄱ.도 ㄴ.·ㄷ.과 한 묶음", len(g) == 1, g)

print("틀린 것", bad)
sys.exit(1 if bad else 0)
