"""속을 칠한 동그라미 번호(제목 앞의 ❷)와 색 번호 ①②③(1064): 찾아야 할 것만 찾고, 다른 줄에 번호를 지어 붙이지 않는가. 그림은 모두 합성."""
import os, shutil, sys, tempfile
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "app", "src", "main")
sys.path.insert(0, os.path.join(R, "python"))
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import ranked, rejoin, rings
import scan2svg as S

F = os.path.join(R, "assets", "fonts")
bad = 0
def ok(name, cond, more=""):
    global bad
    bad += not cond
    print(("  맞음  " if cond else "  틀림  ") + name, more)

import atexit
T = tempfile.mkdtemp()                                     # 글꼴 한 집안만(다 읽으면 오래 걸린다)
atexit.register(shutil.rmtree, T, True)
for f in os.listdir(F):
    if f.startswith("NanumGothic"):
        shutil.copy(os.path.join(F, f), T)
faces = S.load_fonts([T])
bold = lambda n: ImageFont.truetype(os.path.join(F, "NanumGothic-Bold.ttf"), n)


def page(things):
    im = Image.new("RGB", (1654, 700), "white")
    d = ImageDraw.Draw(im)
    for x, y, r, fill, text, size in things:
        if fill:
            d.ellipse((x - r, y - r, x + r, y + r), fill=fill)
            d.text((x, y), text, fill="white", font=bold(size), anchor="mm")
        else:
            d.ellipse((x - r, y - r, x + r, y + r), outline=(20, 110, 140), width=3)
            d.text((x, y), text, fill=(20, 110, 140), font=bold(size), anchor="mm")
    a = cv2.GaussianBlur(np.array(im)[:, :, ::-1].copy(), (0, 0), 1.0).astype(np.int16)
    return np.clip(a + np.random.default_rng(3).normal(0, 3, a.shape), 0, 255).astype(np.uint8)


C = [(31, 116, 149), (200, 70, 40), (40, 40, 40)]
T_ = [(120 + 170 * i, 130, 36, C[i % 3], str(i + 1), 44) for i in range(9)]
sh, el, im, at = rings.disks(page(T_), 1.0, lambda: faces, S)
ok("칠한 동그라미 1~9", "".join(e["text"] for e in sorted(el, key=lambda e: e["x"])) == "123456789", [e["text"] for e in el])
ok("자리와 크기", all(min(abs(e["cx"] - t[0]) + abs(e["cy"] - t[1]) + abs(e["rx"] - t[2]) for t in T_) < 5 for e in sh))
ok("그 자리를 비움", at is not None and im[100:160, 90:150].min() > 235)
O = [(150, 150, 45, (255, 190, 60), "태양", 30), (350, 150, 14, (30, 30, 30), "", 10), (550, 150, 40, (31, 116, 149), "", 10), (750, 150, 20, None, "2", 26), (950, 150, 40, (31, 116, 149), "가", 44)]
ok("태양·점·빈 원·고리·글자는 그대로", not rings.disks(page(O), 1.0, lambda: faces, S)[1])

ws = [dict(text=t, x=x, w=w, conf=95.0) for t, x, w in (("다음은", 0, 90), ("묽은", 100, 60), ("염산과", 170, 90))]
def heard(t):
    return dict(words=t.split(), conf=98.0, chars=[(c, a, a + 28) for c, a in zip(t.replace(" ", ""), (0, 30, 60, 100, 130, 170, 200, 230))], probs=[0.9] * 8)
soft = np.zeros((40, 262), np.float32)
for a in (0, 30, 60, 100, 130, 170, 200, 230):
    soft[5:35, a + 2:a + 27] = 1
out = lambda a, b: " ".join(w["text"] for w in ranked.join(a, heard(b), soft)[0])
ok("아는 낱말의 글자를 로마자로 바꾸지 않음", out(ws, "다음은 y은 염산과") == "다음은 묽은 염산과", out(ws, "다음은 y은 염산과"))
w2 = [dict(w, text=t) for w, t in zip(ws, ("다음은", "ソ는", "염산과"))]
ok("기기가 못 읽은 y는 그대로 받음", out(w2, "다음은 y는 염산과") == "다음은 y는 염산과", out(w2, "다음은 y는 염산과"))

face = next(f for f in faces if f.weight == 400)
K = np.zeros(3, np.uint8)
t = lambda s, x, **k: dict(type="text", text=s, x=float(x), y=100.0, size=30.0, wsp=0.0, face=face, bgr=K, score=0.9, **k)
ok("색 번호는 조각난 줄로 보지 않음", [[e["text"] for e in r] for r in rejoin._rows([t("③", 20, ring=True), t("칸 수가 늘어날 때", 60)])] == [["칸 수가 늘어날 때"]])


class Row:
    def __init__(self, text, y):
        self.text, self.x0, self.y0, self.H, self.W, self.ctx = text, 200, y, 26, 400, []
        self.words, self.nsp = text.split(), text.count(" ")
    def set_words(self, w):
        self.words, self.text = list(w), " ".join(w)
keep = S._line_chains, S._lead_round, S._lead_sim
S._line_chains, S._lead_round, S._lead_sim = (lambda L: [L]), (lambda f: True), (lambda a, b: 0.9)
try:
    L = [Row(v, 100 + 50 * i) for i, v in enumerate(("모눈종이에서 15 cm", "칸 수를 센다.", "거리는 그대로", "칸 수가 늘어날 때"))]
    S.RINGED.clear()
    S._marker_run_fix(L, refit=False)
    ok("읽힌 번호가 없으면 지어 붙이지 않음", not any(c in f.text for f in L for c in "①②③④"), [f.text[:6] for f in L])
    L[0].text = "① 모눈종이에서"
    S.RINGED[:] = [(165, 145, 180)]
    S._marker_run_fix(L, refit=False)
    ok("왼쪽에 색 번호가 있으면 그대로", not any(c in f.text for f in L[1:] for c in "①②③④"), [f.text[:6] for f in L])
finally:
    S._line_chains, S._lead_round, S._lead_sim = keep
    S.RINGED.clear()
print("모두 맞음" if not bad else f"{bad}개 틀림")
sys.exit(bool(bad))
