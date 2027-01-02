"""90도 돌아간 글 알아보기(sideways, 1066): 그래프의 세로축 이름을 읽어 돌린 글로 바꾸고, 세로로 늘어선 눈금 숫자·세로쓰기·가로 글은 두는지 본다.
실행: python dev/tests/sideways_text.py (진짜 읽기 모델을 쓴다)"""
import os
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

APP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "app", "src", "main")
APP = os.environ.get("APPMAIN") or APP
sys.path.insert(0, os.environ.get("APPPY") or os.path.join(APP, "python"))
import edit  # noqa: E402
import math_ocr  # noqa: E402
import ppocr  # noqa: E402
import scan2svg as S  # noqa: E402
import sideways  # noqa: E402

M = os.path.join(APP, "assets", "models")
R = ppocr.LineReader(math_ocr.LocalRunner(M), M)
TTF = next(os.path.join(r, f) for r, _, fs in os.walk(os.path.join(APP, "assets", "fonts")) for f in fs if f == "Pretendard-Regular.ttf")
import shutil, tempfile  # noqa: E402,E401
D = tempfile.mkdtemp()
shutil.copy(TTF, D)
FACE = S.load_fonts([D])[0]
W, H, bad = 1100, 1400, 0


def ok(name, good, more=""):
    global bad
    bad += not good
    print(("  통과  " if good else "  실패  ") + name, more)


def scan(blur=0.8):
    im = Image.new("L", (W, H), 246)
    d = ImageDraw.Draw(im)
    texts = []

    def put(t, x, y, size=30, known=True):
        d.text((x, y), t, font=ImageFont.truetype(TTF, size), fill=25, anchor="ls")
        if known:
            texts.append(dict(type="text", id=t, text=t, x=float(x), y=float(y), size=float(size), wsp=0.0, face=FACE, bgr=np.zeros(3, np.uint8), score=0.95, lang="ko"))

    def side(t, cx, cy, up=True, size=30):
        f = ImageFont.truetype(TTF, size)
        w = int(f.getlength(t)) + 20
        q = Image.new("L", (w, size * 2), 246)
        ImageDraw.Draw(q).text((10, int(size * 1.4)), t, font=f, fill=25, anchor="ls")
        q = q.rotate(90 if up else 270, expand=True)
        im.paste(q, (cx - q.width // 2, cy - q.height // 2))
    for i, t in enumerate(("다음 그래프는 수온과 깊이의 관계를 나타낸 것이다.", "이에 대한 설명으로 옳은 것을 모두 고르시오.", "단, 염분의 변화는 생각하지 않는다.")):
        put(t, 80, 90 + 50 * i)
    for x0, lab in ((150, "깊이(km)"), (650, "상대적 밝기")):
        d.rectangle((x0, 300, x0 + 3, 800), fill=25)
        d.rectangle((x0, 797, x0 + 380, 800), fill=25)
        side(lab, x0 - 80, 540)
        for i in range(6):
            put(str(50 - 10 * i) if i < 5 else "0", x0 - 42, 320 + 95 * i, 26)
    d.line([(160, 790), (300, 600), (500, 360)], fill=25, width=3)
    side("반사율 변화", 1068, 540, up=False)
    side("Temperature", 90, 1050)
    for i, c in enumerate("세로쓰기"):                                 # 바로 선 글자를 세로로 쌓은 것
        put(c, 400, 950 + 34 * i)
    put("수온(도)", 300, 850)
    g = cv2.GaussianBlur(np.array(im), (0, 0), blur).astype(np.float32)
    g += np.random.default_rng(1).normal(0, 3, g.shape)
    return np.clip(g, 0, 255).astype(np.uint8), texts


want = {"깊이(km)", "상대적 밝기", "반사율 변화", "Temperature"}
for blur in (0.8, 1.5):
    gray, T = scan(blur)
    n0 = len(T)
    junk = [dict(type="path", bgr=np.zeros(3, np.uint8), subpaths=[[(x, y), ("L", x + 9, y), ("L", x + 9, y + 9)]], _bb=(x, y, x + 9, y + 9)) for x, y in ((62, 500), (66, 560), (300, 650))]
    pools, images = [[], junk], []
    got = sideways.run(T, [], images, pools, gray, W, H, R.read, [FACE])
    ok(f"흐림 {blur}: 돌아간 글 넷", set(got) == want, got)
    ok(f"흐림 {blur}: 바로 선 글은 그대로", len(T) == n0, n0 - len(T))
    ok(f"흐림 {blur}: 남은 조각을 뺌", len(pools[1]) == 1, len(pools[1]))
    for g in pools[0]:
        b = edit.bbox(g, W, H)
        x0, y0, a = edit._el_alpha(g["items"][0], W, H, g["xf"])
        z = np.zeros((H, W), np.float32)
        z[y0:y0 + a.shape[0], x0:x0 + a.shape[1]] = a
        m = np.s_[max(0, int(b[1]) - 4):int(b[3]) + 4, max(0, int(b[0]) - 4):int(b[2]) + 4]
        z, v = cv2.GaussianBlur(z, (0, 0), blur), (246 - gray[m].astype(np.float32)).ravel()
        k = max(float(np.corrcoef(np.roll(z, (dy, dx), (0, 1))[m].ravel(), v)[0, 1]) for dy in (-1, 0, 1) for dx in (-1, 0, 1))      # 한 화소 안에서 맞으면 된다
        ok(f"흐림 {blur}: '{g['items'][0]['text']}' 자리가 맞음", k > 0.85, round(k, 3))
shutil.rmtree(D, ignore_errors=True)
print("실패" if bad else "모두 통과", bad)
sys.exit(bool(bad))
