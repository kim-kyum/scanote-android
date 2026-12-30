"""토막 난 굵은 제목을 한 줄로 모으기(headline.rows)와 귀퉁이 세모 지우기(clean_rim) 시험. 만든 그림만 쓴다.
쓰는 법: python dev/tests/headline_rows.py   (저장소 맨 위에서)"""
import os
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.stdout.reconfigure(encoding="utf-8")
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "app", "src", "main", "python"))
import headline
import math_ocr
import ppocr
import scan2svg as S

M = os.path.join(ROOT, "app", "src", "main", "assets", "models")
R = ppocr.LineReader(math_ocr.LocalRunner(M), M)
FONT = os.path.join(ROOT, "app", "src", "main", "assets", "fonts", "NotoSansKR-Bold.ttf")
W, H = 1654, 400
u = 1.0
bad = 0


def check(name, ok, note=""):
    global bad
    bad += not ok
    print("통과" if ok else "실패", name, note)


def page(text, size=60, x=80, y=120, join=True):
    im = Image.new("L", (W, H), 255)
    ImageDraw.Draw(im).text((x, y), text, font=ImageFont.truetype(FONT, size), fill=40)
    g = np.array(im)
    ink = (g < 150).astype(np.uint8)
    if join:      # 번져서 옆 글자와 붙은 것처럼
        ink = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((3, 9), np.uint8))
    n, cc, st, _ = cv2.connectedComponentsWithStats(ink, 8)
    comps = np.zeros((n, 6), np.int64)
    comps[1:, 0] = 1
    comps[1:, 1:6] = st[1:, :5]
    cand = np.ones(n, bool)
    cand[0] = False
    return g, cc, comps, cand


T = "수학이라는 세상의 설계도를 펼치다"
g, cc, comps, cand = page(T)
lines = S.find_text_lines(cc, comps, cand, H, W, u)
# 씨앗이 되도록: 넓은 덩어리는 줄에서 빠져 있다고 친다
wide = comps[:, 3] > 1.6 * comps[:, 4]
frag = [dict(ids=l["ids"][~wide[l["ids"]]], box=l["box"]) for l in lines]
frag = [dict(ids=np.array([i]), box=(int(comps[i, 1]), int(comps[i, 2]), int(comps[i, 1] + comps[i, 3]), int(comps[i, 2] + comps[i, 4]))) for l in frag for i in l["ids"][:4]]
out, said = headline.rows(frag, comps, cand, g, u, R)
check("붙은 글자 제목을 한 줄로", len(said) == 1 and said[0].replace(" ", "") == T.replace(" ", ""), str(said))
check("줄이 하나만 남음", len(out) == 1, str(len(out)))

out, said = headline.rows(lines, comps, cand, g, u, R) if lines and not wide.any() else (lines, [])
g2 = np.full((H, W), 255, np.uint8)            # 글자가 아닌 것(톱니 무늬)은 줄로 삼지 않는다
for k in range(9):
    cv2.fillPoly(g2, [np.int32([[100 + 70 * k, 180], [135 + 70 * k, 110], [172 + 70 * k, 180], [150 + 70 * k, 180], [135 + 70 * k, 140], [118 + 70 * k, 180]])], 30)
n, cc, st, _ = cv2.connectedComponentsWithStats((g2 < 128).astype(np.uint8), 8)
comps = np.c_[np.r_[0, np.ones(n - 1, int)], st[:, :5]].astype(np.int64)
cand = np.r_[False, np.ones(n - 1, bool)]
out, said = headline.rows([], comps, cand, g2, u, R)
check("무늬는 그대로", not said, str(said))

p = np.full((2339, 1654, 3), 255, np.uint8)
cv2.fillPoly(p, [np.int32([[1610, 0], [1653, 0], [1653, 170], [1648, 170]])], (70, 72, 75))
q = p.copy()
check("귀퉁이 세모를 지움", S.clean_rim(q) >= 1 and (q[:180, 1590:].min(2) < 200).sum() < 30)
p[:] = 255
cv2.rectangle(p, (1590, 0), (1653, 120), (70, 72, 75), -1)
q = p.copy()
S.clean_rim(q)
check("네모 꼬리표는 그대로", (q != p).sum() == 0)
p[:] = 255
cv2.fillPoly(p, [np.int32([[1560, 0], [1653, 0], [1653, 170]])], (200, 90, 30))
q = p.copy()
S.clean_rim(q)
check("색 있는 귀퉁이 무늬는 그대로", (q != p).sum() == 0)
sys.exit(bad > 0)
