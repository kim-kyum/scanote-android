"""둥근 이름표(badge.py): 닮은 것은 한 벌로 똑같이, 글자·네모·동그라미 번호는 건드리지 않는지. 만든 그림만 쓴다.
저장소 맨 위에서: python dev/tests/pill_badges.py"""
import os
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.stdout.reconfigure(encoding="utf-8")
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "app", "src", "main", "python"))
import badge

F = lambda s: ImageFont.truetype(os.path.join(ROOT, "app", "src", "main", "assets", "fonts", "NotoSansKR-Bold.ttf"), s)
bad = 0


def check(name, ok, note=""):
    global bad
    bad += not ok
    print("통과" if ok else "실패", name, note)


def page(draw, blur=0.8):
    im = Image.new("RGB", (1654, 900), (255, 255, 255))
    draw(ImageDraw.Draw(im))
    return cv2.GaussianBlur(np.array(im)[:, :, ::-1].copy(), (0, 0), blur)


rng = np.random.default_rng(5)


def five(d):
    for i, t in enumerate(("교훈", "교표", "교목", "교화", "교조")):
        dx, dy, dw, dh = rng.integers(-3, 4, 4)
        x, y, w, h = 200 + 270 * i + dx, 200 + dy, 62 + dw, 44 + dh
        d.rounded_rectangle((x, y, x + w, y + h), h // 2, fill=(120, 65, 70))
        d.text((x + w / 2, y + h / 2), t, font=F(21), fill=(255, 255, 255), anchor="mm")
    for i, t in enumerate(("학교비전", "교육목표", "학교상징")):
        dy, dh = rng.integers(-2, 3, 2)
        d.rounded_rectangle((60, 380 + 80 * i + dy, 194, 426 + 80 * i + dy + dh), 23, outline=(120, 80, 90), width=2 + i % 2)
        d.text((127, 403 + 80 * i), t, font=F(24), fill=(120, 65, 70), anchor="mm")


p = page(five)
L, g, at = badge.find(p, 1.0, p)
A = [b for b in L if b["fill"] is not None]
B = [b for b in L if b["fill"] is None]
check("칠한 이름표 다섯", len(A) == 5 and len({(b["w2"], b["h2"], b["r2"], b["cy"], tuple(b["fill"])) for b in A}) == 1, str(len(A)))
check("테두리 이름표 셋", len(B) == 3 and len({(b["w2"], b["h2"], b["r2"], b["cx"], b["width"], tuple(b["stroke"])) for b in B}) == 1, str(len(B)))
check("칠한 자리에는 글자만 남음", 0.03 < (g[195:250, 195:270].min(2) < 128).mean() < 0.35)
check("테두리는 지워지고 글자는 남음", (g[375:432, 55:80].min(2) < 200).sum() == 0 and (g[385:422, 85:170].min(2) < 128).sum() > 200)
check("도형은 둥근 네모", len(badge.shapes(L)) == 8 and all(e["type"] == "rect" and e["rx"] > 15 for e in badge.shapes(L)))


def other(d):
    d.text((80, 80), "송련소식 ㅇㅇㅇ 000 OOO DDD", font=F(90), fill=(40, 40, 40))          # 큰 글자의 'ㅇ'·0·O·D
    d.text((80, 560), "ㅇㅇ 0", font=F(64), fill=(120, 65, 70))                             # 이름표와 색·크기가 비슷한 글자
    d.rounded_rectangle((900, 560, 962, 604), 22, fill=(120, 65, 70))
    d.text((931, 582), "교훈", font=F(21), fill=(255, 255, 255), anchor="mm")
    d.rounded_rectangle((1100, 562, 1162, 606), 22, fill=(120, 65, 70))
    d.text((1131, 584), "교표", font=F(21), fill=(255, 255, 255), anchor="mm")
    d.ellipse((620, 575, 684, 629), outline=(120, 65, 70), width=17)
    for i in range(5):                                                                    # 동그라미 번호
        d.ellipse((100 + 90 * i, 300, 134 + 90 * i, 334), outline=(30, 30, 30), width=2)
        d.text((117 + 90 * i, 317), str(i + 1), font=F(20), fill=(30, 30, 30), anchor="mm")
        d.ellipse((100 + 90 * i, 400, 134 + 90 * i, 434), fill=(30, 30, 30))
        d.text((117 + 90 * i, 417), str(i + 1), font=F(20), fill=(255, 255, 255), anchor="mm")
        d.rectangle((700 + 160 * i, 300, 830 + 160 * i, 346), outline=(30, 30, 30), width=2)   # 네모 칸
        d.text((765 + 160 * i, 323), "내용", font=F(22), fill=(30, 30, 30), anchor="mm")
        d.ellipse((700 + 160 * i, 420, 830 + 160 * i, 490), outline=(30, 30, 30), width=2)     # 타원
        d.text((765 + 160 * i, 455), "세포", font=F(22), fill=(30, 30, 30), anchor="mm")
        d.rounded_rectangle((100 + 40 * i, 800 - 60 * i, 124 + 40 * i, 850), 12, fill=(90, 90, 90))   # 막대그래프


p = page(other)
L, g, at = badge.find(p, 1.0, p)
check("글자·번호·네모·타원·막대는 그대로", sorted(b["x"] // 100 for b in L) == [8, 10] and (g[:540] == p[:540]).all(), str([(b["x"], b["y"], b["w"], b["h"], b["fill"] is not None) for b in L]))
sys.exit(bad > 0)
