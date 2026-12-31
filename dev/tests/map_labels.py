"""그림 속 이름표 다시 읽기(sweep.relabel, 1062) 시험: 읽기는 흉내 내고(자리마다 정답을 돌려준다), 고를 것과 두어야 할 것을 가르는지 본다(약 10초)."""
import os
import sys

import cv2
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "app", "src", "main")
sys.path.insert(0, os.path.join(ROOT, "python"))
import edit
import scan2svg as S
import sweep

faces = S.load_fonts([os.path.join(ROOT, "assets", "fonts")])
sans = next(f for f in faces if f.family == "Noto Sans KR" and f.weight == 400)
W, H, bad = 1200, 900, 0


def T(text, x, y, size=30.0):
    return dict(type="text", id=text, text=text, x=float(x), y=float(y), size=size, face=sans, bgr=np.zeros(3, np.uint8), wsp=0.0)


def check(name, ok, more=""):
    global bad
    bad += not ok
    print("맞음" if ok else "틀림", name, more if not ok else "")


def scan(items):
    from PIL import Image, ImageDraw, ImageFont
    im = Image.new("L", (W, H), 255)
    d = ImageDraw.Draw(im)
    for e in items:
        x = e["x"]
        for c in e["text"]:
            ft = ImageFont.truetype(sans.path, int(e["size"]), index=getattr(sans, "index", 0) or 0)
            d.text((x, e["y"]), c, font=ft, fill=20, anchor="ls")
            x += ft.getlength(c) + e.get("gap", 0)
    return cv2.GaussianBlur(np.array(im), (3, 3), 0.6)


def reader(truth):
    """자리마다 정답을 돌려주는 가짜 읽기"""
    def f(gray, b, read):
        for (x0, y0, x1, y1), t in truth:
            if b[0] < x0 + 8 and b[2] > x1 - 8 and b[1] < (y0 + y1) / 2 < b[3]:
                return t, 99.8, 0.99
        return "", 0, 0
    return f


base = [T("이 그림은 여름철 하늘의 별자리를 나타낸 것이다.", 60, 60), T("각 별의 이름을 알맞게 쓰시오.", 60, 110)]
true = [T("견우성", 300, 300), T("M57", 700, 300), T("M56", 300, 500), T("M29", 300, 600), dict(T("은하수", 700, 500), gap=16)]
gray = scan(base + true)
sweep._read3 = reader([((300, 275, 380, 303), "견우성"), ((700, 278, 755, 300), "M57,"), ((700, 475, 812, 503), "은 하수")])
wrong = [T("겨으서", 300, 298), T("5", 726, 300), T("M56", 300, 500), T("M29", 300, 600)]
half = lambda a, b: dict(type="path", _bb=(a, 278, b, 300))
E = base + wrong
piece = [dict(type="path", _bb=(x, 476, x + 27, 503)) for x in (700, 743, 787)]
pools = [[], [], [half(701, 725), half(742, 757)], piece]
said = sweep.relabel(E, [], pools, gray, W, H, None)
got = [e["text"] for e in E]
check("'겨으서'를 '견우성'으로", "견우성" in got and "겨으서" not in got, said)
check("조각난 M57을 하나로, 조각은 지운다", "M57" in got and not pools[2], (said, len(pools[2])))
check("벌려 쓴 은하수를 벌린 채로", "은 하 수" in got and not pools[3], (said, len(pools[3])))
check("다른 이름표와 본문은 그대로", got[:2] == [e["text"] for e in base] and "M56" in got and "M29" in got, got)
E = base + [T("견우성", 300, 300), T("3", 100, 700), T("M56", 300, 500)]
sweep._read3 = reader([((0, 0, 1200, 900), "아무말")])
check("맞는 것·홀로 선 숫자는 건드리지 않는다", sweep.relabel(E, [], [[], [], [], []], gray, W, H, None) == [], [e["text"] for e in E])
print("틀린 것", bad)
sys.exit(1 if bad else 0)
