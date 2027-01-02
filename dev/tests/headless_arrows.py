"""화살촉 없는 화살표는 줄표로(tails.arrows, 1066). 진짜 화살표는 그대로 두어야 한다.
실행: python dev/tests/headless_arrows.py"""
import os
import shutil
import sys
import tempfile

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

APP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "app", "src", "main")
APP = os.environ.get("APPMAIN") or APP
sys.path.insert(0, os.environ.get("APPPY") or os.path.join(APP, "python"))
import scan2svg as S  # noqa: E402
import tails  # noqa: E402

D = tempfile.mkdtemp()
W, H, bad = 900, 200, 0
shutil.copy(os.path.join(APP, "assets", "fonts", "Pretendard-Regular.ttf"), D)
TTF = os.path.join(D, "Pretendard-Regular.ttf")
FACE = S.load_fonts([D])[0]
CASES = [("음(−)이면 척력이", "음(→)이면 척력이", False), ("방출—물질", "방출←물질", False),
         ("산화수 −2로 변한다", "산화수 →2로 변한다", False), ("기체 → 액체", "기체 → 액체", True), ("A ← B 과정", "A ← B 과정", True)]
for size in (22, 30, 44):
    for blur in (0.5, 1.4):
        for real, read, keep in CASES:
            im = Image.new("L", (W, H), 246)
            ImageDraw.Draw(im).text((60, 120), real, font=ImageFont.truetype(TTF, size), fill=25, anchor="ls")
            g = cv2.GaussianBlur(np.array(im), (0, 0), blur)
            e = dict(type="text", id=1, text=read, x=60.0, y=120.0, size=float(size), wsp=0.0, face=FACE, bgr=np.zeros(3, np.uint8), score=0.95, lang="ko")
            tails.arrows([e], g, W, H)
            good = (e["text"] == read) if keep else not any(c in e["text"] for c in "←→")
            bad += not good
            print("  통과  " if good else "  실패  ", size, blur, read, "→", e["text"])
print("모두 통과" if not bad else f"{bad}개 실패")
sys.exit(bad > 0)
