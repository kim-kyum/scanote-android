"""꾸민 쪽(색 바탕·사진 위의 글)을 바탕 그림과 글로 나누기(backdrop) 시험. 가짜 쪽을 그려서 본다(약 15초)."""
import os
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "app", "src", "main")
sys.path.insert(0, os.path.join(ROOT, "python"))
import backdrop
import scan2svg as S

F = S.load_fonts([os.path.join(ROOT, "assets", "fonts")])
ko = next(f for f in F if f.label == "HCR Batang Regular")
bad, W, H = 0, 1654, 2339


def check(name, ok, more=""):
    global bad
    bad += not ok
    print("맞음" if ok else "틀림", name, more if not ok else "")


def photo(h, w, seed=3):
    r = np.random.default_rng(seed)
    z = cv2.resize(r.integers(0, 255, (9, 9, 3), np.uint8), (w, h), interpolation=cv2.INTER_CUBIC).astype(np.float32) * 0.55
    return np.clip(z + cv2.resize(r.normal(0, 30, (h // 6, w // 6)).astype(np.float32), (w, h))[..., None], 0, 255).astype(np.uint8)


def write(a, rows, size=34, ink=(40, 60, 30)):
    im = Image.fromarray(a[..., ::-1])
    for x, y, t in rows:
        ImageDraw.Draw(im).text((x, y), t, fill=ink[::-1], font=ko.pil(size), anchor="ls")
    return np.asarray(im)[..., ::-1].copy()


a = np.full((H, W, 3), (120, 235, 255), np.uint8)                  # 노란 머리말, 아래 반은 사진
a[1400:] = photo(H - 1400, W)
clean = a.copy()
T = [(200, 300 + 60 * k, "수학을 공부하는 이유는 바르게 생각하기 위해서입니다") for k in range(5)]
a = write(a, T)
u = W / 1654
b = backdrop.find(a, u)
check("꾸민 쪽을 알아본다", b is not None and b.at.mean() > 0.95)
check("노란 바탕 위의 글줄 다섯", b is not None and len(b.lines) == 5, b and b.lines)
p = b.paper(a)
check("글은 흰 종이 위로", p[200, 1500].min() > 250 and p[1900, 800].min() > 250 and (p[250:560, 200:1100].min(2) < 120).mean() > 0.02)
x, y, im = b.picture(b.lines)
d = np.abs(im[200:600].astype(int) - clean[y + 200:y + 600, x:x + im.shape[1]]).max(2)
check("글자로 바꾼 자리는 바탕색으로 메운다", (d > 12).mean() < 0.002, (d > 12).mean())
x, y, im = b.picture([])
check("못 바꾼 줄은 그림에 남는다", (np.abs(im[200:600].astype(int) - clean[y + 200:y + 600, x:x + im.shape[1]]).max(2) > 60).mean() > 0.01)

box = lambda e: e["b"]
q = b.lines
texts = [dict(type="text", b=q[0], bgr=np.zeros(3, np.uint8))]
junk = [dict(b=q[1], bgr=np.zeros(3, np.uint8)), dict(b=(0, 2000, 50, 2050), bgr=None)]
done = backdrop.settle(b, list(texts), [texts, junk], box)
q2 = q[0]
extra = [dict(type="line", b=(q2[0] + 40, q2[1] + 5, q2[0] + 60, q2[3] - 5)), dict(type="path", b=(q2[2] - 6, q2[1] + 2, q2[2], q2[3])), dict(type="image", b=(300, 1000, 500, 1040))]
t2 = [dict(type="text", b=(q2[0], q2[1], q2[2] - 30, q2[3]), bgr=np.zeros(3, np.uint8))]
backdrop.settle(b, t2, [t2, extra], box)
q3 = q[1]
t3 = [dict(type="text", b=(q3[0] + 90, q3[1], q3[2], q3[3]), bgr=np.zeros(3, np.uint8))]
check("줄 앞의 낱말이 빠진 줄은 그림에 그대로 둔다", backdrop.settle(b, t3, [t3], box) == [] and not t3)
check("글 위의 획 조각·흰 네모는 지우고, 글이 빠진 자리의 조각은 남긴다", [e["type"] for e in extra] == ["path"], extra)
check("글이 놓인 줄만 지운다", done == [q[0]] and len(texts) == 1, done)
check("안 놓인 줄의 조각, 바탕 그림에 이미 있는 것은 버린다", not junk)
check("글자색은 바탕을 나누기 전의 것", np.abs(texts[0]["bgr"].astype(int) - (40, 60, 30)).max() < 14, texts[0]["bgr"])

w = write(np.full((H, W, 3), 252, np.uint8), T)
check("보통 흰 쪽은 그대로", backdrop.find(w, u) is None)
w[800:1100, 200:1400] = (210, 245, 255)
check("한 색으로 칠한 글상자도 그대로", backdrop.find(write(w, [(260, 950, "연노랑 글상자 안의 글입니다")]), u) is None)
w[1200:1800, 300:1300] = photo(600, 1000)
check("흰 쪽의 네모난 사진도 그대로", backdrop.find(w, u) is None)

z = S.light_flat(a)
check("노란 바탕을 하얗게 날리지 않는다", np.abs(z[100, 100].astype(int) - a[100, 100]).max() < 6)
sys.exit(bad)
