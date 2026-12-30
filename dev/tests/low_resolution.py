"""저해상도로 인쇄된 그림은 사진으로 두기(fills.give_up + softness) 시험. 가짜 그림만 쓴다(약 20초).
 1) 옆 글자는 또렷한데 그림만 뭉갬 → 사진   2) 같은 그림이 또렷함 → 그대로   3) 옆 글자까지 흐림(카메라 탓) → 그대로
 4) 흐린 그래프(선뿐) → 그대로   5) 흐려도 읽힌 글이 든 띠 → 그대로"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "app", "src", "main", "python"))
import edit
import fills

W, H = 1000, 1000
BOX = (300, 420, 700, 720)


class Render:                    # 다시 그린 쪽 대신: 그림 자리를 몇 가지 색으로 뭉갠 것
    pic = None

    @staticmethod
    def render(*_):
        return np.dstack([Render.pic, np.full((H, W), 255, np.uint8)])


def page(low, blur=0, graph=False, words=False):
    im = np.full((H, W, 3), 250, np.uint8)
    T = []
    for i in range(12):
        y = 60 + 28 * i if i < 10 else 800 + 28 * i - 280
        cv2.putText(im, "The quick brown fox jumps over", (120, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (20, 20, 20), 2, cv2.LINE_AA)
        T.append(dict(type="text", text="The quick brown fox", size=22, box=(118, y - 20, 560, y + 7)))
    x0, y0, x1, y1 = BOX
    rs = np.random.RandomState(3)
    if graph:
        q = np.full((y1 - y0, x1 - x0, 3), 250, np.uint8)
        cv2.line(q, (20, 280), (380, 280), (30, 30, 30), 3), cv2.line(q, (20, 280), (20, 20), (30, 30, 30), 3), cv2.line(q, (20, 280), (350, 40), (30, 30, 30), 3)
    else:                        # 건물과 하늘 비슷한 결
        q = cv2.resize(rs.randint(40, 215, (30, 40), np.uint8), (x1 - x0, y1 - y0), interpolation=cv2.INTER_NEAREST)
        q = np.dstack([q] * 3)
    if low:
        q = cv2.resize(cv2.resize(q, None, fx=1 / 10, fy=1 / 10, interpolation=cv2.INTER_AREA), (x1 - x0, y1 - y0), interpolation=cv2.INTER_CUBIC)
    im[y0:y1, x0:x1] = q
    if words:
        T.append(dict(type="text", text="제목", size=22, box=(320, 500, 420, 530)))
        T[-1]["text"] = "제목 띠"
    if blur:
        im = cv2.GaussianBlur(im, (0, 0), blur)
    out = im.copy()              # 따라 그린 것: 밝기 셋으로 나누고 조금 어긋남
    z = im[y0:y1, x0:x1].astype(int)
    out[y0:y1, x0:x1] = np.roll(np.clip((z // 90) * 90 + 30, 0, 250), 14, 1).astype(np.uint8)
    Render.pic = out
    return im, T


def run(**k):
    im, T = page(**k)
    old, edit.bbox = edit.bbox, lambda e, *_: e["box"]
    try:
        g = dict(type="group", items=[1] * 5, box=(BOX[0], BOX[1], BOX[2] - 1, BOX[3] - 1))
        return bool(fills.give_up([], [g], [], T, im, 1.0, Render, im))
    finally:
        edit.bbox = old


bad = 0
for name, want, k in (("그림만 저해상도 → 사진", True, dict(low=True)), ("또렷한 그림 → 그대로", False, dict(low=False)),
                      ("쪽이 다 흐림 → 그대로", False, dict(low=False, blur=2.2)), ("흐린 그래프 → 그대로", False, dict(low=True, graph=True)),
                      ("흐려도 읽힌 글이 있음 → 그대로", False, dict(low=True, words=True))):
    got = run(**k)
    bad += got != want
    print("맞음" if got == want else "틀림", name)
sys.exit(bad)
