"""축에 잘린 곡선 토막이 곧은 선이 되지 않는지, 진짜 곧은 선은 그대로 곧은지 (1065: 포물선의 왼쪽 가지)"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "app", "src", "main", "python"))
import drawing as D

bad = 0


def check(name, ok, got=""):
    global bad
    bad += not ok
    print("통과" if ok else "실패", name, got if not ok else "")


def far(res, curve):
    """그려 낸 줄들에서 참 곡선까지의 가장 먼 거리(곡선의 점마다)"""
    P = np.vstack([np.stack([np.linspace(a[0], b[0], 40), np.linspace(a[1], b[1], 40)], 1) for r in res for a, b in zip(r["P"][:-1], r["P"][1:])])
    return max(float(np.linalg.norm(P - q, axis=1).min()) for q in curve)


def draw(lines, w=4):
    m = np.zeros((430, 520), np.uint8)
    for L in lines:
        cv2.polylines(m, [np.round(np.asarray(L) * 16).astype(np.int32).reshape(-1, 1, 2)], False, 255, w, cv2.LINE_AA, 4)
    return m > 127


x = np.linspace(-55, 225, 400)
par = np.stack([200 + x, 250 - 0.0165 * x * (x - 170)], 1)        # y = x(x−2) 꼴: 왼쪽 가지의 처진 정도가 3픽셀쯤
axes = [[(40, 250), (480, 250)], [(200, 20), (200, 410)]]
w, res = D.vectorize(draw([par] + axes), 1.0)[:2]
left = par[(x < -6) & (par[:, 1] > 30)]
check("포물선의 왼쪽 가지는 곡선", far(res, left) < 1.3, round(far(res, left), 2))
check("축은 곧은 선", sum(r["line"] and np.ptp(r["P"], 0).max() > 300 for r in res) == 2, [(r["line"], np.ptp(r["P"], 0).tolist()) for r in res])
bow = lambda a, b, h: [np.array(a) + t * (np.array(b) - a) + h * 4 * t * (1 - t) * np.array([0, 1]) for t in np.linspace(0, 1, 60)]
w, res = D.vectorize(draw([bow((60, 60), (440, 200), 1.6), bow((60, 60), (120, 380), 1.0), [(440, 200), (120, 380)]]), 1.0)[:2]
check("휜 종이의 세모는 곧은 선 셋", all(len(r["P"]) <= 4 for r in res), [(r["line"], len(r["P"])) for r in res])
print("모두 통과" if not bad else f"실패 {bad}개")
sys.exit(bad > 0)
