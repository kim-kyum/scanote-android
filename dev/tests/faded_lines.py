"""흐려서 옅게 잡힌 줄의 색 맞추기(ranked.faded) 시험. 가짜 그림만 쓴다.
 1) 같은 진하기로 찍혔는데 회색으로 잡힌 줄 → 나란한 줄의 색으로  2) 스캔에서도 뚜렷이 옅은 줄 → 그대로  3) 색이 있는 글 → 그대로"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "app", "src", "main", "python"))
import edit
import ranked

W, H, SIZE = 900, 600, 30


def page(rows):
    """rows: [(스캔의 진하기, 잡힌 색)] → (스캔 그림, 글 요소들). 글 자리는 edit.bbox 대신 정한 칸을 쓴다"""
    im, T = np.full((H, W, 3), 250, np.uint8), []
    for i, (ink, col) in enumerate(rows):
        y = 80 + 60 * i
        cv2.putText(im, "Sample line", (100, y), cv2.FONT_HERSHEY_SIMPLEX, 1.0, ink, 2, cv2.LINE_AA)
        T.append({"type": "text", "text": "Sample line", "x": 100, "y": y, "size": SIZE, "bgr": np.array(col, np.uint8), "box": (98, y - 26, 300, y + 8)})
    return im, T


def run(rows):
    im, T = page(rows)
    old, edit.bbox = edit.bbox, lambda e, W, H: e["box"]
    try:
        n = ranked.faded(T, im, 1.0, W, H)
    finally:
        edit.bbox = old
    return n, [tuple(int(v) for v in e["bgr"]) for e in T]


K, G = (0, 0, 0), (175, 173, 171)
bad = 0
for name, rows, want in (
        ("같은 진하기인데 회색으로 잡힘", [((120,) * 3, K), ((125,) * 3, G), ((118,) * 3, K)], [K, K, K]),
        ("스캔에서도 옅은 줄은 그대로", [((20,) * 3, K), ((180,) * 3, G), ((20,) * 3, K)], [K, G, K]),
        ("색이 있는 글은 그대로", [((20,) * 3, K), ((40, 40, 200), (40, 40, 200)), ((20,) * 3, K)], [K, (40, 40, 200), K])):
    n, got = run(rows)
    ok = got == want
    bad += not ok
    print("맞음" if ok else "틀림", name, n, got if not ok else "")
sys.exit(bad)
