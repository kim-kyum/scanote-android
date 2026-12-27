"""뒷면 비침 지우기(1053). 비친 글자는 종이보다 6~20만큼만 어둡고 진짜 잉크는 60 넘게 어둡다 → 그 사이로 가른다.
옅어도 남기는 것: 길고 가는 괘선, 넓게 칠한 옅은 칸(표 머리), 색이 뚜렷한 것(형광펜), 진한 잉크에 이어진 것(그림의 옅은 그늘)."""
import cv2
import numpy as np


def drop(flat):
    """돌려주는 값: (그림, 지운 덩어리 수)"""
    H, W = flat.shape[:2]
    ch = flat[::4, ::4].reshape(-1, 3)
    lum = ch.sum(1)
    paper = np.median(ch[lum >= np.percentile(lum, 50)], axis=0)
    if paper.min() < 215:                                   # 색지는 건드리지 않는다
        return flat, 0
    f = cv2.GaussianBlur(flat, (0, 0), 0.8).astype(np.int16)
    dc = np.clip(paper.astype(np.int16) - f, 0, 255)
    d = dc.max(2).astype(np.uint8)
    n, cc, st, _ = cv2.connectedComponentsWithStats((d > 4).astype(np.uint8), 8)
    if n < 2:
        return flat, 0
    idx, v = cc.ravel(), d.ravel()
    a = np.maximum(1, st[:, 4]).astype(np.float64)
    top = np.zeros(n)
    np.maximum.at(top, idx, v)
    sat = np.bincount(idx, (dc.max(2) - dc.min(2)).ravel(), n) / a
    w, h = st[:, 2], st[:, 3]
    L, S = np.maximum(w, h), np.minimum(w, h)
    line = (L > 0.05 * W) & (a / L < 0.004 * W)
    fill = (a > 0.6 * w * h) & (L > 0.1 * W) & (S > 0.01 * W)
    faint = (top < 28) & ~line & ~fill & (sat < 12)
    faint[0] = False
    # 글자 가까이의 작은 점(쌍점·마침표·가운뎃점)은 흐린 사진에서 20쯤까지 옅어진다. 비친 글자는 16 아래 → 더 옅은 것만 지운다
    r_ = max(3, int(0.02 * W))
    near = cv2.dilate((d >= 60).astype(np.uint8), np.ones((max(3, r_ // 2) | 1, 2 * r_ + 1), np.uint8)) > 0
    hit = np.bincount(idx, near.ravel(), n) / a > 0.5
    faint &= ~(hit & (L < 0.009 * W) & (top >= 11))
    word = faint & (top >= 7) & (a > 6) & (S > 0.003 * W)
    if word.sum() < 25:                                     # 몇 점뿐이면 비침이 아니라 종이 결
        return flat, 0
    m = faint[cc]
    m = cv2.dilate(m.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    m &= d < 34
    out = flat.copy()
    out[m] = paper.astype(np.uint8)
    return out, int(word.sum())
