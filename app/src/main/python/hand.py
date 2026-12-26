"""손글씨 지우기: 편 스캔에서 손으로 쓴 획(연필·펜·동그라미·밑줄)만 찾아 종이색으로 덮는다.

찾기는 작은 U-Net(ci/hand에서 합성 시험지로 학습, 앱의 ONNX Runtime으로 실행)이 화소마다 '손글씨일 확률'로 한다.
지우기는 화소가 아니라 잉크 덩어리로 정한다: 거의 다 손글씨인 덩어리는 통째로, 거의 아닌 덩어리는 그대로, 인쇄 선과 이어진 것만 화소대로.
인쇄 글자가 지워지는 것이 손글씨가 남는 것보다 나쁘므로 애매하면 남긴다."""
import os

import cv2
import numpy as np

MODEL = "hand"
SIDE = 1400       # 모델이 보는 긴 변(학습 때의 A4 한 쪽)


def available(model_dir):
    return bool(model_dir) and os.path.exists(os.path.join(str(model_dir), MODEL + ".onnx"))


def find(runner, bgr):
    """손글씨 확률 0..1 (그림과 같은 크기)"""
    h, w = bgr.shape[:2]
    k = SIDE / max(h, w)
    im = cv2.resize(bgr, None, fx=k, fy=k, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)
    a, b = im.shape[:2]
    H, W = -(-a // 32) * 32, -(-b // 32) * 32
    x = cv2.copyMakeBorder(im, 0, H - a, 0, W - b, cv2.BORDER_REPLICATE)[..., ::-1].astype(np.float32) / 255
    y = runner.run(MODEL, {"x": np.ascontiguousarray(x.transpose(2, 0, 1)[None])}, ["y"])["y"][0, 0][:a, :b]
    return cv2.resize(y, (w, h), interpolation=cv2.INTER_LINEAR)


def _paper(bgr, ink):
    """잉크를 뺀 종이색을 자리마다(그늘·색 바탕을 따라간다)"""
    k = 8
    keep = (~cv2.dilate(ink.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)).astype(np.float32)
    s = (max(1, bgr.shape[1] // k), max(1, bgr.shape[0] // k))
    num = cv2.resize(bgr.astype(np.float32) * keep[..., None], s, interpolation=cv2.INTER_AREA)
    den = cv2.resize(keep, s, interpolation=cv2.INTER_AREA)
    out = np.zeros_like(num)
    got = np.zeros_like(den)
    for sg in (1.5, 5, 20, 80):   # 가까운 종이부터, 없으면 더 멀리서
        n, d = cv2.GaussianBlur(num, (0, 0), sg), cv2.GaussianBlur(den, (0, 0), sg)
        m = (got == 0) & (d > .05)
        out[m] = n[m] / d[m][:, None]
        got[m] = 1
    if (got == 0).any():
        out[got == 0] = np.median(bgr.reshape(-1, 3), 0)
    return cv2.resize(out, (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_LINEAR)


def erase_mask(bgr, p, th=.5):
    """지울 화소. p: find()의 확률"""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    bg = cv2.medianBlur(cv2.resize(cv2.dilate(gray, np.ones((9, 9), np.uint8)), None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA), 21)
    bg = cv2.resize(bg, (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    bl = cv2.GaussianBlur(cv2.resize(lab, None, fx=.125, fy=.125, interpolation=cv2.INTER_AREA), (0, 0), 6)
    bl = cv2.resize(bl, (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_LINEAR)
    faint = (gray < bg - 14) | (np.abs(lab[..., 1:] - bl[..., 1:]).max(-1) > 9)   # 종이보다 조금이라도 진하거나 색이 있는 곳
    n, cc, st, _ = cv2.connectedComponentsWithStats(faint.astype(np.uint8), 8)
    hot = p > th
    area = st[:, cv2.CC_STAT_AREA].astype(np.float64)
    frac = np.bincount(cc.ravel(), weights=hot.ravel(), minlength=n) / np.maximum(1, area)
    whole, none = frac >= .6, frac < .12
    whole[0], none[0] = False, True
    out = hot & faint & ~none[cc]
    # 거의 다 손글씨인 덩어리의 남은 자투리: 찾은 획 바로 옆이거나 작은 조각이면 함께. 크게 남는 것은 맞닿은 인쇄 글자·밑줄이다 → 둔다
    u = max(bgr.shape[:2]) / SIDE
    rest = whole[cc] & faint & ~out
    near = cv2.dilate(out.astype(np.uint8), np.ones((2 * int(round(1.5 * u)) + 1,) * 2, np.uint8)) > 0
    out |= rest & near
    rest &= ~near
    n2, c2, s2, _ = cv2.connectedComponentsWithStats(rest.astype(np.uint8), 8)
    small = s2[:, cv2.CC_STAT_AREA] < 40 * u * u
    small[0] = False
    out |= small[c2]
    # 지우는 획의 옅은 가장자리(번짐)까지. 이어진 인쇄 획은 확률이 낮아 남는다
    fringe = cv2.dilate(out.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    keep = none[cc] & faint
    return out | (fringe & ~keep & ((p > .15) | ~faint)), faint


def _lines(bgr, faint, m):
    """손글씨가 지나간 가로줄(밑줄·표 선)의 끊긴 자리: (되살릴 화소, 그 자리의 색). 줄이 양옆에 남아 있고 원본에도 잉크가 있던 곳만"""
    u = max(bgr.shape[:2]) / SIDE
    kept = (faint & ~m).astype(np.uint8)
    tall = cv2.morphologyEx(kept, cv2.MORPH_OPEN, np.ones((int(6 * u) + 1, 1), np.uint8))
    seg = cv2.morphologyEx(kept & ~tall, cv2.MORPH_OPEN, np.ones((1, int(14 * u)), np.uint8))
    if not seg.any():
        return None, None
    L = int(90 * u)
    pad = cv2.copyMakeBorder(seg, 2, 2, L, L, cv2.BORDER_CONSTANT)
    thick = cv2.dilate(pad, np.ones((3, 1), np.uint8))          # 조금 기운 줄도 이어지게
    full = cv2.morphologyEx(thick, cv2.MORPH_CLOSE, np.ones((1, L), np.uint8))[2:-2, L:-L]
    fill = (full > 0) & m & faint
    if not fill.any():
        return None, None
    num = cv2.blur(bgr.astype(np.float32) * seg[..., None], (2 * L + 1, 7))
    den = cv2.blur(seg.astype(np.float32), (2 * L + 1, 7))
    fill &= den > 1e-6
    return fill, num[fill] / den[fill][:, None]


def clean(runner, bgr, th=.5):
    """(손글씨를 지운 그림, 지운 잉크가 쪽에서 차지하는 비율)"""
    p = find(runner, bgr)
    m, ink = erase_mask(bgr, p, th)
    if not m.any():
        return bgr, 0.0
    a = cv2.GaussianBlur(m.astype(np.float32), (0, 0), .8)
    a = np.maximum(a, m)[..., None]
    out = bgr * (1 - a) + _paper(bgr, ink | m) * a
    fill, col = _lines(bgr, ink, m)
    if fill is not None:
        out[fill] = col
    return out.clip(0, 255).astype(np.uint8), float((m & ink).mean())
