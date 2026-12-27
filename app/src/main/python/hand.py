"""손글씨 지우기: 편 스캔에서 손으로 쓴 획(연필·펜·동그라미·밑줄)만 찾아 종이색으로 덮는다.

찾기는 작은 U-Net(ci/hand에서 합성 시험지로 학습, 앱의 ONNX Runtime으로 실행)이 화소마다 '손글씨일 확률'로 한다.
글자만 한 잉크 덩어리는 통째로 정하고(거의 다 손글씨면 지우고 거의 아니면 둔다), 표·그림처럼 큰 덩어리와 겹친 곳은 화소대로 한다.
인쇄 글자가 지워지는 것이 손글씨가 남는 것보다 나쁘므로 애매하면 남긴다."""
import os

import cv2
import numpy as np

MODEL = "hand"
SIDE = 1400       # 모델이 보는 긴 변(학습 때의 A4 한 쪽)
SURE = .6         # 획 하나를 지우려면 넘어야 하는 평균 확률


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
    u = max(bgr.shape[:2]) / SIDE
    n, cc, st, _ = cv2.connectedComponentsWithStats(faint.astype(np.uint8), 8)
    frac = np.bincount(cc.ravel(), weights=(p > .5).ravel(), minlength=n) / np.maximum(1, st[:, cv2.CC_STAT_AREA])
    big = np.maximum(st[:, cv2.CC_STAT_WIDTH], st[:, cv2.CC_STAT_HEIGHT]) > 60 * u   # 표·단 나눔 선·그림: 손글씨가 붙어 있어도 덩어리로는 못 정한다
    # 획: 약한 화소까지 잇되, 확실한 화소가 든 것만
    m, c2 = cv2.connectedComponents(((p > th - .1) & faint).astype(np.uint8), connectivity=8)
    seed = np.bincount(c2.ravel(), weights=((p > th) & faint).ravel(), minlength=m)
    inbig = np.bincount(c2.ravel(), weights=big[cc].ravel(), minlength=m) > 0
    seed = seed >= np.where(inbig, 40, 6) * u * u        # 그림·표 속의 작은 얼룩은 잘못 본 것이 많다
    seed[0] = False
    out = seed[c2]
    # 글자만 한 덩어리는 통째로 정한다. 확률이 아주 낮은 화소는 겹친 인쇄 글자다 → 둔다
    none, whole = (frac < .12) & ~big, (frac >= .6) & ~big
    none[0] = whole[0] = False
    keep = none[cc] | (p <= .1)
    out = (out | whole[cc] & faint) & ~keep
    near = cv2.dilate(out.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    out |= near & faint & ~keep
    # 어중간한 획(평균 .6 아래)은 흐린 인쇄 글자일 때가 많다(진짜 손글씨는 .7 위) → 둔다
    m, c3 = cv2.connectedComponents(out.astype(np.uint8), connectivity=8)
    sure = np.bincount(c3.ravel(), weights=p.ravel(), minlength=m) >= SURE * np.maximum(1, np.bincount(c3.ravel(), minlength=m))
    out &= sure[c3]
    # 지우는 획의 옅은 가장자리(번짐)까지. 인쇄 획은 건드리지 않는다
    r = 2 * int(round(3 * u)) + 1
    fringe = cv2.dilate(out.astype(np.uint8), np.ones((r, r), np.uint8)) > 0
    return out | (fringe & ~(keep & faint)), faint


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


def _by_rows(fill_t, col):
    """옆으로 눕힌 그림에서 얻은 색을 원래 그림의 행 차례로"""
    t = np.zeros(fill_t.shape + (3,), np.float32)
    t[fill_t] = col
    return t.transpose(1, 0, 2)[fill_t.T]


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
    fill, col = _lines(bgr.transpose(1, 0, 2), ink.T, m.T)     # 세로줄(단 나눔·표)도 같은 방법으로
    if fill is not None:
        out[fill.T.nonzero()] = _by_rows(fill, col)
    return out.clip(0, 255).astype(np.uint8), float((m & ink).mean())
