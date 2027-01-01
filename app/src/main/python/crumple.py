"""휘고 구겨진 종이: 펴기 모델 UVDoc(Apache-2.0, PaddlePaddle/UVDoc_onnx)이 짐작하는 격자, 글줄이 얼마나 휘었는지 재기, 구김 그늘 지우기.
종이를 찾아 펴는 일은 locate.py, 글줄로 마무리하는 일은 relief.py."""
import os

import cv2
import numpy as np

MODEL, OUT = "unwarp", "Add.83"
SIZE = (488, 712)


def available(model_dir):
    return bool(model_dir) and os.path.exists(os.path.join(str(model_dir), MODEL + ".onnx"))


def grid(runner, page):
    """쪽 그림 → 2x45x31 격자(-1..1): 편 쪽의 자리마다 원래 그림의 어디를 볼지"""
    x = cv2.resize(page, SIZE, interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    g = runner.run(MODEL, {"image": np.ascontiguousarray(x.transpose(2, 0, 1)[None])}, [OUT])[OUT]
    return np.asarray(g, np.float32).reshape(2, 45, 31)


def warp(page, g, size=None):
    h, w = page.shape[:2]
    W, H = size or (w, h)
    mx = (cv2.resize(g[0], (W, H), interpolation=cv2.INTER_LINEAR) + 1) / 2 * (w - 1)
    my = (cv2.resize(g[1], (W, H), interpolation=cv2.INTER_LINEAR) + 1) / 2 * (h - 1)
    return cv2.remap(page, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def waviness(page, segments, light):
    """글줄이 곧은 가로줄에서 벗어난 정도(줄 길이의 %, 긴 줄에 무게). 줄이 적으면 None"""
    W, o = page.shape[1], []
    for t in segments(light(page), side=1400, tracks=True)[0]:
        t = np.asarray(t, np.float64)
        L = float(np.ptp(t[:, 0]))
        if L < 0.12 * W:
            continue
        o.append((float(np.polyfit(t[:, 0], t[:, 1], 1)[0]), t, L))
    if len(o) < 5:
        return None
    tilt = float(np.median([a for a, _, _ in o]))          # 쪽 전체의 기울기는 나중에 바로잡는다
    v = sorted((float(np.ptp(np.percentile(t[:, 1] - tilt * t[:, 0], (5, 95)))) / L, L) for _, t, L in o)
    c = np.cumsum([b for _, b in v])
    return 100 * v[int(np.searchsorted(c, c[-1] * 0.6))][0]


def _paper_light(img, k):
    """글자를 메운 종이의 밝기(구김 그늘의 뚜렷한 모서리는 그대로 남는다)"""
    return cv2.medianBlur(cv2.morphologyEx(img, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))), 5)


def _fills(L, c, k):
    """색칠한 면·사진(그늘이 아닌 것): 색이 있거나 아주 어둡거나, 네모나고 고른 회색"""
    keep = cv2.morphologyEx(((c > 40) | (L < 70)).astype(np.uint8), cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    n, cc, st, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx((L < 246).astype(np.uint8), cv2.MORPH_OPEN, np.ones((k, k), np.uint8)), 8)
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if a > 0.85 * w * h and min(w, h) > 1.5 * k:
            m = cv2.erode((cc[y:y + h, x:x + w] == i).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            if m.any() and np.ptp(np.percentile(L[y:y + h, x:x + w][m], (10, 90))) < 7:
                keep[y:y + h, x:x + w][cc[y:y + h, x:x + w] == i] = 1
    return keep


def photos(b):
    """쪽에 실린 사진·그림의 자리(b: 글자를 메운 밝기, 너비 800쯤). 구김 그늘은 옅고 색이 없지만 사진에는 아주 어둡거나 색이 있는 데가 섞여 있다.
    사진의 나무·벽을 그늘로 보고 밝혀서 하얀 얼룩이 졌다(1064 사용자: "원본을 피기만 해서 넣어야 하는데 색이 이상하게")"""
    f = b.astype(np.float32)
    L, c = f.mean(2), f.max(2) - f.min(2)
    deep = cv2.morphologyEx(((L < 150) | (c > 45)).astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    e = 24
    near = cv2.copyMakeBorder(deep, e, e, e, e, cv2.BORDER_CONSTANT)                  # 진한 데끼리 이어 덩어리로(사이의 하늘·창까지)
    near = cv2.morphologyEx(near, cv2.MORPH_CLOSE, np.ones((21, 21), np.uint8))[e:-e, e:-e]
    near = cv2.morphologyEx(near, cv2.MORPH_OPEN, np.ones((15, 15), np.uint8))         # 이어진 그늘 줄기·제목 띠는 뗀다
    grey = cv2.morphologyEx(((L < 238) | (c > 20)).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    out = np.zeros(L.shape, np.uint8)
    n, cc, st, _ = cv2.connectedComponentsWithStats(near, connectivity=4)
    for i in range(1, n):
        x, y, w, h, a = (int(v) for v in st[i])
        if min(w, h) < 30:
            continue
        g = max(cv2.findContours((cc == i).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], key=cv2.contourArea)
        (cx, cy), (rw, rh), t = cv2.minAreaRect(g)
        m = np.zeros(L.shape, np.uint8)
        if a > 0.5 * max(1.0, rw * rh):                                                # 네모난(둥근) 사진: 그 네모를 조금 넓혀, 회색으로 이어진 데까지
            cv2.fillPoly(m, [cv2.boxPoints(((cx, cy), (rw + 14, rh + 14), t)).astype(np.int32)], 1)
            m &= grey
        cv2.drawContours(m, [g], -1, 1, cv2.FILLED)
        cv2.drawContours(m, cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], -1, 1, cv2.FILLED)      # 속의 밝은 데까지
        out |= m
    return out


def score(flat):
    """구김 그늘이 덮은 몫(0..1)"""
    s = 800.0 / flat.shape[1]
    b = _paper_light(cv2.resize(flat, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), 17).astype(np.float32)
    L, c = b.mean(2), b.max(2) - b.min(2)
    m = (L < 242) & (L > 110) & (c < 26) & (cv2.dilate(_fills(L, c, 15) | photos(b), np.ones((9, 9), np.uint8)) == 0)
    e = int(0.04 * L.shape[1])
    return float(m[e:-e, e:-e].mean())


def creases(flat):
    """가로·세로가 아닌 빗금 그늘(구김)이 있는 칸의 몫. 회색 제목 띠·표 머리 같은 색칠은 모서리가 가로·세로라 거의 안 걸린다"""
    s = 800.0 / flat.shape[1]
    b = _paper_light(cv2.resize(flat, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), 17).astype(np.float32)
    L, c = cv2.GaussianBlur(b.mean(2), (0, 0), 1.5), b.max(2) - b.min(2)
    gx, gy = cv2.Sobel(L, 5, 1, 0) / 8, cv2.Sobel(L, 5, 0, 1) / 8
    m, a = np.hypot(gx, gy), np.degrees(np.arctan2(np.abs(gy), np.abs(gx)))
    ok = (m > 1.2) & (m < 12) & (a > 12) & (a < 78) & (c < 30) & (L > 120) & (cv2.dilate(photos(b), np.ones((13, 13), np.uint8)) == 0)
    ok[:32] = ok[-32:] = False
    ok[:, :32] = ok[:, -32:] = False
    return float((cv2.resize(ok.astype(np.float32), (10, 14), interpolation=cv2.INTER_AREA) > 0.04).mean())


def relight(flat):
    """그늘을 지운다: 자리마다 글자를 메운 밝기로 나누고, 종이에 가까운 값은 종이로"""
    h, w = flat.shape[:2]
    k = int(round(w / 1700.0 * 31)) | 1
    b = _paper_light(flat, k)
    s = 0.5
    bs = cv2.resize(b, None, fx=s, fy=s, interpolation=cv2.INTER_AREA).astype(np.float32)
    keep = _fills(bs.mean(2), bs.max(2) - bs.min(2), max(5, k // 2))
    z = 800.0 / bs.shape[1]
    pic = photos(cv2.resize(bs, None, fx=z, fy=z, interpolation=cv2.INTER_AREA))
    keep |= cv2.resize(cv2.dilate(pic, np.ones((5, 5), np.uint8)), (bs.shape[1], bs.shape[0]), interpolation=cv2.INTER_NEAREST)
    a = cv2.GaussianBlur(cv2.dilate(keep, np.ones((5, 5), np.uint8)).astype(np.float32), (0, 0), 3)
    # 그늘이 없는 데는 건드리지 않는다: 흐리고 옅은 글자가 종이로 여겨져 끊겼다(1064 신문)
    wide = cv2.morphologyEx(cv2.resize(flat, (bs.shape[1], bs.shape[0]), interpolation=cv2.INTER_AREA), cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))      # 글줄 사이의 흰 데까지 보는 넓은 창
    lit = cv2.blur((cv2.erode(wide.min(2), np.ones((9, 9), np.uint8)) > 251).astype(np.float32), (9, 9))
    a = cv2.resize(np.maximum(a, lit), (w, h))[..., None]
    r = flat.astype(np.float32) / np.maximum(b.astype(np.float32), 1.0)
    t = np.clip((r.min(2) - 0.74) / 0.17, 0, 1)
    t = (t * t * (3 - 2 * t))[..., None]
    r = r * (1 - t) + t
    return np.clip(255 * r * (1 - a) + flat * a, 0, 255).astype(np.uint8)
