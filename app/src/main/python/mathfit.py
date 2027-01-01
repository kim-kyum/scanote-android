"""긴 한 줄 수식은 글꼴마다 기호 사이 간격이 조금씩 달라 뒤로 갈수록 어긋난다. 맞게 읽고도 겹침이 .4로 나와 버려졌다(1064, =√(a²+b²)(cos α sin θ + …)).
그린 수식을 기호 덩이(위아래로 겹치는 획은 한 덩이: 루트와 그 속, 분수)로 나누고, 왼쪽부터 덩이마다 원본에서 가장 잘 맞는 자리로 조금씩 밀어 다시 견준다."""
import cv2
import numpy as np

import scan2svg as S


def chunks(polys):
    """(가로로 겹치는 획끼리 묶은 덩이들 [[조각 번호…], …] 왼쪽부터, 가로줄들). 루트 지붕·분수선은 글꼴마다 길이가 달라 따로 본다"""
    B = [(float(p[:, 0].min()), float(p[:, 0].max()), float(p[:, 1].min()), float(p[:, 1].max())) for p in polys]
    tall = max(b[3] - b[2] for b in B)
    bars = [i for i, b in enumerate(B) if b[1] - b[0] > 8 * (b[3] - b[2]) and b[1] - b[0] > 0.8 * tall]
    out, hi = [], None
    for a, b, i in sorted((B[i][0], B[i][1], i) for i in range(len(B)) if i not in bars):
        if hi is None or a > hi - 0.15 * (b - a):
            out.append([])
            hi = b
        out[-1].append(i)
        hi = max(hi, b)
    return out, bars


def elastic(polys, s, x, y, ink, u):
    """덩이마다 자리를 맞춘 겹침(0~1)과 가장 안 맞는 덩이의 겹침. 덩이가 적으면 (0, 0)"""
    H, W = ink.shape
    C, bars = chunks(polys)
    if len(C) < 5:
        return 0.0, 0.0
    ys = np.nonzero(ink.any(1))[0]
    h = min(ys[-1] + 1 - ys[0], 46 * u)
    if not bars:                                          # 루트·분수를 빠뜨리고 읽은 것: 원본에는 긴 가로줄이 있는데 그린 것에는 없다
        run = cv2.morphologyEx(ink.astype(np.uint8), cv2.MORPH_OPEN, np.ones((1, max(8, int(0.9 * h))), np.uint8))
        if run.any():
            return 0.0, 0.0
    sig = max(1.2 * u, 0.035 * h)
    k = int(3 * sig) + 1
    B = cv2.GaussianBlur(ink.astype(np.float32), (0, 0), sig)
    reach = int(max(4 * u, 0.3 * h))

    def put(c, dx, dy, v, full=None):
        """덩이 하나를 (dx, dy) 둘레에서 가장 잘 맞는 자리로: (겹침, 무게, 옮긴 x, 옮긴 y)"""
        m = S._math_raster([polys[i] for i in c], s, x + dx, y + dy, W, H)
        yy, xx = np.nonzero(m > 0.05)
        if not len(xx):
            return None
        x0, x1, y0, y1 = max(0, xx.min() - k), min(W, xx.max() + k + 1), max(0, yy.min() - k), min(H, yy.max() + k + 1)
        t = cv2.GaussianBlur(m[y0:y1, x0:x1], (0, 0), sig)
        win = cv2.copyMakeBorder(B, v, v, reach, reach, cv2.BORDER_CONSTANT)[y0:y1 + 2 * v, x0:x1 + 2 * reach]
        r = cv2.matchTemplate(win, t, cv2.TM_CCORR_NORMED)
        q = r - 0.10 * (np.abs(np.arange(r.shape[1]) - reach) / max(1, reach))[None, :]      # 멀수록 조금씩 깎는다(넓은 빈칸을 건너 다른 글자에 붙지 않게)
        j, i = np.unravel_index(int(np.argmax(q)), q.shape)
        ox, oy = int(i) - reach, int(j) - v
        if full is not None:
            a0, a1, b0, b1 = max(0, x0 + ox), min(W, x1 + ox), max(0, y0 + oy), min(H, y1 + oy)
            full[b0:b1, a0:a1] = np.maximum(full[b0:b1, a0:a1], t[b0 - y0 - oy:b1 - y0 - oy, a0 - x0 - ox:a1 - x0 - ox])
        return float(r[j, i]), float((t * t).sum()), ox, oy

    # 루트가 높은 글꼴은 글자 줄이 통째로 아래에 온다 → 먼저 줄의 높이를 정하고, 그다음은 조금만 움직이게
    drift, up = 0.0, []
    for c in C:
        r = put(c, drift, 0, max(2, int(0.2 * h)))
        if r:
            drift += r[2]
            up += [r[3]] * max(1, int(r[1]))
    dy = float(np.median(up)) if up else 0.0
    full, drift, each, at = np.zeros((H, W), np.float32), 0.0, [], []
    for c in C:
        r = put(c, drift, dy, max(2, int(0.07 * h)), full)
        if r:
            drift += r[2]
            each.append(r[:2])
            at.append((min(polys[i][:, 0].min() for i in c), drift))
    for i in bars:                                        # 가로줄은 그 왼쪽 글자를 따라간다
        d_ = [d for a, d in at if a <= polys[i][:, 0].min() + 1]
        put([i], d_[-1] if d_ else 0.0, dy, max(2, int(0.2 * h)), full)
    d = float((full * B).sum() / (np.sqrt((full * full).sum() * (B * B).sum()) + 1e-6))
    big = max(w for _, w in each) if each else 1.0
    return d, min((v for v, w in each if w > 0.12 * big), default=0.0)
