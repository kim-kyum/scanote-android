"""인쇄 탓에 고르지 않은 칠을 고르게(1060, 사용자: "인쇄의 퀄리티 차이로 인해서 명암 차이가 발생한 건지 … 구분할 수 있어야 돼").
같은 인쇄물을 두세 번씩 찍어 견주니 펴고 나서 남은 명암 차이의 6~8할은 사진마다 같은 자리에 되풀이됐다 = 인쇄 탓이고, 그림자는 1% 안팎이었다.
흑백 프린터는 회색을 점(망점)과 얼룩으로 찍는다. 그대로 두면 제목 띠가 '사진'으로 갈려 그 안의 흰 글자를 읽지 못한다.
넓고 네모난 칠에서 천천히 변하는 얼룩과 잔점을 걷어 한 가지 색으로 만든다. 정말 사진이면(색이 여럿이거나 자잘한 것이 많으면) 두지 않는다."""
import cv2
import numpy as np


def plates(img, u):
    """고르게 할 칠들 [(x, y, w, h, 가면, 둘레 중앙값 그림, 색)]"""
    L = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    k = max(5, int(26 * u)) | 1
    s = 0.5
    sm = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    med = cv2.medianBlur(sm, max(3, int(k * s)) | 1)
    ml = cv2.cvtColor(med, cv2.COLOR_BGR2GRAY)
    n, cc, st, _ = cv2.connectedComponentsWithStats((ml < 236).astype(np.uint8), connectivity=4)
    out = []
    for i in range(1, n):
        x, y, w, h, a = (int(v) for v in st[i])
        if min(w, h) < 22 * u * s or a < 0.8 * w * h or a > 0.6 * ml.size:
            continue
        m = cv2.erode((cc[y:y + h, x:x + w] == i).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        q = sm[y:y + h, x:x + w].astype(np.float32)
        if m.sum() < 200:
            continue
        mid = np.median(med[y:y + h, x:x + w][m].astype(np.float32), axis=0)
        fill = (m & (np.abs(q - mid).max(2) < 45)).astype(np.float32)               # 글자를 뺀 칠
        if fill.sum() < 0.5 * m.sum():
            continue
        z = max(2.0, 12 * u * s)
        g = cv2.GaussianBlur(fill, (0, 0), z)
        b = np.stack([cv2.GaussianBlur(q[..., j] * fill, (0, 0), z) for j in range(3)], -1) / np.maximum(g, 1e-3)[..., None]
        b[g < 0.05] = mid
        c = b[m]
        lo, hi = np.percentile(c, 4, axis=0), np.percentile(c, 96, axis=0)
        if float((hi - lo).max()) > 48 or float(np.abs((c - mid) - (c - mid).mean(1, keepdims=True)).mean()) > 5:      # 빛깔이나 밝기가 크게 변하면 사진
            continue
        out.append((x, y, w, h, m, b, mid, s))
    return out


def smooth(img, u):
    """둥근 칠·작은 칠까지: 회색 칠 안의 잔점을 둘레의 가운데 값으로(획과 가장자리는 둔다). 종이는 건드리지 않는다"""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    k = max(5, int(9 * u)) | 1
    ml = cv2.medianBlur(g, k)
    d = cv2.absdiff(g, ml)
    on = cv2.erode((ml < 246).astype(np.uint8), np.ones((3, 3), np.uint8))
    # 글자가 촘촘한 데는 칠이 아니다: 진한 획이 넓이의 5분의 1을 넘으면 뺀다(망점은 그만큼 진하지 않다)
    w = int(24 * u) | 1
    on &= (cv2.blur(((d > 42) | (ml < g.mean() * 0.35)).astype(np.uint8) * 255, (w, w)) < 38).astype(np.uint8)
    on = cv2.morphologyEx(on, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(6 * u) + 1,) * 2))
    n, cc, st, _ = cv2.connectedComponentsWithStats(on, connectivity=8)
    out = None
    for i in range(1, n):
        x, y, w, h, a = (int(v) for v in st[i])
        if a < 260 * u * u:
            continue
        m = cc[y:y + h, x:x + w] == i
        q = cv2.GaussianBlur(d[y:y + h, x:x + w].astype(np.float32), (0, 0), 1.2)
        t = float(np.clip(2.5 * np.median(q[m]) + 3, 7, 18))
        c = img[y:y + h, x:x + w]
        X, Y = max(0, x - k), max(0, y - k)
        med = cv2.medianBlur(img[Y:y + h + k, X:x + w + k], k)[y - Y:y - Y + h, x - X:x - X + w].astype(np.float32)
        v = np.clip((q - t) / t, 0, 1)
        v[~m] = 1
        if out is None:
            out = img.copy()
        out[y:y + h, x:x + w][m] = np.clip(np.round(med + (c - med) * v[..., None]), 0, 255).astype(np.uint8)[m]
    return img if out is None else out


def flat(img, u):
    """(고른 그림, 고친 칠의 수). 고칠 것이 없으면 그림을 그대로 돌려준다"""
    P = plates(img, u)
    img = smooth(img, u)
    if not P:
        return img, 0
    out = img.copy()
    n = 0
    for x, y, w, h, m, med, mid, s in P:
        X, Y, W, H = int(x / s), int(y / s), int(w / s), int(h / s)
        W, H = min(W, img.shape[1] - X), min(H, img.shape[0] - Y)
        a = img[Y:Y + H, X:X + W].astype(np.float32)
        b = cv2.resize(med, (W, H), interpolation=cv2.INTER_LINEAR)
        k = cv2.resize(m.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
        d = a - b
        q = cv2.GaussianBlur(d, (0, 0), 0.9).mean(2)
        t = float(np.clip(2.2 * np.median(np.abs(q[k > 0.5])) + 4, 6, 20))
        v = np.clip((np.abs(q) - t) / (0.7 * t), 0, 1)[..., None]                 # 글자는 두고, 잔점과 얼룩만 지운다
        new = mid + d * v
        out[Y:Y + H, X:X + W] = np.clip(np.round(a + (new - a) * k[..., None]), 0, 255).astype(np.uint8)
        n += 1
    return out, n
