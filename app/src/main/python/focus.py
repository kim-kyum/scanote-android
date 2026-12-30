"""초점이 흐린 곳의 글자를 또렷하게(1056).
가까이서 비스듬히 찍은 종이는 위쪽 몇 줄만 초점을 벗어나, 잉크가 번지며 옅어진다. 색 나누기는 쪽 전체에서 같은 문턱을 쓰므로
그 줄만 획이 끊겨 부서진 조각이 되었다. 쪽 안의 또렷한 글자와 견주어 '옅고, 그리고 번진' 글자만 골라 번짐을 되돌리고 진하기를 맞춘다.
일부러 옅게 쓴 회색 글씨는 가장자리가 또렷하므로 건드리지 않는다."""
import cv2
import numpy as np

STEP = 14   # 타일 하나를 이만큼으로 줄여 잉크의 모양을 본다


def _tiles(a, gh, gw, t):
    return a[:gh * t, :gw * t].reshape(gh, t, gw, t).transpose(0, 2, 1, 3).reshape(gh, gw, -1)


def _pct(a, gh, gw, t, q):
    a = a[:gh * t, :gw * t].reshape(gh, t, gw, t)[:, ::2, :, ::2]      # 하나 걸러 하나씩만 봐도 넉넉하다
    T = a.transpose(0, 2, 1, 3).reshape(gh, gw, -1)
    k = int(q * T.shape[2])
    return np.partition(T, k, 2)[:, :, k]


def measure(flat, u):
    """타일마다 (잉크 진하기, 가장자리의 또렷함, 검은 글자가 든 타일인가, 종이 밝기, 타일 크기)"""
    g = cv2.cvtColor(flat, cv2.COLOR_BGR2GRAY)
    H, W = g.shape
    t = max(8, int(28 * u))
    gh, gw = H // t, W // t
    P = float(np.percentile(g[::4, ::4], 90))
    f = g.astype(np.float32)
    pk = _pct(np.clip(P - f, 0, None), gh, gw, t, 0.97)
    G = cv2.magnitude(cv2.Sobel(f, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(f, cv2.CV_32F, 0, 1, ksize=3)) / 8
    r = _pct(G, gh, gw, t, 0.97) / np.maximum(pk, 1)
    # 글자 타일: 잉크가 듬성듬성하고 종이가 보이며 색이 없다(그림자·사진·색 띠를 뺀다)
    lab = cv2.cvtColor(cv2.resize(flat[:gh * t, :gw * t], (gw * STEP, gh * STEP), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2LAB).astype(np.float32)
    td = _tiles((np.percentile(lab[..., 0], 90) - lab[..., 0]) * (100 / 255), gh, gw, STEP)
    ch = _tiles(np.hypot(lab[..., 1] - np.median(lab[..., 1]), lab[..., 2] - np.median(lab[..., 2])), gh, gw, STEP)
    n = td.shape[2]
    td, ch = np.sort(td, 2), np.partition(ch, int(0.95 * n), 2)[:, :, int(0.95 * n)]
    mx, lo = td[:, :, int(0.95 * n)], td[:, :, int(0.1 * n)]
    text = (pk > 24) & ((td > 0.5 * mx[..., None]).mean(2) < 0.45) & (lo < 0.35 * mx) & (ch < 9)
    solid = (pk > 24) & (td[:, :, n // 2] > 25)      # 책상·사진·색 띠
    return pk, r, text, solid, P, t


def sharpen(flat, u, least=100):
    """→ (그림, 고친 타일 수). 흐린 글자가 넓게(타일 least개 넘게) 이어진 곳이 없으면 받은 그림을 그대로 돌려준다."""
    pk, r, text, solid, P, t = measure(flat, u)
    if text.sum() < 40:
        return flat, 0
    D = float(np.percentile(pk[text], 75))
    r0 = float(np.median(r[text & (pk > 0.7 * D)]))
    w = cv2.GaussianBlur(text.astype(np.float32), (0, 0), 2.0)
    sm = lambda a: cv2.GaussianBlur(np.where(text, a, 0).astype(np.float32), (0, 0), 2.0) / np.maximum(w, 1e-3)
    L, R = sm(pk), sm(r)
    hit = text & (L < 0.65 * D) & (R < 0.88 * r0)
    n, lb = cv2.connectedComponents(cv2.dilate(hit.astype(np.uint8), np.ones((3, 3), np.uint8)), connectivity=8)
    keep = np.zeros(hit.shape, np.uint8)
    for i in range(1, n):
        h = hit & (lb == i)
        # 흐린 글자는 옅어져도 또렷한 글자의 절반쯤은 남는다. 훨씬 옅은 타일이 많으면 원래 옅은 무늬(벌집·모눈)다: 진하게 하면 그림이 망가진다
        if h.sum() >= least and (pk[h] < 0.32 * D).mean() < 0.33:
            keep[lb == i] = 1
    if not keep.any():
        return flat, 0
    # 고칠 곳은 또렷한 글자 쪽으로 서서히 옅어지게 한다(한 줄 안에서 굵기가 뚝 바뀌지 않게)
    M = np.clip(1.6 * cv2.GaussianBlur(cv2.dilate(keep, np.ones((5, 5), np.uint8)).astype(np.float32), (0, 0), 1.5), 0, 1)
    M *= np.clip((0.95 * D - L) / (0.25 * D), 0, 1)
    M[solid] = 0
    ys, xs = np.nonzero(M > 0.02)
    H, W = flat.shape[:2]
    y0, y1, x0, x1 = max(0, (ys.min() - 1) * t), min(H, (ys.max() + 2) * t), max(0, (xs.min() - 1) * t), min(W, (xs.max() + 2) * t)
    up = lambda a: cv2.resize(cv2.copyMakeBorder(a.astype(np.float32), 0, 1, 0, 1, cv2.BORDER_REPLICATE), ((a.shape[1] + 1) * t, (a.shape[0] + 1) * t),
                              interpolation=cv2.INTER_LINEAR)[y0:y1, x0:x1]
    part = flat[y0:y1, x0:x1]
    d = np.clip(P - cv2.cvtColor(part, cv2.COLOR_BGR2GRAY).astype(np.float32), 0, None) + 0.5
    x, s = d.copy(), (0, 0)
    for _ in range(9):      # 번짐 되돌리기(리처드슨-루시): 잉크는 0보다 작을 수 없어 글자 둘레에 흰 테가 생기지 않는다
        x *= cv2.GaussianBlur(d / np.maximum(cv2.GaussianBlur(x, s, 1.6 * u), 0.5), s, 1.6 * u)
    x -= 0.5
    d -= 0.5
    # 되돌린 잉크의 진하기를 다시 재서 또렷한 글자만큼으로
    full = np.zeros((H, W), np.float32)
    full[y0:y1, x0:x1] = x
    gh, gw = pk.shape
    q = sm(_pct(full, gh, gw, t, 0.97))
    k = up(np.clip(0.95 * D / np.maximum(q, 1), 1, 5))
    m = up(M) * np.clip((d - 3) / 8, 0, 1)
    new = D * np.clip((x * k / D - 0.12) / 0.55, 0, 1) ** 0.9     # 가운데 톤을 진하게: 얇은 가로획이 색을 나눌 때 끊기지 않는다
    out = flat.copy()
    out[y0:y1, x0:x1] = np.clip(part.astype(np.float32) - (m * (new - d))[..., None], 0, 255).astype(np.uint8)
    return out, int(keep.sum())
