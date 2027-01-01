"""이미 편 쪽(불러온 PDF의 스캔본)에 옆 페이지가 조금 같이 나온 것을 지운다(1063, 사용자: "옆 페이지 같이 나온 것을 못 제거함").
사진으로 찍은 쪽은 종이를 찾을 때 골에서 끊지만(locate.gutter), PDF 쪽은 반듯하다고 보고 그 단계를 건너뛴다.
쪽의 크기는 그대로 두고(필기와 원본 PDF의 자리가 어긋나지 않게) 골 너머만 이 쪽의 바탕색으로 덮고, 골 앞의 그늘을 편다."""
import numpy as np
import cv2

EDGE = 0.2       # 옆 페이지는 쪽 너비의 이만큼까지만(그보다 넓으면 펼친 두 쪽 → 앱이 나눌지 묻는다)


def _track(C):
    """위에서 아래로 가장 뚜렷한 줄(줄마다 한 칸까지만 옆으로)"""
    H, W = C.shape
    back = np.zeros((H, W), np.int8)
    v = C[0].copy()
    for i in range(1, H):
        k = np.stack([np.r_[-1e9, v[:-1]] - 0.3, v, np.r_[v[1:], -1e9] - 0.3])
        j = k.argmax(0)
        back[i] = j - 1
        v = k[j, np.arange(W)] + C[i]
    x = np.zeros(H, int)
    x[-1] = int(v.argmax())
    for i in range(H - 1, 0, -1):
        x[i - 1] = x[i] + back[i, x[i]]
    return x


def _side(lab, rows):
    """오른쪽 끝에서 옆 페이지와의 경계: 줄마다 x(lab의 px) 또는 None. 경계는 쪽의 위부터 아래까지 이어진 색의 꺾임이고, 책이 접히는
    자리라 그 둘레가 어둡다. 쪽 옆의 색 띠(디자인)는 이어지기는 해도 그늘이 없다"""
    H, W = lab.shape[:2]
    d = 3
    G = np.zeros((H, W), np.float32)
    G[:, d:-d] = np.linalg.norm((lab[:, 2 * d:] - lab[:, :-2 * d]) * np.float32([1, 1.3, 1.3]), axis=2)
    x0 = int((1 - EDGE) * W)
    C = np.minimum(1, G[:, x0:W - d] / 10)[rows]
    y = np.flatnonzero(rows)
    x = _track(C) + x0
    p = np.polyfit(y, x, 1)
    for _ in range(8):
        p = np.polyfit(y, x, 1, w=1 / (1 + (np.abs(np.polyval(p, y) - x) / 4) ** 2))
    fit = np.polyval(p, y)
    if abs(p[0]) > 0.06 or fit.max() > W + 2 or fit.min() < x0:
        return None
    at = lambda q: np.clip(np.round(q), 0, W - 1).astype(int)
    near = np.max([G[y, at(fit + o)] for o in range(-4, 5)], axis=0)
    on = near > 4.5
    parts = [float(q.mean()) for q in np.array_split(on, 10)]
    if on.mean() < 0.82 or sorted(parts)[1] < 0.45:
        return None
    L = lab[..., 0]
    room = float(W - 1 - np.median(fit))
    inn = [float(np.median(L[y, at(fit - o)] / np.maximum(20, L[y, at(fit - 40)]))) for o in (4, 8)]
    o_ = min(26, room - 1)
    out = float(np.median(L[y, at(fit + 3)] / np.maximum(20, L[y, at(fit + o_)]))) if o_ > 8 else 1.0
    if min(inn + [out]) > 0.955:                                     # 그늘이 없다
        return None
    o = np.arange(-14, int(min(14, room - 1)) + 1)
    dip = np.array([float(np.median(L[y, at(fit + v)])) for v in o])
    if room > 12 and abs(dip[-1] - dip[0]) < 1.5 and int((dip < max(dip[0], dip[-1]) - 2).sum()) < 9:
        return None                                                  # 양옆이 같은 밝기이고 어두운 데가 좁다: 접힌 그늘이 아니라 쪽에 그은 선(테두리)이다
    return p


def seams(img):
    """골의 자리들: [(왼쪽인가, 줄마다 x(img의 px))]. 펼친 책은 한쪽이지만, 다른 쪽 끝에도 밑에 깔린 장이 실처럼 보이곤 한다"""
    H, W = img.shape[:2]
    h = int(round(800 * H / W))
    w = cv2.resize(img, (800, h), interpolation=cv2.INTER_AREA)
    lab = cv2.GaussianBlur(cv2.cvtColor(w.astype(np.float32) / 255, cv2.COLOR_BGR2LAB), (0, 0), 1.2)
    got = []
    for left in (False, True):
        a = lab[:, ::-1] if left else lab
        e = a[:, int(0.7 * 800):]
        rows = ~((e[..., 0] > 97).mean(1) > 0.985)                   # 스캔 앱이 위아래에 댄 흰 띠는 쪽이 아니다
        k = np.flatnonzero(rows)
        if len(k) < 0.6 * h:
            continue
        rows[:] = False
        rows[k[0] + 3:k[-1] - 2] = True
        p = _side(a, rows)
        if p is None:
            continue
        ys = np.arange(H) * h / H
        x = (np.polyval(p, ys) + 0.5) * W / 800
        x = W - 1 - x if left else x
        got.append((left, x))
    return got


def clean(img):
    """(옆 페이지를 지운 그림, 지운 너비의 몫). 지울 것이 없으면 (img, 0)"""
    w = 0.0
    for left, x in seams(img):
        img, v = _wipe(img, left, x)
        w += v
    return img, w


def _wipe(img, left, x):
    H, W = img.shape[:2]
    a = img[:, ::-1] if left else img
    s = W - 1 - x if left else x                                    # 이제 골은 오른쪽
    n = max(8, int(0.10 * W))
    X = np.arange(W)[None]
    # 골에서 쪽 안으로 들어가며 종이의 밝기: 글자를 지운 바탕을, 골까지의 거리마다 세로로 길게 뭉뚱그려 잰다
    rel = np.clip(np.round(s[:, None] - np.arange(n)[None]), 0, W - 1).astype(int)
    k = max(9, int(0.02 * W)) | 1
    pap = cv2.morphologyEx(a, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8)).astype(np.float32)
    strip = pap[np.arange(H)[:, None], rel]                         # H x n x 3, 0이 골
    L = strip.mean(2)
    ref = np.median(L[:, int(0.8 * n):], axis=1, keepdims=True)
    gain = np.median(L / np.maximum(30, ref), axis=0)                # 거리마다 한 값: 쪽 전체에서 같은 그늘
    gain = np.maximum.accumulate(cv2.GaussianBlur(gain[None], (0, 0), 2)[0])
    gain = np.clip(gain / max(1e-3, gain[-1]), 0.05, 1)
    out = a.astype(np.float32)
    d = s[:, None] - X
    g = np.interp(d, np.arange(n), gain)
    dark = int(np.argmax(gain > 0.8))                                # 너무 어두운 곳은 되살려도 얼룩이다 → 바탕으로 덮는다
    out /= np.where(d >= 0, g, 1)[..., None]
    base = strip[:, int(0.8 * n):].reshape(H, -1, 3)
    bg = np.median(base, axis=1)
    if np.percentile(bg.min(1), 20) < 150 or np.median(bg.std(0)) > 25:   # 쪽 끝까지 사진이나 색이 찬 쪽: 번진 띠를 늘이지 않고 흰 여백으로
        bg = np.full_like(bg, 255)
    bg = cv2.GaussianBlur(bg.astype(np.float32)[:, None, :], (0, 0), sigmaX=0.1, sigmaY=max(1.0, H / 300))
    gone = d < max(2, dark)
    out = np.where(gone[..., None], bg, out)
    out = np.clip(out, 0, 255).astype(np.uint8)
    return (out[:, ::-1].copy() if left else out), float((W - s.mean()) / W)
