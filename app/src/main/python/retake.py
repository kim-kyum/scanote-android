"""흐리거나 잘못 읽힌 곳만 가까이서 다시 찍은 사진을 쪽에 갈아 끼운다(1061, 사용자: "다시 찍을 부분을 상자로 선택하고, 가까이서 더 높은 화질로 찍을 수 있게").
1) 상자 안의 무늬(글자)로 자리를 맞춘다: 특징점 → 원근 변환. 흐려서 특징점이 모자라면 뭉갠 그림끼리 크기를 바꿔 가며 견준다
2) 남은 어긋남은 칸마다 재되 매끈한 2차 곡면으로만 편다(새 사진이 더 반듯하므로 그 모양을 따른다)
3) 이음매는 글자를 지나지 않는 빈 곳에 둔다"""
import json
import os

import cv2
import numpy as np

LIST = "retake.json"


def _ink(img, s):
    """글자만 남긴 그림: 넓은 밝기는 빼고 s만큼 뭉갠다"""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    return cv2.GaussianBlur(g, (0, 0), s) - cv2.GaussianBlur(g, (0, 0), 14 * max(1.0, s))


def _same(a, b, s):
    """같은 글인가: 줄의 배치(가로줄 평균)는 빼고, 자리마다 글자 무늬가 닮았는지 칸별로 재서 그 가운데값. 줄 간격만 같은 딴 글은 0에 가깝다"""
    T = int(max(48, 14 * s))
    a, b = (v - cv2.blur(v, (6 * T + 1, 1)) for v in (a, b))
    q = [_ncc(a[y:y + T, x:x + 2 * T], b[y:y + T, x:x + 2 * T]) for y in range(0, a.shape[0] - T + 1, T) for x in range(0, a.shape[1] - 2 * T + 1, 2 * T)
         if a[y:y + T, x:x + 2 * T].std() > 0.5 * a.std()]
    return float(np.median(q)) if q else 0.0


def _u8(a):
    return np.uint8(np.clip(128 + a * 40 / (a.std() + 1e-3), 0, 255))


def _ncc(a, b):
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-6))


def _points(R, P):
    """특징점으로 맞춘 원근 변환(P 자리 → R 자리)과 맞은 점의 수"""
    if not hasattr(cv2, "SIFT_create"):
        return None, 0
    f = cv2.SIFT_create(6000, contrastThreshold=0.01)
    ka, da = f.detectAndCompute(R, None)
    kb, db = f.detectAndCompute(P, None)
    if da is None or db is None or len(ka) < 20 or len(kb) < 20:
        return None, 0
    m = cv2.BFMatcher().knnMatch(db, da, k=2)
    m = [q[0] for q in m if len(q) == 2 and q[0].distance < 0.8 * q[1].distance]
    if len(m) < 12:
        return None, 0
    s, d = np.float32([kb[q.queryIdx].pt for q in m]), np.float32([ka[q.trainIdx].pt for q in m])
    H, inl = cv2.findHomography(s, d, cv2.RANSAC, 4.0, maxIters=5000)
    return (H, int(inl.sum())) if H is not None else (None, 0)


def _layout(R, P):
    """뭉갠 글 배치만으로: 크기와 작은 기울기를 바꿔 가며 가장 닮은 자리"""
    k = 420.0 / max(R.shape)
    r = cv2.resize(R, None, fx=k, fy=k, interpolation=cv2.INTER_AREA).astype(np.float32) - 128
    best = (0.0, None)
    ph, pw = P.shape
    c = 0.12
    core = P[int(c * ph):int((1 - c) * ph), int(c * pw):int((1 - c) * pw)].astype(np.float32) - 128
    for ang in (0, -3, 3, -6, 6):
        q = core if not ang else cv2.warpAffine(core, cv2.getRotationMatrix2D((core.shape[1] / 2, core.shape[0] / 2), ang, 1), core.shape[::-1])
        for z in np.geomspace(0.55, 1.35, 16):
            t = cv2.resize(q, None, fx=k * z, fy=k * z, interpolation=cv2.INTER_AREA)
            if t.shape[0] >= r.shape[0] or t.shape[1] >= r.shape[1] or min(t.shape) < 40:
                continue
            m = cv2.matchTemplate(r, t, cv2.TM_CCOEFF_NORMED)
            _, v, _, at = cv2.minMaxLoc(m)
            if v > best[0]:
                A = np.vstack([cv2.getRotationMatrix2D((core.shape[1] / 2, core.shape[0] / 2), ang, 1), [0, 0, 1]])
                T = np.float64([[z, 0, at[0] / k], [0, z, at[1] / k], [0, 0, 1]]) @ A @ np.float64([[1, 0, -c * pw], [0, 1, -c * ph], [0, 0, 1]])
                best = (v, T)
    if best[1] is None or best[0] < 0.35:
        return None
    H = np.linalg.inv(best[1]).astype(np.float32)
    try:                                                           # 원근까지 조금 더
        _, H = cv2.findTransformECC(R, P, H, cv2.MOTION_HOMOGRAPHY, (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 60, 1e-5), None, 5)
    except cv2.error:
        pass
    return np.linalg.inv(H.astype(np.float64))


def _rest(R, W, ok):
    """맞춘 뒤 남은 어긋남 → 매끈한 2차 곡면의 이동 마당 (h, w, 2)"""
    h, w = R.shape
    T = int(np.clip(min(h, w) / 5, 64, 200)) // 2 * 2
    win = cv2.createHanningWindow((T, T), cv2.CV_32F)
    A, D = [], []
    for y in np.linspace(0, h - T, 9).astype(int):
        for x in np.linspace(0, w - T, 9).astype(int):
            if ok[y:y + T, x:x + T].mean() < 0.98:
                continue
            a, b = R[y:y + T, x:x + T], W[y:y + T, x:x + T]
            if a.std() < 0.35 * R.std() or b.std() < 0.35 * W.std():
                continue
            (dx, dy), v = cv2.phaseCorrelate(a, b, win)
            if v > 0.12 and max(abs(dx), abs(dy)) < T / 5:
                A.append(((x + T / 2) / w * 2 - 1, (y + T / 2) / h * 2 - 1))
                D.append((dx, dy))
    if len(A) < 9:
        return None
    A, D = np.float64(A), np.float64(D)
    B = lambda x, y: np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], -1)
    M, wt = B(A[:, 0], A[:, 1]), np.ones(len(A))
    for _ in range(12):
        s = np.sqrt(wt)[:, None]
        q = np.linalg.lstsq(np.vstack([M * s, np.diag([0, .1, .1, .5, .5, .5])]), np.vstack([D * s, np.zeros((6, 2))]), rcond=None)[0]
        wt = 1 / (1 + (np.linalg.norm(M @ q - D, axis=1) / 1.0) ** 2)
    xx, yy = np.meshgrid(np.linspace(-1, 1, w), np.linspace(-1, 1, h))
    return (B(xx, yy) @ q).astype(np.float32)


def _seam(ink, lo, hi):
    """lo..hi 사이에서 글자를 가장 덜 지나는 자리"""
    lo, hi = int(max(0, lo)), int(min(len(ink), hi))
    if hi - lo < 3:
        return lo
    return lo + int(np.argmin(cv2.GaussianBlur(ink[lo:hi].astype(np.float32)[:, None], (0, 0), 2)[:, 0]))


def put(flat, photo, box, S, log=lambda s: None):
    """(갈아 끼운 쪽, 갈아 끼운 자리 (x0, y0, x1, y1)) 또는 (None, 까닭)"""
    H, W = flat.shape[:2]
    bx = [box[0] * W, box[1] * H, box[2] * W, box[3] * H]
    bw, bh = bx[2] - bx[0], bx[3] - bx[1]
    if min(bw, bh) < 40:
        return None, "고른 자리가 너무 작아요"
    m = 0.14
    X0, Y0, X1, Y1 = int(max(0, bx[0] - m * bw)), int(max(0, bx[1] - m * bh)), int(min(W, bx[2] + m * bw)), int(min(H, bx[3] + m * bh))
    old = flat[Y0:Y1, X0:X1]
    # 새 사진을 쪽과 비슷한 크기로(화면에 상자를 가득 채워 찍는다고 보고 어림)
    k = 1.5 * max(bw, bh) / max(photo.shape[:2])
    big = cv2.resize(photo, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else photo
    big = S.flatten_illumination(big)
    u = W / 1654.0
    best = None
    turns = [None, cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_90_COUNTERCLOCKWISE]
    if (big.shape[1] > big.shape[0]) != (bw > bh):                 # 상자와 사진의 눕힌 방향이 다르면 돌린 것부터
        turns = turns[1:] + turns[:1]
    for t in turns:
        p = big if t is None else cv2.rotate(big, t)
        a = bw / p.shape[1] if bw / p.shape[1] > bh / p.shape[0] else bh / p.shape[0]
        q = cv2.resize(p, None, fx=a, fy=a, interpolation=cv2.INTER_AREA)
        for s in (1.2 * u, 2.6 * u):                               # 옛것이 흐리면 새것도 그만큼 뭉개야 같은 무늬가 된다
            R, P = _u8(_ink(old, s)), _u8(_ink(q, s))
            Hm, n = _points(R, P)
            if Hm is None or n < 25:
                L = _layout(R, P)
                Hm = L if L is not None else Hm
            if Hm is None:
                continue
            c = cv2.perspectiveTransform(np.float32([[[0, 0], [q.shape[1], 0], [q.shape[1], q.shape[0]], [0, q.shape[0]]]]), Hm)[0]
            z = np.sqrt(abs(cv2.contourArea(c)) / (q.shape[0] * q.shape[1]))
            if not cv2.isContourConvex(c.astype(np.int32)) or not 0.3 < z < 2.2:
                continue
            w = cv2.warpPerspective(P, Hm, R.shape[::-1], borderValue=128)
            on = cv2.warpPerspective(np.full(P.shape, 255, np.uint8), Hm, R.shape[::-1]) > 250
            if on.mean() < 0.25:
                continue
            v = _ncc(R[on].astype(np.float32), w[on].astype(np.float32))
            if best is None or v > best[0]:
                best = v, Hm @ np.diag([a, a, 1.0]), p, s
        if best and best[0] > 0.6:
            break
    if best is None or best[0] < 0.3:
        return None, "고른 자리와 맞는 글자를 찾지 못했어요"
    v, Hm, p, s = best
    wh = (old.shape[1], old.shape[0])
    inv = np.linalg.inv(Hm)
    xx, yy = np.meshgrid(np.arange(wh[0], dtype=np.float64), np.arange(wh[1], dtype=np.float64))

    def maps(f):
        x, y = (xx, yy) if f is None else (xx + f[..., 0], yy + f[..., 1])
        d = inv[2, 0] * x + inv[2, 1] * y + inv[2, 2]
        return ((inv[0, 0] * x + inv[0, 1] * y + inv[0, 2]) / d).astype(np.float32), ((inv[1, 0] * x + inv[1, 1] * y + inv[1, 2]) / d).astype(np.float32)
    R = _ink(old, s)
    F = None
    for _ in range(3):
        mx, my = maps(F)
        new = cv2.remap(p, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        ok = (mx > 2) & (my > 2) & (mx < p.shape[1] - 3) & (my < p.shape[0] - 3)
        f = _rest(R, _ink(new, s), ok)
        if f is None or np.abs(f).max() < 0.3:
            break
        F = f if F is None else F + f
    mx, my = maps(F)
    # 줄여 넣을 때 자글거리지 않게 먼저 그만큼 뭉갠다
    z = float(np.sqrt(np.abs(np.median(np.gradient(mx, axis=1)) * np.median(np.gradient(my, axis=0))) + 1e-9))
    src = cv2.GaussianBlur(p, (0, 0), 0.45 * z) if z > 1.2 else p
    new = cv2.remap(src, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    ok = (mx > 2) & (my > 2) & (mx < p.shape[1] - 3) & (my < p.shape[0] - 3)
    v = _ncc(R[ok], _ink(new, s)[ok])
    ys, xs = np.nonzero(ok)
    c = (slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1)) if len(ys) else (slice(0, 0),) * 2
    same = _same(R[c], _ink(new, s)[c], s)
    log(f"    다시 찍은 곳: 배치 {v:.2f}, 글자 {same:.2f}")
    if v < 0.35 or same < 0.62:
        return None, "고른 자리와 맞는 글자를 찾지 못했어요"
    # 넣을 네모: 고른 상자 안에서 새 사진이 다 덮은 곳
    x0, y0, x1, y1 = [int(round(t)) for t in (bx[0] - X0, bx[1] - Y0, bx[2] - X0, bx[3] - Y0)]
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(wh[0], x1), min(wh[1], y1)
    for _ in range(4 * max(wh)):
        e = [ok[y0:y1, x0].mean(), ok[y0, x0:x1].mean(), ok[y0:y1, x1 - 1].mean(), ok[y1 - 1, x0:x1].mean()]
        i = int(np.argmin(e))
        if e[i] > 0.995 or x1 - x0 < 20 or y1 - y0 < 20:
            break
        x0, y0, x1, y1 = x0 + (i == 0), y0 + (i == 1), x1 - (i == 2), y1 - (i == 3)
    if (x1 - x0) * (y1 - y0) < 0.3 * bw * bh:
        return None, "고른 자리가 사진에 다 들어오지 않았어요"
    dark = np.maximum(255 - cv2.cvtColor(new, cv2.COLOR_BGR2GRAY).astype(np.float32), 255 - cv2.cvtColor(old, cv2.COLOR_BGR2GRAY).astype(np.float32))
    dark = np.maximum(0, dark - 25)
    g = 0.07
    dw, dh = g * (x1 - x0), g * (y1 - y0)
    r, c = dark[y0:y1].mean(0), dark[:, x0:x1].mean(1)
    x0, x1 = _seam(r, x0, x0 + dw) if x0 + X0 > 2 else x0, _seam(r, x1 - dw, x1) if x1 + X0 < W - 2 else x1
    y0, y1 = _seam(c, y0, y0 + dh) if y0 + Y0 > 2 else y0, _seam(c, y1 - dh, y1) if y1 + Y0 < H - 2 else y1
    a = np.zeros(wh[::-1], np.float32)
    a[y0:y1, x0:x1] = 1
    a = cv2.GaussianBlur(a, (0, 0), 1.5 * u)[..., None]
    out = flat.copy()
    out[Y0:Y1, X0:X1] = np.clip(old * (1 - a) + new * a + 0.5, 0, 255).astype(np.uint8)
    log(f"    다시 찍은 곳을 갈아 끼움: {x1 - x0}×{y1 - y0}, 닮은 정도 {v:.2f}, 화소 {1 if z < 1 else z:.1f}배")
    return out, (X0 + x0, Y0 + y0, X0 + x1, Y0 + y1)


def items(page_dir):
    try:
        with open(os.path.join(page_dir, LIST), encoding="utf-8") as fp:
            return [q for q in json.load(fp) if os.path.exists(os.path.join(page_dir, q["file"]))]
    except (OSError, ValueError, KeyError, TypeError):
        return []


def apply(flat, page_dir, S, log=lambda s: None):
    """쪽 폴더에 모아 둔 다시 찍은 사진들을 차례로 넣는다"""
    for q in items(page_dir):
        try:
            out, why = put(flat, cv2.imread(os.path.join(page_dir, q["file"])), q["box"], S, log)
        except cv2.error as e:
            out, why = None, str(e)[:80]
        if out is None:
            log(f"    ! 다시 찍은 곳을 넣지 못함: {why}")
        else:
            flat = out
    return flat


def trial(page_dir, shot_dir, box, S, log=lambda s: None):
    """방금 찍은 사진(shot_dir/src.jpg와 이어 찍은 장들)을 지금 스캔에 넣어 본다. 남기는 것: retake_try.jpg(합친 사진), retake_view.jpg(바뀐 자리)"""
    p = os.path.join(shot_dir, "src.jpg")
    img = cv2.imread(p)
    flat = cv2.imread(os.path.join(page_dir, "result_scan.jpg"))
    if img is None or flat is None:
        return dict(ok=False, error="사진을 읽지 못했어요")
    img = S.merge_burst(img, p)
    out, at = put(flat, img, box, S, log)
    if out is None:
        return dict(ok=False, error=at)
    cv2.imwrite(os.path.join(page_dir, "retake_try.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    x0, y0, x1, y1 = at
    m = int(0.06 * max(x1 - x0, y1 - y0))
    cv2.imwrite(os.path.join(page_dir, "retake_view.jpg"), out[max(0, y0 - m):y1 + m, max(0, x0 - m):x1 + m], [cv2.IMWRITE_JPEG_QUALITY, 90])
    return dict(ok=True)


def keep(page_dir, box):
    """넣어 본 사진을 이 쪽의 것으로 정한다. 같은 자리를 또 찍었으면 앞의 것은 버린다"""
    L = items(page_dir)
    b = box
    old = [q for q in L if max(0, min(b[2], q["box"][2]) - max(b[0], q["box"][0])) * max(0, min(b[3], q["box"][3]) - max(b[1], q["box"][1]))
           > 0.85 * (q["box"][2] - q["box"][0]) * (q["box"][3] - q["box"][1])]
    n = 1 + max([int(q["file"].split("_")[1].split(".")[0]) for q in L] or [0])
    name = f"retake_{n}.jpg"
    os.replace(os.path.join(page_dir, "retake_try.jpg"), os.path.join(page_dir, name))
    L = [q for q in L if q not in old] + [dict(file=name, box=[float(v) for v in b])]
    with open(os.path.join(page_dir, LIST), "w", encoding="utf-8") as fp:
        json.dump(L, fp)
    for q in old:
        os.remove(os.path.join(page_dir, q["file"]))
