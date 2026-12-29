"""찍자마자 보여 줄 빠른 스캔: 종이를 찾아 펴고 밝기만 고른다(1초 안팎). 앞 장을 변환하는 동안 다른 스레드에서 돌므로
scan2svg의 전역 값(QUAD_HINT 등)을 건드리지 않는다. 뒤에서 제대로 다듬은 스캔이 나오면 remap()으로 필기를 옮긴다."""
import json
import math
import os

import cv2
import numpy as np

GRID = (24, 32)   # 필기 옮김표의 칸 수(가로, 세로)


def _hint(path, shape):
    """quad.txt의 네 꼭짓점과 휜 변(scan2svg._load_quad_hint와 같은 형식)"""
    p = os.path.join(os.path.dirname(os.path.abspath(path)), "quad.txt")
    if not os.path.isfile(p):
        return None
    v = [float(t) for t in open(p, encoding="utf-8").read().split()]
    if len(v) < 9:
        return None
    rot, (h, w) = int(round(v[0])) % 360, shape[:2]
    sw, sh = (w, h) if rot in (0, 180) else (h, w)
    q = np.array(v[1:9], np.float64).reshape(4, 2) * [sw, sh]
    x, y = q[:, 0].copy(), q[:, 1].copy()
    q = np.stack({90: (sh - y, x), 180: (sw - x, sh - y), 270: (y, sw - x)}.get(rot, (x, y)), 1)
    return q


def _clockwise(q):
    q = np.asarray(q, np.float64)
    c = q.mean(0)
    q = q[np.argsort(np.arctan2(q[:, 1] - c[1], q[:, 0] - c[0]))]
    return np.roll(q, -int(np.argmin(q.sum(1))), axis=0)


def _read(src):
    """아주 큰 사진(5천만 화소 등)은 반으로 줄여 읽는다"""
    try:
        from PIL import Image
        if max(Image.open(src).size) >= 6000:
            return cv2.imread(src, cv2.IMREAD_REDUCED_COLOR_2)
    except Exception:
        pass
    return cv2.imread(src)


def scan(src, out, flat=False, a4=True, side=2400, runner=None, sharp=True, info=None):
    """src → out(jpg). runner: 펴기 모델을 돌리는 것(없으면 색·밝기로만 찾는다). 돌려주는 값: (가로, 세로)"""
    import page3d
    import paper
    import scan2svg as S
    img = _read(src)
    if img is None:
        raise ValueError("사진을 열 수 없어요")
    page, straight = None, False
    if not flat:
        q = edges = m = None
        if runner is not None:       # 펴기 모델은 휜 책·구겨진 종이·진한 제목 띠도 한 번에 찾는다. 흐릿할 때만 색으로 찾는다
            try:
                import locate
                m = locate.find(runner, img)
                if m["score"] >= 0.9:
                    page, straight, _ = locate.page_of(img, m, S._focal_px(src, img.shape), S.true_aspect, side, a4)
            except Exception:
                m = None
        if page is None:
            r = paper.find(img, fine=800)
            if r is not None:
                q, edges = r["quad"], r["edges"]
            else:
                q = _hint(src, img.shape)
                if q is None or S._quad_inside_paper(img, q):
                    q = None if S._paper_fills_image(img) else S.find_page_quad(img, refine=False)
                    if q is not None:            # 흐릿한 네모로 잘랐다가 글이 잘려 나가느니 사진째 보여 준다
                        import locate
                        q = q if locate.of_quad(img, _clockwise(q)) > 0.85 else None
                q = None if q is None else _clockwise(q)
            if m is not None and locate.better(img, m, q, edges)[0]:
                (page, straight, _), q = locate.page_of(img, m, S._focal_px(src, img.shape), S.true_aspect, side, a4), None
        if q is not None:
            tl, tr, br, bl = np.asarray(q, np.float64)
            wA = (np.linalg.norm(tr - tl) + np.linalg.norm(br - bl)) / 2
            hA = (np.linalg.norm(bl - tl) + np.linalg.norm(br - tr)) / 2
            k = S.true_aspect(np.float32(q), img.shape, S._focal_px(src, img.shape)) or hA / max(wA, 1)
            if a4 and 1.22 <= max(k, 1 / k) <= 1.62:
                k = math.sqrt(2) if k > 1 else 1 / math.sqrt(2)
            W = min(max(wA, hA / k), side / max(1.0, k))
            W, H = int(round(W)), int(round(W * k))
            if edges is not None:
                page = page3d.coons_unwarp(img, np.float32(q), edges, (W, H))
            else:
                M = cv2.getPerspectiveTransform(np.float32([tl, tr, br, bl]), np.float32([[0, 0], [W, 0], [W, H], [0, H]]))
                page = cv2.warpPerspective(img, M, (W, H), flags=cv2.INTER_LINEAR)
    if page is None:
        k = min(1.0, side / max(img.shape[:2]))
        page = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else img
    page = S.flatten_illumination(page)
    if not flat and not straight:
        try:   # 글줄·표 선으로 확실히 아는 곳의 기울기로 남은 굴곡을 편다
            import relief
            page, _ = relief.flatten(page, lambda p: S._ink_segments(p, side=1000, tracks=True), border=(255, 255, 255))
        except Exception:
            pass
    if info is not None:
        try:
            info["spread"] = None if flat else S.detect_spread(page)          # 변환하기 전에 두 쪽으로 나눌지 묻는다
        except Exception:
            info["spread"] = None
    if sharp:
        b = cv2.GaussianBlur(page, (0, 0), 1.6)
        page = cv2.addWeighted(page, 1.6, b, -0.6, 0)          # 글자 획을 또렷하게(필기할 바탕)
    tmp = out + ".q.jpg"
    cv2.imwrite(tmp, page, [cv2.IMWRITE_JPEG_QUALITY, 88 if sharp else 95])
    os.replace(tmp, out)
    return page.shape[1], page.shape[0]


def remap(old, new, out):
    """앞 스캔(old 그림 파일)의 자리 → 새 스캔(new 배열)의 자리 표를 out(json)에. 필기를 같은 글자 위로 옮기는 데 쓴다.
    {"w","h"(앞 스캔 크기), "W","H"(새 스캔 크기), "nx","ny", "p": [x0,y0,x1,y1,…](새 스캔 px, 칸의 꼭짓점 차례로)}"""
    a = cv2.imread(old, cv2.IMREAD_GRAYSCALE)
    if a is None:
        return False
    b = cv2.cvtColor(new, cv2.COLOR_BGR2GRAY)
    (h, w), (H, W) = a.shape, b.shape
    s = 900.0 / max(H, W)
    sw, sh = int(round(W * s)), int(round(H * s))
    # 먼저 크게 어긋난 것(자른 자리·방향)을 특징점으로 맞추고, 남은 것은 촘촘한 흐름으로
    f = lambda g: cv2.GaussianBlur(255 - cv2.resize(g, (sw, sh), interpolation=cv2.INTER_AREA), (0, 0), 1.2)
    A, B = f(a), f(b)
    M = np.eye(3)
    try:
        orb = cv2.ORB_create(2500)
        ka, da = orb.detectAndCompute(A, None)
        kb, db = orb.detectAndCompute(B, None)
        m = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(da, db)
        pa = np.float32([ka[i.queryIdx].pt for i in m])
        pb = np.float32([kb[i.trainIdx].pt for i in m])
        Q, ok = cv2.findHomography(pa, pb, cv2.RANSAC, 8.0)
        if Q is not None and ok.sum() >= 40:
            c = cv2.perspectiveTransform(np.float32([[[0, 0], [sw, 0], [sw, sh], [0, sh]]]), Q)[0]
            if cv2.contourArea(c) > 0.4 * sw * sh and cv2.isContourConvex(c):
                M = Q
    except Exception:
        pass
    A2 = cv2.warpPerspective(A, M, (sw, sh))
    fl = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM).calc(A2, B, None)
    wt = cv2.GaussianBlur((A2 > 40).astype(np.float32), (0, 0), 14) + 1e-3          # 글자가 있는 곳의 흐름만 믿고 둘레로 잇는다
    fl = np.dstack([cv2.GaussianBlur(fl[..., i] * (A2 > 40), (0, 0), 14) / wt for i in (0, 1)])
    nx, ny = GRID
    g = np.float32([[x * sw / nx, y * sh / ny] for y in range(ny + 1) for x in range(nx + 1)])
    p = cv2.perspectiveTransform(g[None], M)[0]
    ix, iy = np.clip(p[:, 0], 0, sw - 1).astype(int), np.clip(p[:, 1], 0, sh - 1).astype(int)
    p = (p + fl[iy, ix]) * [W / sw, H / sh]
    with open(out + ".tmp", "w", encoding="utf-8") as fp:
        json.dump(dict(w=w, h=h, W=W, H=H, nx=nx, ny=ny, p=[round(float(v), 1) for v in p.ravel()]), fp)
    os.replace(out + ".tmp", out)
    return True
