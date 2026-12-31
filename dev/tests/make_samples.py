#!/usr/bin/env python3
"""앱의 '예시'에 넣을 가짜 시험 사진을 만든다(사용자 문서는 쓰지 않는다 — 시험도 이것으로 한다).

1035부터(사용자: "같은 것을 너무 많이 했어, 헛소리를 쓸 바에는 수는 적어도 더 자세하게, 평탄하지 말고 입체로 휜 효과를"):
- 문서는 장마다 내용이 다르고(같은 문단을 되풀이하지 않는다), 실제 학교 자료처럼 말이 되는 글을 쓴다.
- 표(병합 칸 포함)·그래프·붙어 있는 도형(고리 있는 행성, 부딪치는 두 공)·글상자·손글씨·코드·펼친 책을 고루 넣는다.
1058부터(사용자: "예시 세트 퀄리티를 좀 올려봐", "너무 대충 만들고 아무거나 쓴 느낌이야"): 문서를 PIL로 그리지 않고 samples/*.html로 조판해
  브라우저(Edge·Chrome 화면 없이)로 찍는다. 8장 모두 쪽을 꽉 채운 실제 학교 자료 꼴이고, 문제의 답·표의 값·그림의 배치가 맞는지 따져 본 것이다.
- 사진은 종이를 3차원 곡면(아치처럼 들뜬 종이, 책 제본 쪽으로 휘어 들어간 쪽, 접힌 자국, 들린 모서리, 물결)으로 만든 뒤
  기울어진 카메라로 원근 투영하고, 곡면의 기울기에 따른 명암(빛의 방향)을 입힌다. 조각조각 아핀 변환(삼각형 그물)으로 찍는다.
사용: python dev/tests/make_samples.py [출력 폴더=app/src/main/assets/samples]"""
import functools
import html
import math
import os
import pathlib
import random
import re
import subprocess
import sys
import tempfile

import cv2
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")
FONTS = os.path.join(ROOT, "app", "src", "main", "assets", "fonts")
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "app", "src", "main", "assets", "samples")


# ───────────── 문서 ─────────────
def browser():
    import shutil
    for p in [os.environ.get("BROWSER_BIN"), r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe", r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
              shutil.which("google-chrome"), shutil.which("chromium"), shutil.which("chromium-browser")]:
        if p and os.path.exists(p):
            return p
    raise SystemExit("문서를 그릴 브라우저(Edge·Chrome)가 없습니다. BROWSER_BIN으로 알려 주세요")


def math_svg(m):
    """$…$ → 글자 크기를 따르는 SVG(기준선을 맞춘다)"""
    sys.path.insert(0, os.path.join(ROOT, "app", "src", "main", "python"))
    import math_ocr
    t = html.unescape(m[1])
    r = math_ocr.latex_svg(t, 100, None)
    assert r, t
    x, y, w, h = (float(v) for v in re.search(r'viewBox="([^"]+)"', r[0])[1].split())
    k = 1.06 / 100
    svg = re.sub(r"^.*?<svg", "<svg", r[0], flags=re.S)
    svg = re.sub(r'(<svg[^>]*?) width="[^"]*"', r"\1", re.sub(r'(<svg[^>]*?) height="[^"]*"', r"\1", svg, count=1), count=1)
    return svg.replace("<svg", f'<svg class=m style="width:{w * k:.4f}em;height:{h * k:.4f}em;vertical-align:{-(y + h) * k:.4f}em"', 1)


@functools.lru_cache(None)
def page(name, size, k=2):
    """dev/tests/samples/<이름>.html을 조판해 그림으로(1px → k px)"""
    src = open(os.path.join(HERE, "samples", name + ".html"), encoding="utf-8").read()
    if "<script" not in src:
        src = re.sub(r"\$([^$]+)\$", math_svg, src)
    css = open(os.path.join(HERE, "samples", "base.css"), encoding="utf-8").read().replace("FONTS", pathlib.Path(FONTS).resolve().as_uri())
    src = "<!doctype html><meta charset=utf-8>" + src.replace("<link rel=stylesheet href=base.css>", "<style>" + css + "</style>")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as t:
        p, png = os.path.join(t, "p.html"), os.path.join(t, "p.png")
        open(p, "w", encoding="utf-8").write(src)
        subprocess.run([browser(), "--headless=new", "--disable-gpu", "--no-sandbox", "--hide-scrollbars", "--allow-file-access-from-files",
                        "--user-data-dir=" + os.path.join(t, "u"), f"--force-device-scale-factor={k}", "--virtual-time-budget=8000",
                        f"--window-size={size[0]},{size[1]}", "--screenshot=" + png, pathlib.Path(p).as_uri()],
                       check=True, timeout=90, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return Image.open(png).convert("RGB").copy()


# 문서와 그 문서를 찍는 3차원 상황(곡면) — 장마다 다르게
A4, SPREAD = (827, 1170), (1150, 815)
FINE = 4                                              # 찍을 쪽은 사진 속 크기보다 크게 조판한다(작게 조판해 늘리면 흐리다)
DOCS = [("1_math", "arch", A4), ("2_textbook", "beside", A4), ("3_stars", "staple", A4), ("4_english", "crumple", A4), ("5_exam", "magnet", A4),
        ("6_lab", "corner", A4), ("7_note", "pin", A4), ("8_book", "spread", SPREAD)]


def beside(im):
    """왼쪽에 옆쪽이 이어진 펼친 책(사진에는 옆쪽이 조금만 걸린다)"""
    w, h = im.size
    k = int(0.3 * w)
    out = Image.new("RGB", (w + k, h), (253, 252, 248))
    out.paste(page("2_textbook_left", A4, FINE).crop((w - k, 0, w, h)), (0, 0))
    out.paste(im, (k, 0))
    return out


def flipped(out, H, w, h, back, r, k=1.0):
    """스테이플러로 묶은 종이의 앞장을 넘긴 모습: 왼쪽 위 귀퉁이를 비스듬히 접어 젖힌 앞장의 뒷면이 귀퉁이를 덮고 책상까지 나간다.
    H: 쪽 자리(px) → 사진 자리. 접은 선에 거울처럼 비춘 자리가 앞장의 자리라, 뒷면에는 앞장의 글이 거꾸로 희미하게 비친다"""
    CH, CW = out.shape[:2]
    a, b = 0.185 * w, 0.115 * w
    n = np.float64([1 / a, 1 / b])
    L = np.linalg.norm(n)
    n /= L                                          # 접은 선: n·p = c, 귀퉁이 쪽이 작다
    c = 1 / L
    yy, xx = np.mgrid[0:CH:2, 0:CW:2].astype(np.float32)
    q = np.linalg.inv(H) @ np.stack([xx.ravel(), yy.ravel(), np.ones(xx.size, np.float32)])
    X, Y = (q[0] / q[2]).reshape(xx.shape), (q[1] / q[2]).reshape(xx.shape)
    d = c - (X * n[0] + Y * n[1])                  # 접은 선에서 젖힌 쪽으로 간 거리
    mx, my = X + 2 * d * n[0], Y + 2 * d * n[1]
    up = lambda m: cv2.resize(m.astype(np.float32), (CW, CH), interpolation=cv2.INTER_LINEAR)
    d, mx, my = up(d), up(mx), up(my)
    m = ((d > 0) & (mx > 0) & (my > 0) & (mx < w - 1) & (my < h - 1)).astype(np.float32)
    ink = cv2.GaussianBlur(np.array(back.convert("L")).astype(np.float32), (0, 0), 3.5 * k)
    t = 226 - 0.07 * (255 - cv2.remap(ink, mx, my, cv2.INTER_LINEAR, borderValue=255))
    near = np.exp(-np.abs(d) / (70.0 * k))         # 접은 등만 떠 있고, 젖힌 쪽은 책상에 닿는다
    k = np.clip(d / (46.0 * k), 0, 1)                     # 접혀 넘어가는 둥근 등: 접은 선 쪽이 어둡다가 밝아진다
    t = t * (0.70 + 0.34 * np.sin(k * np.pi / 2) - 0.04 * k)
    sh = cv2.GaussianBlur(cv2.warpAffine(m * near, np.float32([[1, 0, 7], [0, 1, 10]]), (CW, CH)), (0, 0), 9)
    fl = cv2.GaussianBlur(cv2.warpAffine(m, np.float32([[1, 0, 2], [0, 1, 2.5]]), (CW, CH)), (0, 0), 2)
    out *= (1 - np.maximum(0.40 * sh, 0.30 * fl) * (1 - m))[..., None]
    m = cv2.GaussianBlur(m, (0, 0), 0.8)[..., None]
    out[:] = out * (1 - m) + t[..., None] * np.float32([0.985, 0.995, 1.0]) * m


def ball(out, x, y, rad, color, pin=False):
    """자석(납작한 원판)이나 압정 머리를 그림자와 함께"""
    n = int(rad * 3.2)
    x0, y0 = int(x) - n, int(y) - n
    yy, xx = np.mgrid[0:2 * n, 0:2 * n].astype(np.float32)
    xx, yy = (xx - n) / rad, (yy - n) / rad
    e = lambda dx, dy, k: np.clip((k - np.hypot(xx - dx, yy - dy)) * rad / 1.5, 0, 1)
    A, B, C, D = max(0, y0), min(out.shape[0], y0 + 2 * n), max(0, x0), min(out.shape[1], x0 + 2 * n)
    cut = lambda m: m[A - y0:B - y0, C - x0:D - x0, None]
    v = out[A:B, C:D]
    s = cv2.GaussianBlur(e(0.45 if pin else 0.16, 0.7 if pin else 0.26, 1.0), (0, 0), 0.22 * rad)
    v *= 1 - 0.5 * cut(s)
    c = np.float32(color)
    lit = 1 - 0.28 * np.clip((xx + yy * 1.3) / 1.6, -1, 1)
    v[:] = v * (1 - cut(e(0, 0, 1))) + c * cut(lit * 0.82) * cut(e(0, 0, 1))
    k = 0.60 if pin else 0.78                       # 가운데 볼록한 곳
    v[:] = v * (1 - cut(e(-0.03, -0.05, k))) + np.minimum(255, c * cut(lit * 1.08)) * cut(e(-0.03, -0.05, k))
    g = cv2.GaussianBlur(e(-0.3, -0.36, 0.17), (0, 0), 0.07 * rad)
    v[:] = v * (1 - 0.75 * cut(g)) + 255 * 0.75 * cut(g)


# ───────────── 3차원 종이 → 사진 ─────────────
def surface(kind, w, h, r):
    """종이 위 점(u, v: 0..1)의 높이 z(종이 짧은 변 길이 단위)를 돌려주는 함수"""
    if kind == "arch":       # 가운데가 들뜬 종이(세로로 아치)
        a = r.uniform(0.035, 0.06)
        return lambda u, v: a * np.sin(np.pi * u) * (0.85 + 0.15 * np.sin(np.pi * v))
    if kind == "bookpage":   # 책의 한 쪽: 왼쪽 제본으로 갈수록 휘어 들어간다
        a = r.uniform(0.08, 0.12)
        return lambda u, v: a * (1 - np.exp(-u / 0.16)) - 0.012 * u
    if kind == "wave":       # 물결(두 번 휜 종이)
        a = r.uniform(0.012, 0.02)
        return lambda u, v: a * np.sin(2 * np.pi * (u * 1.3 + 0.2)) + 0.01 * v
    if kind == "corner":     # 오른쪽 아래 모서리가 들렸다
        a = r.uniform(0.10, 0.16)
        return lambda u, v: a * np.clip((u + v - 1.25) / 0.75, 0, None) ** 2
    if kind == "fold":       # 가운데 가로로 접혔다 편 자국(능선)
        a = r.uniform(0.02, 0.035)
        return lambda u, v: a * np.maximum(0, 1 - np.abs(v - 0.5) / 0.5) ** 1.5 + 0.004 * np.sin(6 * u)
    if kind == "magnet":     # 세 번 접어 온 종이를 화이트보드에 붙였다: 접힌 금 둘, 아래쪽이 조금 뜬다
        return lambda u, v: 0.017 * np.interp(v, [0, 1 / 3, 0.5, 2 / 3, 1], [0, 1, 0.25, 0.95, 0.5]) * np.clip(6 * v, 0, 1) + 0.02 * v ** 3
    if kind == "pin":        # 위쪽만 꽂아 아래 두 귀퉁이가 안으로 말려 든다
        return lambda u, v: v ** 2 * (0.10 * np.abs(u - 0.5) ** 1.6 * 2 + 0.012 * np.sin(3 * u + 1)) + 0.01 * v
    if kind == "curl":       # 아래쪽이 말려 올라간다
        a = r.uniform(0.09, 0.14)
        return lambda u, v: a * np.clip((v - 0.62) / 0.38, 0, None) ** 2.2
    if kind == "crumple":    # 구겼다 편 종이: 여러 방향의 접힌 금이 겹친다
        q = np.random.default_rng(r.randint(0, 9999))
        F_ = [(q.uniform(0, np.pi), q.uniform(-0.45, 0.45), q.uniform(0.05, 0.16), q.uniform(-1, 1)) for _ in range(16)]
        a = r.uniform(0.014, 0.018)

        def z(u, v):
            s = 0.012 * np.sin(2.2 * np.pi * u + 1.0) + 0.012 * np.sin(1.7 * np.pi * v)
            for t, c, w_, g in F_:
                s = s + a * g * np.maximum(0, 1 - np.abs((u - 0.5) * np.cos(t) + (v - 0.5) * 1.4 * np.sin(t) - c) / w_)
            return s
        return z
    if kind == "beside":     # 한쪽만 휜 책: 제본(왼쪽에서 23%)으로 휘어 들어간다
        a = r.uniform(0.07, 0.09)
        return lambda u, v: a * (1 - np.exp(-np.abs(u - 0.2308) / 0.085)) * (1 - 0.35 * np.clip(u - 0.23, 0, 1))
    if kind == "spread":     # 펼친 책: 가운데 제본 골짜기, 양쪽이 부풀었다
        a = r.uniform(0.05, 0.08)
        return lambda u, v: a * (1 - np.exp(-np.abs(u - 0.5) / 0.07)) * (1 - 0.6 * np.abs(u - 0.5))
    return lambda u, v: 0 * u + 0.0 * v   # tilt: 평평(카메라만 많이 기운다)


def rot(ax, ay, az):
    cx, sx, cy, sy, cz, sz = math.cos(ax), math.sin(ax), math.cos(ay), math.sin(ay), math.cos(az), math.sin(az)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


# 책상(1058, 사용자: "뒤 배경도 다양하게 해. 다른 종이들 있는 것도 추가하고, 선 있는 책상"): 무늬를 평평하게 그린 뒤 사진처럼 비스듬히 놓는다
def _noise(q, h, w, ky, kx):
    n = q.normal(0, 1, (max(2, h // ky) + 2, max(2, w // kx) + 2)).astype(np.float32)
    n = cv2.resize(n, (w, h), interpolation=cv2.INTER_CUBIC)
    return n / (n.std() + 1e-6)


def _wood(q, w, h, base, plank=0, grain=9):
    """나뭇결: 결을 따라 길게 늘인 얼룩 + 휘어 흐르는 나이테. plank면 널 사이에 이음 선이 있다"""
    y = np.arange(h, dtype=np.float32)[:, None]
    img = np.zeros((h, w), np.float32)
    bands = [(0, h)] if not plank else [(t, min(h, t + plank)) for t in range(0, h, plank)]
    for t, e in bands:
        k = e - t
        flow = _noise(q, k, w, max(60, k // 2), 900) * 26
        img[t:e] = grain * (0.55 * np.sin((y[t:e] + flow) / q.uniform(7, 11)) + 0.7 * _noise(q, k, w, 5, 420) + 0.35 * _noise(q, k, w, 2, 90)) + (q.uniform(-16, 16) if plank else 0)
    out = np.float32(base)[None, None, :] + img[..., None] * np.float32([0.85, 0.95, 1.0])
    for t, e in bands[1:]:
        out[t - 4:t + 4] *= 0.38
        out[t + 4:t + 8] += 14
    if plank:
        for t, e in bands:
            for x in range(int(q.integers(0, 1500)), w, 1700):
                out[t:e, x:x + 6] *= 0.45
    return out


def desk_bg(r, w, h, kind):
    q = np.random.default_rng(r.randint(0, 99999))
    W, H = int(1.5 * w), int(1.5 * h)
    if kind == "planks":        # 널을 이어 붙인 책상
        img = _wood(q, W, H, (92, 128, 168), plank=430)
    elif kind == "darkplanks":
        img = _wood(q, W, H, (52, 70, 96), plank=560, grain=7)
    elif kind == "school":      # 교실 책상: 밝은 나무 판
        img = _wood(q, W, H, (138, 182, 214), grain=6)
    elif kind == "mat":         # 재단 매트: 초록 바탕에 모눈
        img = np.full((H, W, 3), (98, 112, 44), np.float32) + _noise(q, H, W, 3, 3)[..., None] * 2
        for step, th, c in ((38, 1, (128, 142, 78)), (190, 4, (178, 190, 130))):
            for x in range(0, W, step):
                cv2.line(img, (x, 0), (x, H), c, th, cv2.LINE_AA)
            for y in range(0, H, step):
                cv2.line(img, (0, y), (W, y), c, th, cv2.LINE_AA)
    elif kind == "stripes":     # 줄무늬 책상보
        x = np.arange(W, dtype=np.float32)
        k = (np.clip(np.sin(x / 52) * 9, -1, 1) * 0.5 + 0.5)[None, :, None]
        img = np.float32((214, 220, 222)) * (1 - k) + np.float32((168, 138, 104)) * k
        img = np.repeat(img, H, 0) + (_noise(q, H, W, 2, 60) + _noise(q, H, W, 60, 2))[..., None] * 4
    elif kind == "board":       # 화이트보드: 매끈한 흰 판에 덜 지워진 자국과 형광등 비침
        img = np.full((H, W, 3), (226, 228, 226), np.float32) + _noise(q, H, W, 500, 700)[..., None] * 3
        img -= np.clip(_noise(q, H, W, 14, 260) - 1.1, 0, 2)[..., None] * np.float32([5, 9, 10])
        g = np.exp(-((np.arange(W, dtype=np.float32) - 0.30 * W) / (0.05 * W)) ** 2)[None, :, None]
        img += g * 16
    elif kind == "cork":        # 게시판: 코르크 알갱이
        img = np.full((H, W, 3), (112, 160, 198), np.float32) + _noise(q, H, W, 12, 12)[..., None] * 9 + _noise(q, H, W, 5, 5)[..., None] * 8
        for sp, c in ((6, (62, 98, 138)), (9, (150, 196, 226))):
            k = np.clip((_noise(q, H, W, sp, sp + 3) - 1.5) * 1.8, 0, 1)[..., None]
            img = img * (1 - k) + np.float32(c) * k
    elif kind == "tiles":       # 네모 타일
        img = np.full((H, W, 3), (196, 202, 206), np.float32) + _noise(q, H, W, 40, 40)[..., None] * 4
        for x in range(0, W, 520):
            img[:, x:x + 520] += q.uniform(-6, 6)
            cv2.line(img, (x, 0), (x, H), (128, 134, 140), 11, cv2.LINE_AA)
        for y in range(0, H, 520):
            cv2.line(img, (0, y), (W, y), (128, 134, 140), 11, cv2.LINE_AA)
    else:                       # 무늬 없는 책상
        img = np.full((H, W, 3), (112, 122, 134), np.float32) + _noise(q, H, W, 30, 30)[..., None] * 5 + _noise(q, H, W, 2, 2)[..., None] * 3
    a = r.uniform(-0.16, 0.16)
    k = r.uniform(0.02, 0.07)
    c, sn = math.cos(a) * 0.98, math.sin(a) * 0.98
    M = np.float64([[c, -sn, w / 2 - c * W / 2 + sn * H / 2], [sn, c, h / 2 - sn * W / 2 - c * H / 2], [0, 0, 1]])
    T = np.float64([[1, 0, w / 2], [0, 1, h / 2], [0, 0, 1]])
    M = T @ np.float64([[1, 0, 0], [0, 1, 0], [0, k / h, 1]]) @ np.linalg.inv(T) @ M
    return np.clip(cv2.warpPerspective(img, M, (w, h), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REFLECT), 0, 255)


def lay(out, pic, cx, cy, width, deg, dim=1.0, alpha=None, lift=2.5):
    """책상 위에 납작한 것(다른 종이·연필)을 그림자와 함께 놓는다"""
    CH, CW = out.shape[:2]
    h, w = pic.shape[:2]
    k = width / w
    if k < 1:
        pic = cv2.resize(pic, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        alpha = None if alpha is None else cv2.resize(alpha, (pic.shape[1], pic.shape[0]), interpolation=cv2.INTER_AREA)
        h, w = pic.shape[:2]
        k = 1.0
    M = cv2.getRotationMatrix2D((w / 2, h / 2), deg, k)
    M[:, 2] += [cx - w / 2, cy - h / 2]
    m = cv2.warpAffine(np.ones((h, w), np.float32) if alpha is None else alpha, M, (CW, CH), flags=cv2.INTER_LINEAR)
    sh = cv2.GaussianBlur(cv2.warpAffine(m, np.float32([[1, 0, lift * 0.7], [0, 1, lift]]), (CW, CH)), (0, 0), lift * 0.8)
    out *= (1 - (0.30 if lift < 5 else 0.38) * sh)[..., None]
    p = cv2.warpAffine(pic.astype(np.float32) * dim, M, (CW, CH), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    out[:] = out * (1 - m[..., None]) + p * m[..., None]


def pencil():
    h, w = 64, 1300
    p, a = np.zeros((h, w, 3), np.float32), np.zeros((h, w), np.float32)
    for y0, y1, c in ((8, 24, (40, 150, 214)), (24, 42, (62, 184, 246)), (42, 56, (30, 118, 176))):
        p[y0:y1] = c
    p[:, :70] = (150, 140, 226)                     # 지우개
    p[:, 70:130] = (168, 176, 180)                  # 쇠테
    p[:, 85:92] = p[:, 108:115] = (110, 116, 120)
    p[:, w - 130:] = (150, 198, 228)                # 깎은 나무
    p[:, w - 38:] = (50, 50, 54)                    # 심
    cv2.fillPoly(a, [np.int32([[0, 8], [w - 130, 8], [w - 1, 32], [w - 130, 56], [0, 56]])], 1.0, cv2.LINE_AA)
    return p, a


def clutter(r, out, things):
    """things: (무엇, 가운데 x, 가운데 y — 사진 너비·높이의 몇 배, 폭 — 사진 너비의 몇 배, 돌린 각도)"""
    CH, CW = out.shape[:2]
    for what, x, y, k, deg in things:
        if isinstance(what, tuple):                 # (글, 글씨 색, 바탕 색 또는 None=화이트보드에 바로 쓴 글씨)
            text, ink, bgc = what
            from PIL import ImageDraw, ImageFont
            f = ImageFont.truetype(os.path.join(FONTS, "NanumPenScript-Regular.ttf"), 150)
            im = Image.new("L", (900, 900 if bgc else 170 * (text.count("\n") + 1)), 0)
            ImageDraw.Draw(im).multiline_text((60, 80) if bgc else (0, 0), text, 255, f, spacing=10, stroke_width=0 if bgc else 3)
            m = np.array(im).astype(np.float32) / 255
            if bgc:
                p = np.float32(bgc) * (1 - m[..., None]) + np.float32(ink) * m[..., None]
                p *= np.linspace(1.03, 0.93, p.shape[0], dtype=np.float32)[:, None, None]
                lay(out, p, x * CW, y * CH, k * CW, deg)
            else:
                lay(out, np.full((*m.shape, 3), ink, np.float32), x * CW, y * CH, k * CW, deg, 1.0, 0.9 * m, lift=0.01)
        elif what == "pencil":
            p, a = pencil()
            lay(out, p, x * CW, y * CH, k * CW, deg, 0.92, a, lift=11)
        else:
            p = cv2.cvtColor(np.array(page(what, SPREAD if what == "8_book" else A4)), cv2.COLOR_RGB2BGR).astype(np.float32)
            lay(out, p, x * CW, y * CH, k * CW, deg, r.uniform(0.84, 0.92))


# 문서마다 다른 책상과 그 위에 놓인 것
SCENE = {
    "1_math": ("school", [("5_exam", 0.62, 0.58, 0.80, -11), ("pencil", 0.93, 0.30, 0.42, 78)]),
    "2_textbook": ("mat", []),
    "3_stars": ("planks", []),
    "4_english": ("tiles", []),
    "5_exam": ("board", [(("12월 14일\n과학 시험!", (60, 60, 190), None), 0.17, 0.045, 0.30, 3), (("준비물 : 계산기", (150, 70, 30), None), 0.80, 0.035, 0.34, -2)]),
    "6_lab": ("stripes", [("7_note", 0.20, 0.82, 0.62, 13)]),
    "7_note": ("cork", [(("금요일까지\n공책 검사", (60, 50, 50), (120, 226, 250)), 0.91, 0.90, 0.26, -8), ("4_english", 0.02, 0.14, 0.50, 6)]),
    "8_book": ("darkplanks", [("3_stars", 0.88, 0.80, 0.48, 14), ("4_english", 0.10, 0.18, 0.46, -10)]),
}


# 책의 두께: 종류 → (제본 자리 u, 왼쪽에 쌓인 두께, 오른쪽에 쌓인 두께 — 종이 짧은 변의 몇 배)
BOOK = {"spread": (0.5, 0.075, 0.095), "beside": (0.2308, 0.06, 0.085)}


def book_body(r, out, z, spine, thick, w, h, short, proj):
    """펼친 쪽 아래에 쌓인 책장들과 표지(사용자: "책은 앞뒤로 페이지가 많아야지"). 아래 장일수록 바깥으로 조금씩 밀려 나와 옆면에 책장 결이 보인다"""
    q = np.random.default_rng(r.randint(0, 9999))
    T = max(thick) * short
    for side, t in ((0, thick[0]), (1, thick[1])):
        t *= short
        uo = float(side)
        N = int(round(t / short * 420))
        fan = (1.05 * t / w + 0.012) * (1 if side else -1)  # 맨 아래 장이 밀려 나온 만큼(멀어서 작아 보이는 것보다 커야 옆면이 보인다)
        for n in range(N + 1, 0, -1):
            cover = n == N + 1
            f = min(1.0, n / N)
            pad = 0.011 if cover else 0.0
            u = np.linspace(spine, uo, 26)
            grow = (u - spine) / (uo - spine)
            jit = 0 if cover else q.normal(0, 0.0007)
            uu = u + grow * (fan * f ** 0.8 + (pad + jit) * (1 if side else -1))
            v0, v1 = -pad * w / h - abs(jit) * 0.5, 1 + pad * w / h + abs(jit) * 0.5
            low = f * t if not cover else T                 # 얇은 쪽도 표지는 책상에 닿는다
            line = lambda v: np.stack([(uu - 0.5) * w, np.full(26, (v - 0.5) * h), -z(u, np.clip(v, 0, 1)) * short * (1 - 0.55 * f) + low], -1)
            poly = proj(np.concatenate([line(v0), line(v1)[::-1]]))
            if cover:
                c = np.float32([96, 62, 38])
            else:
                c = np.float32([214, 224, 230]) * (0.97 - 0.20 * f + q.normal(0, 0.03) - (0.16 if n % 3 == 0 else 0))
            cv2.fillPoly(out, [np.round(poly * 8).astype(np.int32)], c.tolist(), cv2.LINE_AA, 3)


def shadow(P, R, dist, fpx, cx, cy, L, short, CW, CH):
    """종이가 책상에 드리우는 그림자. 점마다 책상에서 뜬 높이만큼 빛의 반대쪽으로 밀리고 그만큼 번진다: 바닥에 닿은 곳은 닿은 선만 가늘게 어둡다"""
    q = P.copy()
    up = q[..., 2].max() - q[..., 2]                # 책상(가장 낮은 곳)에서 뜬 높이
    k = L[:2] / L[2]                                # 빛은 왼쪽 위에서 온다
    q[..., 0] += up * k[0] * 0.9
    q[..., 1] += up * k[1] * 0.9
    q[..., 2] = q[..., 2].max()
    q = q @ R.T
    x, y = fpx * q[..., 0] / (q[..., 2] + dist) + cx, fpx * q[..., 1] / (q[..., 2] + dist) + cy
    s = 4                                           # 그림자는 작은 그림에서 만들어 늘린다
    m, hi = np.zeros((CH // s, CW // s), np.float32), np.zeros((CH // s, CW // s), np.float32)
    D = np.stack([x, y], -1) / s
    for i in range(P.shape[0] - 1):
        for j in range(P.shape[1] - 1):
            c = np.round(np.float32([D[i, j], D[i, j + 1], D[i + 1, j + 1], D[i + 1, j]]) * 8).astype(np.int32)
            cv2.fillConvexPoly(m, c, 1.0, cv2.LINE_AA, 3)
            cv2.fillConvexPoly(hi, c, float(up[i, j] / short), cv2.LINE_8, 3)
    hi = cv2.GaussianBlur(cv2.dilate(hi, np.ones((9, 9))), (0, 0), 5)
    out = np.zeros_like(m)
    H = [0.0, 0.02, 0.06, 0.14]                     # 뜬 높이마다 번짐과 짙기
    B = [cv2.GaussianBlur(m, (0, 0), g) * a for g, a in ((0.8, 0.30), (3, 0.34), (8, 0.36), (17, 0.34))]
    for n in range(4):
        w = np.interp(hi, H, np.eye(4)[n])
        out += w.astype(np.float32) * B[n]
    return cv2.resize(out, (CW, CH), interpolation=cv2.INTER_LINEAR)


def photo(r, im, kind, doc):
    if kind == "beside":
        im = beside(im)
    pg = cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR).astype(np.float32)
    h, w = pg.shape[:2]
    short = float(min(w, h))
    z = surface(kind, w, h, r)
    # 종이 위 그물(격자점) → 3차원 점
    gw, gh = (64, 46) if w > h else (46, 64)
    if kind == "crumple":
        gw, gh = 2 * gw, 2 * gh
    us, vs = np.meshgrid(np.linspace(0, 1, gw + 1), np.linspace(0, 1, gh + 1))
    Z = z(us, vs) * short
    P = np.stack([(us - 0.5) * w, (vs - 0.5) * h, -Z], -1)   # 카메라 쪽(위)이 -z
    if kind == "corner":     # 오른쪽 아래 귀퉁이를 원통에 감듯 만다(높이 함수로는 넘어간 종이를 못 나타낸다)
        n = np.float64([0.80, 0.60])
        q = P[..., :2] @ n
        far, rad = float(q[-1, -1]), 0.085 * short
        d = np.maximum(0, q - (far - 0.235 * short))
        t = d / rad
        P[..., :2] += (rad * np.sin(t) - d)[..., None] * n
        P[..., 2] = -rad * (1 - np.cos(t))
    # 기울어진 카메라: 종이를 돌리고 앞에 둔다
    tilt = 0.35 if kind in ("tilt", "pin") else 0.18
    R = rot(r.uniform(-tilt, tilt), r.uniform(-tilt, tilt) * 0.8, r.uniform(-0.06, 0.06))
    if kind in BOOK:                                      # 책은 아래쪽에 서서 내려다본다: 아래 책장 결이 보인다
        R = rot(-0.30, r.uniform(-0.05, 0.05), r.uniform(-0.05, 0.05))
    Pc = P @ R.T
    landscape = w > h and kind != "beside"
    CW, CH = (4000, 3000) if landscape else (3000, 4000)      # 폰 사진(1200만 화소)과 같은 크기(1063 전에는 그 절반이라 글자가 폰으로 찍은 것보다 흐렸다)
    fill = r.uniform(0.76, 0.82) if SCENE[doc][1] else r.uniform(0.8, 0.88)      # 요즘 찍는 만큼 화면에 가득(밑에 다른 것이 있으면 조금 멀리)
    if kind in BOOK:
        fill = 0.72 if landscape else 0.76
    fpx = 0.9 * max(CW, CH)                               # 초점거리(px)
    dist = fpx * max((w if kind != "beside" else w / 1.3) / (fill * CW), h / (fill * CH))     # 종이까지 거리(종이 px 단위)
    Pc[..., 2] += dist
    cx, cy = CW / 2 + (0 if kind == "spread" else r.uniform(-0.04, 0.04) if kind != "beside" else -0.13) * CW, CH / 2 + r.uniform(-0.04, 0.04) * CH
    X = fpx * Pc[..., 0] / Pc[..., 2] + cx
    Y = fpx * Pc[..., 1] / Pc[..., 2] + cy
    # 명암: 곡면의 법선과 빛(왼쪽 위 앞) — 들뜬 곳·휘어 들어간 곳이 밝고 어둡게
    nrm = np.cross(np.gradient(P, axis=0), np.gradient(P, axis=1))   # 위(-z)를 보는 법선
    nrm /= np.linalg.norm(nrm, axis=-1, keepdims=True)
    nrm = nrm @ R.T
    L = np.array([r.uniform(-0.5, -0.1), r.uniform(-0.6, -0.2), -1.0])
    L /= np.linalg.norm(L)
    shade = 0.55 + 0.5 * np.clip((nrm * L).sum(-1), 0, 1)
    shade = cv2.resize(shade.astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    if kind in ("bookpage", "spread", "beside"):   # 제본 쪽 그늘
        uu = np.linspace(0, 1, w)[None, :]
        g = np.exp(-uu / 0.05) if kind == "bookpage" else np.exp(-np.abs(uu - (0.5 if kind == "spread" else 0.2308)) / 0.022)
        shade = shade * (1 - 0.35 * g)
    pg = pg * shade[..., None]
    # 삼각형 그물마다 아핀 변환으로 찍는다
    out = desk_bg(r, CW * 3 // 4, CH * 3 // 4, SCENE[doc][0])
    clutter(r, out, SCENE[doc][1])
    out = cv2.resize(out, (CW, CH), interpolation=cv2.INTER_CUBIC)
    mask = np.zeros((CH, CW), np.float32)
    canvas = np.zeros((CH, CW, 3), np.float32)
    S = np.stack([us * (w - 1), vs * (h - 1)], -1)
    D = np.stack([X, Y], -1)
    order = [(i, j) for i in range(gh) for j in range(gw)]
    if kind == "corner":                                  # 말려 넘어온 곳(카메라에 가까운 곳)이 앞을 가린다
        order.sort(key=lambda q: P[q[0], q[1], 2])
    for i, j in order:
            for tri in (((i, j), (i, j + 1), (i + 1, j)), ((i + 1, j + 1), (i + 1, j), (i, j + 1))):
                s = np.float32([S[a, b] for a, b in tri])
                dd = np.float32([D[a, b] for a, b in tri])
                x0, y0 = np.floor(dd.min(0)).astype(int)
                x1, y1 = np.ceil(dd.max(0)).astype(int) + 1
                x0, y0, x1, y1 = max(0, x0), max(0, y0), min(CW, x1), min(CH, y1)
                if x1 <= x0 or y1 <= y0:
                    continue
                sx0, sy0 = np.floor(s.min(0)).astype(int) - 2
                sx1, sy1 = np.ceil(s.max(0)).astype(int) + 3
                sx0, sy0, sx1, sy1 = max(0, sx0), max(0, sy0), min(w, sx1), min(h, sy1)
                e1, e2 = dd[1] - dd[0], dd[2] - dd[0]
                if e1[0] * e2[1] - e1[1] * e2[0] < 0:      # 뒷면이 보인다
                    k = 0.86
                    m = np.zeros((y1 - y0, x1 - x0), np.uint8)
                    cv2.fillConvexPoly(m, np.round((dd - [x0, y0]) * 4).astype(np.int32), 1, lineType=cv2.LINE_8, shift=2)
                    sel = (m > 0) & (mask[y0:y1, x0:x1] == 0)
                    canvas[y0:y1, x0:x1][sel] = np.float32([228, 231, 233]) * k
                    mask[y0:y1, x0:x1][sel] = 1
                    continue
                A = cv2.getAffineTransform((s - [sx0, sy0]).astype(np.float32), (dd - [x0, y0]).astype(np.float32))
                patch = cv2.warpAffine(pg[sy0:sy1, sx0:sx1], A, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
                m = np.zeros((y1 - y0, x1 - x0), np.uint8)
                cv2.fillConvexPoly(m, np.round((dd - [x0, y0]) * 4).astype(np.int32), 1, lineType=cv2.LINE_8, shift=2)
                sel = (m > 0) & (mask[y0:y1, x0:x1] == 0)
                canvas[y0:y1, x0:x1][sel] = patch[sel]
                mask[y0:y1, x0:x1][sel] = 1
    if kind in BOOK:
        spine, *thick = BOOK[kind]
        T = max(thick) * short
        B = P.copy()                                      # 그림자는 책 덩이의 것: 바닥에 닿은 표지에서 시작한다
        B[..., 0] *= 1.045
        B[..., 1] *= 1.012
        B[..., 2] = -0.5 * T
        B[gh // 2, gw // 2, 2] = 0
        out *= (1 - shadow(B + [0, 0, T], R, dist, fpx, cx, cy, L, short, CW, CH))[..., None]

        def proj(q):
            q = q @ R.T
            return np.stack([fpx * q[:, 0] / (q[:, 2] + dist) + cx, fpx * q[:, 1] / (q[:, 2] + dist) + cy], -1)
        book_body(r, out, z, spine, thick, w, h, short, proj)
    else:
        out *= (1 - shadow(P, R, dist, fpx, cx, cy, L, short, CW, CH))[..., None]
    mk = cv2.GaussianBlur(mask, (0, 0), 0.7)[..., None]
    out = out * (1 - mk) + canvas * mk
    # 쪽 자리 → 사진 자리(평평하다고 볼 때): 자석·압정·넘긴 앞장을 놓는다
    T = np.float64([[1, 0, -w / 2], [0, 1, -h / 2], [0, 0, 1]])
    H = np.float64([[fpx, 0, cx], [0, fpx, cy], [0, 0, 1]]) @ np.stack([R[:, 0], R[:, 1], [0, 0, dist]], 1) @ T
    at = lambda x, y: (lambda q: (q[0] / q[2], q[1] / q[2]))(H @ np.float64([x * w, y * h, 1]))
    if kind == "staple":
        flipped(out, H, w, h, page("6_lab", A4, FINE), r, FINE / 2)
    if kind == "magnet":
        for x, c in ((0.13, (60, 60, 214)), (0.87, (196, 120, 40))):
            ball(out, *at(x, 0.008), 0.030 * CW, c)
    if kind == "pin":
        ball(out, *at(0.5, 0.017), 0.0165 * CW, (52, 170, 60), True)
        ball(out, *at(0.045, 0.016), 0.0165 * CW, (52, 52, 220), True)
        ball(out, *at(0.955, 0.016), 0.0165 * CW, (52, 52, 220), True)
    gx = np.linspace(r.uniform(0.8, 0.95), r.uniform(0.98, 1.05), CW)[None, :]
    gy = np.linspace(r.uniform(0.86, 1.0), r.uniform(0.95, 1.04), CH)[:, None]
    out *= (gx * gy)[..., None]
    out = cv2.GaussianBlur(out, (0, 0), r.uniform(0.6, 1.0))
    out += np.random.default_rng(r.randint(0, 9999)).normal(0, r.uniform(2, 4), out.shape)
    return out.clip(0, 255).astype(np.uint8)


def main():
    os.makedirs(OUT, exist_ok=True)
    only = set(sys.argv[2].split(",")) if len(sys.argv) > 2 else None      # 몇 장만 다시: … <폴더> stars,math
    for f in os.listdir(OUT) if not only else []:
        os.remove(os.path.join(OUT, f))
    r = random.Random(2026)
    tot = 0
    for i, (doc, kind, size) in enumerate(DOCS):
        if only and doc[2:] not in only:
            continue
        r = random.Random(2026 + i)
        im = page(doc, size, FINE)
        if only:
            im.save(os.path.join(OUT, doc[2:] + "_page.png"))
        ph = photo(r, im, kind, doc)
        name = f"{i + 1:02d}_{doc[2:]}_{kind}.jpg"
        p = os.path.join(OUT, name)
        cv2.imwrite(p, ph, [cv2.IMWRITE_JPEG_QUALITY, 84])
        tot += os.path.getsize(p)
        print(name, ph.shape[1], ph.shape[0], os.path.getsize(p) // 1024, "KB", flush=True)
    print("합계", round(tot / 1e6, 1), "MB")


if __name__ == "__main__":
    main()
