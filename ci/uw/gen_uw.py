"""휜 종이 사진과 정답 격자를 만든다: 낱장, 옆쪽이 딸려 온 책·신문. 정답은 '찍으려던 쪽'만의 45x31 격자(그림 좌표 0..1).
진짜 스캔은 쓰지 않는다(모두 만든 그림)."""
import glob, math, os
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

IW, IH = 488, 712
KO = "가나다라마바사아자차카타파하고노도로모보소오조초코토포호구누두루무부수우주추은는이을를의에서과와한할합니다습있없것수학교생물리화지구문제풀이정답그림표실험관찰결과학생선생님우리나라세계시간공부방법"
EN = "etaoinshrdlucmfwypvbgkETAOINSHRDL0123456789"


class Pages:
    """신문·교과서·시험지처럼 생긴 쪽(글은 뜻 없는 글자). 모델은 4~6px짜리 글줄만 보므로 배치와 농담만 닮으면 된다"""
    def __init__(s, fonts, seed, n=70):
        q = np.random.default_rng(seed)
        fs = []
        for p in sorted(glob.glob(os.path.join(fonts, "*.[ot]tf"))):
            try:
                f = ImageFont.truetype(p, 30)
                if f.getlength("가나다") > 45 and f.getmask("각").getbbox() and f.getmask("각").getbbox() != f.getmask("힣").getbbox():
                    fs.append(p)
            except OSError:
                pass
        s.fs = fs
        s.P = [s.make(q) for _ in range(n)]

    def text(s, q, n, en):
        t = ""
        while len(t) < n:
            t += "".join(q.choice(list(EN if en else KO), int(q.integers(2, 6)))) + " "
        return t

    def make(s, q):
        W, H = 1000, int(1000 * q.uniform(1.25, 1.55))
        im = Image.new("RGB", (W, H), (255, 255, 255))
        d = ImageDraw.Draw(im)
        f = lambda z: ImageFont.truetype(s.fs[int(q.integers(len(s.fs)))], int(z))
        kind = q.choice(["news", "news", "book", "exam", "table", "sparse", "dark"])
        ink = tuple(int(v) for v in (q.integers(0, 90, 3) if q.random() < .3 else [int(q.integers(0, 80))] * 3))
        m = int(q.uniform(35, 110))
        y = int(q.uniform(30, 90))
        en = q.random() < .2
        if q.random() < .7:                                       # 머리말
            d.text((m if q.random() < .5 else W * .6, y - 15), s.text(q, 14, en), ink, f(17))
        if q.random() < .75:                                      # 제목
            z = q.uniform(30, 75)
            for _ in range(int(q.integers(1, 3))):
                d.text((m, y + 10), s.text(q, int(q.uniform(.4, .95) * (W - 2 * m) / z), en), ink, f(z)); y += int(z * 1.25)
            y += 25
        if q.random() < .4:
            d.rectangle((m, y, W - m, y + int(q.integers(2, 26))), fill=tuple(int(v) for v in q.integers(40, 230, 3))); y += 40
        nc = {"news": int(q.integers(3, 6)), "book": 1, "exam": 2, "table": 1, "sparse": 1, "dark": int(q.integers(1, 4))}[kind]
        gap = int(q.uniform(18, 45))
        cw = (W - 2 * m - gap * (nc - 1)) / nc
        z = q.uniform(13, 17) if nc > 2 else q.uniform(17, 26)
        lead = z * q.uniform(1.35, 2.0)
        body = f(z)
        per = max(4, int(cw / max(4., body.getlength(s.text(q, 40, en)) / 40)))
        for c in range(nc):
            x, yy = m + c * (cw + gap), y
            bot = H - q.uniform(30, 110)
            while yy < bot - lead:
                r = q.random()
                if r < (.03 if kind != "sparse" else .12):         # 그림·사진
                    h = q.uniform(.4, .9) * cw * (1 if nc > 1 else .5)
                    w = cw * (1 if q.random() < .7 else q.uniform(.4, .9))
                    if yy + h < bot:
                        a = cv2.resize(q.integers(0, 256, (int(q.integers(3, 14)), int(q.integers(3, 14)), 3), np.uint8), (int(w), int(h)), interpolation=cv2.INTER_CUBIC)
                        im.paste(Image.fromarray((a * q.uniform(.5, 1)).astype(np.uint8)), (int(x), int(yy)))
                        yy += h + lead
                elif r < .06:
                    d.line((x, yy + lead / 2, x + cw, yy + lead / 2), ink, int(q.integers(1, 4))); yy += lead
                elif r < .09:
                    yy += lead * q.uniform(1, 6 if kind == "sparse" else 2.5)
                elif r < .11 or (kind == "table" and r < .3):      # 표·상자
                    nr, k, h = int(q.integers(1, 7)), int(q.integers(1, 6)), lead * q.uniform(1.1, 2)
                    if yy + nr * h < bot:
                        for i in range(nr + 1): d.line((x, yy + i * h, x + cw, yy + i * h), ink, 2)
                        for i in range(k + 1): d.line((x + i * cw / k, yy, x + i * cw / k, yy + nr * h), ink, 2)
                        for i in range(nr):
                            for j in range(k): d.text((x + j * cw / k + 6, yy + i * h + 3), s.text(q, max(2, per // k // 2), en), ink, body)
                        yy += nr * h + lead
                elif r < .14:
                    d.text((x, yy), s.text(q, per // 2, en), tuple(int(v) for v in q.integers(0, 170, 3)), f(z * 1.3)); yy += lead * 1.4
                else:
                    for i in range(int(q.integers(2, 12))):
                        if yy > bot - lead: break
                        d.text((x, yy), s.text(q, per, en)[:per], ink, body); yy += lead
        a = np.asarray(im)[..., ::-1]
        if kind == "dark" and q.random() < .3:
            a = 255 - a
        return a.copy()


def sheet(q, spine, n=161):
    """한 쪽의 단면: 가로로 간 길이 s → (x, z). 제본이 있으면 거기서 솟아 볼록하게 넘어가고(볼록), 바깥으로 갈수록 눕는다. 종이는 늘어나지 않는다"""
    s = np.linspace(0, 1, n)
    if spine:
        t = q.uniform(.03, .3)
        a = q.uniform(.15, 1.25) * np.exp(-s / t) - q.uniform(0, .3) * np.exp(-((s - q.uniform(.2, .7)) / q.uniform(.15, .5)) ** 2)
    else:
        a = q.uniform(-.5, .5) * np.cos(np.pi * s) * (q.random() < .6) + q.uniform(-.25, .25) * np.sin(2 * np.pi * s + q.uniform(0, 6)) * (q.random() < .4)
    if q.random() < .3:                                            # 바깥쪽 끝이 들리거나 말림
        a = a + q.uniform(-.2, .9) * np.clip((s - q.uniform(.6, .9)) / .3, 0, 1)
    ds = 1 / (n - 1)
    cum = lambda v: np.r_[0, np.cumsum((v[1:] + v[:-1]) / 2) * ds]
    return s, cum(np.cos(a)), cum(np.sin(a))


def mesh(q, spine, side, asp, share):
    """쪽 하나 → 격자점의 3차원 자리 (45, 61, 3). side=+1이면 제본에서 오른쪽으로"""
    s, x0, z0 = sheet(q, spine)
    _, x1, z1 = sheet(q, spine)
    mix = q.uniform(0, .5) if spine else q.uniform(0, 1)
    u = np.linspace(0, 1, 61)
    if spine: u = u ** 1.4                                         # 휜 곳을 촘촘히
    v = np.linspace(0, 1, 45)
    k = (v[:, None] if q.random() < .5 else 1 - v[:, None]) * mix
    at = lambda f: np.interp(u, s, f)[None]
    X, Z = at(x0) * (1 - k) + at(x1) * k, at(z0) * (1 - k) + at(z1) * k
    Y = np.repeat(v[:, None], 61, 1) * asp
    if not spine:                                                  # 낱장: 세로로도 휘고, 구겨지고, 귀퉁이가 들린다
        if q.random() < .4: Z = Z + q.uniform(-.06, .06) * np.sin(np.pi * v[:, None] * q.uniform(.6, 1.6) + q.uniform(0, 3))
        if q.random() < .25:
            for _ in range(int(q.integers(2, 12))):
                t = q.uniform(0, np.pi)
                Z = Z + q.uniform(-.015, .015) * np.maximum(0, 1 - np.abs((u[None] - .5) * np.cos(t) + (v[:, None] - .5) * 1.4 * np.sin(t) - q.uniform(-.5, .5)) / q.uniform(.05, .25))
        if q.random() < .25:
            a, b = (u[None] if q.random() < .5 else 1 - u[None]), (v[:, None] if q.random() < .5 else 1 - v[:, None])
            Z = Z + q.uniform(.05, .25) * np.clip((a + b - 1.3) / .7, 0, None) ** 2
    else:
        Z = Z + share["z"] * v[:, None] + share["b"] * np.sin(np.pi * v[:, None])
        X = X + share["x"] * (v[:, None] - .5) * u[None]
    return u, v, np.stack([side * X, Y, -Z], -1)


def back(q, h, w):
    """책상: 단색에 무늬·결·얼룩"""
    c = np.float32(q.uniform(20, 235, 3)) if q.random() < .3 else np.float32([1, 1, 1]) * q.uniform(25, 225) + np.float32([-1, 0, 1]) * q.uniform(-10, 60)
    a = np.repeat(np.repeat(c[None, None], h, 0), w, 1)
    for _ in range(int(q.integers(1, 5))):
        n = q.normal(0, 1, (int(q.choice([2, 6, 30, h // 3])), int(q.choice([2, 6, 30, w // 3]))) ).astype(np.float32)
        a += cv2.resize(n, (w, h), interpolation=cv2.INTER_CUBIC)[..., None] * q.uniform(1, 22) * np.float32(q.uniform(.6, 1.2, 3))
    for _ in range(int(q.integers(0, 5))):                         # 모서리·물건
        p = (q.uniform(-.3, 1.3, (4, 2)) * [w, h]).astype(np.int32)
        cv2.fillConvexPoly(a, cv2.convexHull(p), q.uniform(0, 250, 3).tolist(), cv2.LINE_AA)
    return a


def white(q, h, w, lev):
    """종이와 색이 거의 같은 책상(흰 책상·흰 식탁보·흰 종이 더미 위, 1066). 그 위에 놓인 회색 패드·공책, 아래로 보이는 어두운 바닥"""
    c = lev * (1 + np.float32([1, 0, -1]) * q.uniform(-.03, .03))
    a = np.repeat(np.repeat(np.float32(c)[None, None], h, 0), w, 1)
    a += (q.normal(0, 1, (h // 3, w // 3)).astype(np.float32).repeat(3, 0).repeat(3, 1)[..., None] * q.uniform(0, 5) if h % 3 == 0 and w % 3 == 0
          else cv2.resize(q.normal(0, 1, (h // 3, w // 3)).astype(np.float32), (w, h))[..., None] * q.uniform(0, 5))
    n = cv2.resize(q.normal(0, 1, (3, 3)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    a += n[..., None] * q.uniform(2, 14)                           # 넓은 그늘
    line = lambda: (q.uniform(-.2, 1.2), q.uniform(-.35, .35))
    for _ in range(int(q.integers(0, 4))):                         # 책상 끝 너머 바닥, 회색 패드, 다른 물건: 그림을 가로지르는 곧은 변
        m, s = line()
        side = int(q.integers(4))
        y, x = np.mgrid[0:h:3, 0:w:3] / np.float32([[[h]], [[w]]])
        f = {0: y - .25 * m - s * (x - .5), 1: 1 - y - .25 * m - s * (x - .5), 2: x - .2 * m - s * (y - .5), 3: 1 - x - .2 * m - s * (y - .5)}[side]
        on = cv2.resize((f < 0).astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR) > .5
        d = np.float32(q.uniform(.3, 1) * np.float32([1, 1, 1]) * q.uniform(20, 170) + q.uniform(-18, 18, 3))
        a[on] = d + n[on][:, None] * q.uniform(0, 12)
        if q.random() < .3:                                        # 체크무늬 옷·줄무늬
            z = (np.sin(np.arange(w) * q.uniform(.05, .3))[None] * np.sin(np.arange(h) * q.uniform(.05, .3))[:, None]).astype(np.float32)
            a[on] += z[on][:, None] * q.uniform(10, 60)
    for _ in range(int(q.integers(0, 3))):                         # 컵·다른 흰 종이
        x, y = q.uniform(0, w), q.uniform(0, h)
        if q.random() < .5: cv2.ellipse(a, (int(x), int(y)), (int(q.uniform(40, 160)), int(q.uniform(40, 160))), 0, 0, 360, (np.float32([1, 1, 1]) * q.uniform(120, 235)).tolist(), -1, cv2.LINE_AA)
        else: cv2.fillConvexPoly(a, np.int32(cv2.boxPoints(((x, y), (q.uniform(150, 600), q.uniform(150, 800)), q.uniform(0, 90)))), (np.float32([1, 1, 1]) * q.uniform(200, 245)).tolist(), cv2.LINE_AA)
    return a


def coil(q, out, ids, E, px):
    """스프링 제본: 쪽의 제본 쪽 변(E: 위→아래 점들)을 따라 고리와 구멍. 고리는 종이 안쪽 구멍에서 바깥으로 둥글게 나간다"""
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(E, axis=0), axis=1))]
    n = int(q.integers(16, 46))
    t = np.linspace(.03, .97, n) * s[-1]
    P = np.stack([np.interp(t, s, E[:, i]) for i in (0, 1)], 1)
    c = E.mean(0)
    inn = np.sign(px - c[0])                                       # 종이 쪽
    a, b = q.uniform(.008, .02) * s[-1], q.uniform(.012, .035) * s[-1]
    col = (np.float32([1, 1, 1]) * (q.uniform(10, 70) if q.random() < .75 else q.uniform(170, 235))).tolist()
    w = max(2, int(q.uniform(.0018, .0045) * s[-1]))
    for x, y in P:
        h = (int(x + inn * a), int(y))
        cv2.circle(out, h, w + 2, (np.float32([1, 1, 1]) * q.uniform(60, 190)).tolist(), -1, cv2.LINE_AA)
        for dy in ((0,) if q.random() < .4 else (-w, w)):
            cv2.ellipse(out, (int(x + inn * (a - b) / 2), int(y + dy)), (int((a + b) / 2), max(2, int(.35 * (a + b)))), q.uniform(-4, 4), 180, 360, col, w, cv2.LINE_AA)


def paint(q, uv, ids, dep, M, u, v, D, n):
    """그물 칸마다 (u, v)를 적는다. 가까운 것이 앞을 가린다"""
    h, w = ids.shape
    for i in range(0, len(v) - 1, 2):
        for j in range(0, len(u) - 1, 2):
            I, J = [i, i, i + 2, i + 2], [j, j + 2, j + 2, j]
            p = M[I, J].astype(np.float32)
            x0, y0 = np.floor(p.min(0)).astype(int); x1, y1 = np.ceil(p.max(0)).astype(int) + 1
            x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
            if x1 <= x0 or y1 <= y0: continue
            e, f = p[1] - p[0], p[3] - p[0]
            if e[0] * f[1] - e[1] * f[0] <= 0.05: continue         # 뒤집혀 안 보이는 칸
            m = np.zeros((y1 - y0, x1 - x0), np.uint8)
            cv2.fillConvexPoly(m, np.round((p - [x0, y0]) * 16).astype(np.int32), 1, cv2.LINE_8, 4)
            z = D[I, J].mean()
            on = (m > 0) & (z < dep[y0:y1, x0:x1])
            if not on.any(): continue
            A = cv2.getPerspectiveTransform(p, np.float32([[u[j], v[i]], [u[j + 2], v[i]], [u[j + 2], v[i + 2]], [u[j], v[i + 2]]]))
            yy, xx = np.nonzero(on)
            t = A @ np.stack([xx + x0, yy + y0, np.ones(len(xx))])
            uv[y0:y1, x0:x1][on] = (t[:2] / t[2]).T
            ids[y0:y1, x0:x1][on] = n
            dep[y0:y1, x0:x1][on] = z


def sample(q, P, kind=None, desk=None):
    """→ (그림 uint8 BGR 712x488, 격자 45x31x2 (0..1), 무게 45x31)"""
    kind = kind or q.choice(["spread", "single"], p=[.62, .38])
    pg = P.P[int(q.integers(len(P.P)))]
    asp = pg.shape[0] / pg.shape[1]
    sp = kind == "spread"
    desk = desk if desk is not None else q.random() < .5           # 종이와 색이 비슷한 책상
    side = int(q.choice([-1, 1]))                                  # +1: 제본이 왼쪽인 오른쪽 쪽
    share = dict(z=q.uniform(-.12, .12), b=q.uniform(-.05, .05), x=q.uniform(-.05, .05))
    L = [mesh(q, sp, side if sp else 1, asp, share)]
    if sp: L.append(mesh(q, True, -side, asp, share))
    rx, ry, rz = q.normal(0, .16), q.normal(0, .14), q.normal(0, .07)
    if q.random() < .3: rx -= q.uniform(0, .45)
    cx, sx, cy, sy, cz, sz = math.cos(rx), math.sin(rx), math.cos(ry), math.sin(ry), math.cos(rz), math.sin(rz)
    R = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]]) @ np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]]) @ np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    mid = np.array([.5 * (side if sp else 1), asp / 2, 0])
    dist = q.uniform(1.3, 3.2) * asp
    G = []
    for u, v, M in L:
        C = (M - mid) @ R.T
        C[..., 2] += dist
        G.append((u, v, C[..., :2] / C[..., 2:], C[..., 2], M))
    t = G[0][2]
    lo, hi = t.reshape(-1, 2).min(0), t.reshape(-1, 2).max(0)
    b = (hi - lo)
    e = lambda big: q.uniform(.0, .06) if q.random() < .6 else q.uniform(0, big)
    pad = [e(.35), e(.25), e(.35), e(.25)]                         # 왼 위 오른 아래
    if sp: pad[0 if side == 1 else 2] = q.choice([q.uniform(0, .12), q.uniform(.05, .6)])
    if q.random() < .12: pad[int(q.integers(4))] = -q.uniform(0, .04)       # 끝이 조금 잘린 사진
    a, z = lo - b * pad[:2], hi + b * pad[2:]
    S = 2
    w, h = IW * S, IH * S
    k = np.array([w, h]) / (z - a)
    uv, ids, dep = np.zeros((h, w, 2), np.float32), np.zeros((h, w), np.uint8), np.full((h, w), 1e9, np.float32)
    for n, (u, v, p, D, M) in enumerate(G):
        # 왼쪽 쪽은 제본이 오른쪽: u를 뒤집어 늘 왼→오른쪽으로 적는다
        p2 = (p - a) * k
        if sp and (side if n == 0 else -side) == -1: u, p2, D = 1 - u[::-1], p2[:, ::-1], D[:, ::-1]
        paint(q, uv, ids, dep, p2, u, v, D, n + 1)
    tone = q.uniform(.75, .97)
    lift = q.uniform(0, 25)
    out = white(q, h, w, (255 * tone * q.uniform(.86, 1) + lift) * q.uniform(.93, 1.05)) if desk else back(q, h, w)
    if q.random() < .5:                                            # 종이가 드리운 그늘, 밑에 깔린 쪽들
        on = (ids > 0).astype(np.uint8)
        dx, dy = q.uniform(-14, 14, 2)
        sh = cv2.GaussianBlur(cv2.warpAffine(on.astype(np.float32), np.float32([[1, 0, dx], [0, 1, dy]]), (w, h)), (0, 0), q.uniform(2, 14))
        out *= (1 - q.uniform(.03 if desk else .15, .25 if desk else .6) * sh)[..., None]
        if q.random() < .5:
            for i in range(int(q.integers(2, 10)), 0, -1):
                mm = cv2.warpAffine(on, np.float32([[1, 0, dx * i / 7], [0, 1, abs(dy) * i / 7]]), (w, h))
                out[mm > 0] = q.uniform(150, 235)
    tint = np.float32([1, 1, 1]) - np.float32([1, .5, .2]) * q.uniform(0, .16)
    li = np.array([q.uniform(-1, 1), q.uniform(-1, 1), -q.uniform(.7, 2)]); li /= np.linalg.norm(li)
    for n, (u, v, p, D, M) in enumerate(G):
        on = ids == n + 1
        if not on.any(): continue
        src = pg if n == 0 else P.P[int(q.integers(len(P.P)))]
        H, W = src.shape[:2]
        c = cv2.remap(src, uv[..., 0] * (W - 1), uv[..., 1] * (H - 1), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
        nr = np.cross(np.gradient(M, axis=0), np.gradient(M, axis=1)); nr /= np.linalg.norm(nr, axis=-1, keepdims=True) + 1e-9
        nr *= np.sign(nr[..., 2:]) * -1
        lam = np.clip((nr * li).sum(-1), 0, 1).astype(np.float32)
        s = q.uniform(.35, .7); lam = 1 - s + s * lam / max(.2, lam.max())
        lu = uv[..., 0] if not (sp and (side if n == 0 else -side) == -1) else 1 - uv[..., 0]
        col = np.interp(lu, u, np.arange(len(u))).astype(np.float32)
        sd = cv2.remap(lam, col, uv[..., 1] * (len(v) - 1), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        if sp: sd = sd * (1 - q.uniform(0, .5) * np.exp(-lu / q.uniform(.01, .06)))
        c = c * tone * q.uniform(.97, 1.01) * tint * sd[..., None] + lift
        if desk and q.random() < .5:                               # 뒷면 비침·넓은 그늘(폰과 손의 그늘)
            c = c * (1 - q.uniform(0, .3) * np.clip(cv2.resize(q.normal(0, 1, (4, 3)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC), 0, 1.5))[..., None]
        out[on] = c[on]
    if q.random() < (.45 if sp else .12):                          # 스프링 제본 책·공책(1066)
        u, v, p, D, M = G[0]
        e = (p[:, 0] - a) * k                                      # u=0이 제본 쪽
        if sp or q.random() < .5: coil(q, out, ids, e.astype(np.float64), float(((p - a) * k).reshape(-1, 2).mean(0)[0]))
    if q.random() < .15:                                           # 손가락·물건이 가장자리를 가린다
        x, y = [(q.uniform(0, w), h), (0, q.uniform(0, h)), (w, q.uniform(0, h))][int(q.integers(3))]
        cv2.ellipse(out, (int(x), int(y)), (int(q.uniform(30, 90)), int(q.uniform(50, 140))), q.uniform(0, 180), 0, 360, (q.uniform(90, 160), q.uniform(120, 185), q.uniform(170, 235)), -1, cv2.LINE_AA)
    g = lambda n: np.linspace(q.uniform(.75, 1.12), q.uniform(.75, 1.12), n, dtype=np.float32)
    out = out * g(w)[None, :, None] * g(h)[:, None, None] * np.float32(q.uniform(.88, 1.1, 3))
    out = cv2.GaussianBlur(out, (0, 0), q.uniform(.3, 2.2))
    if q.random() < .3:                                            # 한쪽만 초점이 나감
        t = np.clip(np.linspace(q.uniform(-1.5, .5), q.uniform(.5, 1.5), w, dtype=np.float32), 0, 1)[None, ::int(q.choice([-1, 1])), None]
        out = out * (1 - t) + cv2.GaussianBlur(out, (0, 0), q.uniform(2, 7)) * t
    out = cv2.resize(out, (IW, IH), interpolation=cv2.INTER_AREA)
    out += q.normal(0, q.uniform(.5, 6), out.shape)
    u, v, p, D, M = G[0]
    p = (p - a) * k / [w, h]
    if sp and side == -1: u, p = 1 - u[::-1], p[:, ::-1]
    gu = np.linspace(0, 1, 31)
    y = np.stack([[np.interp(gu, u, p[i, :, c]) for i in range(45)] for c in (0, 1)], -1).astype(np.float32)
    # 다른 것에 가려진 자리(골 너머로 접혀 안 보이는 곳)와 그림 밖은 덜 믿는다
    px = np.clip((y * [w, h]).astype(int), 0, [w - 1, h - 1])
    seen = cv2.dilate((ids == 1).astype(np.uint8), np.ones((9, 9), np.uint8))[px[..., 1], px[..., 0]] > 0
    ins = (y > -.01).all(-1) & (y < 1.01).all(-1)
    return out.clip(0, 255).astype(np.uint8), y, np.where(seen & ins, 1, .3).astype(np.float32)


if __name__ == "__main__":
    import sys, time
    P = Pages(sys.argv[1], 1, 12)
    q = np.random.default_rng(int(sys.argv[3]) if len(sys.argv) > 3 else 5)
    t = time.time(); o = []
    for i in range(12):
        im, y, wt = sample(q, P, None, (i % 3 != 2) if len(sys.argv) > 4 else None); im = im.copy()
        for i in list(range(0, 45, 4)): cv2.polylines(im, [np.int32(y[i] * [IW, IH])], False, (0, 200, 0), 1, cv2.LINE_AA)
        for j in range(0, 31, 3): cv2.polylines(im, [np.int32(y[:, j] * [IW, IH])], False, (0, 200, 0), 1, cv2.LINE_AA)
        o.append(im)
    print("한 장", (time.time() - t) / 12, "초")
    cv2.imwrite(sys.argv[2], np.vstack([np.hstack(o[:6]), np.hstack(o[6:])]))
