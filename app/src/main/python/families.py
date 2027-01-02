"""그래프의 곡선을 아는 함수로(1066, 사용자: "수학 수식에서 자주 등장하는 그래프 개형은 미리 알아놓으면", "문제에 그래프 식이 나오는 경우가 있으니 그렇게").
뼈대를 토막마다 맞추면 구겨진 종이의 흔들림을 그대로 따라가, 포물선의 한쪽 팔이 곧은 선이 되거나 축의 반쪽과 곡선이 한 줄로 이어졌다.
→ 좌표축이 있는 그림은 잉크를 통째로 본다: 가로·세로축을 빼고 남은 점들을 직선·포물선·삼차·사차·유리·무리·지수·로그·사인 가운데
가장 단순하게 맞는 함수 몇 개로 나눈다. 거의 모든 잉크가 설명될 때만 바꾸고, 하나라도 남으면 손대지 않는다."""
import re

import numpy as np

# 이름: (쓰는 수의 개수, 비선형 수 후보를 내는 함수, 밑함수들)
POLY = {"line": 2, "quad": 3, "cubic": 4, "quart": 5, "free": 8}      # free: 이름은 모르지만 한 줄로 매끈한 함수
ORDER = ("line", "quad", "cubic", "quart", "sqrt", "frac", "exp", "log", "sin", "free")
COST = dict(line=2, quad=3, sqrt=3, frac=3, exp=3, log=3, cubic=4, sin=4, quart=5, free=8)


def _grid(name, x0, x1):
    """비선형 수 하나의 후보. x는 가운데 0, 반너비 1로 맞춘 값"""
    if name in POLY:
        return [0.0]
    if name == "exp":
        g = np.geomspace(0.5, 7, 16)
        return list(np.r_[-g, g])
    if name == "sin":
        return list(np.geomspace(1.4, 40, 60))
    s = np.r_[0.0, np.geomspace(0.01, 2.5, 22)]      # 무리·로그·유리: 점근선(시작점)은 그려진 범위 밖에
    return [(1, x0 - d) for d in s] + [(-1, x1 + d) for d in s]


def _base(name, p, x):
    return _bases(name, [p], x)[0]


def _bases(name, ps, x):
    """후보마다의 밑함수 값 (후보, 점, 수)"""
    if name in POLY:
        return np.stack([x ** k for k in range(POLY[name])], 1)[None]
    o = np.ones((len(ps), len(x)))
    if name == "exp":
        return np.stack([np.exp(np.clip(np.asarray(ps)[:, None] * x, -30, 30)), o], 2)
    if name == "sin":
        t = np.asarray(ps)[:, None] * x
        return np.stack([np.sin(t), np.cos(t), o], 2)
    q = np.asarray(ps, float)
    z = np.maximum(q[:, :1] * (x - q[:, 1:]), 1e-4)
    return np.stack([np.sqrt(z) if name == "sqrt" else np.log(z + 1e-3) if name == "log" else 1 / (z + 0.02), o], 2)


class Curve:
    def __init__(self, name, p, c, mx, sx, x0, x1):
        self.name, self.p, self.c, self.mx, self.sx, self.x0, self.x1 = name, p, c, mx, sx, x0, x1

    def y(self, x):
        return _base(self.name, self.p, (np.asarray(x, float) - self.mx) / self.sx) @ self.c

    def off(self, P):
        """점과 곡선 사이의 거리(가파른 곳에서도 어림이 맞게 기울기로 나눈다)"""
        y = self.y(P[:, 0])
        h = 0.5
        s = (self.y(P[:, 0] + h) - self.y(P[:, 0] - h)) / (2 * h)
        return np.abs(y - P[:, 1]) / np.sqrt(1 + s * s)


def fit(P, names, tol, heavy=None):
    """점들에 이름난 함수들을 맞춘다 → [(어긋남, Curve)] (어긋남 = 거리의 제곱평균제곱근).
    heavy(점들): 더 지켜야 할 점의 무게(축과 만나는 곳)"""
    x0, x1 = float(P[:, 0].min()), float(P[:, 0].max())
    if x1 - x0 < 4 * tol:
        return []
    mx, sx = (x0 + x1) / 2, (x1 - x0) / 2
    Q = P[:: max(1, len(P) // 90)]
    x = (Q[:, 0] - mx) / sx
    v = np.ones(len(Q)) if heavy is None else heavy(Q)
    out = []
    h = 1e-3
    for name in names:
        ps = _grid(name, -1.0, 1.0)
        B = _bases(name, ps, x)
        D = (_bases(name, ps, x + h) - _bases(name, ps, x - h)) / (2 * h * sx)
        w = np.ones(B.shape[:2])
        for _ in range(3):                           # 가파른 곳은 세로 어긋남이 크게 보인다 → 기울기로 나눠 다시
            A = B * (w * v)[..., None]
            M = np.einsum("gni,gnj->gij", A, A)
            M += np.eye(M.shape[1]) * 1e-9 * np.trace(M, axis1=1, axis2=2)[:, None, None]
            c = np.linalg.solve(M, np.einsum("gni,gn->gi", A, Q[:, 1] * w * v)[..., None])[..., 0]
            w = 1 / np.sqrt(1 + np.einsum("gni,gi->gn", D, c) ** 2)
        r = np.sqrt((((np.einsum("gni,gi->gn", B, c) - Q[:, 1]) * w) ** 2).mean(1))
        k = int(np.argmin(np.where(np.isfinite(r), r, 1e9)))
        out.append((float(r[k]), Curve(name, ps[k], c[k], mx, sx, x0, x1)))
    return out


def choose(fits, hints, tol):
    """가장 단순하면서 맞는 것. 문제의 글이 가리키는 모양(hints)은 조금 더 어긋나도 고른다"""
    if not fits:
        return None
    low = min(r for r, _ in fits)
    ok = [(COST[c.name] - (1.5 if c.name in hints else 0), r, c) for r, c in fits
          if r <= tol and r <= (1.9 * low + 0.35 * tol if c.name in hints else 1.35 * low + 0.12 * tol)]
    return min(ok, key=lambda q: (q[0], q[1]))[1:] if ok else None


def hints(words):
    """식과 글에서: y = x² → 포물선, 삼차함수의 도함수 그래프 → 포물선, sin → 사인 …
    → (가능한 모양들, 그림 전체가 이 모양 하나라고 글이 못 박았으면 그 이름)"""
    s = " ".join(words)
    t = re.sub(r"\s|\\[,;:! ]|\\left|\\right|\\displaystyle", "", s)
    out = set()
    for m in re.finditer(r"(?:y|f(?:\^\{?\\prime\}?|')?\(x\)|g\(x\))=([^,가-힣]{1,60})", t):
        q = m.group(1)
        if re.search(r"\\(sin|cos)|\bsin|cos", q):
            out.add("sin")
        elif re.search(r"\\(log|ln)|ln|log", q):
            out.add("log")
        elif "\\sqrt" in q:
            out.add("sqrt")
        elif re.search(r"\\frac\{[^{}]*\}\{[^{}]*x", q):
            out.add("frac")
        elif re.search(r"\^\{?-?[^{}]*x", q):
            out.add("exp")
        else:
            d = [int(k) for k in re.findall(r"x\^\{?(\d)", q)]
            if d:
                out.add({2: "quad", 3: "cubic", 4: "quart"}.get(max(d), "quart"))
            elif "x" in q and len(q) < 16:
                out.add("line")
    eq = set(out)
    g = re.sub(r"\s|[$\\{}]", "", s)
    sure = None
    d = {"이차": 2, "삼차": 3, "사차": 4}
    for k, v in d.items():
        if k + "함수" in g or k + "곡선" in g:
            low = re.search(k + r"함수.{0,12}도함수.{0,24}그래프", g)        # 그려진 것은 도함수다
            n = {1: "line", 2: "quad", 3: "cubic", 4: "quart"}[v - 1 if low else v]
            out.add(n)
            if not eq and re.search(k + r"함수.{0,40}그래프", g):
                sure = n if sure in (None, n) else ""
    if "포물선" in g:
        out.add("quad")
    for k, v in (("지수함수", "exp"), ("로그함수", "log"), ("유리함수", "frac"), ("무리함수", "sqrt"), ("일차함수", "line")):
        if k in g:
            out.add(v)
    if len(eq) == 1:
        sure = next(iter(eq))
    return out, sure or None


def _runs(xs, gap):
    """x가 이어지는 구간들"""
    xs = np.sort(xs)
    k = np.nonzero(np.diff(xs) > gap)[0]
    return list(zip(np.r_[xs[:1], xs[k + 1]], np.r_[xs[k], xs[-1:]]))


def split(pieces, tol, hint=(), holes=(), least=0.985, sure=None, ya=None):
    """곡선 토막들(점 배열) → 함수들. 모두 설명하지 못하면 None.
    holes: 축이 지나가 잉크를 뺀 x 구간(거기서 끊긴 것은 끊긴 것이 아니다)"""
    pieces = [p for p in pieces if len(p) >= 4]
    if not pieces:
        return None
    R = np.vstack(pieces)
    tot = len(R)
    if tot < 20 * tol / 3:
        return None
    if sure:                                          # 글이 말한 모양 하나로 그림 전체: 종이가 구겨져 꽤 어긋나도, 축과 만나는 곳은 지키면서
        size = float(max(np.ptp(R[:, 0]), np.ptp(R[:, 1])))
        f = fit(R, (sure,), tol, None if ya is None else lambda Q: np.where(np.abs(Q[:, 1] - ya) < 0.06 * size, 2.5, 1.0))
        if f:
            d = f[0][1].off(R)
            cols = [R[np.abs(R[:, 0] - x) < tol, 1] for x in np.linspace(R[:, 0].min(), R[:, 0].max(), 15)[1:-1]]
            lo = [np.ptp(q) for q in cols if len(q)] or [1e9]
            if f[0][0] < 0.03 * size and d.max() < 0.075 * size and np.median(lo) < 0.12 * size:              # 함수 하나면 x마다 한 곳
                f[0][1].rms = f[0][0]
                return [f[0][1]]
    done = []
    left = np.ones(tot, bool)
    own = np.repeat(np.arange(len(pieces)), [len(p) for p in pieces])
    for _ in range(4):
        n = int(left.sum())
        if n <= (1 - least) * tot or n < 3 * tol:
            break
        big = [i for i in sorted(range(len(pieces)), key=lambda i: -int((left & (own == i)).sum())) if (left & (own == i)).sum() > max(2.5 * tol, 0.04 * tot)][:7]
        best = None
        sets = [(i,) for i in big] + [(i, j) for a, i in enumerate(big[:5]) for j in big[a + 1:5]]
        names = [k for k in ORDER if k in hint or k in ("line", "quad", "cubic")]
        for stage, q in [(0, q) for q in sets] + [(1, q) for q in sets]:
            if stage and best is not None and best[3] > 0.9 * n:      # 쉬운 모양으로 다 맞았으면 다른 것은 보지 않는다
                break
            P = R[left & np.isin(own, q)]
            for name in names if not stage else [k for k in ORDER if k not in names]:
                f = fit(P, (name,), tol)
                if not f or f[0][0] > tol:
                    continue
                c = f[0][1]
                for _k in range(3):                  # 맞는 점을 모두 불러 모아 다시 맞춘다
                    on = (c.off(R) < 2.2 * tol)
                    if (on & left).sum() < 8:
                        break
                    g = fit(R[on], (name,), tol)
                    if not g:
                        break
                    c = g[0][1]
                on = c.off(R) < 2.2 * tol
                got = int((on & left).sum())
                bonus = 0.06 * n if name in hint else 0
                s = got + bonus - COST[name] * 0.035 * n - 0.02 * n * len(done)
                if got >= 0.12 * tot and (best is None or s > best[0]):
                    best = s, on, c, got
        if best is None:
            return None
        on = best[1]
        pick = choose(fit(R[on], ORDER, tol), hint, tol)
        if pick is None:
            return None
        r, c = pick
        on &= c.off(R) < 2 * tol
        xs = R[on][:, 0]
        rs = _runs(xs, 3 * tol)                       # 끊긴 곳은 축이 지나간 자리여야 한다
        if any(not any(h0 - 2 * tol <= a[1] and b[0] <= h1 + 2 * tol for h0, h1 in holes) and b[0] - a[1] > 0.3 * (xs.max() - xs.min()) for a, b in zip(rs, rs[1:])):
            return None
        c.x0, c.x1, c.rms = float(xs.min()), float(xs.max()), r
        if np.percentile(c.off(R[on]), 96) > 1.6 * tol:
            return None
        done.append(c)
        left &= ~on
    return done if done and left.sum() <= (1 - least) * tot + tol else None


def line_of(c, u):
    """곡선의 점들(굽은 곳이 매끈하게 보이도록 길이를 고르게)"""
    x = np.linspace(c.x0, c.x1, 1500)
    y = c.y(x)
    s = np.r_[0, np.cumsum(np.hypot(np.diff(x), np.diff(y)))]
    k = np.linspace(0, s[-1], int(max(24, min(160, s[-1] / (5 * u)))))
    return np.c_[np.interp(k, s, x), np.interp(k, s, y)]


# ───────────── 그림에서 ─────────────

def _dense(it):
    import tangent
    if it.get("type") == "line" and not it.get("xf"):
        a, b = np.array([it["x1"], it["y1"]], float), np.array([it["x2"], it["y2"]], float)
        return np.linspace(a, b, int(np.linalg.norm(b - a)) + 2), float(it.get("sw") or 2)
    c = tangent.centre(it)
    if c is None:
        return None
    P, w = c
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    k = np.linspace(0, s[-1], int(s[-1]) + 2)
    return np.c_[np.interp(k, s, P[:, 0]), np.interp(k, s, P[:, 1])], w


def _column(g, x, y0, y1, r):
    """세로로 긴 잉크의 가운데 x(종이가 휘어 조금 굽었어도)와 위아래 끝. 아니면 None"""
    h = g[y0:y1]
    xs = np.arange(max(0, int(x - r)), min(g.shape[1], int(x + r) + 1))
    on = h[:, xs]
    rows = on.any(1)
    k = np.nonzero(rows)[0]
    if len(k) < 12 or rows[k[0]:k[-1] + 1].mean() < 0.96:
        return None
    thin = on.sum(1)[k] <= 0.8 * r
    c = (on[k] * xs).sum(1) / on[k].sum(1)
    if thin.mean() < 0.6:
        return None
    return float(np.median(c[thin])) + 0.5, y0 + int(k[0]), y0 + int(k[-1]) + 1


def refit(groups, gray, words, u, band):
    """좌표축이 있는 그림의 곡선을 함수로 다시 그린다. words: [(상자, 글)]. 바꾼 것 [(함수 이름들, 그림 상자)]"""
    import drawing
    import edit
    import tangent
    H, W = gray.shape[:2]
    out = []
    for g in groups:
        items = g.get("items")
        if g.get("type") != "group" or not items or not 3 <= len(items) <= 60:
            continue
        b = edit.bbox(g, W, H)
        if min(b[2] - b[0], b[3] - b[1]) < 90 * u or max(b[2] - b[0], b[3] - b[1]) > 1100 * u:
            continue
        axs = [(a, it) for a, it in ((tangent._axis(i, u), i) for i in items) if a]
        if len(axs) != 1:
            continue
        (ya, xa, xb), xit = axs[0]
        x0, y0, x1, y1 = (int(max(0, b[0] - 4)), int(max(0, b[1] - 4)), int(min(W, b[2] + 5)), int(min(H, b[3] + 5)))
        lines = [(it, *q) for it, q in ((i, _dense(i)) for i in items if i is not xit) if q is not None]
        if not lines:
            continue
        sw = float(np.median([w for _, _, w in lines] + [float(xit.get("sw") or lines[0][2])]))
        m = gray[y0:y1, x0:x1] < 150
        for bx, _ in words:
            if bx[0] < x1 and bx[2] > x0 and bx[1] < y1 and bx[3] > y0:
                m[max(0, int(bx[1]) - y0 - 1):max(0, int(bx[3]) - y0 + 2), max(0, int(bx[0]) - x0 - 1):max(0, int(bx[2]) - x0 + 2)] = False
        # 세로축: 화살촉이나 세로 선이 있는 자리에서, 잉크가 위아래로 죽 이어진다
        tol = max(2.2 * u, 0.0075 * max(x1 - x0, y1 - y0))
        cand = []
        heads = []
        for it in items:
            q = edit.bbox(it, W, H)
            if it["type"] == "path" and 5 * u < max(q[2] - q[0], q[3] - q[1]) < 34 * u and _dense(it) is None:
                heads.append((it, q))
                if q[3] < ya - 25 * u or q[1] > ya + 25 * u:
                    cand.append((q[0] + q[2]) / 2)
            if it["type"] == "line" and abs(it["x1"] - it["x2"]) < 0.06 * abs(it["y1"] - it["y2"]) and abs(it["y1"] - it["y2"]) > 30 * u:
                cand.append((it["x1"] + it["x2"]) / 2)
        col = None
        for x in cand:
            c = _column(m, x - x0, 0, y1 - y0, 5 * u + 1.2 * sw)
            if c and c[2] - c[1] > 0.45 * (y1 - y0) and c[1] + y0 < ya + 3 * sw and (col is None or c[2] - c[1] > col[2] - col[1]):
                col = c
        if col is None:
            continue
        xv, yt, yb = col[0] + x0, col[1] + y0, col[2] + y0
        if not xa - 12 * u < xv < xb + 12 * u:
            continue
        sk = drawing.thin(m)
        yy, xx = np.mgrid[y0:y1, x0:x1]
        near = 1.1 * sw + 2.2 * u
        sk &= ~((np.abs(yy + 0.5 - ya) < near) & (xx > xa - 14 * u) & (xx < xb + 20 * u))
        sk &= ~((np.abs(xx + 0.5 - xv) < near + 1.5 * u) & (yy > yt - 2) & (yy < yb + 2))
        for it, q in heads:
            sk[max(0, int(q[1]) - y0 - 3):int(q[3]) - y0 + 4, max(0, int(q[0]) - x0 - 3):int(q[2]) - x0 + 4] = False
        nodes, br = drawing._branches(sk)
        P = [np.asarray(p, float) + (x0, y0) for _, _, p in br if len(p) >= 5 * u]
        if not P or len(P) > 24:
            continue
        # 이 그림을 다루는 글: 그림 안과 옆의 이름표, 같은 단에서 바로 위의 글
        say = [t for bx, t in words if bx[2] > x0 - 260 * u and bx[0] < x1 + 200 * u and y0 - 260 * u < (bx[1] + bx[3]) / 2 < y1 + 30 * u]
        hole = [(xv - 9 * u, xv + 9 * u)]
        allp = np.vstack(P)
        flat_ = allp[np.abs(allp[:, 1] - ya) < 12 * u]
        if len(flat_):                                # 축에 스치며 닿는 곳(y = x²의 꼭짓점)
            hole += [(a - 30 * u, b_ + 30 * u) for a, b_ in _runs(flat_[:, 0], 30 * u)]
        hint, sure = hints(say)
        cs = split(P, tol, hint, hole, sure=sure, ya=ya)
        if not cs or all(c.name == "line" for c in cs):
            continue
        new = [(c, line_of(c, u)) for c in cs]
        if any(L[:, 1].min() < y0 - 6 * u or L[:, 1].max() > y1 + 6 * u for _, L in new):
            continue
        # 새 선이 설명하는 옛 선은 빼고, 나머지(눈금, 점, 점선, 칠)는 그대로
        every = np.vstack([L for _, L in new])
        def told(Q):
            d = np.minimum(np.abs(Q[:, 1] - ya), np.abs(Q[:, 0] - xv))
            for _, L in new:
                k = np.clip(np.searchsorted(L[:, 0], Q[:, 0]), 1, len(L) - 1)
                a, c_ = L[k - 1], L[k]
                v = c_ - a
                t = np.clip(((Q - a) * v).sum(1) / np.maximum(1e-9, (v * v).sum(1)), 0, 1)
                d = np.minimum(d, np.linalg.norm(Q - a - v * t[:, None], axis=1))
            return float(np.mean(d < (0.06 * max(x1 - x0, y1 - y0) if sure and len(cs) == 1 else 3.2 * tol) + sw))
        gone = [it for it, Q, w in lines if told(Q) > 0.85 and np.ptp(Q, 0).max() > 12 * u]
        if not gone:
            continue
        bgr = next((it["bgr"] for it in gone if it.get("bgr") is not None), np.uint8([0, 0, 0]))
        top = max([q[3] for it, q in heads if abs((q[0] + q[2]) / 2 - xv) < 10 * u and q[3] < ya] + [yt])
        low = min([q[1] for it, q in heads if abs((q[0] + q[2]) / 2 - xv) < 10 * u and q[1] > ya] + [yb])
        for it, q in heads:                           # 기운 화살촉도 축 위로
            if abs((q[0] + q[2]) / 2 - xv) < 10 * u:
                edit_move(it, xv - (q[0] + q[2]) / 2)
        at = min(i for i, it in enumerate(items) if any(it is q for q in gone))
        keep = [it for it in items if not any(it is q for q in gone)]
        add = [dict(type="line", x1=round(xv, 2), y1=float(low), x2=round(xv, 2), y2=float(top), sw=round(max(1.0, sw), 2), stroke=1, bgr=bgr)]
        for c, L in new:
            e = dict(type="path", subpaths=band(L, max(1.0, sw)), bgr=bgr, arc=True, curve=c.name)
            add.append(e)
        items[:] = keep[:at] + add + keep[at:]
        out.append(([c.name for c in cs], b))
    return out


def edit_move(it, dx):
    for s in it.get("subpaths", ()):
        for i, q in enumerate(s):
            if isinstance(q[0], str):
                s[i] = (q[0],) + tuple((p[0] + dx, p[1]) for p in q[1:])
            else:
                s[i] = (q[0] + dx, q[1])
