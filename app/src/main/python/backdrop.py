"""꾸민 쪽의 바탕(1063). 쪽을 채운 색·사진 위에 글이 얹힌 교과서의 머리말·단원 첫 쪽은, 통째로 사진으로 보면 글이 하나도 안 나오고
글까지 읽으면 사진에 남은 글과 겹쳐 두 번 보였다 → 바탕은 한 장의 그림으로 떼어 두고, 고른 바탕 위의 글만 흰 종이에 옮겨 읽는다.
글자로 바뀐 줄은 그림에서 지워 메우고, 바뀌지 못한 줄은 그림에 그대로 둔다."""
import cv2
import numpy as np


def _base(im, v):
    """글자(짙은 획)를 지운 바탕. im은 줄인 그림, v는 그 그림의 길이 단위"""
    r = max(3, int(round(24 * v)) | 1)
    return cv2.medianBlur(cv2.morphologyEx(im, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (r, r))), max(3, int(round(9 * v)) | 1))


def region(im, base, v, near=9):
    """꾸민 바탕의 자리. 없으면 None. 한 가지 색만 칠한 네모(글상자·표)는 도형으로 그리는 편이 나아 그대로 둔다"""
    lab = cv2.cvtColor(base.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)
    far = np.linalg.norm(lab - np.float32([100, 0, 0]), axis=2)
    on = (far > near).astype(np.uint8)
    n = max(3, int(40 * v))
    on = cv2.morphologyEx(on, cv2.MORPH_OPEN, np.ones((n, n), np.uint8))
    k, cc, st, _ = cv2.connectedComponentsWithStats(on, connectivity=4)
    out = np.zeros(on.shape, np.uint8)
    for i in range(1, k):
        x, y, w, h, a = (int(t) for t in st[i])
        if a < 0.2 * on.size:
            continue
        m = cc == i
        px = lab[m][:: max(1, a // 20000)]
        if (px.std(0) < 5).all():                                # 색 하나
            continue
        # 네모난 사진 하나가 흰 쪽에 놓인 것은 pictures가 다룬다
        if a > 0.94 * w * h and w * h < 0.7 * on.size and not (x < 3 and x + w > on.shape[1] - 3):
            continue
        # 사진의 밝은 곳(하늘·창)은 종이처럼 희다: 옅은 기운이 이어지는 데까지 넓히고 속의 흰 틈을 메운다
        g = max(3, int(60 * v)) | 1
        q = cv2.copyMakeBorder(m.astype(np.uint8), g, g, g, g, cv2.BORDER_REPLICATE)
        q = cv2.morphologyEx(q, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (g, g)))[g:-g, g:-g]
        if a < 0.9 * on.size:
            t = np.ones((max(2, int(8 * v)),) * 2, np.uint8)
            _, c2 = cv2.connectedComponents(cv2.morphologyEx(((far > (2.5 if near < 10 else 7)) | (q > 0)).astype(np.uint8), cv2.MORPH_OPEN, t), connectivity=4)
            w2 = np.isin(c2, np.setdiff1d(np.unique(c2[q > 0]), [0])).astype(np.uint8)
            e = max(3, int(60 * v))                              # 넷으로 줄여 크게 닫는다(사진 가운데의 하얀 창)
            s4 = cv2.copyMakeBorder(cv2.resize(w2, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_NEAREST), e, e, e, e, cv2.BORDER_REPLICATE)
            s4 = cv2.morphologyEx(s4, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (e | 1, e | 1)))[e:-e, e:-e]
            q |= w2 | cv2.resize(s4, (q.shape[1], q.shape[0]), interpolation=cv2.INTER_NEAREST)
            if q[:, :3].any() and q[:, -3:].any() and q.any(0).all():      # 쪽 너비를 가로지른 사진: 위·아래 변이 움푹 꺼진 데(하얀 천장)를 메운다
                z = int(0.55 * q.shape[1]) | 1
                f = lambda w_: cv2.morphologyEx(np.float32(w_)[None], cv2.MORPH_OPEN, np.ones((1, z), np.uint8))[0].astype(int)
                up, dn = f(q.argmax(0)), q.shape[0] - f(q[::-1].argmax(0))
                row = np.arange(q.shape[0])[:, None]
                q |= ((row >= up) & (row < dn) & (q.argmax(0) < dn)).astype(np.uint8)
        c, _ = cv2.findContours(q, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(q, c, -1, 1, cv2.FILLED)
        out |= q
    return out if out.any() else None


def lines(im, base, at, v):
    """바탕 위에서 읽을 만한 글줄 [(x0, y0, x1, y1)](줄인 그림의 자리)"""
    g, b = (cv2.cvtColor(z, cv2.COLOR_BGR2GRAY).astype(np.float32) for z in (im, base))
    q = g / np.maximum(b, 1)
    ink = ((q < 0.74) & (b > 95) & (at > 0)).astype(np.uint8)
    n, cc, st, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    sheet, C = np.zeros(ink.shape, np.uint8), []
    for i in range(1, n):
        x, y, w, h, a = (int(t) for t in st[i])
        if 5 * v <= max(w, h) and h <= 155 * v and w <= 260 * v and a >= 3:
            e = int(round(0.75 * max(h, 0.6 * w, 10 * v)))
            cv2.rectangle(sheet, (x - e, y), (x + w + e, y + h), 1, -1)
            C.append((x, y, w, h))
    n, cc, st, _ = cv2.connectedComponentsWithStats(sheet, connectivity=4)
    B = {}
    for x, y, w, h in C:
        B.setdefault(int(cc[y + h // 2, x + w // 2]), []).append((x, y, w, h))
    near = cv2.dilate(ink, np.ones((5, 5), np.uint8)) > 0
    out = []
    for i, L in B.items():
        x0, y0 = min(c[0] for c in L), min(c[1] for c in L)
        x1, y1 = max(c[0] + c[2] for c in L), max(c[1] + c[3] for c in L)
        h = y1 - y0
        if not i or h < 9 * v or h > 190 * v or x1 - x0 < 1.3 * h or len(L) < 3:
            continue
        p = max(2, int(0.2 * h))
        s = np.s_[max(0, y0 - p):y1 + p, max(0, x0 - p):x1 + p]
        free = ~near[s]
        if free.sum() < 30 or ink[s].mean() > 0.6:
            continue
        r, d = q[s][free], b[s]
        if r.std() > (0.045 if h < 50 * v else 0.07) or (np.percentile(d, 95) - np.percentile(d, 5)) > (0.2 if h < 50 * v else 0.3) * d.mean():      # 사진의 결·색이 바뀌는 자리
            continue
        out.append((x0, y0, x1, y1))
    return out


class Backdrop:
    def __init__(self, flat, u):
        H, W = flat.shape[:2]
        k = min(1.0, 1000.0 / W)
        im = cv2.resize(flat, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        v = u * k
        base = _base(im, v)
        at = region(im, base, v)
        self.ok = at is not None
        if not self.ok:
            return
        self.src, self.u = flat, u
        # 사진 위 변에 걸친 제목: 흰 바탕의 글자가 사진 쪽으로 조금 들어간 것은 글자 쪽에 준다
        g, b = (cv2.cvtColor(z, cv2.COLOR_BGR2GRAY).astype(np.float32) for z in (im, base))
        n, cc, st, _ = cv2.connectedComponentsWithStats(((g < 0.74 * b) & (b > 228)).astype(np.uint8), connectivity=8)
        fit = lambda i: i and st[i][3] <= 155 * v and st[i][2] <= 260 * v
        out_ = [i for i in np.unique(cc[at == 0]) if fit(i)]
        # 받침처럼 통째로 사진 쪽에 든 조각도, 바깥 글자에 바로 붙어 있으면 그 글자의 것이다
        reach = cv2.dilate(np.isin(cc, [i for i in out_ if st[i][3] > 25 * v]).astype(np.uint8), np.ones((int(22 * v) | 1, 3), np.uint8))
        cut = [i for i in set(out_) | set(np.unique(cc[reach > 0])) if fit(i) and (at[cc == i] > 0).any()]
        if cut:
            at[cv2.dilate(np.isin(cc, cut).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0] = 0
        L = lines(im, base, at, v)
        self.at = cv2.resize(at, (W, H), interpolation=cv2.INTER_NEAREST) > 0
        self.base = cv2.resize(base, (W, H), interpolation=cv2.INTER_CUBIC)
        self.lines = []
        for x0, y0, x1, y1 in L:
            p = 0.22 * (y1 - y0) + 2
            self.lines.append((max(0, int((x0 - p) / k)), max(0, int((y0 - p) / k)), min(W, int((x1 + p) / k)), min(H, int((y1 + p) / k))))

    def _under(self, im, q):
        """글줄 자리의 (획의 가면, 획을 걷어 낸 바탕색). 획 둘레의 색을 고르게 섞는다: 획을 지운 바탕(self.base)은 조금 밝고, 굵은 제목은 덜 지워진다"""
        x0, y0, x1, y1 = q
        e = int(0.6 * (y1 - y0))
        X, Y = max(0, x0 - e), max(0, y0 - e)
        part = im[Y:y1 + e, X:x1 + e]
        g = cv2.cvtColor(part, cv2.COLOR_BGR2GRAY).astype(np.float32)
        t, l = y0 - Y, x0 - X
        ref = float(np.percentile(g[t:t + y1 - y0, l:l + x1 - x0], 80))
        r = max(3, int(round(5 * self.u)) | 1)
        ink = cv2.dilate((g < 0.9 * ref).astype(np.uint8), np.ones((r, r), np.uint8))
        f, sg = (ink == 0).astype(np.float32), max(2.0, 0.22 * (y1 - y0))
        w = cv2.GaussianBlur(f, (0, 0), sg)
        mean = np.float32([float(part[..., c][ink == 0].mean()) for c in range(3)]) if (ink == 0).any() else np.float32([ref] * 3)
        fill = (cv2.GaussianBlur(part.astype(np.float32) * f[..., None], (0, 0), sg) + 1e-3 * mean) / (w + 1e-3)[..., None]
        s = np.s_[t:t + y1 - y0, l:l + x1 - x0]
        return ink[s] > 0, np.clip(fill[s], 1, 255)

    def paper(self, im):
        """바탕을 걷어 낸 쪽: 바탕은 희게, 고른 바탕 위의 글줄만 흰 종이 위의 글로"""
        out = im.copy()
        out[self.at] = 255
        for q in self.lines:
            s = np.s_[q[1]:q[3], q[0]:q[2]]
            ink, under = self._under(im, q)
            z = np.clip(im[s].astype(np.float32) / under * 262, 0, 255).astype(np.uint8)
            out[s] = np.where((self.at[s] & ink)[..., None], np.minimum(out[s], z), out[s])
        return out

    def picture(self, done):
        """바탕 그림 (x, y, 그림). done: 글자로 바뀐 줄의 상자들 [(x0, y0, x1, y1)] - 그 자리의 획은 바탕색으로 메운다"""
        im = np.where(self.at[..., None], self.src, np.uint8(255))
        for q in done:
            s = np.s_[q[1]:q[3], q[0]:q[2]]
            ink, under = self._under(self.src, q)
            im[s] = np.where((ink & self.at[s])[..., None], under.astype(np.uint8), im[s])
        ys, xs = np.nonzero(self.at)
        x0, x1, y0, y1 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
        return x0, y0, im[y0:y1, x0:x1].copy()


def find(flat, u):
    """꾸민 쪽이면 Backdrop, 아니면 None"""
    b = Backdrop(flat, u)
    return b if b.ok else None


def _missing(back, q, T):
    """줄에서 글이 놓이지 않은 획의 너비(px). 줄 앞의 낱말이 통째로 빠졌는데 그림에서 줄을 다 지워 글이 사라졌다(1063)"""
    x0, y0, x1, y1 = q
    h = y1 - y0
    z = cv2.cvtColor(back.src[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY).astype(np.float32)
    under = back._under(back.src, q)[1].mean(2)
    col = ((z < 0.66 * under) & back.at[y0:y1, x0:x1])[int(0.15 * h):int(0.85 * h) + 1].sum(0) > max(1, 0.03 * h)
    for b in T:
        if b and y0 <= (b[1] + b[3]) / 2 <= y1:
            col[max(0, int(b[0] - x0 - 0.12 * h)):max(0, int(b[2] - x0 + 0.12 * h) + 1)] = False
    return int(col.sum())


def settle(back, texts, others, box):
    """글자로 바뀐 줄의 상자들. 글이 하나도 놓이지 않은 줄은 그림에 남기므로, 그 자리에 생긴 도형·조각은 지운다. box: 요소의 자리"""
    T, done = [box(e) for e in texts], []
    for x0, y0, x1, y1 in back.lines:
        hit = sum(max(0, min(x1, b[2]) - max(x0, b[0])) for b in T if b and y0 <= (b[1] + b[3]) / 2 <= y1)
        if hit > 0.55 * (x1 - x0) and _missing(back, (x0, y0, x1, y1), T) < 0.3 * (y1 - y0):
            done.append((x0, y0, x1, y1))
            continue
        for L in others + [texts]:
            L[:] = [e for e in L if not ((lambda b: b and x0 - 3 <= (b[0] + b[2]) / 2 <= x1 + 3 and y0 - 3 <= (b[1] + b[3]) / 2 <= y1 + 3)(box(e)))]
    # 글자로 바꾼 줄에서 글 위에 한 번 더 남은 획 조각, 바탕에 그대로 있는 것을 또 오려 낸 사진(흰 네모가 얹혔다)
    H, W = back.at.shape
    pad = [(b[0] - 2, b[1] - 2, b[2] + 2, b[3] + 2) for b in T if b]
    for L in others:
        out = []
        for e in L:
            b = None if e.get("type") in ("text", "math") else box(e)
            if b:
                x, y = min(W - 1, max(0, int((b[0] + b[2]) / 2))), min(H - 1, max(0, int((b[1] + b[3]) / 2)))
                if back.at[y, x] and (b[2] - b[0]) * (b[3] - b[1]) < 0.1 * W * H:
                    a = max(1.0, (b[2] - b[0]) * (b[3] - b[1]))
                    on = max([max(0, min(b[2], t[2]) - max(b[0], t[0])) * max(0, min(b[3], t[3]) - max(b[1], t[1])) for t in pad] or [0]) / a
                    if e.get("type") == "image" or on > 0.6 or not any(q[0] - 3 <= x <= q[2] + 3 and q[1] - 3 <= y <= q[3] + 3 for q in done):
                        continue
            out.append(e)
        L[:] = out
    C = []
    for e in texts:                                            # 색은 바탕을 나누기 전의 스캔에서(노란 바탕의 초록 제목이 파랗게 됐다)
        b = box(e)
        if not b or e.get("bgr") is None or not any(q[1] <= (b[1] + b[3]) / 2 <= q[3] and q[0] <= (b[0] + b[2]) / 2 <= q[2] for q in done):
            continue
        z = back.src[max(0, int(b[1])):int(b[3]) + 1, max(0, int(b[0])):int(b[2]) + 1].reshape(-1, 3)
        if len(z) > 20:
            lum = z.astype(np.float32).sum(1)
            e["bgr"] = np.median(z[lum <= np.percentile(lum, 2.5)], axis=0).astype(np.uint8)
            C.append(e)
    for e in C:                                               # 가는 글자는 바탕색이 섞여 줄마다 옅기가 다르다 → 같은 크기의 비슷한 색은 가장 짙은 쪽으로
        k = [np.asarray(q["bgr"], float) for q in C if abs(np.log(q["size"] / e["size"])) < 0.12 and np.abs(q["bgr"].astype(float) - e["bgr"]).max() < 50] if e.get("size") else []
        if len(k) > 2:
            e["_c"] = np.percentile(np.array(k), 20, axis=0).round().astype(np.uint8)
    for e in C:
        if "_c" in e:
            e["bgr"] = e.pop("_c")
    return done
