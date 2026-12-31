"""배열 바로 뒤(앞)에 읽으면 꺼지는 쪽을 두고 엔진이 쓰는 계산을 하나씩 돌린다: 폰용(arm64) 코드가 배열 끝을 넘겨 읽는 곳을 우연에 맡기지 않고 찾는다.
꺼지면 다음에 불렸을 때 그 계산을 '꺼짐'으로 적고 이어 간다. 다 끝나면 GUARD_DONE"""
import ctypes
import json
import mmap
import os
import time

import cv2
import numpy as np

RAW = dict(d=cv2.dilate, e=cv2.erode, m=cv2.morphologyEx)
import armsafe as safecv

PG = 4096
try:
    LIBC = ctypes.CDLL(None)
    LIBC.mprotect.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
except Exception:
    LIBC = None
if LIBC is not None:                      # 실제로 넘겨 읽어도 되는 자리를 벽 앞까지만 준다: 여유가 모자라면 여기서 꺼진다
    def _roomy(a):
        a = np.asarray(a)
        f, k = safecv.FRONT, a.dtype.itemsize
        b = guard(np.zeros((f + safecv.BACK) // k + a.size, a.dtype))
        r = b[f // k:f // k + a.size].reshape(a.shape)
        r[...] = a
        return r
    safecv.roomy = _roomy


def guard(a, front=False, gap=0):
    a = np.ascontiguousarray(a)
    n = a.nbytes + gap
    k = (n + PG - 1) // PG * PG
    m = mmap.mmap(-1, k + 2 * PG)
    base = ctypes.addressof(ctypes.c_char.from_buffer(m))
    r = np.frombuffer(m, a.dtype, a.size, PG + gap if front else PG + k - n).reshape(a.shape)
    r[...] = a
    if LIBC is not None:
        LIBC.mprotect(base, PG, 0)
        LIBC.mprotect(base + PG + k, PG, 0)
    return r


K5, K3 = np.ones((5, 5), np.uint8), np.ones((3, 3), np.uint8)
E7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
U = "u8"
F = "f32"
IMG = {                                   # 붙어 있는 그림
    "dilate5": (U, lambda a: cv2.dilate(a, K5)), "dilate3": (U, lambda a: cv2.dilate(a, K3)), "dilateE7": (U, lambda a: cv2.dilate(a, E7)),
    "dilate1x9": (U, lambda a: cv2.dilate(a, np.ones((1, 9), np.uint8))), "dilate9x1": (U, lambda a: cv2.dilate(a, np.ones((9, 1), np.uint8))),
    "dilate25": (U, lambda a: cv2.dilate(a, np.ones((25, 25), np.uint8))), "erode3": (U, lambda a: cv2.erode(a, K3)), "erode5": (U, lambda a: cv2.erode(a, K5)),
    "dilate5f": (F, lambda a: cv2.dilate(a, K5)), "close": (U, lambda a: cv2.morphologyEx(a, cv2.MORPH_CLOSE, K5)), "open": (U, lambda a: cv2.morphologyEx(a, cv2.MORPH_OPEN, K3)),
    "gauss.8": (U, lambda a: cv2.GaussianBlur(a, (0, 0), 0.8)), "gauss2": (U, lambda a: cv2.GaussianBlur(a, (0, 0), 2)), "gauss3x3": (U, lambda a: cv2.GaussianBlur(a, (3, 3), 0)),
    "gauss5x5": (U, lambda a: cv2.GaussianBlur(a, (5, 5), 0)), "gauss.8f": (F, lambda a: cv2.GaussianBlur(a, (0, 0), 0.8)), "gauss2f": (F, lambda a: cv2.GaussianBlur(a, (0, 0), 2)),
    "median3": (U, lambda a: cv2.medianBlur(a, 3)), "median5": (U, lambda a: cv2.medianBlur(a, 5)), "blur3": (U, lambda a: cv2.blur(a, (3, 3))), "blur9f": (F, lambda a: cv2.blur(a, (9, 9))),
    "resA": (U, lambda a: cv2.resize(a, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA) if min(a.shape[:2]) > 1 else 0),
    "resA.7": (U, lambda a: cv2.resize(a, (max(1, int(a.shape[1] * 0.7)), max(1, int(a.shape[0] * 0.7))), interpolation=cv2.INTER_AREA)),
    "resL": (U, lambda a: cv2.resize(a, (a.shape[1] * 2, a.shape[0] * 2), interpolation=cv2.INTER_LINEAR)), "resC": (U, lambda a: cv2.resize(a, (a.shape[1] * 2, a.shape[0] * 2), interpolation=cv2.INTER_CUBIC)),
    "resAf": (F, lambda a: cv2.resize(a, (max(1, int(a.shape[1] * 0.5)), max(1, int(a.shape[0] * 0.5))), interpolation=cv2.INTER_AREA)),
    "resLf": (F, lambda a: cv2.resize(a, (a.shape[1] * 2, a.shape[0] * 2), interpolation=cv2.INTER_LINEAR)), "resCf": (F, lambda a: cv2.resize(a, (a.shape[1] * 2, a.shape[0] * 2), interpolation=cv2.INTER_CUBIC)),
    "cc": (U, lambda a: cv2.connectedComponentsWithStats((a > 0).astype(np.uint8), connectivity=8)), "ccraw": (U, lambda a: cv2.connectedComponentsWithStats(a, connectivity=8)),
    "contours": (U, lambda a: cv2.findContours(a, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)), "dist": (U, lambda a: cv2.distanceTransform(a, cv2.DIST_L2, 5)), "dist3": (U, lambda a: cv2.distanceTransform(a, cv2.DIST_L2, 3)),
    "thr": (U, lambda a: cv2.threshold(a, 100, 255, cv2.THRESH_BINARY)), "otsu": (U, lambda a: cv2.threshold(a, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)),
    "adapt": (U, lambda a: cv2.adaptiveThreshold(a, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 5, 4)), "sobel": (U, lambda a: cv2.Sobel(a, cv2.CV_32F, 1, 0)), "sobelf": (F, lambda a: cv2.Sobel(a, cv2.CV_32F, 0, 1)),
    "lap": (F, lambda a: cv2.Laplacian(a, cv2.CV_32F)), "filter2D": (F, lambda a: cv2.filter2D(a, -1, np.ones((3, 7), np.float32))), "border": (U, lambda a: cv2.copyMakeBorder(a, 4, 4, 4, 4, cv2.BORDER_REPLICATE)),
    "warp": (U, lambda a: cv2.warpAffine(a, np.float32([[1, .1, 0], [0, 1, .3]]), (a.shape[1], a.shape[0]), flags=cv2.INTER_CUBIC)), "remap": (F, lambda a: cv2.remap(a, *(np.float32(q) for q in np.meshgrid(np.arange(a.shape[1]) + .3, np.arange(a.shape[0]) + .2)), cv2.INTER_LINEAR)),
    "count": (U, cv2.countNonZero), "minmax": (F, cv2.minMaxLoc), "integral": (U, cv2.integral), "reduce": (F, lambda a: cv2.reduce(a, 0, cv2.REDUCE_SUM)), "absdiff": (U, lambda a: cv2.absdiff(a, a)),
    "gray2bgr": (U, lambda a: cv2.cvtColor(a, cv2.COLOR_GRAY2BGR)), "match": (U, lambda a: cv2.matchTemplate(cv2.copyMakeBorder(a, 3, 3, 3, 3, 0), a, cv2.TM_CCOEFF_NORMED)),
    "n/": (F, lambda a: a / 1.7), "nclip": (F, lambda a: np.clip(a, 0, 1)), "n*u8": ("mix", lambda a: a[0] * a[1]), "n*": (F, lambda a: a * a), "n-": (F, lambda a: a - 3.0), "nneg": (F, lambda a: -a), "nabs": (F, np.abs), "nsqrt": (F, lambda a: np.sqrt(np.abs(a))),
    "n<": (F, lambda a: a < 0.5), "u<": (U, lambda a: a < 128), "u==": (U, lambda a: a == 1), "u>f": (U, lambda a: a.astype(np.float32)), "u>b": (U, lambda a: a.astype(bool)), "u>i": (U, lambda a: a.astype(np.int16)), "f>u": (F, lambda a: np.abs(a).astype(np.uint8)), "255-u": (U, lambda a: 255 - a),
    "nmax": (F, np.max), "umax": (U, np.max), "nsum": (F, np.sum), "umean": (U, np.mean), "nsum0": (F, lambda a: a.sum(0)), "nsum1": (F, lambda a: a.sum(1)), "nmax0": (F, lambda a: a.max(0)), "umin1": (U, lambda a: a.min(1)), "pct": (F, lambda a: np.percentile(a, 97)), "upct": (U, lambda a: np.percentile(a, 90)), "med": (F, np.median),
    "argmax": (F, np.argmax), "uargmax": (U, np.argmax), "nonzero": (U, np.nonzero), "isin": ("i32", lambda a: np.isin(a, [3, 7, 9])), "where": (F, lambda a: np.where(a > 0, a, 0)), "exp": (F, np.exp), "log": (F, lambda a: np.log(np.abs(a) + 1)), "sin": (F, np.sin), "hypot": (F, lambda a: np.hypot(a, a)), "cumsum": (F, lambda a: np.cumsum(a, 0)), "sort": (F, lambda a: np.sort(a, None)), "argsort": (F, lambda a: np.argsort(a, None)), "isnan": (F, np.isnan), "any": (U, lambda a: a.any()), "max2": (F, lambda a: np.maximum(a, 0.2)), "round": (F, np.round), "dot": (F, lambda a: a @ a.T), "i<": ("i32", lambda a: a < 5), "i>f": ("i32", lambda a: a.astype(np.float32)), "f64neg": ("f64", lambda a: -a), "f64<": ("f64", lambda a: a < 0.2), "f64*": ("f64", lambda a: a * 2.0),
}
C3 = {                                    # 색 그림
    "gray": (U, lambda a: cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)), "lab": (U, lambda a: cv2.cvtColor(a, cv2.COLOR_BGR2LAB)), "labf": (F, lambda a: cv2.cvtColor(a, cv2.COLOR_BGR2LAB)), "lab2bgr": (F, lambda a: cv2.cvtColor(a, cv2.COLOR_LAB2BGR)), "hsv": (U, lambda a: cv2.cvtColor(a, cv2.COLOR_BGR2HSV)),
    "gauss3": (U, lambda a: cv2.GaussianBlur(a, (0, 0), 1.2)), "gauss3f": (F, lambda a: cv2.GaussianBlur(a, (0, 0), 1.2)), "res3A": (U, lambda a: cv2.resize(a, (max(1, a.shape[1] // 2), max(1, a.shape[0] // 2)), interpolation=cv2.INTER_AREA)), "res3L": (U, lambda a: cv2.resize(a, (a.shape[1] * 2, a.shape[0] * 2))), "res3C": (U, lambda a: cv2.resize(a, (a.shape[1] * 2, a.shape[0] * 2), interpolation=cv2.INTER_CUBIC)),
    "median3c": (U, lambda a: cv2.medianBlur(a, 3)), "dilate3c": (U, lambda a: cv2.dilate(a, K3)), "split": (U, cv2.split), "warp3": (U, lambda a: cv2.warpPerspective(a, np.float64([[1, .02, 0], [0, 1, .3], [0, 0, 1]]), (a.shape[1], a.shape[0]), flags=cv2.INTER_LINEAR)),
    "sum2": (F, lambda a: ((a - np.float32([1, 2, 3])) * np.float32([1, .3, .3])).sum(2)), "min2": (U, lambda a: a.min(2)), "max2": (U, lambda a: a.max(2)), "ptp": (U, lambda a: np.ptp(a, 2)), "med2": (U, lambda a: np.median(a.reshape(-1, 3), 0)), "cast3": (U, lambda a: a.astype(np.float32)),
    "norm": (F, lambda a: np.linalg.norm(a, axis=2)), "rev": (U, lambda a: a[:, :, ::-1].copy()), "chan": (U, lambda a: a[..., 2].astype(np.float32)), "chan<": (U, lambda a: a[..., 2] < 90), "chanf-": (F, lambda a: a[..., 2] - 1.0), "chanf*": (F, lambda a: a[..., 2] * a[..., 1]),
}
S_ = {                                    # 떨어져 놓인 열
    "<": lambda x: x < 3, "*": lambda x: x * 2.0, "*x": lambda x: x * x, "-": lambda x: x - 1, "+x": lambda x: x + x, "/": lambda x: x / 1.7, "max": np.max, "min": np.min, "sum": np.sum, "mean": np.mean, "cast": lambda x: x.astype(np.float32), "cast64": lambda x: x.astype(np.float64),
    "argsort": np.argsort, "copy": lambda x: x.copy(), "maximum": lambda x: np.maximum(x, 2), "minx": lambda x: np.minimum(x, x), "ptp": np.ptp, "pct": lambda x: np.percentile(x, 50), "med": np.median, "nz": np.nonzero, "argmax": np.argmax, "hypot": lambda x: np.hypot(x, x), "where": lambda x: np.where(x > 1, x, 0),
    "arctan2": lambda x: np.arctan2(x, x), "sin": np.sin, "exp": lambda x: np.exp(-0.01 * x.copy()), "expS": np.exp, "logS": lambda x: np.log(x + 1), "round": np.round, "floor": np.floor, "clip": lambda x: np.clip(x, 0, 5), "interp": lambda x: np.interp(x, [0, 5, 9], [1, 2, 3]), "diff": np.diff, "cumsum": np.cumsum, "@": lambda x: x @ x, "polyfit": lambda x: np.polyfit(np.arange(len(x)), x, 1) if len(x) > 3 else 0, "any": lambda x: x.any(), "==": lambda x: x == 3, "&": lambda x: (x > 1) & (x < 9), "unique": np.unique, "NEG(비교용)": lambda x: -x,
}
X = {                                     # 엔진이 쓰는데 첫 시험에 없던 것
    "erodeE7": (U, lambda a: cv2.erode(a, E7)), "erode3f": (F, lambda a: cv2.erode(a, K3)), "blackhat": (U, lambda a: cv2.morphologyEx(a, cv2.MORPH_BLACKHAT, K5)), "tophat": (U, lambda a: cv2.morphologyEx(a, cv2.MORPH_TOPHAT, E7)), "dilate5x2": (U, lambda a: cv2.dilate(a, K5, iterations=2)),
    "imencode": (U, lambda a: cv2.imencode(".png", a)), "jpg": (U, lambda a: cv2.imdecode(cv2.imencode(".jpg", a)[1], 1)), "subtract": (U, lambda a: cv2.subtract(a, a)), "rot": (U, lambda a: cv2.rotate(a, cv2.ROTATE_90_CLOCKWISE)), "magnitude": (F, lambda a: cv2.magnitude(a, a)), "inRange": (U, lambda a: cv2.inRange(a, 20, 90)),
    "divide": (F, lambda a: cv2.divide(a, a + 1)), "multiply": (F, lambda a: cv2.multiply(a, a)), "boxFilter": (F, lambda a: cv2.boxFilter(a, -1, (5, 5))), "addWeighted": (U, lambda a: cv2.addWeighted(a, 1.5, a, -.5, 0)), "normalize": (F, lambda a: cv2.normalize(a, None, 0, 1, cv2.NORM_MINMAX)), "max": (U, lambda a: cv2.max(a, a)),
    "findNonZero": (U, cv2.findNonZero), "distL": (U, lambda a: cv2.distanceTransformWithLabels(a, cv2.DIST_L2, 5)), "and": (U, lambda a: cv2.bitwise_and(a, a)), "cmap": (U, lambda a: cv2.applyColorMap(a, 2)), "merge": (U, lambda a: cv2.merge([a, a, a])), "flood": (U, lambda a: cv2.floodFill(a.copy(), None, (0, 0), 7)),
    "phase": (F, lambda a: cv2.phaseCorrelate(a, a) if min(a.shape) > 3 else 0), "warpL": (F, lambda a: cv2.warpPerspective(a, np.float64([[1, .02, 0], [0, 1, .3], [0, 0, 1]]), (a.shape[1], a.shape[0]))), "warpN": (U, lambda a: cv2.warpAffine(a, np.float32([[1, .1, 0], [0, 1, .3]]), (a.shape[1], a.shape[0]), flags=cv2.INTER_NEAREST)), "remapC": (U, lambda a: cv2.remap(a, *(np.float32(q) for q in np.meshgrid(np.arange(a.shape[1]) + .3, np.arange(a.shape[0]) + .2)), cv2.INTER_CUBIC)), "nearest": (U, lambda a: cv2.resize(a, (a.shape[1] * 3, a.shape[0] * 3), interpolation=cv2.INTER_NEAREST)), "lanczos": (U, lambda a: cv2.resize(a, (a.shape[1] * 2, a.shape[0] * 2), interpolation=cv2.INTER_LANCZOS4)),
    "nstack": (F, lambda a: np.stack([a, a], -1)), "nconc": (U, lambda a: np.concatenate([a, a], 1)), "bincount": (U, lambda a: np.bincount(a.ravel())), "flatnz": (U, np.flatnonzero), "roll": (F, lambda a: np.roll(a, 1, 1)), "cos": (F, np.cos), "argmin": (F, np.argmin), "repeat": (U, lambda a: np.repeat(a, 2, 1)), "isfinite": (F, np.isfinite), "ceil": (F, np.ceil), "sign": (F, np.sign), "rot90": (U, lambda a: np.rot90(a).copy()), "gradient": (F, lambda a: np.gradient(a) if min(a.shape) > 1 else 0), "pad": (U, lambda a: np.pad(a, 3)), "std": (F, np.std), "nanmax": (F, np.nanmax), "partition": (F, lambda a: np.partition(a.ravel(), a.size // 2)), "accum": (F, lambda a: np.maximum.accumulate(a, 1)), "einsum": (F, lambda a: np.einsum("ij,ij->i", a, a)), "corr": (F, lambda a: np.corrcoef(a.ravel(), a.ravel())), "svd": ("f64", lambda a: np.linalg.svd(a[:20, :20])), "lstsq": ("f64", lambda a: np.linalg.lstsq(a[:30, :8], a[:30, 0], rcond=None)), "angle": (F, np.angle), "searchsorted": (F, lambda a: np.searchsorted(np.sort(a, None), a.ravel())), "u&": (U, lambda a: a & 1), "b~": (U, lambda a: ~(a > 3)), "sum2": (U, lambda a: (a > 3).sum(1)), "f16": (F, lambda a: a.astype(np.float16).astype(np.float32)),
}
P2 = {                                    # 점 목록
    "area": cv2.contourArea, "bound": cv2.boundingRect, "hull": cv2.convexHull, "minrect": cv2.minAreaRect, "ellipse": lambda p: cv2.fitEllipse(p) if len(p) > 5 else 0, "fitline": lambda p: cv2.fitLine(p, cv2.DIST_L2, 0, .01, .01), "arc": lambda p: cv2.arcLength(p, True), "approx": lambda p: cv2.approxPolyDP(p, 1.5, True), "convex": cv2.isContourConvex, "ppt": lambda p: cv2.pointPolygonTest(p, (3., 3.), True), "persp": lambda p: cv2.perspectiveTransform(p, np.float64([[1, .02, 0], [0, 1, .3], [0, 0, 1]])), "homog": lambda p: cv2.findHomography(p, p + 1, cv2.RANSAC, 3) if len(p) > 4 else 0,
    "fill": lambda p: cv2.fillPoly(np.zeros((90, 90), np.uint8), [p.astype(np.int32)], 1), "draw": lambda p: cv2.drawContours(np.zeros((90, 90), np.uint8), [p.astype(np.int32)], -1, 1, -1), "poly": lambda p: cv2.polylines(np.zeros((90, 90), np.uint8), [p.astype(np.int32)], True, 1, 2, cv2.LINE_AA), "kmeans": lambda p: cv2.kmeans(p.reshape(-1, 2), 2, None, (3, 9, .1), 1, cv2.KMEANS_PP_CENTERS) if len(p) > 3 else 0,
}
GAPS = (0, 1, 8, 16, 32, 64, 128, 256, 1024)
DT = {"u8": np.uint8, "f32": np.float32, "f64": np.float64, "i32": np.int32}


def jobs():
    J = [("img", k, t, f) for k, (t, f) in IMG.items()] + [("rgb", k, t, f) for k, (t, f) in C3.items()]
    J += [("img", "2 " + k, t, f) for k, (t, f) in X.items()] + [("pts", k, "f32", f) for k, f in P2.items()] + [("pts", "i " + k, "i32", f) for k, f in P2.items() if k not in ("persp", "homog", "kmeans")]
    J += [(f"gap{g} {w}", k, U, f) for g in GAPS for w in ("뒤", "앞") for k, f in (("d5", lambda a: RAW["d"](a, K5)), ("d3", lambda a: RAW["d"](a, K3)), ("d25", lambda a: RAW["d"](a, np.ones((25, 25), np.uint8))), ("e3", lambda a: RAW["e"](a, K3)))]
    J += [("wide", k, U, f) for k, f in (("d5", lambda a: RAW["d"](a, K5)), ("d3", lambda a: RAW["d"](a, K3)), ("e3", lambda a: RAW["e"](a, K3)))]
    return J + [("col " + t, k, t, f) for t in DT for k, f in S_.items()]


def run(state, part=0, parts=1, budget=600):
    st = json.load(open(state)) if os.path.exists(state) else dict(done=[], bad=[], err=[], run=None)
    prog = state + ".at"

    def save():
        with open(state + ".t", "w") as h:
            json.dump(st, h)
        os.replace(state + ".t", state)
    if st["run"]:                                        # 지난번에 이 계산에서 꺼졌다
        st["bad"].append([st["run"], open(prog).read() if os.path.exists(prog) else ""])
        st["done"].append(st["run"])
        st["run"] = None
        save()
    t0, h = time.time(), os.open(prog, os.O_RDWR | os.O_CREAT)
    for kind, k, t, f in jobs()[part::parts]:
        name = f"{kind} {k}"
        if name in st["done"]:
            continue
        if time.time() - t0 > budget:
            return "GUARD_MORE " + json.dumps(st["bad"], ensure_ascii=False)
        st["run"] = name
        save()
        r = np.random.default_rng(7)
        for i in range(140):
            if kind.startswith("col"):
                n = int(i // 2 + 1 if i < 100 else r.integers(60, 6000))
                shape = (n, int(r.integers(2, 6)))
            else:
                shape = (int(r.integers(1, 40)), i + 1) if i < 80 else (int(r.integers(1, 90)), int(r.integers(60, 1500)))
                shape += (3,) if kind == "rgb" else ()
                if kind == "pts":
                    shape = (i + 1, 1, 2)
                if kind == "wide":                       # 글자 줄만 한 그림에서도 넘겨 읽나
                    shape = (int(r.integers(20, 90)), int(r.integers(60, 1500)))
            os.pwrite(h, (str(shape) + (" 앞" if i % 2 else " 뒤") + " " * 20).encode(), 0) if hasattr(os, "pwrite") else None
            if t == "mix":
                a = (guard(r.random(shape).astype(np.float32), i % 2 > 0), guard(r.integers(0, 3, shape).astype(np.uint8), i % 2 > 0))
            else:
                front = " 앞" in kind if kind.startswith("gap") else i % 2 > 0
                a = guard((r.random(shape) * (250 if t in ("u8", "i32") else 9)).astype(DT[t]), front, int(kind[3:].split()[0]) if kind.startswith("gap") else 0)
            try:
                f(a[:, 0 if i % 2 else -1] if kind.startswith("col") else a)
            except Exception as e:
                if len(st["err"]) < 40 and not any(q[0] == name for q in st["err"]):
                    st["err"].append([name, f"{shape} {type(e).__name__}: {str(e)[:90]}"])
        st["done"].append(name)
        st["run"] = None
        save()
    return f"GUARD_DONE {len(st['done'])} 꺼짐 " + json.dumps(st["bad"], ensure_ascii=False) + " 오류 " + json.dumps(st["err"], ensure_ascii=False)
