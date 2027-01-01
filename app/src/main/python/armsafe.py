"""폰(arm64)에서만 앱째 꺼지던 계산을 막는다. 엔진의 다른 파일보다 먼저 불러온다.

폰용 OpenCV 4.5.1의 dilate·erode는 폭이 아주 좁은 uint8 그림(폭 1칸)에서 엉뚱한 곳을 읽고, 폰용 numpy 1.26의 한 항 계산(-x, abs, **2,
floor, sin …. 띄엄띄엄 놓인 배열에서)은 배열의 끝을 조금 넘겨 읽는다. 읽으면 안 되는 자리에 닿으면 그 자리에서 앱이 꺼진다
(SIGSEGV. 예외가 아니라서 except로 잡히지 않는다). PC용 코드는 그러지 않아 PC와 x86 에뮬레이터에서는 드러나지 않는다.
 - dilate·erode·morphologyEx: 작은 그림은 결과에 영향이 없는 값으로 둘레를 넓혀 계산하고 도로 잘라 낸다.
 - 한 항 계산: 띄엄띄엄 놓인 배열이면 붙여 놓고 계산한다. np.이름뿐 아니라 -x·abs(x)·x ** 2·x.round() 같은 기호도 함께 바뀐다.
"""
import warnings

import cv2
import numpy as np

import turn

LEAST = 64
_dilate, _erode = cv2.dilate, cv2.erode
_LOW = {"uint8": 0, "uint16": 0, "int16": -32768, "float32": -float(np.finfo(np.float32).max), "float64": -float(np.finfo(np.float64).max)}
_HIGH = {"uint8": 255, "uint16": 65535, "int16": 32767, "float32": float(np.finfo(np.float32).max), "float64": float(np.finfo(np.float64).max)}


def _once(f, src, kernel, iterations, kw):
    h, w = src.shape[:2]
    need = max(LEAST, 2 * iterations * max(kernel.shape) + 2)
    if min(h, w) >= need or not src.size or src.dtype.name not in _LOW:            # 빈 그림·못 다루는 형식은 OpenCV가 알리던 대로
        return f(src, kernel, iterations=iterations, **kw)
    v = kw.get("borderValue", (_LOW if f is _dilate else _HIGH)[src.dtype.name])       # OpenCV가 그림 밖을 치는 값 그대로
    b = cv2.copyMakeBorder(src, 0, max(0, need - h), 0, max(0, need - w), cv2.BORDER_CONSTANT, value=v if isinstance(v, tuple) else (v,) * 4)
    r = f(b, kernel, iterations=iterations, **kw)
    return r[:h, :w].copy()


def _run(f, src, kernel, iterations, kw):
    turn.breathe()
    src = np.asarray(src)
    kernel = np.ones((3, 3), np.uint8) if kernel is None else np.asarray(kernel)
    if iterations > 1 and not kernel.all():                       # 네모가 아닌 붓은 한 번씩
        for _ in range(iterations):
            src = _once(f, src, kernel, 1, kw)
        return src
    return _once(f, src, kernel, iterations, kw)


def dilate(src, kernel, iterations=1, **kw):
    return _run(_dilate, src, kernel, iterations, kw)


def erode(src, kernel, iterations=1, **kw):
    return _run(_erode, src, kernel, iterations, kw)


def morphologyEx(src, op, kernel, iterations=1, **kw):
    """두 계산을 잇는 것도 가운데 결과를 다시 읽으므로 나눠 부른다"""
    if op == cv2.MORPH_ERODE:
        return erode(src, kernel, iterations, **kw)
    if op == cv2.MORPH_DILATE:
        return dilate(src, kernel, iterations, **kw)
    if op in (cv2.MORPH_OPEN, cv2.MORPH_TOPHAT):
        r = dilate(erode(src, kernel, iterations, **kw), kernel, iterations, **kw)
        return r if op == cv2.MORPH_OPEN else cv2.subtract(np.asarray(src), r)
    if op in (cv2.MORPH_CLOSE, cv2.MORPH_BLACKHAT):
        r = erode(dilate(src, kernel, iterations, **kw), kernel, iterations, **kw)
        return r if op == cv2.MORPH_CLOSE else cv2.subtract(r, np.asarray(src))
    if op == cv2.MORPH_GRADIENT:
        return cv2.subtract(dilate(src, kernel, iterations, **kw), erode(src, kernel, iterations, **kw))
    raise ValueError(f"armsafe: 모르는 계산 {op}")


cv2.dilate, cv2.erode, cv2.morphologyEx = dilate, erode, morphologyEx


def _packed(f):
    """띄엄띄엄 놓인 배열이면 붙여 놓고 부른다"""
    def g(x, *a, **k):
        if turn._busy:
            turn.breathe()
        if type(x) is np.ndarray and x.dtype.kind in "fiuc" and not x.flags.forc:
            x = x.copy("K")
        return f(x, *a, **k)
    g.__name__ = g.__qualname__ = f.__name__
    return g


_ONE = ("negative", "absolute", "fabs", "square", "sqrt", "reciprocal", "floor", "ceil", "rint", "trunc", "isnan", "isfinite", "isinf", "signbit",
        "sin", "cos", "tan", "arcsin", "arccos", "arctan", "sinh", "cosh", "tanh", "exp", "exp2", "expm1", "log", "log2", "log10", "log1p", "cbrt", "sign",
        "degrees", "radians", "deg2rad", "rad2deg", "invert", "positive")
if isinstance(np.negative, np.ufunc):                 # 두 번 바꾸지 않는다
    _new = {n: _packed(getattr(np, n)) for n in _ONE}
    for _n, _f in _new.items():
        setattr(np, _n, _f)
    np.abs = np.absolute
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        np.set_numeric_ops(**{n: _new[n] for n in ("negative", "absolute", "square", "sqrt", "reciprocal", "floor", "ceil", "rint", "cbrt", "invert", "positive")})
