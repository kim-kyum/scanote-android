"""폰(arm64)에서만 앱째 꺼지던 계산을 막는다. 엔진의 다른 파일보다 먼저 불러온다.

폰용 OpenCV 4.5.1의 dilate·erode와 폰용 numpy 1.26의 한 항 계산(-x, abs, **2, floor, round …. 띄엄띄엄 놓인 배열에서)은 받은 배열의 끝을
조금 넘겨 읽는다. 배열이 메모리 구역의 끝에 닿아 있으면 그 자리에서 앱이 꺼진다(SIGSEGV. 예외가 아니라서 except로 잡히지 않는다).
PC용 코드는 넘겨 읽지 않아 PC와 x86 에뮬레이터에서는 드러나지 않는다.
 - dilate·erode·morphologyEx: 앞뒤에 빈자리를 둔 곳에 그림을 옮겨 놓고 계산한다. 넘겨 읽어도 우리 자리 안이고 결과는 그대로다.
 - 한 항 계산: 띄엄띄엄 놓인 배열이면 붙여 놓고 계산한다. np.이름뿐 아니라 -x·abs(x)·x ** 2·x.round() 같은 기호도 함께 바뀐다.
"""
import warnings

import cv2
import numpy as np

FRONT, BACK = 256, 4096
_dilate, _erode = cv2.dilate, cv2.erode


def roomy(a):
    """앞뒤에 빈자리가 있는 곳으로 옮긴 같은 그림"""
    a = np.asarray(a)
    k = a.dtype.itemsize
    b = np.zeros((FRONT + BACK) // k + a.size, a.dtype)
    r = b[FRONT // k:FRONT // k + a.size].reshape(a.shape)
    r[...] = a
    return r


def _run(f, src, kernel, iterations, kw):
    if kernel is None:
        kernel = np.ones((3, 3), np.uint8)
    kernel = np.asarray(kernel)
    if iterations > 1 and not kernel.all():      # 네모가 아닌 붓은 안에서 결과를 다시 읽으므로 한 번씩 나눠 부른다
        for _ in range(iterations):
            src = f(roomy(src), kernel, **kw)
        return src
    return f(roomy(src), kernel, iterations=iterations, **kw)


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
    """띄엄띄엄 놓인 실수 배열이면 붙여 놓고 부른다"""
    def g(x, *a, **k):
        if type(x) is np.ndarray and x.dtype.kind == "f" and not x.flags.forc:
            x = x.copy("K")
        return f(x, *a, **k)
    g.__name__ = g.__qualname__ = f.__name__
    return g


_ONE = ("negative", "absolute", "fabs", "square", "sqrt", "reciprocal", "floor", "ceil", "rint", "trunc", "isnan", "isfinite", "isinf", "signbit")
if isinstance(np.negative, np.ufunc):                 # 두 번 바꾸지 않는다
    _new = {n: _packed(getattr(np, n)) for n in _ONE}
    for _n, _f in _new.items():
        setattr(np, _n, _f)
    np.abs = np.absolute
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        np.set_numeric_ops(**{n: _new[n] for n in ("negative", "absolute", "square", "sqrt", "reciprocal", "floor", "ceil", "rint")})
