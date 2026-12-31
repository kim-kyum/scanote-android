"""armsafe로 바꾼 계산이 OpenCV·numpy 것과 한 점도 다르지 않은지, 기호로 쓴 계산도 바뀌었는지 본다"""
import os
import sys

import cv2
import numpy as np

U = {k: getattr(np, k) for k in "negative absolute fabs square sqrt reciprocal floor ceil rint trunc isnan isfinite isinf signbit sin cos tan arctan tanh exp log log2 log10 sign degrees radians".split()}
O = dict(d=cv2.dilate, e=cv2.erode, m=cv2.morphologyEx)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../app/src/main/python"))
import armsafe as Z                                                  # noqa: E402

assert cv2.dilate is Z.dilate and cv2.erode is Z.erode and cv2.morphologyEx is Z.morphologyEx
r = np.random.default_rng(3)
K = [np.ones((a, b), np.uint8) for a, b in ((1, 1), (3, 3), (5, 5), (1, 9), (9, 1), (2, 2), (25, 25))]
K += [cv2.getStructuringElement(s, (n, n)) for s in (cv2.MORPH_ELLIPSE, cv2.MORPH_CROSS) for n in (3, 7)] + [None]
OPS = [cv2.MORPH_ERODE, cv2.MORPH_DILATE, cv2.MORPH_OPEN, cv2.MORPH_CLOSE, cv2.MORPH_TOPHAT, cv2.MORPH_BLACKHAT, cv2.MORPH_GRADIENT]
n = 0
for i in range(900):
    s = (int(r.integers(1, 60)), int(r.integers(1, 90))) if i % 2 else (int(r.integers(1, 200)), int(r.integers(1, 5)))
    s = s[::-1] if i % 6 == 0 else s
    s = s + (3,) if i % 5 == 4 else s
    a = (r.random(s) * 255).astype((np.uint8, np.uint8, np.float32, np.uint16, np.uint8, np.int16, np.float64)[i % 7])
    if i % 3 == 0:                                                  # 큰 그림에서 잘라 낸 조각
        a = np.repeat(a, 2, 1)[:, ::2]
    k, it = K[i % len(K)], 1 + i % 3
    kw = dict(borderValue=0) if i % 7 == 0 else {}
    for f, g in ((O["d"], cv2.dilate), (O["e"], cv2.erode)):
        assert np.array_equal(f(a.copy(), k, iterations=it, **kw), g(a, k, iterations=it, **kw)), (s, a.dtype, i)
        n += 1
    if k is not None:
        for op in OPS:
            assert np.array_equal(O["m"](a.copy(), op, k, iterations=it), cv2.morphologyEx(a, op, k, iterations=it)), (s, a.dtype, op, i)
            n += 1
print("armsafe: 견준", n, "번 모두 같음")

with np.errstate(all="ignore"):
    for dt in (np.float32, np.float64, np.float16, np.int32, np.uint8):
        a = (r.random((501, 4)) * 90 - (40 if dt not in (np.uint8,) else 0)).astype(dt)
        for x in (a, a[:, 1], a[::3, 2], a.T, a[2:9, 1:3], a[0, 0], a[5, 1:2]):
            for k, f in U.items():
                if dt in (np.int32, np.uint8) and k in ("negative", "reciprocal") and dt is np.uint8:
                    continue
                assert np.array_equal(f(x), getattr(np, k)(x), equal_nan=np.asarray(f(x)).dtype.kind == "f"), (k, dt)
            if dt is not np.uint8 and np.ndim(x):                    # 값 하나의 제곱은 numpy가 다른 길로 셈한다
                assert np.array_equal(-x, U["negative"](x)) and np.array_equal(abs(x), U["absolute"](x)) and np.array_equal(x ** 2, U["square"](x))
            assert np.array_equal(np.round(x), np.asarray(x).round())
            y = np.array(x)
            y **= 2
            assert np.array_equal(y, U["square"](x))
keep = np.set_numeric_ops()                                          # 기호가 우리 것을 부르나: 바꿔 둔 것의 이름을 본다
assert all(not isinstance(keep[k], np.ufunc) for k in ("negative", "absolute", "square", "sqrt", "floor", "ceil", "rint")), keep
print("armsafe: 한 항 계산도 같고, 기호까지 바뀜")
for f, g in ((O["d"], cv2.dilate), (O["e"], cv2.erode)):              # 못 하는 것은 원래처럼 알린다
    for a in (np.zeros((0, 5), np.uint8), np.zeros((5, 0), np.uint8), np.zeros((5, 5), bool), np.zeros((5, 5), np.int32)):
        for h in (f, g):
            try:
                h(a, K[1])
                raise SystemExit("알리지 않음")
            except cv2.error:
                pass
