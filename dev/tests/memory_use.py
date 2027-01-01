"""메모리가 새지 않는가(1064): 쪽을 그린 그림이 바로 풀리고, 글자 그림 보관함이 센 만큼만 들고 있는지.
성도 쪽에서 선 하나 볼 때마다 58MB가 남아 2.4GB까지 늘었고, 두 쪽을 함께 변환하던 일꾼이 꺼졌다."""
import gc, os, sys, tracemalloc
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "app", "src", "main", "python"))
import numpy as np
import scan2svg as S

bad = 0
def ok(name, cond, more=""):
    global bad
    bad += not cond
    print(("  맞음  " if cond else "  틀림  ") + name, more)

W, H = 1200, 1700
K = np.zeros(3, np.uint8)
els = [dict(type="rect", x=100.0, y=100.0, w=300.0, h=80.0, rx=0.0, bgr=K, stroke=1, sw=3.0),
       dict(type="group", items=[dict(type="line", x1=50.0, y1=900.0, x2=1000.0, y2=900.0, bgr=K, stroke=1, sw=3.0)])]
S.render(els, W, H)
gc.collect(); gc.disable()                                 # 쓰레기 수거가 늦게 오는 때를 흉내
tracemalloc.start()
try:
    a = tracemalloc.get_traced_memory()[0]
    for _ in range(6):
        S.render(els, W, H)
    left = tracemalloc.get_traced_memory()[0] - a
finally:
    gc.enable()
    tracemalloc.stop()
ok("여섯 번 그려도 쌓이지 않음", left < 2_000_000, f"{left / 1e6:.1f}MB 남음")

import shutil, tempfile
F = os.path.join(os.path.dirname(S.__file__), "..", "assets", "fonts")
with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as T:     # 글꼴 한 벌만: 다 읽으면 오래 걸린다
    for f in sorted(os.listdir(F)):
        if "NanumGothic" in f:
            shutil.copy(os.path.join(F, f), T)
    face = S.load_fonts([T])[0]
    a = S.render_ref(face, "별자리 이름과 밝은 별")[0]
ok("글자 그림이 큰 그림을 붙들지 않음", a.base is None or a.base.nbytes <= a.nbytes, a.shape)

import lastlook
flat = np.full((H, W, 3), 255, np.uint8)
lines = [dict(type="line", x1=50.0, y1=100.0 + 40 * i, x2=1000.0, y2=100.0 + 40 * i, bgr=K.copy(), stroke=1, sw=3.0) for i in range(12)]
red = [dict(type="rect", x=10.0 + 60 * i, y=1500.0, w=40.0, h=40.0, rx=0.0, bgr=np.array([30, 30, 180], np.uint8)) for i in range(4)]
for e in lines:
    flat[int(e["y1"]) - 2:int(e["y1"]) + 3, 50:1000] = (40, 40, 170)
tracemalloc.start()
n = lastlook.inks([], [lines + red], flat, W, H, S)
peak = tracemalloc.get_traced_memory()[1]
tracemalloc.stop()
ok("붉게 찍힌 선 12개에 색을 돌려줌", n == 12, n)
ok("선마다 쪽 전체를 그리지 않음", peak < 90e6, f"꼭대기 {peak / 1e6:.0f}MB")
print("모두 맞음" if not bad else f"{bad}개 틀림")
sys.exit(bool(bad))
