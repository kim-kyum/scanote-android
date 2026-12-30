"""이름이 끼어 끊긴 테두리(<보 기>)도 상자 하나로 고르는지, 그래프 축·밑줄·표의 선은 상자로 묶지 않는지.
저장소 맨 위에서: PYTHONPATH=app/src/main/python python dev/tests/label_box.py"""
import sys
sys.path.insert(0, 'app/src/main/python')
import objects

W, k = 1654, [0]


def bar(x0, y0, x1, y1):
    k[0] += 1
    return ("s%d" % k[0], [x0, y0, x1, y1], dict(type="path", id="s%d" % k[0]))


L = lambda x, y0, y1: bar(x, y0, x + 3, y1)
R = lambda y, x0, x1: bar(x0, y, x1, y + 3)
CASES = [
    ("이름이 끼어 위가 끊긴 상자", [R(100, 100, 340), R(100, 480, 703), R(400, 100, 703), L(100, 100, 403), L(700, 100, 403)], 1),
    ("온전한 네 변", [R(100, 100, 703), R(400, 100, 703), L(100, 100, 403), L(700, 100, 403)], 1),
    ("나란한 상자 둘", [R(y, x, x + 303) for x in (100, 500) for y in (100, 300)] + [L(x + d, 100, 303) for x in (100, 500) for d in (0, 300)], 2),
    ("그래프 축", [R(300, 100, 700), L(300, 100, 500)], 0),
    ("위아래 줄과 가운데 단 선", [R(100, 100, 1500), R(2000, 100, 1500), L(800, 100, 2003)], 0),
    ("한쪽이 트인 ㄷ자", [R(100, 100, 703), R(400, 100, 703), L(100, 100, 403)], 0),
    ("위쪽이 거의 없는 상자", [R(100, 100, 200), R(400, 100, 703), L(100, 100, 403), L(700, 100, 403)], 0),
    ("밑줄 여러 개", [R(y, 100, 700) for y in range(100, 500, 60)], 0),
]
bad = 0
for name, top, want in CASES:
    n = len(objects._boxes(top, W))
    bad += n != want
    print("OK " if n == want else "틀림", name, n)
# 합친 상자: 네모 하나, 이름 자리만 비고, 네 귀가 틈 없이 붙는다
import cv2, numpy as np
import scan2svg as S
B = np.array([80, 80, 80], np.uint8)
ln = lambda x1, y1, x2, y2: dict(type="line", x1=x1, y1=y1, x2=x2, y2=y2, sw=2.4, bgr=B, stroke=1, shape=True)
table = ln(900, 100, 1200, 100)
rules = [table, ln(100, 100, 340, 100), ln(480, 100.6, 700, 100.6), ln(100.4, 400, 700, 400), ln(100, 101, 100, 399), ln(700.5, 101, 700.5, 399.5)]
n = objects.solder(rules, 1.0, {0})
left = [r for r in rules if not r.get("_in_cell")]
e = left[-1]
im = S.render([e], 800, 500)[:, :, 0]
ink = lambda x, y: int(im[y, x])
corners = [ink(x, y) for x in (99, 700) for y in (99, 400)]
svg = S.svg_shape(e)
good = n == 1 and rules[0] is table and len(left) == 2 and e["type"] == "rect" and max(corners) < 200 and ink(410, 100) > 250 and ink(300, 100) < 200 and svg.startswith("<polyline")
bad += not good
print("OK " if good else "틀림", "끊긴 테두리를 네모 하나로", n, corners, e.get("gap"))
print("모두 통과" if not bad else f"{bad}개 틀림")
sys.exit(bool(bad))
