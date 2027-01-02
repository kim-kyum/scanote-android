"""못 읽은 글: 딸려 간 긴 줄 떼기(fills.untangle)와 획이 끊긴 윤곽은 스캔 그대로(fills.poor). 모두 직접 그린 가짜 쪽"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../app/src/main/python"))
import cv2, numpy as np
import scan2svg as S, fills

bad = 0
def ok(name, v, more=""):
    global bad
    bad += not v
    print("통과" if v else "실패", name, more)


W, H = 1654, 900
def page(level=90):
    p = np.full((H, W, 3), 255, np.uint8)
    for k, x in enumerate((300, 800, 1200)):
        cv2.putText(p, "Hanok", (x, 200), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (level,) * 3, 2, cv2.LINE_AA)
    cv2.rectangle(p, (100, 240), (1500, 246), (90, 88, 137), -1)
    return p


rect = lambda x, y, w, h: dict(type="rect", x=x, y=y, w=w, h=h, rx=0, bgr=np.uint8([0, 0, 0]), stroke=None)
def traced(p, part=1.0):
    """글자의 잉크를 가로 토막 네모로 따라 그린 것. part: 그 가운데 남긴 비율"""
    out, m = [], (p[:225].min(2) < 180)
    for y in range(m.shape[0]):
        x = 0
        while x < W:
            if m[y, x]:
                e = x
                while e < W and m[y, e]:
                    e += 1
                if (y * 7 + x * 3) % 10 < 10 * part:
                    out.append(rect(x, y, e - x, 1))
                x = e
            x += 1
    return out


p = page()
bar = rect(900, 240, 600, 7)
g = dict(type="group", items=traced(p, 0.4) + [bar], box=[300, 180, 1500, 247], ocr="?", size=60.0)
U, sh = [g], []
ok("긴 줄을 뗀다", fills.untangle(U, sh, [], p, 1.0) == 1 and sh == [bar] and abs(int(bar["bgr"][2]) - 137) < 6, [int(v) for v in bar["bgr"]])
ok("떨어진 글 셋으로", len(U) == 3, [q["box"] for q in U])
U2, sh2 = [dict(g, items=traced(p, 0.4) + [rect(900, 240, 600, 7)])], [rect(100, 239, 1401, 8)]
fills.untangle(U2, sh2, [], p, 1.0)
ok("이미 있는 줄은 더 그리지 않는다", len(sh2) == 1)
B = fills.poor(U, [sh], [], [], p, 1.0, S)
ok("끊긴 윤곽은 스캔으로", len(B) == 3 and not U, B)
full = [dict(type="group", items=traced(p), box=[300, 180, 395, 204], ocr="?", size=24.0)]
ok("온전한 윤곽은 그대로", fills.poor(full, [], [], [], p, 1.0, S) == [] and len(full) == 1)
ok("빈 목록", fills.untangle([], [], [], p, 1.0) == 0 and fills.poor([], [], [], [], p, 1.0, S) == [])
print("모두 통과" if not bad else "실패 %d" % bad)
sys.exit(bad > 0)
