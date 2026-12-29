"""각진 상자를 둥글게 본 것만 바로잡고 진짜 둥근 상자는 두는지(ranked.corners). 저장소 맨 위에서: python dev/tests/corner_check.py"""
import sys
import cv2, numpy as np
sys.path.insert(0, 'app/src/main/python')
import ranked


def page(r, blur, off):
    big = np.full((1600, 2400), 255, np.uint8)            # 4배로 그려 줄인다
    x0, y0, x1, y1 = [int(4 * (v + off)) for v in (100, 100, 400, 200)]
    if r:
        for a, b in (((x0 + 4 * r, y0), (x1 - 4 * r, y0)), ((x0 + 4 * r, y1), (x1 - 4 * r, y1)), ((x0, y0 + 4 * r), (x0, y1 - 4 * r)), ((x1, y0 + 4 * r), (x1, y1 - 4 * r))):
            cv2.line(big, a, b, 70, 8)
        for cx, cy, t in ((x0 + 4 * r, y0 + 4 * r, 180), (x1 - 4 * r, y0 + 4 * r, 270), (x1 - 4 * r, y1 - 4 * r, 0), (x0 + 4 * r, y1 - 4 * r, 90)):
            cv2.ellipse(big, (cx, cy), (4 * r, 4 * r), t, 0, 90, 70, 8)
    else:
        cv2.rectangle(big, (x0, y0), (x1, y1), 70, 8)
    im = cv2.GaussianBlur(cv2.resize(big, (600, 400), interpolation=cv2.INTER_AREA), (0, 0), blur)
    im = np.clip(im + np.random.default_rng(1).normal(0, 5, im.shape), 0, 255).astype(np.uint8)
    return cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)


bad = 0
for true in (0, 8, 12, 18, 25):
    for blur in (0.6, 1.3):
        for off in (0, 1.5):
            guess = true or 10
            e = dict(type='rect', x=100.0, y=100.0, w=300.0, h=100.0, rx=float(guess), sw=2.0, stroke=1, bgr=np.uint8([70, 70, 70]))
            ranked.corners([e], page(true, blur, off), 1.0)
            ok = (e['rx'] == 0) == (true == 0)
            bad += not ok
            print('통과' if ok else '실패', f'진짜 반지름 {true}, 흐림 {blur}, 밀림 {off} → {e["rx"]}')
sys.exit(bad)
