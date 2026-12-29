"""회색으로 찍힌 것에 잘못 묻은 색만 빼고 진짜 색(자리가 어긋난 손글씨 포함)은 두는지(ranked.neutral). 저장소 맨 위에서: python dev/tests/stray_colour.py"""
import sys
import cv2, numpy as np
sys.path.insert(0, 'app/src/main/python')
import ranked

W, H, bad = 400, 200, 0
for name, ink, drawn, move, want in (('회색 선에 하늘색', (120, 120, 120), (229, 199, 153), 0, True), ('회색 점선에 갈색', (165, 163, 160), (134, 171, 194), 0, True),
                                     ('진짜 하늘색', (225, 195, 150), (229, 199, 153), 0, False), ('옅게 찍힌 갈색', (190, 205, 215), (134, 171, 194), 0, False),
                                     ('자리가 4칸 어긋난 파란 글씨', (160, 60, 45), (160, 60, 45), 4, False)):
    im = np.full((H, W, 3), 250, np.uint8)
    cv2.line(im, (50, 100 + move), (350, 100 + move), ink, 3)
    im = cv2.GaussianBlur(im, (0, 0), 0.7)
    e = dict(type='line', x1=50.0, y1=100.0, x2=350.0, y2=100.0, sw=3.0, bgr=np.uint8(drawn))
    ranked.neutral(([e],), im, W, H)
    ok = (e['bgr'].tolist() != list(drawn)) == want
    bad += not ok
    print('통과' if ok else '실패', name, e['bgr'].tolist())
sys.exit(bad)
