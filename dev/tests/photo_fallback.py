"""색이 틀리게 그려진 그림만 사진으로 바뀌는지(fills.give_up). 만든 그림만 쓴다. 저장소 맨 위에서: python dev/tests/photo_fallback.py"""
import sys
import cv2, numpy as np
sys.path.insert(0, 'app/src/main/python')
import scan2svg as S, fills

W, H = 900, 700


def page(col):
    im = np.full((H, W, 3), 255, np.uint8)
    for i in range(6):
        cv2.rectangle(im, (150 + 60 * i, 200), (190 + 60 * i, 420), col[i % len(col)], -1)
    return im


def group(col):
    it = [dict(type='rect', x=150.0 + 60 * i, y=200.0, w=41.0, h=221.0, rx=0.0, bgr=np.uint8(col[i % len(col)])) for i in range(6)]
    return dict(type='group', items=it, bgr=np.uint8(col[0]))


RED, BLUE, GRAY = (60, 60, 200), (200, 120, 40), (120, 120, 120)
bad = 0
for name, scan, drawn, want in (('색이 맞는 그림은 그대로', [RED, BLUE], [RED, BLUE], 0),
                                ('인쇄가 옅은 정도는 그대로', [(80, 80, 205), (205, 130, 60)], [RED, BLUE], 0),
                                ('색이 뒤바뀐 그림은 사진으로', [RED, BLUE], [BLUE, RED], 1),
                                ('색을 잃은 그림은 사진으로', [RED, BLUE], [GRAY, GRAY], 1)):
    far = dict(type='rect', x=20.0, y=600.0, w=30.0, h=30.0, rx=0.0, bgr=np.uint8((0, 0, 0)))
    shapes, illus = [far], [group(drawn)]
    out = fills.give_up(shapes, illus, [], [], page(scan), 1.0, S)
    # 사진 상자는 그림 둘레만이어야 하고(쪽 전체가 아니라), 밖의 도형은 남아야 한다
    ok = len(out) == want and len(shapes) == 1 and all(w < 420 and h < 260 for _, _, w, h in out)
    bad += not ok
    print('통과' if ok else '실패', name, out)
sys.exit(bad)
