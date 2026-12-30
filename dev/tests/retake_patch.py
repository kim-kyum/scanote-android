"""고른 곳만 가까이서 다시 찍은 사진이 제자리에 들어가는가(retake.py). 만든 쪽만 쓴다."""
import glob, os, sys, tempfile, json
import cv2, numpy as np
from PIL import Image, ImageDraw, ImageFont
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "app", "src", "main", "python"))
import scan2svg as S, retake
rng = np.random.default_rng(3)
F = os.path.join(HERE, "..", "..", "app", "src", "main", "assets", "fonts", "NanumGothic-Regular.ttf")
F = F if os.path.exists(F) else sorted(glob.glob(os.path.join(os.path.dirname(F), "Nanum*Gothic*.ttf")))[0]
W, H, K = 1700, 2400, 2                                    # 진짜 쪽은 K배 크기로 그려 두고 '가까이서 찍은 사진'을 거기서 만든다
im = Image.new("RGB", (W * K, H * K), "white"); d = ImageDraw.Draw(im)
f = ImageFont.truetype(F, 24 * K)
syl = [chr(0xAC00 + 28 * int(v)) for v in rng.integers(0, 399, 400)]
for c in range(3):
    for i in range(62):
        t = "".join(rng.choice(syl, 16)); t = t[:int(rng.integers(3, 7))] + " " + t[7:int(rng.integers(12, 17))]
        d.text(((90 + c * 530) * K, (90 + i * 36) * K), t, (25, 25, 25), f)
true = np.asarray(im)[..., ::-1].copy()
page = cv2.resize(true, (W, H), interpolation=cv2.INTER_AREA)
bad = 0


def run(name, box, blur, bend, turn, quad, fail=False):
    """box: 고른 상자(0..1). blur: 옛 스캔의 흐림. bend: 옛 스캔이 덜 펴진 만큼(px). quad: 사진 네 귀퉁이의 흔들림"""
    global bad
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    old = cv2.remap(page, xx + bend * np.sin(yy / H * 3), yy + bend * np.sin(xx / W * 3.1), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    old = cv2.GaussianBlur(old, (0, 0), blur)
    old = np.clip(old * .9 + 25 + rng.normal(0, 2, old.shape), 0, 255).astype(np.uint8)
    x0, y0, x1, y1 = box[0] * W, box[1] * H, box[2] * W, box[3] * H
    w, h = (1600, 1200) if x1 - x0 > y1 - y0 else (1200, 1600)
    src = np.float32([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]) * K
    j = rng.uniform(-quad, quad, (4, 2)) * [x1 - x0, y1 - y0] * K
    e = np.float32([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * [(x1 - x0) * K * .04, (y1 - y0) * K * .04]
    A = cv2.getPerspectiveTransform((src + e + j).astype(np.float32), np.float32([[0, 0], [w, 0], [w, h], [0, h]]))
    ph = cv2.warpPerspective(true if not fail else true[::-1].copy(), A, (w, h), flags=cv2.INTER_AREA, borderValue=(90, 120, 150))
    ph = ph * np.linspace(.6, .95, w)[None, :, None] * np.linspace(.8, 1, h)[:, None, None] * [.93, .98, 1]
    ph = np.clip(ph + rng.normal(0, 3, ph.shape), 0, 255).astype(np.uint8)
    if turn: ph = cv2.rotate(ph, cv2.ROTATE_90_CLOCKWISE)
    out, at = retake.put(old, ph, box, S, print)
    if fail:
        ok, got = out is None, at
    elif out is None:
        ok, got = False, at
    else:
        # 원래 쪽의 글자와 얼마나 닮았나(휜 만큼은 허용: 칸마다 가장 닮은 자리)
        a, b, c0, e0 = at
        s = []
        for q in range(12):
            tx, ty = int(rng.uniform(a + 20, c0 - 170)), int(rng.uniform(b + 20, e0 - 110))
            t = out[ty:ty + 80, tx:tx + 140]
            r = page[max(0, ty - 25):ty + 105, max(0, tx - 25):tx + 165]
            if t.std() > 20: s.append(cv2.minMaxLoc(cv2.matchTemplate(r, t, cv2.TM_CCOEFF_NORMED))[1])
        # 이음매: 상자 테두리에서 옛것과 어긋나지 않았나
        g = lambda v: cv2.GaussianBlur(v, (0, 0), blur + 1).astype(np.float32)
        m = np.zeros((H, W), bool); m[b:e0, a:c0] = 1; m[b + 60:e0 - 60, a + 60:c0 - 60] = 0
        n = np.corrcoef(g(out)[m].ravel(), g(old)[m].ravel())[0, 1]
        got = f"글자 {np.median(s):.3f} 이음매 {n:.3f}"
        ok = np.median(s) > .9 and n > .85
    bad += not ok
    print("OK " if ok else "XX ", name, got)


only = int(sys.argv[1]) if len(sys.argv) > 1 else None
if only is None:                                            # 경우마다 따로 돌린다(한 번에 셋씩)
    import subprocess
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(3) as ex:
        R = list(ex.map(lambda i: subprocess.run([sys.executable, __file__, str(i)], capture_output=True, encoding="utf-8", env={**os.environ, "PYTHONUTF8": "1"}), range(8)))
    print("".join(r.stdout + r.stderr[-600:] for r in R), end="")
    sys.exit(sum(r.returncode != 0 for r in R))
L, T = [.30, .30, .75, .54], [.55, .05, .95, .43]
C = [("또렷한 스캔", L, .6, 0, False, .03),
     ("흐린 스캔", L, 4, 3, False, .05),
     ("아주 흐린 스캔", L, 6, 3, False, .04),
     ("세로 상자", T, 4, 4, False, .05),
     ("눕혀 찍은 사진", L, 3, 3, True, .04),
     ("덜 펴진 스캔", L, 3, 9, False, .06),
     ("다른 곳을 찍음", L, 3, 2, False, .03, True)]
if only < 7:
    run(*C[only])
    sys.exit(bad)
with tempfile.TemporaryDirectory() as t:
    for i in range(2):
        cv2.imwrite(t + "/retake_try.jpg", page[:50, :50]); retake.keep(t, [.1, .1, .5, .4])
    q = retake.items(t); ok = len(q) == 1 and q[0]["file"] == "retake_2.jpg" and not os.path.exists(t + "/retake_1.jpg")
    bad += not ok; print("OK " if ok else "XX ", "같은 자리를 또 찍으면 새것만")
sys.exit(bad)
