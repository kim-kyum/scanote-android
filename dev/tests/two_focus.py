"""초점을 두 군데 맞춰 찍은 장들 합치기(scan2svg.merge_burst + focus.txt): 가짜 쪽을 앞 묶음은 오른쪽 위가, 뒤 묶음은 왼쪽 아래가 번지게 만들어 합친다."""
import os, sys, tempfile
import cv2, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "app", "src", "main", "python"))
import scan2svg as S
S.MERGE_CLEANUP = True
W, H = 1536, 2048
rng = np.random.default_rng(3)
page = np.full((H, W, 3), 205, np.uint8)
for y in range(60, H - 40, 34):
    x = 60
    while x < W - 120:
        s = "".join(rng.choice(list("abcdefghkmnprstuvwxyzABDEFGHKMNRST0123456789"), rng.integers(3, 9)))
        cv2.putText(page, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (40, 40, 45), 2, cv2.LINE_AA)
        x += 14 * len(s) + 24
gy, gx = np.mgrid[0:H, 0:W].astype(np.float32)
far = np.clip((gx / W - gy / H + 0.1) / 0.5, 0, 1)[..., None]      # 오른쪽 위 = 1
blur = lambda a: cv2.blur(cv2.GaussianBlur(a, (0, 0), 2.6), (7, 3)).astype(np.float32)


def shot(second, k):
    im = page.astype(np.float32)
    m = 1 - far if second else far
    im = im * (1 - m) + blur(page) * m
    s = 1.013 if second else 1.0                                  # 초점을 옮기면 배율이 조금 달라진다
    M = np.float32([[s, 0, rng.uniform(-5, 5) - (s - 1) * W / 2], [0, s, rng.uniform(-5, 5) - (s - 1) * H / 2]]) if k or second else np.float32([[1, 0, 0], [0, 1, 0]])
    im = cv2.warpAffine(im, M, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE) * (0.93 if second else 1.0)
    return np.clip(im + rng.normal(0, 4, im.shape), 0, 255).astype(np.uint8)


def nv21(im):
    y = cv2.cvtColor(im, cv2.COLOR_BGR2YUV_I420)
    f = y[H:].reshape(-1); n = f.size // 2
    vu = np.empty(f.size, np.uint8); vu[0::2], vu[1::2] = f[n:], f[:n]
    return b"NV21" + np.array([W, H, 0], "<i4").tobytes() + y[:H].tobytes() + vu.tobytes()


with tempfile.TemporaryDirectory() as d:
    for k in range(8):
        im = shot(k >= 4, k)
        open(f"{d}/burst_{k}.yuv", "wb").write(nv21(im))
        if k == 0:
            first = im
            cv2.imwrite(f"{d}/src.jpg", im)
    open(f"{d}/focus.txt", "w").write("4")
    open(f"{d}/quad.txt", "w").write("0 0.01 0.01 0.99 0.01 0.99 0.99 0.01 0.99")
    out = S.merge_burst(cv2.imread(f"{d}/src.jpg"), f"{d}/src.jpg")
if len(sys.argv) > 1:
    cv2.imwrite(sys.argv[1], np.hstack([first[80:480, 1000:1500], out[80:480, 1000:1500], out[1500:1900, 80:580]]))
hp = lambda a: (S._hp(cv2.cvtColor(a, cv2.COLOR_BGR2GRAY).astype(np.float32)))
bad = 0
for name, sl in (("오른쪽 위", np.s_[80:700, 900:1480]), ("가운데", np.s_[800:1300, 500:1000]), ("왼쪽 아래", np.s_[1400:1960, 80:700])):
    e = [np.corrcoef(hp(a)[sl].ravel(), hp(page)[sl].ravel())[0, 1] for a in (first, out)]
    ok = e[1] > 0.8 and e[1] > e[0] - 0.02
    bad += not ok
    print("OK " if ok else "XX ", name, f"또렷한 쪽과 닮은 정도 {e[0]:.2f} → {e[1]:.2f}")
sys.exit(bad)
