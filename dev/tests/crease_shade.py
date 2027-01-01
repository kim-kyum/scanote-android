"""구김 그늘 지우기(crumple.relight): 그늘은 지우되, 쪽에 실린 사진의 색과 흐린 글자는 그대로(1064 신문: 사진의 나무·벽이 하얗게 떴다)"""
import os, sys
import numpy as np
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "app", "src", "main")
sys.path.insert(0, os.path.join(R, "python"))
import cv2
import crumple
import scan2svg as S

bad = 0


def ok(name, c, more=""):
    global bad
    bad += not c
    print("통과" if c else "실패", name, more)


W, H = 1700, 2400
rng = np.random.RandomState(4)
face = next(f for f in S.load_fonts([os.path.join(R, "assets", "fonts")]) if f.label == "Pretendard Regular")


def text(im, x0, x1, y0, y1, dark=40, blur=0.0):
    a = np.zeros((H, W), np.float32)
    for y in range(y0, y1, 62):
        e = dict(type="text", text="구겨진 종이의 글자도 사진도 제 모습 그대로 남아야 해요" [: max(4, int((x1 - x0) / 30))], face=face, size=34.0, wsp=0.0, fit=None, rot=None, bgr=np.uint8([dark] * 3), x=float(x0), y=float(y))
        a = np.maximum(a, S.text_alpha(e, 0, 0, W, H))
    if blur:
        a = cv2.GaussianBlur(a, (0, 0), blur)
    return im * (1 - a[..., None]) + dark * a[..., None]


def creases():
    """여러 방향의 접힌 금: 금의 한쪽은 밝고 한쪽은 차츰 어둡다"""
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    s = np.ones((H, W), np.float32)
    for _ in range(16):
        t, x, y = rng.uniform(0.25, 1.3) * rng.choice([-1, 1]), rng.uniform(0, W), rng.uniform(0, H)
        d = (xx - x) * np.cos(t) + (yy - y) * np.sin(t)
        s *= 1 - rng.uniform(0.12, 0.26) * np.exp(-np.maximum(d, 0) / 110) * (d > 0)
    return cv2.GaussianBlur(s, (0, 0), 2)[..., None]


def photo(w, h, base):
    """나무와 건물이 있는 사진: 회색 벽, 어두운 나뭇잎, 파란 하늘"""
    p = np.full((h, w, 3), base, np.float32)
    p[: h // 3] = (200, 150, 95)
    for _ in range(260):
        cv2.circle(p, (int(rng.randint(0, w)), int(rng.randint(h // 4, h))), int(rng.randint(5, 26)), [float(v) for v in rng.randint(25, 120, 3)], -1)
    return cv2.GaussianBlur(p, (0, 0), 1.5)


page = np.full((H, W, 3), 255, np.float32)
page = text(page, 100, 1600, 160, 700)
page = text(page, 100, 1600, 1700, 2300)
P = (200, 800, 900, 620)
page[P[1]:P[1] + P[3], P[0]:P[0] + P[2]] = photo(P[2], P[3], (150, 158, 160))
clean = page.copy()

im = np.clip(clean, 0, 255).astype(np.uint8)                       # 구김 없는 신문 쪽
ok("사진만 있는 쪽은 구김으로 보지 않음", not (crumple.score(im) > 0.03 and crumple.creases(im) > 0.12), f"{crumple.score(im):.3f} {crumple.creases(im):.3f}")
out = crumple.relight(im)
z = lambda q: q[P[1] + 15:P[1] + P[3] - 15, P[0] + 15:P[0] + P[2] - 15].astype(np.float32)
ok("사진의 색은 그대로", np.abs(z(out) - z(im)).mean() < 2, f"{np.abs(z(out) - z(im)).mean():.1f}")

faint = np.clip(text(np.full((H, W, 3), 255, np.float32), 100, 1600, 160, 2300, 90, 3.2), 0, 255).astype(np.uint8)
out = crumple.relight(faint)
a, b = (255 - q.astype(np.float32).min(2) for q in (faint, out))
ok("그늘 없는 데의 흐린 글자는 그대로", b.sum() > 0.97 * a.sum(), f"{b.sum() / a.sum():.2f}")

sh = creases()
im = np.clip(clean * sh + rng.normal(0, 1.5, (H, W, 1)), 0, 255).astype(np.uint8)
ok("구긴 쪽은 구김으로 봄", crumple.score(im) > 0.03 and crumple.creases(im) > 0.12, f"{crumple.score(im):.3f} {crumple.creases(im):.3f}")
out = crumple.relight(im)
white = (clean.min(2) > 250)
white[P[1] - 45:P[1] + P[3] + 45, P[0] - 45:P[0] + P[2] + 45] = False
ok("그늘이 지워짐", (out.min(2)[white] > 244).mean() > 0.97, f"{(im.min(2)[white] > 244).mean():.2f} → {(out.min(2)[white] > 244).mean():.3f}")
d0, d1 = (np.abs(z(q) - z(clean * sh)).mean() for q in (im, out))
ok("구긴 쪽의 사진도 밝아지지 않음", d1 < 6, f"{d0:.1f} {d1:.1f}")
cv2.imwrite(os.environ["SHOW"], np.hstack([cv2.resize(q, None, fx=0.4, fy=0.4, interpolation=cv2.INTER_AREA) for q in (im, out)])) if os.environ.get("SHOW") else None
# 변에 늘어난 줄무늬(사진 밖) + 이어진 책상: 덮는다. 종이 끝까지 찬 인쇄 띠·사진은 그대로
import paper
base = np.clip(text(np.full((H, W, 3), 255, np.float32), 100, 1600, 160, 2300), 0, 255).astype(np.uint8)
im = base.copy()
desk = np.clip(90 + rng.normal(0, 14, (60, 1000, 3)), 0, 255).astype(np.uint8)
im[40:100, 300:1300] = desk
im[:40, 300:1300] = desk[:1]
out, n = paper.drop_streaks(im)
ok("변의 줄무늬와 책상을 덮음", n == 1 and np.abs(out.astype(int) - base).max(2)[:110].mean() < 2, f"{n} {np.abs(out.astype(int) - base).max(2)[:110].mean():.2f}")
ok("글은 그대로", (out[130:] == im[130:]).all())
im = base.copy()
im[:90] = np.clip(np.float32([150, 90, 60]) + rng.normal(0, 2.5, (90, W, 3)), 0, 255).astype(np.uint8)
out, n = paper.drop_streaks(im)
ok("종이 끝까지 찬 색 띠는 그대로", n == 0)
print("모두 통과" if not bad else f"실패 {bad}")
sys.exit(bool(bad))
