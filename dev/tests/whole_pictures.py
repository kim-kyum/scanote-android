"""네모·둥근 사진은 통째로, 칠한 상자·표는 그대로 두는가(pictures.py) + 원·타원의 치수(fills.ovals)."""
import os, sys
import cv2, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "app", "src", "main", "python"))
import fills, pictures
rng = np.random.default_rng(1)
W, H = 1654, 2339
page = np.full((H, W, 3), 255, np.uint8)


def photo(w, h):
    n = cv2.resize(rng.integers(0, 255, (h // 24, w // 24, 3), np.uint8), (w, h), interpolation=cv2.INTER_CUBIC)
    return np.clip(0.75 * n + rng.normal(0, 6, (h, w, 3)) + 10, 0, 225).astype(np.uint8)


page[200:500, 150:650] = photo(500, 300)
page[202:500, 900:1396] = photo(496, 298)                       # 비슷한 치수: 같은 크기로
for cx, w, h in ((250, 200, 190), (550, 194, 198), (850, 202, 196)):   # 살짝 눌린 원 셋
    im = photo(w, h); m = pictures.oval(w, h); s = page[700:700 + h, cx - w // 2:cx - w // 2 + w]; s[m] = im[m]
im = photo(400, 200); m = pictures.oval(400, 200); page[1000:1200, 200:600][m] = im[m]      # 진짜 타원
cv2.rectangle(page, (900, 1000), (1400, 1250), (190, 225, 250), -1)                           # 글이 든 칠한 상자
for y in range(1040, 1240, 40):
    cv2.putText(page, "a painted box with text", (920, y), 0, 1.0, (30, 30, 30), 2, cv2.LINE_AA)
for i in range(4):                                                                             # 막대 넷
    cv2.rectangle(page, (200 + 150 * i, 1500), (300 + 150 * i, 1900), ((200, 120, 60), (80, 170, 90), (60, 60, 210), (60, 180, 240))[i], -1)
P = pictures.find(page, 1.0)
Z = pictures.sizes(P, 1.0)
bad = 0


def check(name, ok, got=""):
    global bad
    bad += not ok
    print("OK " if ok else "XX ", name, got)


sq, rd = [z for p, z in zip(P, Z) if not p[4]], [z for p, z in zip(P, Z) if p[4]]
wh = lambda z: (z[2] - z[0], z[3] - z[1])
check("네모 사진 둘만", len(sq) == 2, P)
check("둥근 사진 넷", len(rd) == 4)
check("비슷한 네모는 같은 크기", len({wh(z) for z in sq}) == 1, [wh(z) for z in sq])
c = [wh(z) for z in rd if abs(wh(z)[0] - wh(z)[1]) <= 1]
check("눌린 원 셋은 같은 원", len(c) == 3 and len(set(c)) == 1, c)
check("타원은 그 비율대로", any(abs(wh(z)[0] / wh(z)[1] - 2) < 0.06 for z in rd))
e = lambda rx, ry, a=0, **k: dict(type="ellipse", cx=0, cy=0, rx=rx, ry=ry, angle=a, bgr=np.uint8([0, 0, 0]), stroke=1, sw=2, **k)
S = [e(50, 47), e(51, 50), e(80, 40), e(79, 41), e(120, 60), e(41, 80, 90), e(4, 3.8)]
fills.ovals(S, [], 1.0)
check("그린 원", S[0]["rx"] == S[0]["ry"] == S[1]["rx"], [(q["rx"], q["ry"]) for q in S])
check("그린 타원", (S[2]["rx"], S[2]["ry"]) == (S[3]["rx"], S[3]["ry"]) and S[5]["ry"] == S[2]["rx"] and S[4]["rx"] == 120)
check("작은 점은 그대로", S[6]["ry"] == 3.8)
# 학교 상징: 하늘의 새(둥글지만 사진 같지 않다) 하나만 또렷하고, 나머지는 흰 데가 많다. 고른 간격이면 모두 사진이다
def sign(xs, bird=True):
    q = np.full((900, W, 3), 255, np.uint8)
    for n, cx in enumerate(xs):
        s = q[300:480, cx - 90:cx + 90]
        m = pictures.oval(180, 180)
        if n == len(xs) - 1:
            im = np.clip(np.full((180, 180, 3), (215, 150, 120), np.float32) + rng.normal(0, 2.5, (180, 180, 3)), 0, 255).astype(np.uint8)
            cv2.ellipse(im, (90, 90), (45, 14), -60, 0, 360, (50, 50, 60), -1, cv2.LINE_AA)
        elif n:
            im = photo(180, 180)
            cv2.ellipse(im, (90, 0), (55, 45), 0, 0, 360, (253, 253, 253), -1)            # 둘레에 걸친 흰 구름
            cv2.ellipse(im, (90, 90), (89, 89), 0, 0, 360, (190, 170, 150), 2, cv2.LINE_AA)
        else:                                               # 테두리 없는 돌
            im = np.full((180, 180, 3), 255, np.uint8)
            cv2.ellipse(im, (90, 95), (55, 48), 0, 0, 360, (205, 200, 215), -1, cv2.LINE_AA)
        s[m] = im[m]
    return q


got = pictures.find(sign([300, 620, 940, 1260]), 1.0)
check("고르게 놓인 상징 넷", len(got) == 4 and sum(p[4] for p in got) == 3, got)
# 휜 변: 오른쪽 위가 네모 밖으로 솟은 사진도 한 장이다(위의 조각이 따로 그려졌다, 1065 신문)
q = np.full((1100, W, 3), 255, np.uint8)
im = photo(900, 560)
for j in range(900):
    d = int(30 * max(0.0, (j - 400) / 500) ** 1.5)
    q[300 - d:860, 200 + j] = cv2.resize(im[:, j:j + 1], (1, 560 + d))[:, 0]
got = pictures.find(q, 1.0)
left = q.copy()
left[pictures.mask(q.shape, got, 3)] = 255
check("휜 변까지 한 장", len(got) == 1 and (left.min(2) < 200).sum() < 40, (got, int((left.min(2) < 200).sum())))
if got:
    x_, y_, i_ = pictures.flat(q, got[0], 1.0, pictures.sizes(got, 1.0)[0])
    check("휜 변을 곧게", (i_[3, 20:-20].min(1) < 235).mean() > 0.9)
q = np.full((900, W, 3), 255, np.uint8)
for cx in (300, 620, 940):                                  # 칠한 동그라미만 셋이면 그림이다
    cv2.circle(q, (cx, 390), 90, (215, 150, 120), -1, cv2.LINE_AA)
check("칠한 동그라미는 도형", pictures.find(q, 1.0) == [])
sys.exit(bad)
