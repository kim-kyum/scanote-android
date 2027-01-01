"""못 읽은 글자의 획이 선으로 바뀌지 않는가(joints), 그림을 사진으로 바꿀 때 지우는 선까지 사진이 덮는가(lastlook). 가짜 그림만(약 5초)."""
import os
import sys

import cv2
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "app", "src", "main")
sys.path.insert(0, os.path.join(ROOT, "python"))
import edit
import joints
import lastlook
import scan2svg as S

bad = 0
black = np.zeros(3, np.uint8)


def check(name, ok, more=""):
    global bad
    bad += not ok
    print("맞음" if ok else "틀림", name, more if not ok else "")


def one(m):
    k = joints._one(m, 0, 0, dict(bgr=black), 1.0)
    return k, k is not None and not joints._letter(m, [k], 0, 0, 1.0)


# 1. 좁은 θ: 선 하나로 볼 만큼 좁아도 가운데가 비었으면 글자다
n = like = 0
for a in (2.5, 3, 3.5, 4):
    for b in (10, 11, 12):
        for t in (15, 20, 25, 30):
            z = np.zeros((40 * 8, 40 * 8), np.uint8)
            cv2.ellipse(z, (160, 160), (int(a * 8), b * 8), t, 0, 360, 255, 18, cv2.LINE_AA)
            cv2.line(z, (160 - int(a * 8), 160), (160 + int(a * 8), 160), 255, 12, cv2.LINE_AA)
            k, kept = one(cv2.resize(z, (40, 40), interpolation=cv2.INTER_AREA) > 110)
            like += k is not None
            n += kept
check("선으로 착각할 만한 θ가 시험에 들어 있다", like > 0, like)
check("θ는 선이 되지 않는다", n == 0, (n, like))
# 2. 진짜 선과 점은 그대로 선·원
ok = []
for a, b in (((5, 20), (70, 22)), ((5, 5), (60, 50)), ((5, 5), (20, 40))):
    for w in (2, 3):
        z = np.zeros((60, 80), np.uint8)
        cv2.line(z, a, b, 255, w, cv2.LINE_AA)
        ok.append(one(z > 110)[1])
z = np.zeros((40, 40), np.uint8)
cv2.circle(z, (20, 20), 8, 255, -1)
check("곧은 선과 점은 선·원이 된다", all(ok) and one(z > 110)[1], ok)


# 3. 한 줄로 늘어선 못 읽은 글의 획은 두고, 그림 속의 획은 선으로
def path(x, y, h=20, w=3):
    return dict(type="path", subpaths=[[(x, y), ("L", (x + w, y)), ("L", (x + w, y + h)), ("L", (x, y + h)), ("L", (x, y))]], bgr=black.copy())


gray = np.full((200, 400), 255, np.uint8)
row = [dict(type="group", items=[path(20 + 25 * i, 50) for i in range(6)])]
fig = [dict(type="group", items=[path(20 + 25 * i, 120) for i in range(6)])]
joints.run([[], fig, row], gray, 1.0, S)
check("못 읽은 글 줄의 기둥은 그대로", all(e["type"] == "path" for e in row[0]["items"]), [e["type"] for e in row[0]["items"]])
check("그림 속의 기둥은 선으로", all(e["type"] == "line" for e in fig[0]["items"]), [e["type"] for e in fig[0]["items"]])

# 4. 사진이 지운 선을 끝까지 덮는가
W, H = 900, 1200
flat = np.full((H, W, 3), 255, np.uint8)
line = lambda x1, y1, x2, y2, k: dict(type="line", x1=float(x1), y1=float(y1), x2=float(x2), y2=float(y2), sw=3.0, stroke=True, bgr=black.copy(), id=k)
cv2.line(flat, (300, 600), (620, 380), (0, 0, 0), 3, cv2.LINE_AA)
cv2.line(flat, (300, 600), (660, 600), (0, 0, 0), 3, cv2.LINE_AA)
cv2.circle(flat, (480, 480), 70, (60, 60, 60), 5, cv2.LINE_AA)
cv2.rectangle(flat, (430, 430), (530, 540), (90, 90, 90), 9)
illus = [dict(type="group", id="g", items=[line(300, 600, 620, 380, "a"), line(300, 600, 660, 600, "b")])]
images, was = [], lastlook.find
lastlook.find = lambda *a, **k: [(335, 375, 625, 610, 0.3, 5000)]
try:
    lastlook.run([], [], images, [], illus, [], [], flat, 1.0, S)
finally:
    lastlook.find = was
left = [q["id"] for g in illus for q in g["items"]]
ok = bool(images)
for k, (a, b) in dict(a=(300, 620), b=(300, 660)).items():
    ok = ok and (k in left or images[0]["x"] <= a and images[0]["x"] + images[0]["bgr"].shape[1] >= b)
check("지운 선은 사진이 끝까지 덮는다", ok, (left, [(e["x"], e["y"], e["bgr"].shape) for e in images]))
print("실패 %d개" % bad if bad else "모두 맞음")
sys.exit(bool(bad))
