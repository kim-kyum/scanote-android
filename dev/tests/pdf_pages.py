"""불러온 PDF·교과서 스캔본과 1063의 작은 것들: 옆 페이지 지우기(sideleaf), 스캔만 담는 PDF, 막대그래프, 표 가운데, 차례 지키기(turn)."""
import io
import json
import os
import sys
import tempfile
import threading
import time
import zlib

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "app", "src", "main", "python"))
import sideleaf
import stations
import svg2pdf
import turn

bad = 0


def check(name, ok, got=""):
    global bad
    print("  됨  " if ok else "  실패", name, "" if ok else got)
    bad += not ok


def sheet(tint=(255, 255, 255), W=1700, H=2400):
    a = np.full((H, W, 3), tint, np.uint8)
    for k in range(30):
        cv2.putText(a, "sample text line of the page", (220, 300 + 60 * k), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (40, 40, 40), 3, cv2.LINE_AA)
    return a


# 옆 페이지: 오른쪽에 접힌 그늘과 이웃 쪽 조각
a = sheet((170, 235, 250))
x = 1640
for d in range(40):
    a[:, x - d] = (a[:, x - d] * (0.55 + 0.45 * d / 40)).astype(np.uint8)
a[:, x:] = (250, 250, 250)
for k in range(30):
    cv2.putText(a, "xy", (x + 12, 300 + 60 * k), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (40, 40, 40), 3)
r, w = sideleaf.clean(a.copy())
check("오른쪽 옆 페이지를 찾는다", 0.02 < w < 0.06, w)
check("그 자리에 글자가 남지 않는다", cv2.cvtColor(r[:, x + 8:], cv2.COLOR_BGR2GRAY).min() > 120, int(cv2.cvtColor(r[:, x + 8:], cv2.COLOR_BGR2GRAY).min()))
check("본문은 그대로", np.array_equal(r[:, 200:1400], a[:, 200:1400]))
b = a[:, ::-1].copy()
r, w = sideleaf.clean(b)
check("왼쪽 옆 페이지도 찾는다", 0.02 < w < 0.06, w)
for name, p in (("흰 종이", sheet()), ("색 종이", sheet((200, 230, 240)))):
    check(f"{name}는 건드리지 않는다", sideleaf.clean(p)[1] == 0)
p = sheet()
cv2.rectangle(p, (100, 200), (1660, 2200), (60, 60, 60), 4)
check("쪽을 두른 테두리를 접힌 자리로 보지 않는다", sideleaf.clean(p)[1] == 0)

# 스캔만 담는 PDF: svg 없이 크기만으로
with tempfile.TemporaryDirectory() as t:
    j = os.path.join(t, "a.jpg")
    cv2.imwrite(j, sheet()[:, :, ::-1])
    ink = dict(strokes=[dict(c="#FF0000", w=6.0, t="pen", pts=[100, 100, 0.5, 900, 900, 0.5])])
    f = os.path.join(t, "o.pdf")
    svg2pdf.pages_to_pdf([dict(scan=j, size=[1700, 2400]), dict(scan=j, size=[2400, 1700], ink=ink)], f, [], "시험")
    d = open(f, "rb").read()
    check("쪽 둘이 그림 하나씩", d.count(b"/Type /Page ") + d.count(b"/Type /Page\n") + d.count(b"/Type /Page/") >= 2 or d.count(b"/MediaBox") == 2, d.count(b"/MediaBox"))
    check("짧은 변이 A4 너비", b"595.28" in d, d[:400])

# 막대그래프
K = (40, 40, 40)
S = []
for i, (h, s) in enumerate([(300, 2.0), (420, 2.1), (180, 5.5), (350, 2.0)]):
    q = dict(x=300.0 + 200 * i, y=900.0 - h, w=80.0, h=float(h))
    S += [dict(type="rect", id=f"s{2 * i}", bgr=np.uint8([200, 180, 160 + i]), **q), dict(type="rect", id=f"s{2 * i + 1}", bgr=np.uint8(K), stroke=True, sw=s, **q)]
page = dict(W=1700, H=2400, layers=[("shapes", "도형", S), ("illustrations", "그림", [])])
try:
    stations.bars(page)
    G = [e["items"] for e in page["layers"][1][2]]
    check("막대 넷이 저마다 한 묶음", len(G) == 4 and not page["layers"][0][2], (len(G), len(page["layers"][0][2])))
    check("테두리 굵기와 칠이 같다", len({g[1]["sw"] for g in G}) == 1 and len({tuple(int(v) for v in g[0]["bgr"]) for g in G}) == 1, [(g[1]["sw"], g[0]["bgr"]) for g in G])
    hs = [round(g[0]["h"]) for g in G]
    check("높이(값)는 그대로", all(abs(p - q) < 6 for p, q in zip(hs, [300, 420, 180, 350])), hs)
except Exception as e:
    check("막대그래프", False, repr(e))
S = [dict(type="line", id="a", x1=100, y1=500, x2=900, y2=500, bgr=K, w=2.0), dict(type="line", id="b", x1=300, y1=500.5, x2=500, y2=500.5, bgr=K, w=2.0), dict(type="line", id="c", x1=100, y1=560, x2=300, y2=560, bgr=K, w=2.0)]
page = dict(W=1700, H=2400, layers=[("shapes", "도형", S)])
check("겹쳐 그은 짧은 선만 뺀다", stations.doubled(page) == 1 and [e["id"] for e in page["layers"][0][2]] == ["a", "c"], [e["id"] for e in page["layers"][0][2]])

# 노란 바탕 쪽: 바탕색을 그늘로 보고 하얗게 날리지 않는다. 흰 쪽은 사진처럼 고른다
import scan2svg as S_
pg = np.full((2000, 1414, 3), (110, 232, 255), np.uint8)
pg[1200:] = (90, 40, 20)
pg[300:320, 200:900] = (40, 40, 40)
out = S_.light_flat(pg)
check("노란 바탕이 그대로", np.abs(out[600, 700].astype(int) - pg[600, 700]).max() < 6, out[600, 700])
pg = np.full((2000, 1414, 3), 225, np.uint8)
pg[300:320, 200:900] = 40
check("흰 쪽의 회색 기운은 날린다", S_.light_flat(pg)[600, 700].min() > 248, S_.light_flat(pg)[600, 700])

# 고치기가 먼저: 변환은 고치기가 도는 동안 숨을 고른다
turn.converting(True)
log = []


def work():
    with turn.first():
        time.sleep(0.4)
        log.append("고치기 끝")


th = threading.Thread(target=work)
th.start()
time.sleep(0.1)
turn.breathe()
log.append("변환 이어서")
th.join()
turn.converting(False)
check("변환이 고치기를 기다린다", log == ["고치기 끝", "변환 이어서"], log)

print("틀린 것", bad)
sys.exit(1 if bad else 0)
