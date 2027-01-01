"""나란한 어두운 칸의 글자 한 벌(bands.alike)과, 빈칸 밑줄·색칠한 칸을 사진으로 남기지 않기(sweep._inkless)"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "app", "src", "main", "python"))
import cv2
import bands
import scan2svg as S
import sweep

F = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "app", "src", "main", "assets", "fonts")
bad = 0


def ok(name, c, more=""):
    global bad
    bad += not c
    print("통과" if c else "실패", name, more)


faces = S.load_fonts([F]) if hasattr(S, "load_fonts") else []
faces = {f.label: f for f in faces}
sans, serif = faces.get("Pretendard Bold"), next((f for k, f in faces.items() if "Lora" in k and "Bold" in k or k == "Noto Serif CJK KR Bold"), None)
W, H, s = 900, 900, 34.0
page = np.full((H, W), 250, np.uint8)
T = lambda t, f, x, y, c=255, z=s: dict(type="text", text=t, face=f, size=z, wsp=0.0, fit=None, rot=None, bgr=np.array([c] * 3, np.uint8), x=float(x), y=float(y))
texts = []
for i, (t, r, f, c) in enumerate((("A", "A", serif, 255), ("B", "B", serif, 0), ("C", "C", serif, 255), ("D", "C", sans, 255))):
    y = 100 + 180 * i
    page[y:y + 44, 60:120] = 112
    true = T(t, sans, 78, y + 34)
    a = S.text_alpha(true, 0, 0, W, H)
    page[:] = (page * (1 - a) + 252 * a).astype(np.uint8)
    texts += [T(r, f, 77, y + 33, c), T("본문에서 알맞은 낱말", sans, 140, y + 34, 0)]
page = cv2.GaussianBlur(page, (0, 0), 1.0)
bands.alike(texts, page, 1.0, W, H, S)
L = texts[::2]
ok("차례", [e["text"] for e in L] == list("ABCD"), [e["text"] for e in L])
ok("모두 흰색", all(np.asarray(e["bgr"]).min() == 255 for e in L))
ok("한 글꼴", all(e["face"] is sans for e in L), {e["face"].label for e in L})
ok("한 크기", len({e["size"] for e in L}) == 1 and abs(L[0]["size"] / s - 1) < 0.06, L[0]["size"])
ok("제목은 그대로", all(e["text"] == "본문에서 알맞은 낱말" and e["bgr"][0] == 0 for e in texts[1::2]))

L[1]["text"], L[1]["face"] = "8", serif                     # B를 8로 읽은 것
bands.alike(texts, page, 1.0, W, H, S)
ok("A 8 C D도 차례대로", [e["text"] for e in L] == list("ABCD"), [e["text"] for e in L])

g = np.full((200, 600), 250, np.uint8)
g[120:125, 40:400] = 130                                   # 빈칸 밑줄
g[40:84, 450:510] = 112                                    # 색칠한 칸
a = S.text_alpha(T("낱말", sans, 180, 110), 0, 0, 600, 200)
g = cv2.GaussianBlur((g * (1 - a) + 90 * a).astype(np.uint8), (0, 0), 1.5)
ok("밑줄뿐인 자리는 버림", sweep._inkless(g, [45, 85, 170, 128], 34))
ok("옆 글자 끄트머리가 걸려도 버림", sweep._inkless(g, [45, 85, 186, 128], 34))
ok("색칠한 칸은 버림", sweep._inkless(g, [448, 52, 515, 74], 34))
ok("밑줄 위 흐린 낱말은 남김", not sweep._inkless(g, [175, 78, 255, 128], 34))
ok("밑줄 없는 흐린 낱말은 남김", not sweep._inkless(g, [175, 78, 255, 116], 34))
print("모두 통과" if not bad else f"실패 {bad}")
sys.exit(bool(bad))
