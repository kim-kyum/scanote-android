"""요소 돌리기(1066): 도형은 그 자리에서, 글·수식·여럿은 묶음 하나로 싸서 돌린다. 돌린 글은 줄마다 고칠 수 있고 PDF·누르는 지도·워드에도 돌아간 채로 나온다.
실행: python dev/tests/turned.py"""
import json
import os
import re
import shutil
import sys
import tempfile
import zlib

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
APP = os.environ.get("APPMAIN") or os.path.join(HERE, "..", "..", "app", "src", "main")
sys.path.insert(0, os.environ.get("APPPY") or os.path.join(APP, "python"))
import edit  # noqa: E402
import math_ocr  # noqa: E402
import scan2svg as S  # noqa: E402

FONTS = os.path.join(APP, "assets", "fonts")
D = tempfile.mkdtemp()
os.mkdir(D + "/f")
one = next(os.path.join(r, f) for r, _, fs in os.walk(FONTS) for f in fs if f.startswith("Pretendard") and "Regular" in f or f == "Pretendard.ttf")
shutil.copy(one, D + "/f")
FACES = S.load_fonts([D + "/f"])
FACE = FACES[0]
bad = 0


def ok(name, good, more=""):
    global bad
    bad += not good
    print(("  통과  " if good else "  실패  ") + name, more)


K = np.zeros(3, np.uint8)
text = lambda id_, t, x, y, size=36.0: dict(type="text", id=id_, text=t, x=float(x), y=float(y), size=size, wsp=0.0, face=FACE, bgr=K, score=0.9, lang="ko")
r = math_ocr.latex_svg(r"\frac{a}{b}+c", 100, math_ocr.math_font([FONTS, os.path.join(APP, "assets", "models")]))
inner = re.sub(r"^.*?<svg[^>]*>|</svg>\s*$", "", r[0], flags=re.S).replace(' fill="black"', "")
polys = S._math_shapes(inner)
pic = np.zeros((120, 200, 3), np.uint8); pic[:] = (60, 160, 220); pic[:40, :60] = (40, 40, 200)
layers = [("images", "그림", [dict(type="image", id="i1", x=600, y=900, bgr=pic, alpha=np.full((120, 200), 255, np.uint8))]),
          ("shapes", "도형", [dict(type="rect", id="s1", x=100.0, y=900.0, w=300.0, h=100.0, r=0.0, sw=4.0, stroke=True, bgr=K)]),
          ("text", "글", [text("t1", "깊이(km)", 200, 300), text("t2", "세로축 이름", 200, 350), text("t3", "그대로 둔 글", 500, 200)]),
          ("math", "수식", [dict(type="math", id="m1", latex=r"\frac{a}{b}+c", inner=inner, polys=polys, s=0.4, tx=600.0, ty=500.0, bgr=K)])]
edit.save_elements(D, 1000, 1400, (148, 210), layers)


def run(ops):
    r = edit.apply_edits(D, [dict(o, v=59) for o in ops], FACES)
    return r, {i["id"]: i for i in json.load(open(D + "/elements.json", encoding="utf8"))["items"]}


def size(b):
    return b[2] - b[0], b[3] - b[1]


_, A = run([])
both = dict(op="rotate", ids=["t1", "t2"], deg=270)
r, B = run([both, dict(op="rotate", ids=["s1"], deg=90), dict(op="rotate", ids=["m1"], deg=30), dict(op="rotate", ids=["i1"], deg=90)])
ok("모두 적용", not r["failed"], r)
g = B.get("t1@r")
ok("글 두 줄이 묶음 하나로", bool(g) and "t1" not in B and "t2" not in B and [t["text"] for t in g.get("turned", [])] == ["깊이(km)", "세로축 이름"], g and g["bbox"])
a = [min(A["t1"]["bbox"][0], A["t2"]["bbox"][0]), min(A["t1"]["bbox"][1], A["t2"]["bbox"][1]), max(A["t1"]["bbox"][2], A["t2"]["bbox"][2]), max(A["t1"]["bbox"][3], A["t2"]["bbox"][3])]
ok("가로세로가 바뀌고 가운데는 그대로", np.allclose(size(a), size(g["bbox"])[::-1], atol=0.5) and np.allclose([a[0] + a[2], a[1] + a[3]], [g["bbox"][0] + g["bbox"][2], g["bbox"][1] + g["bbox"][3]], atol=0.5))
ok("도형은 그 요소 그대로", np.allclose(size(A["s1"]["bbox"]), size(B["s1"]["bbox"])[::-1], atol=0.5) and B["s1"].get("deg") == 90)
ok("건드리지 않은 글은 그대로", A["t3"]["bbox"] == B["t3"]["bbox"])
J = json.load(open(D + "/elements.json", encoding="utf8"))
ok("글 목록 오류 없음", not [k for k in J if k.endswith("_error")], [J[k] for k in J if k.endswith("_error")])
im = J["idmap"]
M = np.frombuffer(zlib.decompress(open(D + "/idmap.bin", "rb").read()), "<u2").reshape(im["h"], im["w"])
for q, p in (("t1@r", ("t1~", "t2~")), ("m1@r", ("m1~",)), ("s1", ("s1",)), ("i1", ("i1",))):
    w = [k + 1 for k, i in enumerate(im["ids"]) if i in p]
    ys, xs = np.nonzero(np.isin(M, w))
    b = [v * im["s"] for v in B[q]["bbox"]]
    ok("누르는 지도 " + q, len(xs) > 20 and b[0] - 5 <= xs.min() and xs.max() <= b[2] + 5 and b[1] - 5 <= ys.min() and ys.max() <= b[3] + 5, len(xs))
r, C = run([both, dict(op="text", id="t1~", text="깊이(m)"), dict(op="rotate", ids=["t1@r"], deg=90), dict(op="move", id="t1@r", dx=50, dy=0), dict(op="color", id="t1@r", color="#c00000")])
ok("돌린 글 고치고 되돌려 세우고 옮기기", not r["failed"] and C["t1@r"]["turned"][0]["text"] == "깊이(m)" and not C["t1@r"].get("deg") and abs(C["t1@r"]["bbox"][1] - a[1]) < 1, C["t1@r"]["bbox"])
run([both, dict(op="rotate", ids=["s1"], deg=90), dict(op="rotate", ids=["m1"], deg=30), dict(op="rotate", ids=["i1"], deg=90)])
try:
    import fitz  # noqa: E402
except ImportError:
    fitz = None
if fitz:
    pg = fitz.open(D + "/page.pdf")[0]
    t = pg.get_text("rawdict")
    dirs = {round(l["dir"][1], 2): "".join(c["c"] for s in l["spans"] for c in s["chars"]) for bl in t["blocks"] if bl["type"] == 0 for l in bl["lines"]}
    ok("PDF 속 글도 돌아간 글자로", "세로축" in dirs.get(-1.0, "") or "깊이" in dirs.get(-1.0, ""), dirs)
elif os.environ.get("OUT"):
    shutil.copy(D + "/page.pdf", os.environ["OUT"])
import wordfile  # noqa: E402
page, _ = edit.edited(D, [dict(both, v=59), dict(op="rotate", ids=["m1"], deg=30, v=59), dict(op="rotate", ids=["i1"], deg=90, v=59), dict(op="rotate", ids=["s1"], deg=90, v=59)], FACES)
E = {e["id"]: e for _, _, L in page["layers"] for e in L}
for i in ("t1@r", "m1@r", "i1", "s1"):
    o = wordfile._placed(E[i])
    b = edit.bbox(E[i], 1000, 1400)
    ok("워드에 넣을 그림 " + i, len(o) == 1 and o[0]["type"] == "image" and np.allclose((o[0]["bgr"].shape[1], o[0]["bgr"].shape[0]), size(b), atol=14), o and o[0]["bgr"].shape)
shutil.rmtree(D, ignore_errors=True)
print("실패" if bad else "모두 통과", bad)
sys.exit(bool(bad))
