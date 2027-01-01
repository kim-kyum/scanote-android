"""글 속의 수식을 고치기(1064): 기준선은 그대로, 뒤의 글은 바뀐 너비만큼 따라오고, 넘치면 줄을 바꾸며 아래 것이 함께 내려간다.
실행: python dev/tests/formula_edit.py"""
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
APP = os.path.join(HERE, "..", "..", "app", "src", "main")
sys.path.insert(0, os.path.join(APP, "python"))
import edit  # noqa: E402
import math_ocr  # noqa: E402
import scan2svg as S  # noqa: E402

FONTS = os.path.join(APP, "assets", "fonts")
FACES = S.load_fonts([FONTS])
FACE = S.default_face(FACES, None, weight=400, kind="sans")
bad = 0


def ok(name, good, more=""):
    global bad
    bad += not good
    print(("  통과  " if good else "  실패  ") + name, more)


def text(id_, t, x, y, size=30.0):
    return dict(type="text", id=id_, text=t, x=float(x), y=float(y), size=size, wsp=0.0, face=FACE, bgr=np.zeros(3, np.uint8), score=0.9, lang="ko")


def math(id_, tex, x, y, s=0.3):
    r = math_ocr.latex_svg(tex, 100, math_ocr.math_font([FONTS, os.path.join(APP, "assets", "models")]))
    inner = re.sub(r"^.*?<svg[^>]*>|</svg>\s*$", "", r[0], flags=re.S).replace(' fill="black"', "")
    polys = S._math_shapes(inner)
    return dict(type="math", id=id_, latex=tex, inner=inner, polys=polys, s=s, tx=x - np.vstack(polys).min(0)[0] * s, ty=float(y), bgr=np.zeros(3, np.uint8))


def box(id_, x0, y0, x1, y1):
    return dict(type="rect", id=id_, x=float(x0), y=float(y0), w=float(x1 - x0), h=float(y1 - y0), r=0.0, sw=2.0, stroke=True, bgr=np.zeros(3, np.uint8))


def page():
    m = math("m1", r"\left|\frac{X}{n}-p\right|", 300, 300)
    W = 1000
    r = edit.bbox(m, W, 1400)[2]
    T = [text("t0", "확률에 대하여 다음 식이 성립함을 알아보자 표본이 크면", 300, 245), text("t1", "의 값은 작다", r + 8, 300), text("t2", "다음 줄의 글이다", 300, 355),
         text("t3", "표찰", 90, 480), text("t4", "상자 안의 글이 여기에 있다", 310, 480), text("t5", "소제목", 80, 640), text("t6", "옆에 둔 도움말", 60, 300)]
    return dict(W=W, H=1400, page_mm=(148, 210), review=[], blocks=[dict(id="b1", members=["t0", "t1", "t2"], kind="text")],
                layers=[("shapes", "도형", [box("s1", 70, 430, 960, 600)]), ("text", "글", T), ("math", "수식", [m])])


def after(tex):
    p = page()
    pg = edit._Page(p, FACES)
    done = pg.apply(dict(op="latex", id="m1", latex=tex))
    E = {e["id"]: e for _, _, L in p["layers"] for e in L if not e.get("deleted")}
    return done, p, E


def main():
    p0 = page()
    E0 = {e["id"]: e for _, _, L in p0["layers"] for e in L}
    b0 = edit.bbox(E0["m1"], 1000, 1400)
    for name, tex in (("짧게", "p"), ("길게", r"\left|\frac{X}{n}-p\right|<h")):
        done, p, E = after(tex)
        b = edit.bbox(E["m1"], 1000, 1400)
        ok(name + " 고쳐짐", done and E["m1"]["latex"] == tex)
        ok(name + ": 기준선 그대로", abs(E["m1"]["ty"] - E0["m1"]["ty"]) < 0.1 and abs(b[0] - b0[0]) < 0.6)
        ok(name + ": 뒤의 글이 따라옴", abs((E["t1"]["x"] - b[2]) - (E0["t1"]["x"] - b0[2])) < 0.6, f"{E['t1']['x'] - b[2]:.1f}")
        ok(name + ": 다른 줄은 그대로", all(E[k]["x"] == E0[k]["x"] and E[k]["y"] == E0[k]["y"] for k in ("t0", "t2", "t4", "t6")))
        done = edit._Page(p, FACES).apply(dict(op="latex", id="m1", latex=r"\left|\frac{X}{n}-p\right|"))
        ok(name + ": 되돌려 쓰면 제자리", done and abs({e["id"]: e for _, _, L in p["layers"] for e in L}["t1"]["x"] - E0["t1"]["x"]) < 0.8)
    done, p, E = after(r"\left|\frac{X}{n}-p\right|<h+\sin\theta+\cos\theta+\tan\theta+\sqrt{a^2+b^2+c^2+d^2}")
    dy = edit.bbox(E["s1"], 1000, 1400)[1] - 429
    ok("넘치면 줄이 늘고 상자가 내려감", done and dy > 20, f"{dy:.0f}")
    for k, n in (("t3", "상자 안 왼쪽의 표찰"), ("t4", "상자 안의 글"), ("t5", "상자 아래의 소제목")):
        ok(n + "도 같이 내려감", abs(E[k]["y"] - E0[k]["y"] - dy) < 1.5, f"{E[k]['y'] - E0[k]['y']:.0f}")
    ok("옆에 둔 도움말은 그대로", E["t6"]["y"] == E0["t6"]["y"])
    print("모두 통과" if not bad else f"실패 {bad}개")
    return bad


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
