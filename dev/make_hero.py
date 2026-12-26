# 첫 화면 그림: 로고 장면(dev/icon_scene.py의 "P")에서 종이는 얇은 선과 점으로, 샤프는 로고처럼 꽉 찬 면으로 그린다.
# 만드는 것: res/drawable/hero.xml, res/drawable-night/hero.xml   (python dev/make_hero.py)
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import icon_scene as S

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "app", "src", "main", "res")
POST = (0.0, 0.38, 1.0)
DAY = dict(ink="#1A1A1A", tones=("#FBF8F2", "#A3A09A", "#1A1A1A"), paper="#FFFDF8", glow=False)
NIGHT = dict(ink="#E8DDC7", tones=("#3B372F", "#8B8374", "#E8DDC7"), paper="#24221F", glow=True)
W = 240.0      # 그림(종이+샤프) 너비

sc = S.project(S.build(S.COMPS["P"]))
raw = np.vstack([sc["to_icon"](f["P"]) for f in sc["faces"]] + [sc["cast"]])
k = W / np.ptp(raw[:, 0]); lo = raw.min(0) - 3 / k
SIZE = np.ceil(np.ptp(raw, axis=0) * k + 6)
q = lambda P: (np.asarray(P) - lo) * k
ico = lambda P: q(sc["to_icon"](np.asarray(P)))
def d(P, close=True): return "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in P) + ("Z" if close else "")
def circle(x, y, r): return f"M{x - r:.1f},{y:.1f}a{r:.1f},{r:.1f} 0,1 1,{2 * r:.1f} 0a{r:.1f},{r:.1f} 0,1 1,{-2 * r:.1f} 0"

def make(t):
    o = []
    def fill(data, c, a=1.0, seam=0.0):
        s = f' android:strokeColor="{c}" android:strokeWidth="{seam}" android:strokeLineJoin="round"' if seam else ""
        o.append(f'    <path android:fillColor="{c}" android:fillAlpha="{a:.2f}"{s} android:pathData="{data}" />')
    def line(data, w, a=1.0):
        o.append(f'    <path android:strokeColor="{t["ink"]}" android:strokeAlpha="{a:.2f}" android:strokeWidth="{w}" '
                 f'android:strokeLineJoin="round" android:pathData="{data}" />')
    fill(d(ico(sc["paper_outline"])), t["paper"])
    # 종이 그물: 삼각형 변(겹치는 변은 한 번만)과 꼭짓점
    seg, pts = {}, {}
    for f in sc["faces"]:
        if f["grp"] not in ("paper", "flap"): continue
        p = ico(f["P"]); key = [tuple(np.round(a, 0)) for a in p]
        for a, b in ((0, 1), (1, 2), (2, 0)): seg.setdefault(tuple(sorted((key[a], key[b]))), (p[a], p[b]))
        for a in range(3): pts.setdefault(key[a], p[a])
    line(" ".join(d(s, False) for s in seg.values()), 0.6, 0.42)
    if t["glow"]:
        for j, (r, a) in enumerate(((9, .05), (6, .08), (3.6, .14))):
            fill(" ".join(circle(*p, r) for i, p in enumerate(pts.values()) if i % 3 == 0), t["ink"], a)
    fill(" ".join(circle(*p, 1.5) for p in pts.values()), t["ink"], 0.75)
    fill(d(ico(sc["flap_outline"])), t["ink"], 0.2)
    line(d(ico(sc["paper_outline"])), 1.5); line(d(ico(sc["flap_outline"])), 1.0)
    line(" ".join(d(ico(l["P"]), False) for l in sc["lines"] if l["kind"].startswith("dash")), 2.3, 0.8)
    fill(d(q(sc["cast"])), t["tones"][1], 0.55)
    # 샤프: 잇따라 같은 톤인 면은 한 길로 묶는다(그리는 차례는 그대로)
    run, tone = [], None
    for f in [f for f in sc["vis"] if f["grp"] in ("pen", "clip")] + [None]:
        c = None if f is None else t["tones"][POST.index(S.flat_t(f, POST))]
        if c != tone and run: fill(" ".join(run), tone, 1, 0.35); run = []
        if f is not None: run.append(d(q(f["q"]))); tone = c
    return "\n".join(['<?xml version="1.0" encoding="utf-8"?>', "<!-- dev/make_hero.py 로 만든 파일: 고치려면 그 스크립트를 고칠 것 -->",
        '<vector xmlns:android="http://schemas.android.com/apk/res/android"',
        f'    android:width="{SIZE[0]:.0f}dp" android:height="{SIZE[1]:.0f}dp" android:viewportWidth="{SIZE[0]:.0f}" android:viewportHeight="{SIZE[1]:.0f}">',
        *o, "</vector>", ""])

for folder, t in (("drawable", DAY), ("drawable-night", NIGHT)):
    os.makedirs(os.path.join(RES, folder), exist_ok=True)
    s = make(t); open(os.path.join(RES, folder, "hero.xml"), "w", encoding="utf-8", newline="\n").write(s)
    print(folder, SIZE, len(s), s.count("<path"))
