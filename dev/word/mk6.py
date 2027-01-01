"""홈의 글자 그림(word_ink·word_a·word_fold.xml): python mk6.py [판] → res/drawable. 판 이름을 여럿 주면 견주는 그림만 만든다(임시 폴더의 word.png)"""
import math, os, subprocess, sys, tempfile
B = 118                                                       # 바닥줄
COLORS = [("#1A1A1A", "#E8E6E0"), ("#1F7A6B", "#6FC7B5"), ("#9A9385", "#7D786E")]      # 먹색, 강조색(a), 접힌 면
NEW = dict(fold=0, gap=9, up=36, ax=0, aR=21, low=22, high=20, ca=10, half=80, leg=50, hr=4, ow=56, in_=17)
KINDS = {"기본": dict(), "A t 앞에서 띄움": dict(NEW, sp="behind"), "B 이어진 고리": dict(NEW, sp="over"), "C 고리 셋": dict(NEW, sp="three")}


def word(T=54, w=8.8, r=0.35 * 27 + 0.65 * 14, curl=24, sw=53, ca=12, er=10, up=56, roof=0, fold=1, gap=0, ax=-1, aR=21, low=21, high=17, half=72, leg=41, hr=0, ow=52, in_=11, sp="cut"):
    """er: e의 가로줄이 오른쪽에서 꺾이는 곳만 덜 둥글고, 아래 끝은 o처럼 휘어 up도까지 올라간다(사용자). (그림 위끝, 그림 폭, 자르는 모양, [(선, 굵기, 색, 끝 모양)]). T: 소문자의 윗줄, r: 모든 모서리의 둥글기(사용자: 처음 c의 35% + 처음 e의 65%)"""
    n = lambda v: f"{v:.2f}".rstrip("0").rstrip(".")
    A = lambda x, y, s=1: f"A {n(r)} {n(r)} 0 0 {s} {n(x)} {n(y)}"
    # S: 소문자와의 비율은 처음 그대로(89:60). 선이 굵은 만큼 올려 바닥을 똑같이 맞춘다
    ws, wt = w * 13 / 11, w * 12 / 11
    sl, sr = ws / 2, ws / 2 + sw
    sb = B - (ws - w) / 2
    st = sb - (B - T) * 89 / 60
    sm = (st + sb) / 2
    S = (f"M {n(sr)} {n(st + r)} {A(sr - r, st, 0)} H {n(sl + r)} {A(sl, st + r, 0)} V {n(sm - r)} {A(sl + r, sm, 0)} H {n(sr - r)} {A(sr, sm + r)} V {n(sb - r)} {A(sr - r, sb)} H {n(sl + r)} {A(sl, sb - r)}")
    # can: 카메라. c와 n 어깨는 한가운데(m)를 축으로 거울 대칭. c의 아래는 짧게 끝나 n의 다리와 짝이 된다
    l = sr + 28
    rt = l + 2 * half
    m, hw, ht = (l + rt) / 2, 30 + hr, T - 19
    d = m - (leg if roof else hw)                                          # roof: 지붕과 몸통 사이를 띄우는 만큼
    shape = f"L {n(m - 22 - hr)} {n(ht + 5)} Q {n(m - 19 - hr)} {n(ht)} {n(m - 13 - hr)} {n(ht)} H {n(m + 13 + hr)} Q {n(m + 19 + hr)} {n(ht)} {n(m + 22 + hr)} {n(ht + 5)} L {n(m + hw)} {n(T)}"
    cap = shape.rsplit(" L ", 1)[0] + f" L {n(m + 22 + (8 - roof * 0.45))} {n(ht + 5 + (14 - roof * 0.8))}"
    body = (f"M {n(l + r + ca)} {B} H {n(l + r)} {A(l, B - r)} V {n(T + r)} {A(l + r, T)} H {n(d)} " + (shape if not roof else f"M {n(m - 22 - (8 - roof * 0.45))} {n(ht + 5 + (14 - roof * 0.8))} {cap} M {n(m + leg)} {n(T)}")
            + f" H {n(rt - r)} {A(rt, T + r)} V {B}")
    # a: 둥근 네모와 접선. 접선의 끝 = n 왼쪽 다리의 시작, n이 위에 얹힌다
    vx, R, cx, top = m + leg, aR, m + ax, T + 12
    q = min(r, R)
    ox, oy = cx + R - q, top + q                              # 오른쪽 위 모서리 호의 중심
    u = math.atan2(B - oy, vx - ox) - math.acos(q / math.hypot(vx - ox, B - oy))      # 중심에서 본 접점의 방향
    tx, ty = ox + q * math.cos(u), oy + q * math.sin(u)
    a_ = lambda x, y: f"A {n(q)} {n(q)} 0 0 1 {n(x)} {n(y)}"
    ring = (f"M {n(cx + R - q)} {n(top)} {a_(cx + R, top + q)} V {n(B - q)} {a_(cx + R - q, B)} H {n(cx - R + q)} {a_(cx - R, B - q)} V {n(top + q)} {a_(cx - R + q, top)} Z")
    # o·t·e: 모서리가 접힌 노트와 스프링. 스프링은 노트 오른쪽의 곧은 부분만 지난다(모서리 곡선이 끊기지 않게). 아랫줄은 t 뒤를 지나 e의 가로줄이 된다
    o0 = rt + 24
    o1, t, e0, e1 = o0 + ow, o0 + ow + 25 + gap, o0 + ow + 62 + 2 * gap, o0 + ow + 108 + 2 * gap
    g = w / 2 + 1.7
    y1, y2 = T + r + g, B - r - g
    if sp != "cut":
        g += 0.6
        y1, y2 = (T + r + g - 1, B - r - g + 1) if sp == "open" else (T + high, B - low)
    in_ = o1 if sp in ("out", "one") else o1 - in_
    # 왼쪽 아래: 곧은 빗변, 양 끝은 둥글다. 그 안쪽에 접힌 면(직각삼각형, 안쪽 귀만 조금 둥글게)
    k, e, v = curl, 9, 9 * math.sqrt(0.5)
    note = (f"M {n(o1 - r)} {n(T)} H {n(o0 + r)} {A(o0, T + r, 0)} V {n(B - k - e)} Q {n(o0)} {n(B - k)} {n(o0 + v)} {n(B - k + v)} "
            f"L {n(o0 + k - v)} {n(B - v)} Q {n(o0 + k)} {B} {n(o0 + k + e)} {B} H {n(o1 - r)} {A(o1, B - r, 0)} V {n(T + r)} {A(o1 - r, T, 0)} Z")
    px, py = o0 + k, B - k
    flap = f"M {n(o0 + 1)} {n(py)} H {n(px - 4)} Q {n(px)} {n(py)} {n(px)} {n(py + 4)} V {n(B - 1)} Z"
    box = lambda x0, a, x1, b: f"M {n(x0)} {n(a)} H {n(x1)} V {n(b)} H {n(x0)} Z"
    L, M_, N = o0 - 20, o1 - 12, o1 + 12
    clip = " ".join([box(L, T - 20, M_ + 1, B + 12), box(M_, T - 20, N, y1 - g), *([box(M_, y1 + g, N, y2 - g)] if sp == "cut" else []), box(M_, y2 + g, N, B + 12)])
    top_ = min(st - ws / 2, ht - w / 2) - 1
    return top_, e1 + w / 2 + 1, B + w / 2 + 1 - top_, clip, [
        *([(flap, 0, 2, "fill")] if fold else []),
        (ring + f" M {n(tx)} {n(ty)} L {n(vx)} {B}", w, 1, "round"),
        (S, ws, 0, "round"), (body, w, 0, "round"), (f"M {n(vx)} {B} V {n(T)}", w, 0, "round"),
        (note, w, 0, "clip" if sp in ("cut", "open") else "round"), (f"M {n(in_)} {n(y1)} H {n(t + 18)}", w, 0, "round"),
        *([] if sp == "one" else [(f"M {n(in_)} {n(y2)} H {n(o1 + (9 if sp in ('behind', 'three') else 2))}", w, 0, "round")]),
        *([(f"M {n(in_)} {n((y1 + y2) / 2)} H {n(o1 + 9)}", w, 0, "round")] if sp == "three" else []),
        *([] if sp in ("behind", "three") else [(f"M {n(t if sp == 'one' else in_)} {n(y2)} H {n(t - w if sp in ('cut', 'open') else t)}", w, 0, "butt")]),
        (f"M {n(t)} {n(T - 9)} V {n(B - (wt - w) / 2 - r)} {A(t + r, B - (wt - w) / 2, 0)} H {n(t + r + 2)}", wt, 0, "round"),
        (f"M {n(t + 17.5)} {n(y2)} H {n(e0 + 8)}", w, 0, "round") if sp in ("behind", "three") else (f"M {n(t + w if sp in ('cut', 'open') else t)} {n(y2)} H {n(e0 + 8)}", w, 0, "butt"),
        (f"M {n(e0 + 4)} {n(y2)} H {n(e1 - er)} A {er} {er} 0 0 0 {n(e1)} {n(y2 - er)} V {n(T + r)} {A(e1 - r, T, 0)} H {n(e0 + r)} {A(e0, T + r, 0)} V {n(B - r)} {A(e0 + r, B, 0)} H {n(e1 - r)} {A(e1 - r + r * math.sin(math.radians(up)), B - r + r * math.cos(math.radians(up)), 0)}", w, 0, "round")]


def svg(kind, dark, H):
    y, VW, VH, clip, W = word(**KINDS[kind])
    i = f"c{abs(hash(kind))}"
    one = lambda q: (f'<path d="{q[0]}" fill="{COLORS[q[2]][dark]}"/>' if q[3] == "fill" else f'<path d="{q[0]}" fill="none" stroke="{COLORS[q[2]][dark]}" stroke-width="{q[1]:.2f}" stroke-linejoin="round" '
                     + (f'clip-path="url(#{i})"/>' if q[3] == "clip" else f'stroke-linecap="{q[3]}"/>'))
    return f'<svg width="{H * VW / VH:.0f}" height="{H}" viewBox="0 {y:.1f} {VW:.1f} {VH:.1f}"><clipPath id="{i}"><path d="{clip}"/></clipPath>' + "".join(map(one, W)) + "</svg>"


def save(kind, res):
    y, VW, VH, clip, W = word(**KINDS[kind])
    head = ('<!-- 홈 맨 위의 글자 그림(dev/word/mk6.py): can은 카메라, o는 모서리가 접힌 노트, 가로줄 둘은 스프링(1065 사용자 그림). 색은 코드에서 넣는다 -->\n<vector xmlns:android="http://schemas.android.com/apk/res/android"\n'
            f'    android:width="{VW * 0.37:.0f}dp"\n    android:height="{VH * 0.37:.0f}dp"\n    android:viewportWidth="{VW:.1f}"\n    android:viewportHeight="{VH:.1f}">\n  <group android:translateY="{-y:.1f}">\n')

    def one(q, t, c):
        if c == "fill":
            return f'{t}<path\n{t}    android:pathData="{q[0]}"\n{t}    android:fillColor="@android:color/white"/>\n'
        return (f'{t}<path\n{t}    android:pathData="{q[0]}"\n{t}    android:strokeColor="@android:color/white"\n{t}    android:strokeWidth="{q[1]:.2f}"\n'
                f'{t}    android:strokeLineCap="{c}"\n{t}    android:strokeLineJoin="round"/>\n')
    for k, name in ((0, "word_ink"), (1, "word_a"), (2, "word_fold")):
        b = "".join(f'    <group>\n      <clip-path android:pathData="{clip}"/>\n{one(q, "      ", "butt")}    </group>\n' if q[3] == "clip" else one(q, "    ", q[3]) for q in W if q[2] == k)
        open(os.path.join(res, name + ".xml"), "w", encoding="utf8", newline="\n").write(head + b + "  </group>\n</vector>\n")
    print(f"{VW * 0.37:.0f} x {VH * 0.37:.0f} dp")


if __name__ == "__main__":
    K = sys.argv[1:] or ["A t 앞에서 띄움"]
    if len(K) == 1:
        save(K[0], os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "app", "src", "main", "res", "drawable"))
    d = tempfile.gettempdir()
    h = '<meta charset="utf8"><body style="margin:0;width:1160px;font:700 20px Malgun Gothic">'
    for k in K:
        for bg, dk in (("#F4EFE4", 0), ("#151514", 1)) if len(K) == 1 else (("#F4EFE4", 0),):
            h += f'<div style="background:{bg};display:flex;align-items:center;gap:40px;height:285px;padding:0 30px"><span style="width:80px">{k if len(K) > 1 else ""}</span>{svg(k, dk, 250)}{svg(k, dk, 54)}</div>'
    open(os.path.join(d, "word.html"), "w", encoding="utf8").write(h)
    subprocess.run(["C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe", "--headless=new", "--disable-gpu", "--hide-scrollbars", f"--window-size=1160,{285 * max(2, len(K))}",
                    "--screenshot=" + os.path.join(d, "word.png"), "file:///" + os.path.join(d, "word.html").replace("\\", "/")], capture_output=True)
    print(os.path.join(d, "word.png"))
