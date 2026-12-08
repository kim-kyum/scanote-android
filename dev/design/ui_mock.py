"""Scanote 화면 목업을 FigCraft 스크립트(JSON)로 만든다: 지금 화면(코드 그대로) + 새 디자인.
사용: python mock.py out.json  →  figcraft-cli run out.json --out mock.figcraft  →  render
모든 층은 페이지 맨 위에 절대 좌표로 그린 순서대로 쌓는다(이미지도 같은 순서)."""
import json, os, random, re, sys
from PIL import ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
DRAW = "D:/Projects/AndroidBuild/scan2svg-android/app/src/main/res/drawable"
PAGES = os.path.join(HERE, "pages")

BG, SURFACE, SURFACE2 = "#F7F2E8", "#F0E9DB", "#E7DECB"
ON, DIM, LINE, DESK, DANGER = "#1A1A1A", "#6B6459", "#1A1A1A", "#E4DBC8", "#9A2F24"
WHITE = "#FFFFFF"
SANS, SERIF = "Noto Sans KR", "Noto Serif KR"

_fm = {}
def tw(s, size, bold=False):
    k = (size, bold)
    if k not in _fm:
        _fm[k] = ImageFont.truetype("C:/Windows/Fonts/malgunbd.ttf" if bold else "C:/Windows/Fonts/malgun.ttf", int(size * 4))
    return _fm[k].getlength(s) / 4

steps = []
def add(params, cmd="node.create"):
    if cmd != "image.place": params.setdefault("select", False)
    steps.append({"command": cmd, "params": params})

def rect(x, y, w, h, fill=None, stroke=None, sw=1, r=0, chamfer=False, name=None, effects=None, opacity=None):
    p = {"fill": fill or "none"}
    if stroke: p.update(stroke=stroke, strokeWeight=sw, strokeAlign="inside")
    if r: p.update(cornerRadius=r)
    if chamfer: p["cornerStyle"] = "chamfer"
    if effects: p["effects"] = effects
    if opacity is not None: p["opacity"] = opacity
    add({"type": "rectangle", "x": x, "y": y, "width": w, "height": h, "name": name or "rect", "props": p})

def shade(c, d):
    c = c.lstrip("#"); rgb = [int(c[i:i + 2], 16) for i in (0, 2, 4)]
    t = 255 if d > 0 else 0; k = abs(d)
    return "#%02X%02X%02X" % tuple(int(v + (t - v) * k) for v in rgb)

def lum(c):
    c = c.lstrip("#"); r, g, b = [int(c[i:i + 2], 16) for i in (0, 2, 4)]
    return (0.3 * r + 0.59 * g + 0.11 * b) / 255

def poly(x, y, w, h, fill, radius, stroke=None, sw=1, facets=True, name="poly", effects=None):
    """앱의 Ui.PolyBox와 같은 칸: 비스듬히 자른 모서리 + 옅은 삼각형 면 + 곧은 테두리"""
    c = min(radius, h / 2, w / 2) * 0.62
    kids = []
    if facets and fill not in (None, "none"):
        rnd = random.Random(int(w) * 31 + int(h))
        amp = 0.07 if lum(fill) < 0.35 else 0.035
        n = max(1, min(9, int(w / (h * 0.85))))
        def jit(k): return 0 if k in (0, n) else (rnd.random() - 0.5) * w / n * 0.55
        top = [w * k / n + jit(k) for k in range(n + 1)]
        bot = [w * k / n + jit(k) - (w / n * 0.35 if 0 < k < n else 0) for k in range(n + 1)]
        for k in range(n):
            up = [[top[k], 0], [top[k + 1], 0], [bot[k], h]]
            dn = [[top[k + 1], 0], [bot[k + 1], h], [bot[k], h]]
            for pts, col in ((up, shade(fill, amp * (0.6 + 0.8 * rnd.random()))), (dn, shade(fill, -amp * (0.4 + 0.8 * rnd.random())))):
                xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
                # 점 좌표를 그대로 쓰도록 0,0 / w,h 모서리 닻을 둔다
                path = "M0,0L0.001,0Z M%.2f,%.2fL%.2f,%.2fZ " % (w, h, w - 0.001, h) + \
                       "M%.2f,%.2fL%.2f,%.2fL%.2f,%.2fZ" % (pts[0][0], pts[0][1], pts[1][0], pts[1][1], pts[2][0], pts[2][1])
                kids.append({"type": "vector", "x": 0, "y": 0, "path": path, "props": {"fill": col}})
    p = {"fill": fill or "none", "cornerRadius": c, "cornerStyle": "chamfer", "clip": True}
    if stroke: p.update(stroke=stroke, strokeWeight=sw, strokeAlign="inside")
    if effects: p["effects"] = effects
    add({"type": "frame", "x": x, "y": y, "width": w, "height": h, "name": name, "props": p, "children": kids})

_icons = {}
def icon_path(name):
    if name not in _icons:
        s = open(os.path.join(DRAW, name + ".xml"), encoding="utf-8").read()
        _icons[name] = " ".join(re.findall(r'pathData="([^"]+)"', s))
    return _icons[name]

def icon(name, x, y, size=24, color=ON):
    path = "M0,0L0.01,0Z M960,960L959.99,960Z " + icon_path(name)
    add({"type": "vector", "x": x, "y": y, "width": size, "height": size, "path": path, "name": name, "props": {"fill": color}})

def text(s, x, y, size=15, color=ON, bold=False, family=SANS, w=None, align=None, name=None, weight=None):
    p = {"fontSize": size, "fontFamily": family, "fill": color, "fontWeight": weight or (700 if bold else 400), "lineHeight": "130%"}
    if align: p["textAlign"] = align
    q = {"type": "text", "text": s, "x": x, "y": y, "name": name or s[:20], "props": p}
    if w: q["width"] = w; p["textAutoResize"] = "height"
    add(q)

def textc(s, cx, cy, size=15, color=ON, bold=False, family=SANS):
    """가운데 맞춤(가로·세로)"""
    w = tw(s, size, bold) + 2
    text(s, cx - w / 2, cy - size * 0.65, size, color, bold, family, w=w, align="center")

def image(path, x, y, w, h, mode="crop"):
    add({"path": path, "x": x, "y": y, "width": w, "height": h, "mode": mode}, cmd="image.place")

def shadow(blur=16, y=4, a=0.18):
    return [{"type": "dropShadow", "color": "#000000%02X" % int(a * 255), "offset": [0, y], "radius": blur, "visible": True}]

def label(s, x, y):
    """화면 밖 위쪽 이름표"""
    text(s, x, y, 26, ON, True, SERIF)

PG = sorted(os.path.join(PAGES, f) for f in os.listdir(PAGES))
TITLES = ["2학기 기말 통합과학", "교과서 3단원 지구", "영어 A 본문 12", "수학 미분 학습지", "정보 코드 과제",
          "실험 노트 11월", "2학년 시간표", "학교 신문 12월호", "화학 실험 보고서", "소설 두 쪽"]

# ─────────────────────────────── 지금 화면(코드 그대로) ───────────────────────────────
def statusbar(X, Y, W, color=BG, fg=ON):
    rect(X, Y, W, 24, color)
    text("9:41", X + 16, Y + 3, 12, fg)

def before_library(X, Y, W=1280, H=800):
    label("1. 지금 — 문서함", X, Y - 50)
    rect(X, Y, W, H, BG, name="screen")
    statusbar(X, Y, W)
    y = Y + 24 + 16
    text("문서함", X + 16, y, 26, ON, True, SERIF)
    icon("ic_font_download", X + W - 16 - 88 + 10, y + 4); icon("ic_settings", X + W - 16 - 44 + 10, y + 4)
    y += 44 + 10
    tiles = [("ic_photo_camera", "스캔", True), ("ic_photo_library", "사진", False), ("ic_picture_as_pdf", "PDF", False),
             ("ic_add", "노트", False), ("ic_science", "예시", False)]
    tw_ = (W - 32 - 5 * 8) / 5
    for i, (ic, lb, on) in enumerate(tiles):
        tx = X + 16 + 4 + i * (tw_ + 8)
        poly(tx, y, tw_, 84, ON if on else SURFACE2, 14 * 0.62 / 0.62, ON if on else LINE, 1)
        icon(ic, tx + tw_ / 2 - 14, y + 18, 28, BG if on else ON)
        textc(lb, tx + tw_ / 2, y + 60, 12, BG if on else ON)
    y += 84 + 6 + 8
    for k in range(5):
        ry = y + k * (108 + 8)
        if ry + 108 > Y + H: break
        poly(X + 16, ry, W - 32, 108, SURFACE, 14, LINE, 1)
        rect(X + 26, ry + 10, 64, 88, WHITE, r=4, chamfer=True)
        image(PG[k], X + 26, ry + 10, 64, 88)
        text(TITLES[k], X + 26 + 64 + 14, ry + 22, 17, ON, True)
        meta = ["4쪽 · 2026.12.7 21:05", "2쪽 · 2026.12.7 20:40 · 변환 중 1쪽", "1쪽 · 2026.12.6 18:12",
                "3쪽 · 2026.12.5 09:30 · 실패 1쪽", "1쪽 · 2026.12.4 13:02"][k]
        text(meta, X + 26 + 64 + 14, ry + 50, 13, DIM)
        if k == 1:
            rect(X + 26 + 64 + 14, ry + 76, W - 32 - 64 - 14 - 20 - 10, 6, SURFACE2)
            rect(X + 26 + 64 + 14, ry + 76, (W - 160) * 0.55, 6, ON)

def toolbar_before(X, Y, W, wide=True):
    rect(X, Y, W, 52, SURFACE)
    x = X + 4; cy = Y + 26
    def ib(name, on=False, size=44):
        nonlocal x
        if on: poly(x, cy - size / 2, size, size, ON, 12)
        icon(name, x + (size - 24) / 2, cy - 12, 24, BG if on else ON)
        x += size
    def sep():
        nonlocal x
        rect(x + 6, cy - 13, 1, 26, LINE); x += 15
    ib("ic_arrow_back")
    text("2학기 기말 통합과학", x + 6, cy - 12, 17, ON, True); x += 6 + min(200, tw("2학기 기말 통합과학", 17, True)) + 10
    ib("ic_format_shapes", True); ib("ic_document_scanner"); ib("ic_image")
    sep()
    ib("ic_arrow_selector_tool", True); ib("ic_stylus"); ib("ic_ink_highlighter"); ib("ic_ink_eraser"); ib("ic_lasso_select")
    add({"type": "ellipse", "x": x + 11, "y": cy - 11, "width": 22, "height": 22, "props": {"fill": "#1A1A1A", "stroke": LINE, "strokeWeight": 1}}); x += 44
    sep(); ib("ic_undo"); ib("ic_redo"); sep()
    ib("ic_add_photo_alternate"); ib("ic_download"); ib("ic_more_vert")

def page_area(X, Y, W, H, k=0, white=True):
    rect(X, Y, W, H, DESK)
    ph = H - 40; pw = ph / 1.414
    px = X + (W - pw) / 2; py = Y + 20
    rect(px, py, pw, ph, WHITE, effects=shadow(10, 2, 0.12))
    image(PG[k], px, py, pw, ph)
    return px, py, pw, ph

def before_doc(X, Y, W=1280, H=800):
    label("2. 지금 — 쪽 보기", X, Y - 50)
    rect(X, Y, W, H, BG, name="screen")
    statusbar(X, Y, W, SURFACE)
    toolbar_before(X, Y + 24, W)
    strip_h = 104
    page_area(X, Y + 76, W, H - 76 - strip_h)
    # 상태 알림(가운데 아래)
    msg = "글자나 도형을 톡 눌러 고르세요 · 펜으로 끌면 여러 글자 · 고른 것을 끌어 옮기기"
    mw = tw(msg, 13) + 24
    poly(X + (W - mw) / 2, Y + H - strip_h - 10 - 32, mw, 32, SURFACE, 12, LINE, 1)
    text(msg, X + (W - mw) / 2 + 12, Y + H - strip_h - 10 - 32 + 7, 13)
    # 쪽 띠: [진행판][<] 미리보기 … [n/m][>][붙이기]
    sy = Y + H - strip_h
    rect(X, sy, W, strip_h, SURFACE)
    poly(X + 6, sy + 8, 250, strip_h - 16, SURFACE2, 12)
    text("글자 읽기", X + 18, sy + 14, 20, ON, True); text("62%", X + 256 - 12 - tw("62%", 20, True), sy + 14, 20, ON, True)
    rect(X + 18, sy + 46, 226, 10, SURFACE); rect(X + 18, sy + 46, 226 * 0.62, 10, ON)
    text("줄마다 글자를 읽어요\n2쪽 · 기다리는 쪽 1개", X + 18, sy + 60, 11, ON, w=230)
    x = X + 6 + 250 + 8
    icon("ic_chevron_left", x + 10, sy + strip_h / 2 - 12); x += 44
    for k in range(4):
        cx = x + k * 46
        if k == 0: poly(cx, sy + 14, 46, 78, ON, 6)
        rect(cx + 3, sy + 17, 40, 56, WHITE); image(PG[k], cx + 3, sy + 17, 40, 56)
        lb = ["1", "2 62%", "3 ⏳", "4"][k]
        textc(lb, cx + 23, sy + 82, 11, DIM)
    icon("ic_chevron_right", X + W - 6 - 88 + 10, sy + strip_h / 2 - 12)
    textc("1 / 4", X + W - 6 - 88 - 30, sy + strip_h / 2, 14)
    icon("ic_dock_to_left", X + W - 6 - 44 + 10, sy + strip_h / 2 - 12)

# ─────────────────────────────── 새 디자인 ───────────────────────────────
def seg(x, y, items, active, h=40, size=14):
    """글자 붙은 나눔 단추(재구성|스캔|원본)"""
    ws = [tw(s, size, True) + (24 + 6 if ic else 0) + 28 for ic, s in items]
    W = sum(ws) + 8
    poly(x, y, W, h, SURFACE2, 14, LINE, 1, facets=False)
    cx = x + 4
    for i, ((ic, s), w) in enumerate(zip(items, ws)):
        on = i == active
        if on: poly(cx, y + 4, w, h - 8, ON, 10, facets=True)
        col = BG if on else ON
        ix = cx + 14
        if ic: icon(ic, ix, y + h / 2 - 10, 20, col); ix += 26
        text(s, ix, y + h / 2 - size * 0.68, size, col, True)
        cx += w
    return W

def after_library(X, Y, W=1280, H=800, selecting=False):
    label("3. 새 디자인 — 문서함" if not selecting else "4. 새 디자인 — 문서 여러 개 고르기", X, Y - 50)
    rect(X, Y, W, H, BG, name="screen")
    statusbar(X, Y, W)
    M = 28
    y = Y + 24 + 18
    text("문서함", X + M, y, 30, ON, True, SERIF)
    text("10개", X + M + tw("문서함", 30, True) + 12, y + 14, 14, DIM)
    # 오른쪽: 정렬 · 글꼴 · 설정
    rx = X + W - M
    icon("ic_settings", rx - 34, y + 6, 24); icon("ic_font_download", rx - 34 - 44, y + 6, 24)
    sw_ = seg(rx - 34 - 44 - 16 - 170, y + 1, [(None, "최근 순"), (None, "이름 순")], 0, h=36, size=13)
    y += 60
    # 새로 만들기: 큰 '스캔' + 작은 네 칸
    poly(X + M, y, 300, 104, ON, 16, ON, 1)
    icon("ic_photo_camera", X + M + 22, y + 26, 52, BG)
    text("스캔하기", X + M + 92, y + 26, 22, BG, True)
    text("종이를 찍으면 글자·도형으로", X + M + 92, y + 60, 13, shade(BG, -0.25))
    small = [("ic_photo_library", "사진에서", "갤러리 사진 고르기"), ("ic_picture_as_pdf", "PDF 열기", "쪽마다 넣기"),
             ("ic_add", "빈 노트", "필기만 하기"), ("ic_science", "예시로 해 보기", "가짜 시험지 사진")]
    sx = X + M + 300 + 14
    sw2 = (W - M - (sx - X) - 3 * 14) / 4
    for i, (ic, t1, t2) in enumerate(small):
        bx = sx + i * (sw2 + 14)
        poly(bx, y, sw2, 104, SURFACE2, 16, LINE, 1)
        icon(ic, bx + 18, y + 18, 30)
        text(t1, bx + 18, y + 56, 16, ON, True)
        text(t2, bx + 18, y + 78, 12, DIM)
    y += 104 + 28
    text("최근 문서", X + M, y, 15, DIM, True)
    y += 30
    # 카드 바둑판
    cols = 6; gap = 18
    cw = (W - 2 * M - (cols - 1) * gap) / cols
    th = cw * 1.25
    sel = {0, 2} if selecting else set()
    for k in range(10):
        r_, c_ = divmod(k, cols)
        cx = X + M + c_ * (cw + gap); cy = y + r_ * (th + 74)
        if cy + 40 > Y + H: break
        on = k in sel
        poly(cx, cy, cw, th, SURFACE, 14, ON if on else LINE, 3 if on else 1)
        # 종이 미리보기
        pad = 12
        iw = cw - 2 * pad; ih = th - 2 * pad
        landscape = "book" in PG[k]
        if landscape:
            ih2 = iw / 1.41; rect(cx + pad, cy + pad + (ih - ih2) / 2, iw, ih2, WHITE, effects=shadow(6, 1, 0.12))
            image(PG[k], cx + pad, cy + pad + (ih - ih2) / 2, iw, ih2)
        else:
            iw2 = ih / 1.414; rect(cx + (cw - iw2) / 2, cy + pad, iw2, ih, WHITE, effects=shadow(6, 1, 0.12))
            image(PG[k], cx + (cw - iw2) / 2, cy + pad, iw2, ih)
        npg = [4, 2, 1, 3, 1, 5, 1, 2, 3, 2][k]
        # 쪽 수 딱지
        bw = tw(f"{npg}쪽", 11, True) + 14
        poly(cx + cw - pad - bw - 4, cy + th - pad - 26, bw, 22, ON, 8, facets=False)
        text(f"{npg}쪽", cx + cw - pad - bw - 4 + 7, cy + th - pad - 26 + 3, 11, BG, True)
        if on:
            add({"type": "ellipse", "x": cx + cw - 38, "y": cy + 8, "width": 30, "height": 30, "props": {"fill": ON, "stroke": BG, "strokeWeight": 2}})
            icon("ic_check", cx + cw - 38 + 5, cy + 13, 20, BG)
        if k == 1:   # 변환 중
            rect(cx + pad, cy + th - pad - 6, iw, 6, SURFACE2); rect(cx + pad, cy + th - pad - 6, iw * 0.55, 6, ON)
        text(TITLES[k], cx + 2, cy + th + 10, 15, ON, True, w=cw - 4)
        meta = ["12.7 21:05", "변환 중 · 55%", "12.6 18:12", "12.5 09:30 · 실패 1쪽", "12.4 13:02", "12.3 08:44",
                "12.2 17:20", "12.1 12:00", "11.30 15:10", "11.29 22:41"][k]
        text(meta, cx + 2, cy + th + 34, 12, DANGER if "실패" in meta else DIM)
    if selecting:
        # 떠 있는 고르기 막대(아래 가운데)
        items = ["PDF 각각", "PDF 하나로 합치기", "삭제", "모두 고르기"]
        bw = 44 + tw("2개 고름", 15, True) + 20 + sum(tw(s, 14, True) + 32 + 8 for s in items) + 12
        bx = X + (W - bw) / 2; by = Y + H - 28 - 60
        poly(bx, by, bw, 60, ON, 18, ON, 1, effects=shadow(24, 8, 0.3))
        icon("ic_close", bx + 16, by + 18, 24, BG)
        text("2개 고름", bx + 52, by + 18, 15, BG, True)
        x = bx + 52 + tw("2개 고름", 15, True) + 20
        for s in items:
            w = tw(s, 14, True) + 32
            poly(x, by + 12, w, 36, shade(ON, 0.12), 12, shade(BG, -0.4) if s != "삭제" else "#E09A8C", 1, facets=False)
            text(s, x + 16, by + 12 + 8, 14, BG if s != "삭제" else "#F0B4A8", True)
            x += w + 8

def toolbar_after(X, Y, W):
    """윗줄: ← 제목 ▾ | [재구성|스캔|원본] | [도구 묶음 + 펜 색] | ↶ ↷ | 쪽 추가 · [저장] · ⋮"""
    H = 60
    rect(X, Y, W, H, SURFACE)
    rect(X, Y + H - 1, W, 1, shade(SURFACE, -0.12))
    cy = Y + H / 2
    icon("ic_arrow_back", X + 14, cy - 12)
    t = "2학기 기말 통합과학"
    text(t, X + 50, cy - 18, 16, ON, True)
    text("4쪽 중 1쪽 · 재구성 끝", X + 50, cy + 2, 11, DIM)
    x = X + 50 + max(tw(t, 16, True), 140) + 22
    w = seg(x, cy - 20, [("ic_format_shapes", "재구성"), ("ic_document_scanner", "스캔"), ("ic_image", "원본")], 0)
    x += w + 18
    # 도구 묶음
    tools = ["ic_arrow_selector_tool", "ic_stylus", "ic_ink_highlighter", "ic_ink_eraser", "ic_lasso_select"]
    gw = len(tools) * 44 + 8 + 44
    poly(x, cy - 24, gw, 48, SURFACE2, 16, LINE, 1, facets=False)
    for i, ic in enumerate(tools):
        bx = x + 4 + i * 44
        if i == 0: poly(bx + 2, cy - 20, 40, 40, ON, 10)
        icon(ic, bx + 10, cy - 12, 24, BG if i == 0 else ON)
    # 펜 색 동그라미(굵기 점 포함)
    px_ = x + 4 + len(tools) * 44 + 4
    add({"type": "ellipse", "x": px_ + 7, "y": cy - 15, "width": 30, "height": 30, "props": {"fill": "#2B4BA0", "stroke": BG, "strokeWeight": 3}})
    add({"type": "ellipse", "x": px_ + 7, "y": cy - 15, "width": 30, "height": 30, "props": {"fill": "none", "stroke": LINE, "strokeWeight": 1}})
    x += gw + 14
    icon("ic_undo", x + 10, cy - 12); icon("ic_redo", x + 54, cy - 12, 24, shade(ON, 0.6))
    # 오른쪽
    rx = X + W - 10
    icon("ic_more_vert", rx - 34, cy - 12)
    bw = 24 + 8 + tw("저장", 15, True) + 30
    poly(rx - 44 - 8 - bw, cy - 20, bw, 40, ON, 12)
    icon("ic_download", rx - 44 - 8 - bw + 14, cy - 11, 22, BG)
    text("저장", rx - 44 - 8 - bw + 14 + 28, cy - 10, 15, BG, True)
    icon("ic_add_photo_alternate", rx - 44 - 8 - bw - 44, cy - 12)
    return H

def strip_after(X, Y, W, H=112):
    rect(X, Y, W, H, SURFACE)
    rect(X, Y, W, 1, shade(SURFACE, -0.12))
    # 진행 카드(작게)
    poly(X + 12, Y + 12, 260, H - 24, BG, 14, LINE, 1)
    text("글자 읽기", X + 26, Y + 22, 15, ON, True)
    text("2쪽", X + 26 + tw("글자 읽기", 15, True) + 8, Y + 24, 12, DIM)
    text("62%", X + 12 + 260 - 14 - tw("62%", 18, True), Y + 20, 18, ON, True)
    rect(X + 26, Y + 50, 232, 8, SURFACE2, r=0); rect(X + 26, Y + 50, 232 * 0.62, 8, ON)
    text("줄마다 글자를 읽어요 · 기다리는 쪽 1개", X + 26, Y + 66, 11, DIM)
    x = X + 12 + 260 + 16
    icon("ic_chevron_left", x, Y + H / 2 - 12); x += 36
    states = ["done", "run", "wait", "done"]
    for k in range(4):
        cx = x + k * 64
        cur = k == 0
        pw_, ph_ = 52, 72
        rect(cx + 2, Y + 10, pw_, ph_, WHITE, stroke=ON if cur else shade(SURFACE, -0.25), sw=3 if cur else 1)
        image(PG[k], cx + 2 + (3 if cur else 1), Y + 10 + (3 if cur else 1), pw_ - (6 if cur else 2), ph_ - (6 if cur else 2))
        if states[k] == "run":
            rect(cx + 2, Y + 10 + ph_ - 6, pw_, 6, SURFACE2); rect(cx + 2, Y + 10 + ph_ - 6, pw_ * 0.62, 6, ON)
        if states[k] == "wait":
            rect(cx + 2, Y + 10, pw_, ph_, BG, opacity=0.55)
            icon("ic_refresh", cx + 2 + pw_ / 2 - 10, Y + 10 + ph_ / 2 - 10, 20, DIM)
        # 쪽 번호: 지금 쪽은 잉크 딱지
        n = str(k + 1)
        if cur:
            poly(cx + 2 + pw_ / 2 - 13, Y + 10 + ph_ + 6, 26, 18, ON, 6, facets=False)
            textc(n, cx + 2 + pw_ / 2, Y + 10 + ph_ + 15, 11, BG, True)
        else:
            textc(n, cx + 2 + pw_ / 2, Y + 10 + ph_ + 15, 11, DIM, True)
    x += 4 * 64 + 4
    icon("ic_chevron_right", x, Y + H / 2 - 12)
    icon("ic_dock_to_left", X + W - 12 - 30, Y + H / 2 - 12)
    textc("1 / 4", X + W - 12 - 44 - 30, Y + H / 2, 15, ON, True)

def after_doc(X, Y, W=1280, H=800, editing=False):
    label("5. 새 디자인 — 쪽 보기" if not editing else "6. 새 디자인 — 글상자 고른 뒤", X, Y - 50)
    rect(X, Y, W, H, BG, name="screen")
    statusbar(X, Y, W, SURFACE)
    th = toolbar_after(X, Y + 24, W)
    sh = 112
    top = Y + 24 + th
    px, py, pw, ph = page_area(X, top, W, H - (top - Y) - sh)
    if editing:
        # 고른 글상자(쪽 아래쪽 '4.' 문제 보기 상자) + 떠 있는 고치기 막대(고른 것이 아래쪽이라 막대는 위에)
        bx, by, bw_, bh = px + pw * 0.545, py + ph * 0.31, pw * 0.42, ph * 0.13
        rect(bx, by, bw_, bh, None, stroke="#2F6FE0", sw=2)
        for hx, hy in ((bx, by), (bx + bw_, by), (bx, by + bh), (bx + bw_, by + bh)):
            add({"type": "ellipse", "x": hx - 5, "y": hy - 5, "width": 10, "height": 10, "props": {"fill": WHITE, "stroke": "#2F6FE0", "strokeWeight": 2}})
        items = [("ic_edit", "글 고치기"), ("ic_font_download", "글꼴"), ("ic_palette", "색"), ("ic_text_increase", "크게"),
                 ("ic_text_decrease", "작게"), ("ic_delete", "지우기")]
        chips = [("글자", False), ("낱말", False), ("줄", False), ("글상자", True), ("테두리째", False)]
        lab = "글상자 (4줄)"
        lw = tw(lab, 14, True) + 26
        cw_ = sum(tw(c, 13) + 24 + 4 for c, _ in chips)
        bw2 = lw + cw_ + 12 + sum(max(52, tw(s, 11) + 16) for _, s in items) + 44 + 8
        tx = X + (W - bw2) / 2; ty = top + 12
        poly(tx, ty, bw2, 64, BG, 16, LINE, 1, effects=shadow(20, 6, 0.22))
        text(lab, tx + 16, ty + 22, 14, ON, True)
        x = tx + lw
        for c, on in chips:
            w = tw(c, 13) + 24
            poly(x, ty + 16, w, 32, ON if on else SURFACE2, 12, ON if on else LINE, 1)
            textc(c, x + w / 2, ty + 32, 13, BG if on else ON)
            x += w + 4
        x += 6
        rect(x - 4, ty + 14, 1, 36, shade(BG, -0.2))
        for ic, s in items:
            w = max(52, tw(s, 11) + 16)
            icon(ic, x + w / 2 - 12, ty + 10, 24, DANGER if ic == "ic_delete" else ON)
            textc(s, x + w / 2, ty + 48, 11, DANGER if ic == "ic_delete" else DIM)
            x += w
        icon("ic_close", x + 10, ty + 20)
    else:
        msg = "글자나 도형을 톡 눌러 고르세요 · 펜으로 끌면 여러 글자"
        mw = tw(msg, 13) + 28
        poly(X + (W - mw) / 2, Y + H - sh - 14 - 34, mw, 34, ON, 12, effects=shadow(12, 4, 0.2))
        text(msg, X + (W - mw) / 2 + 14, Y + H - sh - 14 - 34 + 8, 13, BG)
    strip_after(X, Y + H - sh, W, sh)

def main(out):
    GAP = 140
    before_library(0, 80)
    before_doc(1280 + GAP, 80)
    after_library(0, 80 + 800 + 140)
    after_library(1280 + GAP, 80 + 800 + 140, selecting=True)
    after_doc(0, 80 + 2 * (800 + 140))
    after_doc(1280 + GAP, 80 + 2 * (800 + 140), editing=True)
    json.dump(steps, open(out, "w", encoding="utf-8"), ensure_ascii=False)
    print(len(steps), "steps")

if __name__ == "__main__":
    main(sys.argv[1])
