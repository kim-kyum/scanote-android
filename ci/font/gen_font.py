"""글꼴 고르기 모델이 배울 줄 그림: 앱에 넣는 무료 글꼴 하나로 한 줄을 그리고, 인쇄·찍기·펴기의 흠을 입힌다(실제 스캔은 쓰지 않는다)."""
import os, random, sys
import cv2
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "rec"))
import gen

H, WMAX = gen.H, 384


class Lines:
    def __init__(s, fonts, lex, cls):
        s.F, s.W = gen.Fonts(fonts), gen.Words(lex + "/ko_lex.txt.gz", lex + "/ko_school.txt")
        s.cls = [l.strip() for l in open(cls, encoding="utf-8") if l.strip()]
        P = {os.path.basename(p): p for p in s.F.cov}
        s.path = [P.get(c) for c in s.cls]
        s.ok = [i for i, p in enumerate(s.path) if p and all(ord(c) in s.F.cov[p] for c in "0123456789")]
        s.ko = {i for i in s.ok if ord("가") in s.F.cov[s.path[i]]}
        s.kol = sorted(s.ko)

    def line(s, r, i, hard=None):
        """글꼴 i로 쓴 한 줄 48×w(-1..1) 또는 None"""
        p = s.path[i]
        k = r.choices(("ko", "sym", "choice", "en"), (.66, .16, .04, .14))[0] if i in s.ko else "en" if r.random() < .85 else "sym"
        t = gen.text(r, s.W, k, r.choice((3, 6, 10, 16, 26)))
        t = " ".join("".join(c for c in t if c == " " or ord(c) in s.F.cov[p] and not s.F.blank(p, c)).split())[:40].strip()
        if sum(c.isalnum() for c in t) < 2:
            return None
        size = r.randint(16, 40)
        S = size * 2
        f = s.F.f(p, S)
        track = 0 if r.random() < .6 else r.uniform(-.05, .1) * S
        gap = r.uniform(.6, 1.1) if r.random() < .75 else r.uniform(1.1, 2.4)
        w = f.getlength(t) + max(0, track) * len(t) + t.count(" ") * S + 4 * S
        if w > 7000:
            return None
        im = gen.Image.new("L", (int(w), int(S * 2.6)), 0)
        d, x = gen.ImageDraw.Draw(im), S
        for ch in t:
            if ch == " ":
                x += gap * .3 * S
                continue
            d.text((x, S * 1.7), ch, font=f, fill=255, anchor="ls")
            x += f.getlength(ch) + track
        a = np.asarray(im, np.float32)[:, :int(x + S)] / 255
        if r.random() < .3:                       # 장평
            a = cv2.resize(a, None, fx=r.uniform(.88, 1.08), fy=1, interpolation=cv2.INTER_AREA)
        q = gen.spoil(r, a, size, r.random() < .12 if hard is None else hard)
        return q and gen.to_input(r, *q)

    def sample(s, r, i=None):
        for _ in range(40):
            j = i if i is not None else r.choice(s.kol if r.random() < .4 else s.ok)     # 학교 자료는 거의 한글이다
            im = s.line(r, j)
            if im is None or im.shape[1] < 24:
                continue
            w = im.shape[1]
            if w > WMAX:
                x = r.randint(0, w - WMAX)
                im = im[:, x:x + WMAX]
            return im, j
        return np.ones((H, 24), np.float32), j


if __name__ == "__main__":      # 눈으로 보기: python gen_font.py <글꼴 폴더> <py 폴더> <classes> <그림>
    import time
    L, r = Lines(*sys.argv[1:4]), random.Random(3)
    t0 = time.time(); S = [L.sample(r) for _ in range(60)]
    print("한 줄 ms", (time.time() - t0) / 60 * 1000, "글꼴", len(L.ok), "한글", len(L.ko))
    c = np.ones((60 * 52, WMAX), np.float32)
    for k, (im, j) in enumerate(S): c[k * 52:k * 52 + H, :im.shape[1]] = im
    print([L.cls[j][:22] for _, j in S][:20])
    cv2.imwrite(sys.argv[4], (np.hstack([c[:20 * 52], c[20 * 52:40 * 52], c[40 * 52:]]) * 127 + 128).clip(0, 255).astype(np.uint8))
