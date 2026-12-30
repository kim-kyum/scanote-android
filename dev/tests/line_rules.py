"""기호 규칙(1061): 글꼴로 그린 줄에 폰에서 나온 오독을 넣고, 규칙이 제대로 고치는지와 맞는 줄은 그대로 두는지 본다. 10초쯤.
쓰기: python dev/tests/line_rules.py"""
import os
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "app", "src", "main", "python"))
sys.stdout.reconfigure(encoding="utf-8")
import ranked  # noqa: E402
import scan2svg as S  # noqa: E402

FACES = S.load_fonts([os.path.join(ROOT, "app", "src", "main", "assets", "fonts")])


def face(fam, w=400):
    return min((q for q in FACES if q.family == fam and not q.italic), key=lambda q: abs(q.weight - w))


def line(real, read, fam, w=400, size=30, y0=0):
    """real을 그린 줄에 read라고 읽은 LineFit"""
    im = Image.new("L", (1400, 90), 0)
    ImageDraw.Draw(im).text((20, 20), real, fill=255, font=face(fam, w).pil(size))
    a = cv2.GaussianBlur(np.asarray(im).astype(np.float32) / 255, (0, 0), 0.8)
    ys, xs = np.nonzero(a > 0.3)
    f = S.LineFit(read, read.split(" "), a[ys.min():ys.max() + 1, xs.min():xs.max() + 1], int(xs.min()), int(ys.min()) + y0)
    f.mask, f.cand = f.soft > 0.5, None
    f.result = f.fine(face(fam, w))
    return f


CASES = [                      # (인쇄된 글, 읽은 글, 글꼴, 굵기, 바라는 글)
    ("그림 III-7을 보고 설명해 보자.", "그림 Ill-7을 보고 설명해 보자.", "SUIT", 400, "그림 III-7을 보고 설명해 보자."),
    ("그림 III-7을 보고 설명해 보자.", "그림 Ⅳ-7을 보고 설명해 보자.", "SUIT", 400, "그림 III-7을 보고 설명해 보자."),
    ("그림 II-3을 보고 설명해 보자.", "그림 I1-3을 보고 설명해 보자.", "SUIT", 400, "그림 II-3을 보고 설명해 보자."),
    ("그림 IV-7을 보고 설명해 보자.", "그림 IV-7을 보고 설명해 보자.", "SUIT", 400, "그림 IV-7을 보고 설명해 보자."),
    ("표 11-7을 보고 설명해 보자.", "표 11-7을 보고 설명해 보자.", "SUIT", 400, "표 11-7을 보고 설명해 보자."),
    ("수학 II", "수학!1", "SUIT", 800, "수학 II"),
    ("② X에서 빛에너지가 전환된다.", "② x에서 빛에너지가 전환된다.", "HCR Batang", 400, "② X에서 빛에너지가 전환된다."),
    ("여기서 x는 시간을 뜻한다.", "여기서 x는 시간을 뜻한다.", "HCR Batang", 400, "여기서 x는 시간을 뜻한다."),
    ("여기서 x는 시간을 뜻한다.", "여기서 X는 시간을 뜻한다.", "HCR Batang", 400, "여기서 x는 시간을 뜻한다."),
    ("② -1", "② -1", "HCR Batang", 400, "② -1"),
    ("a thin part on an insect's head", "a thin part on an insect′shead", "Pretendard", 400, "a thin part on an insect's head"),
    ("ㄱ. ㉠과 ㉡의 합은 3이다.", "ㄱ. ㉠과 ㄴ의 합은 3이다.", "HCR Batang", 400, "ㄱ. ㉠과 ㉡의 합은 3이다."),
]


def main():
    bad = 0
    for real, read, fam, w, want in CASES:
        f = line(real, read, fam, w)
        for rule in (ranked.romans, ranked.numerals, ranked.cases, ranked.circled, ranked.latin, lambda q: ranked.heads(q, []), ranked.exam):
            rule([f])
        ok = f.text.replace("’", "'") == want
        bad += not ok
        print("OK  " if ok else "틀림", read, "→", f.text, "" if ok else f"(바람: {want})")
    # (가)의 짝 (4) → (나)
    L = [line("(가)", "(가)", "SUIT"), line("(나)", "(4)", "SUIT")]
    ranked.circled(L)
    bad += L[1].text != "(나)"
    print("(4) →", L[1].text)
    # 보기 ㄱ. ㄴ. ㄷ.의 차례
    real = ["ㄱ. ㉠과 ㉡의 합은 3이다.", "ㄴ. 성질이 비슷하다.", "ㄷ. 이온 결합 물질이다."]
    L = [line(t, q, "HCR Batang", y0=60 * i) for i, (t, q) in enumerate(zip(real, ["그 ㉠과 ㉡의 합은 3이다.", "ㄴ. 성질이 비슷하다.", "ㄴ. 이온 결합 물질이다."]))]
    ranked.bogi(L)
    bad += [f.text for f in L] != real
    print("보기 차례", [f.text for f in L])
    L = [line(t, t, "HCR Batang", y0=60 * i) for i, t in enumerate(["그 사람은 갔다.", "나는 남았다.", "ㄴ. 성질이 비슷하다.", "ㄷ. 결합이다."])]
    ranked.bogi(L[:2])
    bad += L[0].text != "그 사람은 갔다."
    # 그 기호가 없는 글꼴로는 문단을 맞추지 않는다
    mb, need = face("MaruBuri"), {"hangul"} & set(face("MaruBuri").scripts)
    for t in ("위도가 φ인 지점", "적위 δ를 이용하여", "그림 Ⅲ-7"):
        miss = not all(mb.supports(c) for c in t if c != " ")
        bad += miss and S.face_ok(mb, need, t)
        print(t, "마루 부리로", "못 그림 → 고르지 않음" if miss and not S.face_ok(mb, need, t) else "그림")
    # 단 나눔 선 아래의 쪽 번호 1
    g = Image.new("RGB", (1240, 1754), "white")
    d = ImageDraw.Draw(g)
    d.line((620, 200, 620, 1600), fill="black", width=2)
    d.line((300, 200, 300, 1600), fill="black", width=2)
    ft = face("HCR Batang").pil(26)
    b = d.textbbox((0, 0), "1", font=ft)
    d.text((620 - (b[0] + b[2]) / 2, 1603 - b[1]), "1", fill="black", font=ft)
    r = [q for q in S.extract_rules(cv2.cvtColor(np.asarray(g), cv2.COLOR_RGB2BGR), 1.0)[0] if q.get("type") != "rect"]
    ends = sorted(round(q["y2"]) for q in r)
    ok = len(ends) == 2 and all(abs(e - 1600) <= 3 for e in ends)
    bad += not ok
    print("세로선 끝", ends, "OK" if ok else "틀림")
    print("모두 통과" if not bad else f"{bad}개 틀림")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
