"""사진이 든 쪽의 PDF·DOCX가 작은가(1064: 204쪽이 202 MB가 됐다), 모습은 그대로인가. 가짜 그림만. 실행: python dev/tests/small_files.py"""
import base64
import io
import os
import sys
import tempfile

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "app", "src", "main", "python"))
import svg2pdf  # noqa: E402
import wordfile  # noqa: E402

bad = 0


def ok(name, good, more=""):
    global bad
    bad += not good
    print(("  통과  " if good else "  실패  ") + name, more)


class Tell:
    def __init__(self):
        self.seen = []

    def page(self, i, n):
        self.seen.append((i, n))


def photo(w, h):
    r = np.random.default_rng(1)
    z = cv2.resize(r.integers(0, 255, (9, 12, 3)).astype(np.uint8), (w, h), interpolation=cv2.INTER_CUBIC).astype(float)
    return np.clip(z + cv2.GaussianBlur(r.normal(0, 14, (h, w, 3)), (0, 0), 1.0), 0, 255).astype(np.uint8)


def svg(path, bgra):
    b = base64.b64encode(cv2.imencode(".png", bgra)[1].tobytes()).decode()
    h, w = bgra.shape[:2]
    open(path, "w").write(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="210mm" height="{210 * h / w}mm">'
                          f'<image x="0" y="0" width="{w}" height="{h}" href="data:image/png;base64,{b}"/></svg>')


def main():
    with tempfile.TemporaryDirectory() as d:
        im = photo(1000, 1300)
        cut = np.dstack([im, np.full(im.shape[:2], 255, np.uint8)])
        cv2.circle(cut, (300, 300), 200, (0, 0, 0, 0), -1)
        flat = np.full((1300, 1000, 4), 255, np.uint8)
        cv2.rectangle(flat, (100, 100), (600, 900), (200, 120, 40, 255), -1)
        for n, z in (("a", im), ("b", cut), ("c", flat)):
            svg(f"{d}/{n}.svg", z)
        t, f = Tell(), f"{d}/o.pdf"
        svg2pdf.pages_to_pdf([dict(svg=f"{d}/{n}.svg") for n in "abc"], f, [], "시험", t)
        size = os.path.getsize(f)
        ok("사진 두 장이 든 PDF가 0.9 MB 아래", size < 900_000, f"{size // 1000} KB")
        ok("몇째 쪽인지 차례로 알림", t.seen == [(1, 3), (2, 3), (3, 3)])
        raw = open(f, "rb").read()
        jp = [raw[i:raw.index(b"\nendstream", i)] for i in (raw.index(b"stream\n", k) + 7 for k in [j for j in range(len(raw)) if raw.startswith(b"/DCTDecode", j)])]
        ok("사진은 JPEG로, 색이 적은 그림은 색표로", len(jp) == 2 and b"/Indexed" in raw)
        got = cv2.imdecode(np.frombuffer(jp[0], np.uint8), 1)
        ok("사진의 빛깔 그대로", np.abs(got.astype(int) - im).mean() < 4, f"{np.abs(got.astype(int) - im).mean():.1f}")
        got = cv2.imdecode(np.frombuffer(jp[1], np.uint8), 1)
        m = cut[:, :, 3] > 0
        ok("오려 낸 사진도 그대로(가장자리까지)", np.abs(got.astype(int) - im)[m].mean() < 4 and b"/SMask" in raw)
        w = wordfile._Docx("t")
        w.picture(im); w.picture(cut); w.picture(flat)
        ok("DOCX의 사진은 JPEG, 투명·단순한 그림은 PNG", [n.split(".")[1] for n, _ in w.media] == ["jpeg", "png", "png"], str([len(b) // 1000 for _, b in w.media]))
        ok("DOCX 사진의 빛깔 그대로", np.abs(cv2.imdecode(np.frombuffer(w.media[0][1], np.uint8), 1).astype(int) - im).mean() < 4)
    print("모두 통과" if not bad else f"실패 {bad}개")
    return bad


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
