"""수식 고치기 창의 미리보기(1064): 경로에 앱이 아는 명령(M L Q C Z)만 있고, 덜 쓴 식은 빈 글이다."""
import json, os, re, sys
sys.path.insert(0, os.environ.get("S2S_PY") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "app", "src", "main", "python"))
import android_main as A

bad = 0
for t in (r"h=90^{\circ}-\phi+\frac{1}{2}", r"\sqrt{x^2+1}", r"\lim_{x\to1}f(x)", r"\int_0^3(x^2-2x)dx", r"\left(\frac{a}{b}\right)", r"\sum_{k=1}^{n}k", r"\begin{cases}x^2+a&(x<1)\\3x-1&(x\ge1)\end{cases}", r"\overline{PQ}", r"\vec{a}", r"x\ne1"):
    r = A.formula_preview(t); ok = bool(r)
    if ok:
        j = json.loads(r); ok = set(re.findall("[A-Za-z]", j["d"])) <= set("MLQCZ") and j["box"][2] > 0 and j["d"][0] == "M"
    bad += not ok; print("통과" if ok else "틀림", t)
for t in (r"\frac{1}{", "", r"\sqrt{"):
    ok = A.formula_preview(t) == ""; bad += not ok; print("통과" if ok else "틀림", "덜 쓴 식", repr(t))
sys.exit(1 if bad else 0)
