"""한글 글 속의 짧은 식을 진짜 수식 요소로(사용자, 1061: "ab 이런 거는 latex로", "a는 latex 글씨체로").
변수 글자만 기운 글꼴로 바꾸면 'f( x )'처럼 간격이 벌어진다 → 식이 되는 데까지(f(x), f(1), x = 1, ab, (0, 1)) 묶어 LaTeX로 그린다."""
import re

import numpy as np

import edit
import math_ocr

RUN = re.compile(r"(?:[a-z][′'’]{0,2}\((?:[a-z]|[−-]?\d{1,2})\)){2,3}(?:\s*[<>=≤≥]\s*[−-]?\s*\d+(?![\d.]))?|[a-z][′'’]{0,2}\s*\(\s*(?:[a-z]|[−-]?\s*\d{1,3})\s*\)(?:\s*=\s*[−-]?\s*\d+(?![\d.]))?|[a-z]\s*=\s*[−-]?\s*\d+(?:\.\d+)?|[A-Za-zα-ω]")
PAIR = re.compile(r"\(\s*[−-]?\s*\d{1,3}\s*,\s*[−-]?\s*\d{1,3}\s*\)")


def latex(t):
    t = re.sub(r"\s+", "", t).replace("’", "'").replace("′", "'")
    t = t.replace("²", "^{2}").replace("³", "^{3}")
    t = re.sub(r"([=(,]|^)[−-]", r"\1{-}", t).replace("−", "-")
    return re.sub("[α-ω]", lambda m: "\\" + {"α": "alpha", "β": "beta", "γ": "gamma", "δ": "delta", "θ": "theta", "λ": "lambda", "μ": "mu", "π": "pi", "ρ": "rho", "σ": "sigma",
                                             "τ": "tau", "φ": "phi", "ω": "omega", "ε": "epsilon", "η": "eta"}.get(m.group(), "alpha") + " ", t).replace(",", r",\,")


def make(tex, x, y, size, font, bgr, S):
    """기준선 y, 왼쪽 잉크 끝 x, 글자 크기 size로 놓은 수식 요소. 못 그리면 None"""
    r = math_ocr.latex_svg(tex, 100, font)
    if not r:
        return None
    inner = re.sub(r"^.*?<svg[^>]*>|</svg>\s*$", "", r[0], flags=re.S).replace(' fill="black"', "")
    polys = S._math_shapes(inner)
    if not polys:
        return None
    p, s = np.vstack(polys), size / 100
    return dict(type="math", latex=tex, inner=inner, polys=polys, s=s, tx=float(x - p[:, 0].min() * s), ty=float(y), bgr=bgr, score=0.9, font=font), float(x + (p[:, 0].max() - p[:, 0].min()) * s)


def scale(maths, texts, font):
    """이 쪽 수식의 글자 크기 ÷ 본문 크기(수식이 둘이 안 되면 1.07)"""
    body = [e["size"] for e in texts if re.search("[가-힣]", e["text"]) and len(e["text"]) > 7]
    big = [e["s"] * 100 for e in maths if e.get("s")]
    if len(big) < 2 or len(body) < 3:
        return 1.07
    return float(np.clip(np.median(big) / np.median(body), 0.95, 1.2))
