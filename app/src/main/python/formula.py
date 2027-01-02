"""한글 글 속의 짧은 식을 진짜 수식 요소로(사용자, 1061: "ab 이런 거는 latex로", "a는 latex 글씨체로").
변수 글자만 기운 글꼴로 바꾸면 'f( x )'처럼 간격이 벌어진다 → 식이 되는 데까지(f(x), f(1), x = 1, ab, (0, 1)) 묶어 LaTeX로 그린다."""
import re

import numpy as np

import edit
import math_ocr

RUN = re.compile(r"(?:[a-z][′'’]{0,2}\((?:[a-z]|[−-]?\d{1,2})\)){2,3}(?:\s*[<>=≤≥]\s*[−-]?\s*\d+(?![\d.]))?|[a-z][′'’]{0,2}\s*\(\s*(?:[a-z]|[−-]?\s*\d{1,3})\s*\)(?:\s*=\s*[−-]?\s*\d+(?![\d.]))?|[a-z]\s*=\s*[−-]?\s*\d+(?:\.\d+)?|[A-Za-zα-ω]")
# 이름이 있는 함수: sin 2α, cos²x, tan(α+β), log 3 …(사용자, 1063: "sin, cos, tan이 개별적으로 나왔을 때에도 수식인 것을 확인하도록")
NAMES = "arcsin|arccos|arctan|sin|cos|tan|cosec|sec|csc|cot|log|ln"
_ARG = r"\s*(?:\([^()가-힣]{1,24}\)|\d{0,3}\s*[a-zA-Zα-ωπ](?![A-Za-z가-힣]*[A-Za-z])[²³]?|\d+(?:\.\d+)?°?)"
_NAME = r"(?<![A-Za-z])(?:[Ss]in|[Cc]os|[Tt]an|%s)" % NAMES
_FN = r"%s(?![c-wD-Z])\s?(?:[²³]|[−-]¹)?%s" % (_NAME, _ARG)       # 붙은 로마자는 a·b·x·y·z만(tank·cost는 낱말)
_CORE = r"(?:\d{1,3}\s?)?(?:(?<![A-Za-z])[a-zα-ω]\s?)??%s(?:\s?%s)*" % (_FN, _FN)
_TERM = r"(?:%s|\d+(?![\d.]|\s*[점개명번])|[a-zα-ω](?![A-Za-z]))" % _CORE
FUNC = re.compile(r"(?:(?<![A-Za-z\d.])%s\s*[+−=-]\s*){0,4}%s(?:\s*[+−=-]\s*%s){0,4}|(?<![A-Za-z])(?:%s)(?![A-Za-z(])" % (_TERM, _CORE, _TERM, NAMES))      # 뒤는 홀로 선 sin, cos, tan
# 프라임이 붙은 글자: P′, x″, A′B′C′, AB′. 글로 두면 한글 글꼴의 넓은 프라임 때문에 글자가 찌그러졌다(사용자, 1064)
_P = "[′'’`´]"
PRIME = re.compile(r"(?<![A-Za-z'‘’′])(?:(?=[A-Z]{0,3}%s)(?:[A-Z]%s{0,2}){2,4}|[A-Za-zα-ω]%s{1,2})(?![A-Za-z'’′])" % (_P, _P, _P))
PAIR = re.compile(r"\(\s*[−-]?\s*\d{1,3}\s*,\s*[−-]?\s*\d{1,3}\s*\)")


def greek(tex):
    """각 α, β의 식에서 기운 α는 a로 읽히곤 한다(sin a cos β): β는 있고 b·c는 없는 식의 홀로 선 a는 α다(1063)"""
    if r"\beta" not in tex:
        return tex
    T, out, skip = re.findall(r"\\[a-zA-Z]+|\\.|\s+|.", tex), [], 0
    name = re.compile(r"\\(operatorname|mathrm|text|mathbf|rm)\*?")
    plain, wait = [], False
    for k, q in enumerate(T):                                  # skip: 이름({c o s}) 안의 깊이
        if name.fullmatch(q):
            wait = True
        elif q == "{" and (wait or skip):
            skip, wait = skip + 1, False
        elif q == "}" and skip:
            skip -= 1
        elif not q.isspace():
            wait = False
        plain.append(len(q) == 1 and q.isalpha() and not skip)
    if any(p and q in "bcd" for p, q in zip(plain, T)):
        return tex
    return "".join(("\\alpha " if p and q == "a" else q) for p, q in zip(plain, T))


def primes(t):
    """글 속의 프라임 붙은 글자들의 자리 [(시작, 끝)]. f′(x) = 2처럼 이어지면 거기까지. 닫는 따옴표('점 A')와 영어의 's·students'는 뺀다"""
    out, runs = [], [m.span() for m in RUN.finditer(t)]
    for m in PRIME.finditer(t):
        a, b = m.span()
        q = m.group()[-1]
        if q in "'’" and not re.search("[′'’`´].", m.group()):
            left = t[:a]
            if left.count("‘") > left.count("’") or q == "'" and len(re.findall(r"(?<![A-Za-zα-ω'])'", left)) % 2:
                continue
        out.append(next(((c, d) for c, d in runs if c <= a and d > b), (a, b)))
    return out


def latex(t, upright=False):
    """upright: 대문자를 곧게(점 P′)"""
    tex = greek(_latex(t))
    return re.sub(r"(?<!\\)[A-Z](?![a-z])", r"\\mathrm{\g<0>}", tex) if upright else tex


def _latex(t):
    t = re.sub(r"\s+", "", t).replace("’", "'").replace("′", "'").replace("`", "'").replace("´", "'")
    t = re.sub(r"^j(?=f'{0,2}\()", "", t)
    t = re.sub(r"(?<![A-Za-z\\])(Sin|Cos|Tan)(?=[^A-Za-z]|[a-z](?![a-z]))", lambda m: m[1].lower(), t)
    t = re.sub("(%s)" % NAMES, r"\\\1 ", t).replace("°", r"^{\circ}").replace("⁻¹", "^{-1}").replace("−¹", "^{-1}").replace("-¹", "^{-1}")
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
