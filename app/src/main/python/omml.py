"""LaTeX(수식 읽기가 돌려준 꼴) → 워드 수식(OMML). 워드·한글에서 수식으로 열려 고칠 수 있다."""
import re
from xml.sax.saxutils import escape

SYM = dict(alpha="α", beta="β", gamma="γ", delta="δ", epsilon="ϵ", varepsilon="ε", zeta="ζ", eta="η", theta="θ", vartheta="ϑ", iota="ι", kappa="κ", lamda="λ", mu="μ", nu="ν", xi="ξ",
           pi="π", rho="ρ", sigma="σ", tau="τ", upsilon="υ", phi="ϕ", varphi="φ", chi="χ", psi="ψ", omega="ω", omicron="ο", Gamma="Γ", Delta="Δ", Theta="Θ", Lambda="Λ", Xi="Ξ", Pi="Π",
           Sigma="Σ", Phi="Φ", Psi="Ψ", Omega="Ω", times="×", div="÷", cdot="⋅", pm="±", mp="∓", leq="≤", le="≤", geq="≥", ge="≥", neq="≠", ne="≠", approx="≈", equiv="≡", sim="∼",
           rightarrow="→", to="→", leftarrow="←", leftrightarrow="↔", Rightarrow="⇒", Leftarrow="⇐", Leftrightarrow="⇔", rightleftharpoons="⇌", nearrow="↗", searrow="↘", uparrow="↑",
           downarrow="↓", mapsto="↦", infty="∞", partial="∂", nabla="∇", prime="′", circ="∘", degree="°", bullet="•", cdots="⋯", ldots="…", dots="…", vdots="⋮", ddots="⋱", therefore="∴",
           because="∵", angle="∠", perp="⊥", parallel="∥", triangle="△", cup="∪", cap="∩", subset="⊂", supset="⊃", subseteq="⊆", in_="∈", notin="∉", emptyset="∅", forall="∀", exists="∃",
           hbar="ℏ", ell="ℓ", langle="⟨", rangle="⟩", lbrace="{", rbrace="}", vert="|", mid="|", Vert="‖", star="⋆", ast="∗", square="□", neg="¬", wedge="∧", vee="∨", oplus="⊕", otimes="⊗")
SYM["lambda"], SYM["in"] = "λ", "∈"
NARY = {"int": "∫", "iint": "∬", "oint": "∮", "sum": "∑", "prod": "∏"}
FUNC = {"lim", "sin", "cos", "tan", "log", "ln", "exp", "max", "min", "sec", "csc", "cot", "det", "gcd"}
SPACE = {",": "\u2009", ";": "\u2005", ":": "\u2005", " ": " ", "quad": "\u2003", "qquad": "\u2003\u2003", "!": ""}
ACC = dict(hat="̂", widehat="̂", bar="̅", vec="⃗", dot="̇", ddot="̈", tilde="̃", widetilde="̃")
PLAIN = {"mathrm", "text", "textrm", "operatorname", "mbox", "mathsf", "textnormal"}
SAME = {"mathfrak", "mathbf", "boldsymbol", "mathit", "mathcal", "mathbb", "displaystyle", "textstyle", "bf", "it", "rm", "scriptstyle", "limits", "nolimits"}


def _tokens(s):
    return re.findall(r"\\[A-Za-z]+\*?|\\.|[{}^_&~]|[^\s\\]", s)


def _r(t, plain=False):
    return f'<m:r>{"<m:rPr><m:sty m:val=" + chr(34) + "p" + chr(34) + "/></m:rPr>" if plain else ""}<m:t xml:space="preserve">{escape(t)}</m:t></m:r>' if t else ""


class _P:
    def __init__(self, s):
        self.t, self.i = _tokens(s), 0

    def peek(self):
        return self.t[self.i] if self.i < len(self.t) else None

    def next(self):
        self.i += 1
        return self.t[self.i - 1] if self.i <= len(self.t) else None

    def group(self, plain=False):
        """{...} 또는 토막 하나"""
        if self.peek() == "{":
            self.next()
            x = self.seq({"}"}, plain)
            self.next()
            return x
        return self.atom(plain)

    def raw(self):
        """{...} 안의 글자 그대로"""
        if self.peek() != "{":
            return self.next() or ""
        n, out = 0, ""
        while self.peek() is not None:
            c = self.next()
            n += (c == "{") - (c == "}")
            if n == 0:
                break
            if c not in "{}":
                out += " " if c == "~" else c
        return out

    def seq(self, stop, plain=False):
        out = ""
        while self.peek() is not None and self.peek() not in stop:
            out += self.scripted(plain, stop)
        return out

    def scripted(self, plain, stop):
        c = (self.peek() or "").rstrip("*")
        name = c[1:] if c.startswith("\\") else ""
        if name in NARY:
            self.next()
            sub, sup = self.scripts()
            e = ""
            while self.peek() is not None and self.peek() not in stop and self.peek() not in ("=", "+", "<", ">", "&", "\\\\"):
                e += self.scripted(plain, stop)
            hide = ("" if sub else '<m:subHide m:val="1"/>') + ("" if sup else '<m:supHide m:val="1"/>')
            loc = "subSup" if "int" in name else "undOvr"
            return (f'<m:nary><m:naryPr><m:chr m:val="{NARY[name]}"/><m:limLoc m:val="{loc}"/>{hide}</m:naryPr><m:sub>{sub or ""}</m:sub><m:sup>{sup or ""}</m:sup><m:e>{e or _r(" ")}</m:e></m:nary>')
        if name in FUNC or name == "operatorname":
            self.next()
            word = name if name in FUNC else self.raw().replace(" ", "")
            sub, sup = self.scripts()
            f = _r(word, True)
            if sub and word in ("lim", "max", "min"):
                f = f"<m:limLow><m:e>{f}</m:e><m:lim>{sub}</m:lim></m:limLow>"
            else:
                f = self.wrap(f, sub, sup)
            if self.peek() is None or self.peek() in stop:
                return f
            return f"<m:func><m:fName>{f}</m:fName><m:e>{self.scripted(plain, stop) or _r(' ')}</m:e></m:func>"
        base = self.atom(plain)
        sub, sup = self.scripts()
        if not base and (sub or sup):
            base = _r("\u200b")
        return self.wrap(base, sub, sup)

    def scripts(self):
        sub = sup = None
        while self.peek() in ("^", "_"):
            if self.next() == "^":
                sup = (sup or "") + self.group()
            else:
                sub = (sub or "") + self.group()
        return sub, sup

    @staticmethod
    def wrap(b, sub, sup):
        if sub and sup:
            return f"<m:sSubSup><m:e>{b}</m:e><m:sub>{sub}</m:sub><m:sup>{sup}</m:sup></m:sSubSup>"
        if sup:
            return f"<m:sSup><m:e>{b}</m:e><m:sup>{sup}</m:sup></m:sSup>"
        if sub:
            return f"<m:sSub><m:e>{b}</m:e><m:sub>{sub}</m:sub></m:sSub>"
        return b

    def delim(self):
        c = self.next() or "."
        c = {"\\{": "{", "\\}": "}", "\\|": "‖", ".": ""}.get(c, c)
        return SYM.get(c[1:], "") if c.startswith("\\") else c

    def matrix(self, name):
        if name == "array" and self.peek() == "{":
            self.raw()
        rows, cur = [], []
        while self.peek() is not None:
            cur.append(self.seq({"&", "\\\\", "\\end"}))
            c = self.next()
            if c in ("\\\\", "\\end", None):
                rows.append(cur)
                cur = []
            if c == "\\end":
                self.raw()
                break
        rows = [q for q in rows if any(q)]
        if not rows:
            return ""
        n = max(len(q) for q in rows)
        if n == 1:
            return "<m:eqArr>" + "".join(f"<m:e>{q[0]}</m:e>" for q in rows) + "</m:eqArr>"
        return (f'<m:m><m:mPr><m:mcs><m:mc><m:mcPr><m:count m:val="{n}"/><m:mcJc m:val="center"/></m:mcPr></m:mc></m:mcs></m:mPr>'
                + "".join("<m:mr>" + "".join(f"<m:e>{c}</m:e>" for c in q + [""] * (n - len(q))) + "</m:mr>" for q in rows) + "</m:m>")

    def d(self, a, b, x):
        return f'<m:d><m:dPr><m:begChr m:val="{escape(a)}"/><m:endChr m:val="{escape(b)}"/></m:dPr><m:e>{x}</m:e></m:d>'

    def atom(self, plain=False):
        c = self.next()
        if c is None or c in ("}", "&", "\\\\"):
            return ""
        if c == "{":
            self.i -= 1
            return self.group(plain)
        if c == "~":
            return _r(" ")
        if not c.startswith("\\"):
            return _r({"-": "−", "'": "′"}.get(c, c), plain)
        n = c[1:].rstrip("*")
        if n in SPACE:
            return _r(SPACE[n])
        if n in ("{", "}", "%", "$", "#", "_", "&"):
            return _r(n)
        if n == "|":
            return _r("‖")
        if n in ("frac", "dfrac", "tfrac"):
            a = self.group()
            return f"<m:f><m:num>{a}</m:num><m:den>{self.group()}</m:den></m:f>"
        if n == "sqrt":
            deg = ""
            if self.peek() == "[":
                self.next()
                deg = self.seq({"]"})
                self.next()
            hide = "" if deg else '<m:radPr><m:degHide m:val="1"/></m:radPr>'
            return f"<m:rad>{hide}<m:deg>{deg}</m:deg><m:e>{self.group()}</m:e></m:rad>"
        if n == "left":
            a = self.delim()
            x = self.seq({"\\right"})
            b = self.delim() if self.next() else ""
            return self.d(a, b, x)
        if n == "right":
            return _r(self.delim())
        if n == "begin":
            k = self.raw().rstrip("*")
            x = self.matrix(k)
            p = dict(cases=("{", ""), pmatrix=("(", ")"), bmatrix=("[", "]"), vmatrix=("|", "|")).get(k)
            return self.d(*p, x) if p else x
        if n in PLAIN:
            return self.group(True)
        if n in SAME:
            return "" if n in ("displaystyle", "textstyle", "bf", "it", "rm", "scriptstyle", "limits", "nolimits") else self.group(plain)
        if n in ("overline", "underline"):
            return f'<m:bar><m:barPr><m:pos m:val="{"top" if n == "overline" else "bot"}"/></m:barPr><m:e>{self.group()}</m:e></m:bar>'
        if n in ACC:
            return f'<m:acc><m:accPr><m:chr m:val="{ACC[n]}"/></m:accPr><m:e>{self.group()}</m:e></m:acc>'
        if n in SYM:
            return _r(SYM[n], plain)
        return _r(n, True)


def math(latex, rpr=""):
    """수식 하나. rpr: 옆 글자의 모양(크기·색만 물려받는다)"""
    p = _P(latex)
    x = ""
    while p.peek() is not None:
        i = p.i
        x += p.seq(set())
        if p.i == i:
            p.next()
    keep = "".join(re.findall(r"<w:(?:color|sz|szCs) [^>]*/>", rpr))
    if x:
        w = f'<w:rPr><w:rFonts w:ascii="Cambria Math" w:hAnsi="Cambria Math"/>{keep}</w:rPr>'
        x = re.sub(r"<m:r>(<m:rPr>.*?</m:rPr>)?", lambda m: f"<m:r>{m.group(1) or ''}{w}", x)
    return f"<m:oMath>{x}</m:oMath>" if x else ""
