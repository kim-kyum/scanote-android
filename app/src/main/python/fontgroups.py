"""글꼴의 두 층 묶음(1066, 사용자 설계): ① 글의 갈래(코드·한글·영어·수식·글자가 아닌 것)를 먼저 가르고 ② 갈래마다 스무 남짓한 대표 글꼴과만
견준 뒤 ③ 가장 닮은 대표들의 묶음 안에서 고른다. 묶음은 사람이 보아 같은 부류인 것끼리 정했다(모양 지문으로 저절로 나누면 도현이 본고딕 옆에 섰다).
묶음의 첫 글꼴이 대표다(받은 스캔에서 많이 골라진 것). 여기 없는 글꼴(사용자가 넣은 것)은 저마다 한 묶음으로 본다."""

HANGUL = [
    ["Noto Serif KR", "Noto Serif CJK KR", "Song Myung"],
    ["NanumMyeongjo"],
    ["MaruBuri"],
    ["HCR Batang", "Batang"],
    ["Gowun Batang"],
    ["Hahmlet"],
    ["Diphylleia", "Grandiflora One"],
    ["Gungsuh"],
    ["Noto Sans KR", "Noto Sans CJK KR", "Spoqa Han Sans Neo", "Gothic A1"],
    ["Pretendard", "SUIT", "Wanted Sans", "NanumHuman TTF", "One UI Sans KR VF"],
    ["NanumGothic", "NanumBarunGothic"],
    ["NanumSquare", "NanumSquare Neo"],
    ["NanumSquareRound"],
    ["IBM Plex Sans KR"],
    ["HCR Dotum", "Dotum", "Gulim"],
    ["Black Han Sans", "Gasoek One", "Bagel Fat One", "Do Hyeon", "Paperlogy"],
    ["Orbit", "Gugi", "Sunflower"],
    ["Jua", "Dongle", "Cute Font"],
    ["NanumBarunpen", "Gowun Dodum"],
    ["Nanum Pen", "Nanum Brush Script"],
    ["Gaegu", "Gamja Flower", "Hi Melody", "Single Day", "Poor Story"],
    ["Yeon Sung", "East Sea Dokdo", "Dokdo", "Kirang Haerang"],
    ["Stylish", "Moirai One", "Black And White Picture"],
    ["D2Coding", "NanumGothicCoding"],
    ["Monun Bounce"],
    ["Monun Jaso"],
]

LATIN = [
    ["Arimo", "Inter", "Roboto", "Archivo", "Rubik"],
    ["Noto Sans", "Open Sans", "Source Sans 3", "DejaVu Sans", "Fira Sans"],
    ["Carlito", "Lato", "PT Sans", "Ubuntu", "Mulish", "Nunito", "Karla"],
    ["Montserrat", "Poppins", "Josefin Sans", "Raleway", "Quicksand"],
    ["Work Sans", "DM Sans", "Manrope", "IBM Plex Sans", "Barlow"],
    ["Roboto Condensed", "PT Sans Narrow", "Oswald"],
    ["Tinos", "Crimson Text", "EB Garamond", "Cormorant Garamond", "Old Standard TT"],
    ["LMRoman10", "Latin Modern Math"],
    ["STIX Two Text", "STIX Two Math"],
    ["Lora", "Merriweather", "Noto Serif", "Source Serif 4", "Spectral", "Crimson Pro"],
    ["Caladea", "Gelasio", "Libre Baskerville", "PT Serif", "DejaVu Serif", "IBM Plex Serif", "Frank Ruhl Libre"],
    ["Playfair Display", "Alegreya"],
    ["Roboto Slab", "Arvo", "Bitter"],
    ["Pacifico"],
    ["Caveat", "Kalam", "Patrick Hand", "Comic Neue"],
    ["LMSans10"],
    ["Cousine", "Fira Mono", "Hack", "DejaVu Sans Mono", "Inconsolata", "Fira Code", "Roboto Mono", "Noto Sans Mono", "Source Code Pro",
     "Cascadia Code", "Ubuntu Mono", "IBM Plex Mono", "JetBrains Mono", "Victor Mono", "Space Mono"],
    ["Courier Prime", "Anonymous Pro", "LMMono10"],
    ["Monun Terminal", "Monun Dot", "Monun Arcade"],
    ["Monun Poster", "Monun Tall"],
    ["Monun Headline"],
    ["Monun Block"],
    ["Monun Bubble"],
    ["Monun Orbit", "Monun Turbo"],
]

AT = {}
for _k, _L in (("H", HANGUL), ("L", LATIN)):
    for _i, _g in enumerate(_L):
        for _f in _g:
            AT[_f] = (_k, _i)


def instead(family, have):
    """앱에서 뺀 글꼴로 만든 옛 문서: 같은 묶음에서 가장 앞(대표)에 있는 글꼴의 이름. have = 지금 있는 이름들(소문자)"""
    low = (family or "").lower()
    for L in (HANGUL, LATIN):
        for g in L:
            if any(x.lower() == low for x in g):
                return next((x for x in g if x.lower() in have), None)
    return None


def group(family):
    return AT.get(family) or next((v for k, v in AT.items() if family.startswith(k + " ")), ("?", family))


def split(faces):
    """글꼴 목록 → [(대표 글꼴들(보통·굵게), 묶음의 모든 글꼴)]"""
    G = {}
    for fc in faces:
        G.setdefault(group(fc.family), []).append(fc)
    out = []
    for k, g in G.items():
        L = HANGUL if k[0] == "H" else LATIN if k[0] == "L" else None
        first = next((f for f in (L[k[1]] if L else []) if any(fc.family == f for fc in g)), g[0].family)
        own = [fc for fc in g if fc.family == first and not fc.italic] or g[:1]
        rep = list(dict.fromkeys(min(own, key=lambda fc: abs(fc.weight - w)) for w in (400, 700)))
        out.append((rep, g))
    return out


def scan(score, faces, keep=3, near=0.03):
    """score(글꼴) → 점수. 대표들과 견주어 가장 닮은 keep묶음(과 그와 비긴 묶음)만 안까지 견준다. [(점수, 글꼴)] 높은 것부터, 견준 횟수"""
    S = {}

    def val(fc):
        if fc not in S:
            S[fc] = score(fc)
        return S[fc]
    G = sorted(((max(val(fc) for fc in rep), i, g) for i, (rep, g) in enumerate(split(faces))), key=lambda q: -q[0])
    low = G[min(keep, len(G)) - 1][0] - near if G else 0
    for s, _, g in G[:keep + 2]:
        if s >= low:
            for fc in g:
                val(fc)
    return sorted(((s, fc) for fc, s in S.items()), key=lambda q: -q[0]), len(S)
