"""쪽의 종류(시험지·표·줄글·두 단·그 밖)와 글상자의 유형을 대강 나눈다(1053, 사용자: "종이의 종류를 대략적으로 나눠서 대비", "글상자 유형도 분석해서 정리").
나눈 결과는 기록(result_report.json의 page_kind·box_kinds)에 남고, 같은 유형끼리 글꼴·크기를 맞추는 데 쓴다. 유형별 설명은 dev/docs/layout.md."""
import re

import numpy as np

POINTS = re.compile(r"[\[(（<]\s*(총\s*)?\d{1,2}(\.\d)?\s*점\s*[\])）>]|^\s*점\s*수|배\s*점")
NUMBER = re.compile(r"^\s*(\d{1,3}\s*[.)]|[\[<(]\s*\d{1,2}\s*[\]>)]|[\[<]?\s*(논술|서술|서답|단답)형?\s*\d)")
CHOICE = re.compile(r"^\s*[①-⑳ⓐ-ⓩ㉠-㉻㉮-㉻]|^\s*[ㄱ-ㅎ]\s*[.)]")
BULLET = re.compile(r"^\s*[•·∙○●◦▶▷►■□▪◆◇※★☆✓✔➢➤*\-–]\s*\S")
SOURCE = re.compile(r"^\W*(보\s*기|자\s*료|조\s*건|제\s*시\s*문|실\s*험|참\s*고)\W")

BODY = ("문단", "문항", "선택지", "머리표", "한두 줄", "상자 글")   # 한 쪽에서 글꼴이 같기 쉬운 유형


def box_kinds(blocks, boxes, texts, W, H):
    """blocks: find_blocks의 결과(lines, frame, cell), boxes: 줄 상자 (x0, y0, x1, y1), texts: 줄마다 읽은 글(못 읽었으면 '').
    돌려주는 값: 글상자마다 유형 이름"""
    hs = [b[3] - b[1] for b, t in zip(boxes, texts) if len(t) >= 6]
    med = float(np.median(hs)) if hs else 0.0
    out = []
    for B in blocks:
        L = B["lines"]
        bb = [boxes[j] for j in L]
        t = " ".join(texts[j] for j in L if texts[j]).strip()
        x0, y0, x1, y1 = min(b[0] for b in bb), min(b[1] for b in bb), max(b[2] for b in bb), max(b[3] for b in bb)
        h, yc = float(np.median([b[3] - b[1] for b in bb])), 0.5 * (y0 + y1)
        rows = len({round(b[1] / max(1.0, 0.6 * h)) for b in bb})
        if not t:
            k = "못 읽은 글"
        elif B.get("cell") is not None or B.get("ruled") is not None:
            k = "표 칸"
        elif rows == 1 and (yc < 0.05 * H or yc > 0.95 * H) and (not med or h < 1.25 * med):
            k = "머리말·꼬리말"
        elif med and h > 1.45 * med and rows <= 2:
            k = "제목"
        elif B.get("frame") is not None and SOURCE.match(t + " "):
            k = "상자 글"
        elif B.get("frame") is not None:
            k = "상자 글" if rows >= 2 or len(t) > 30 else "상자 이름표"
        elif CHOICE.match(t):
            k = "선택지"
        elif NUMBER.match(t) or POINTS.search(t):
            k = "문항"
        elif BULLET.match(t):
            k = "머리표"
        elif rows >= 3:
            k = "문단"
        elif x1 - x0 < 0.15 * W and len(t) < 12:
            k = "낱글"
        else:
            k = "한두 줄"
        out.append(k)
    return out


CAPTION = re.compile(r"^\W*(그림|표|사진|자료|Figure|Fig\.?|Table)\s*[<\[(]?\s*[\dⅠ-Ⅻ]+([-–.]\d+)?", re.I)
HEAD = re.compile(r"^\s*(\d{1,2}|[ⅠⅡⅢⅣⅤⅥⅦⅧⅨⅩ]|[A-Z가-하])\s*[.)]\s*\S")


def role(kind, text, cell=None):
    """줄 하나의 구실. 같은 구실이면 한 쪽 안에서 글꼴과 크기가 같기 마련이다(그림 속 봄·여름·가을·겨울, 축의 눈금, 표의 칸,
    1. 목적 / 2. 과정 같은 작은 제목). 짝이 될 만한 구실이 없으면 None. cell: 표 칸이면 (어느 표, 머리줄인가)"""
    t = text.strip()
    if not t:
        return None
    if cell is not None:
        return ("칸",) + tuple(cell)
    if kind in ("제목", "머리말·꼬리말"):
        return None
    if CAPTION.match(t):
        return ("그림 설명",)
    if CHOICE.match(t):
        return ("선지",)
    if len(t) <= 9 and SOURCE.match(t + " "):              # 테두리에 앉은 <보기>·<자료>: 그림 이름표가 아니라 저희끼리 같다(굵은 것이 많다)
        return ("상자 제목",)
    if kind == "낱글" or kind in ("한두 줄", "상자 이름표", "상자 글") and len(t) <= 8 and not t.endswith((".", "?", ",")) and not HEAD.match(t):
        return ("이름표",)
    if kind in ("문항", "한두 줄") and HEAD.match(t) and len(t) <= 16 and not t.endswith(("?", ".", "다", ",")):
        return ("작은 제목",)
    return ("본문",) if kind in BODY else None


def ruled_tables(hlines, W, H):
    """세로선 없이 가로줄만 있는 표(교과서·논문의 표): 양 끝이 나란한 가로줄이 넷 넘게 고른 간격으로. hlines: [(x0, y, x1)] → [(x0, y0, x1, y1)]"""
    L = sorted((l for l in hlines if l[2] - l[0] > 0.2 * W), key=lambda l: l[1])
    out, used = [], set()
    for i, a in enumerate(L):
        if i in used:
            continue
        g = [i]
        for j in range(i + 1, len(L)):
            b = L[j]
            if j in used or abs(b[0] - a[0]) > 0.02 * W or abs(b[2] - a[2]) > 0.02 * W:
                continue
            gap = b[1] - L[g[-1]][1]
            if gap < 0.004 * H:                                  # 두 겹 줄
                continue
            if gap > 0.09 * H or len(g) >= 3 and gap > 2.6 * float(np.median(np.diff([L[k][1] for k in g]))):
                break
            g.append(j)
        if len(g) >= 4:
            used.update(g)
            out.append((min(L[k][0] for k in g), L[g[0]][1], max(L[k][2] for k in g), L[g[-1]][1]))
    return out


def two_columns(boxes, W, H):
    """가운데쯤에 줄이 거의 걸치지 않는 세로 띠가 있고 양쪽에 글이 넉넉하면 그 x, 아니면 None"""
    body = [b for b in boxes if 0.12 * H < 0.5 * (b[1] + b[3]) < 0.96 * H]
    best = None
    for x in np.linspace(0.38 * W, 0.62 * W, 49):
        cross = sum(b[0] < x - 2 and b[2] > x + 2 for b in body)
        n = min(sum(b[2] <= x + 2 for b in body), sum(b[0] >= x - 2 for b in body))
        if cross <= 0.08 * len(body) and n >= max(4, 0.25 * len(body)) and (best is None or n > best[0]):
            best = (n, float(x))
    return best[1] if best else None


def page_kind(boxes, texts, tables, W, H):
    """시험지: 배점([3점])이 둘 넘게 있고 문항 번호나 두 단이 있다. 표: 표가 쪽의 45% 넘게. 줄글: 넓은 줄이 절반 넘게."""
    n = len(boxes)
    pts = sum(bool(POINTS.search(t)) for t in texts)
    num = sum(bool(NUMBER.match(t)) for t in texts)
    ch = sum(bool(CHOICE.match(t)) for t in texts)
    col = two_columns(boxes, W, H) if n >= 8 else None
    tab = sum((t[2] - t[0]) * (t[3] - t[1]) for t in tables) / float(W * H)
    wide = sum(b[2] - b[0] > 0.55 * W for b in boxes) / max(1.0, float(n))
    if tab > 0.4:
        k = "표"
    elif pts >= 2 and (num >= 2 or col) or ch >= 6 and num >= 2:
        k = "시험지"
    elif n >= 8 and wide > 0.45:
        k = "줄글"
    elif col:
        k = "두 단"
    else:
        k = "그 밖"
    return k, dict(lines=n, points=pts, numbers=num, choices=ch, column=col and round(col), table=round(tab, 2), wide=round(wide, 2))
