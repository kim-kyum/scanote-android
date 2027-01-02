"""줄 안의 강조(1061): 다 정해진 줄에서 낱말마다 잉크를 재어, 뚜렷이 굵은 낱말만 굵게 나눈다. 가로지르는 줄이 있으면 취소선.
사용자: "하나의 글상자는 거의 동일한 글꼴이기는 하되, 큰 차이가 있을 때 다른 굵기, 강조, 기울임, 밑줄, 취소선, 글꼴 사용을 허락해야 할듯."
글자마다 나누면 '모으기 위해'가 '모 | 으기위 | 해'로 갈라졌다 → 강조는 낱말 첫머리에서 시작하고 낱말 끝이나 조사 앞에서 끝난다."""
import functools
import math
import re

import cv2
import numpy as np
from PIL import Image

import edit
import variables

JOSA = re.compile(r"(?:은|는|이|가|을|를|의|에|과|와|도|로|으로|이다|이며|이고|이란|란|에서|에는|에게|부터|까지|만|보다|처럼|이라|라|이라고|라고)?[.,?!)’”'\"]*")


def ends(word):
    """그 낱말에서 강조가 끝날 수 있는 자리들(긴 것부터)"""
    return [k for k in range(len(word), 0, -1) if k == len(word) or JOSA.fullmatch(word[k:]) and re.search(r"[0-9A-Za-z가-힣]", word[:k])]


@functools.lru_cache(8192)
def _mass(face, t):
    """200px로 그린 글의 잉크 합. 그림을 배열로 바로 옮긴다(점 하나씩 옮기면 한 쪽에 몇 초가 든다, 1064)"""
    m = face.pil(200).getmask(t)
    return float(np.asarray(Image.Image()._new(m), np.float32).sum()) if m.size[0] and m.size[1] else 0.0


def _ink(e, X, a, b, gray, face):
    """a~b번째 글자의 스캔 잉크 ÷ face로 그린 잉크의 로그, 스캔 잉크"""
    s = e["size"]
    x0, x1, y0, y1 = int(X[a][0] - 0.04 * s), int(math.ceil(X[b - 1][1] + 0.04 * s)), int(e["y"] - 0.95 * s), int(e["y"] + 0.3 * s)
    if x0 < 0 or y0 < 0 or x1 > gray.shape[1] or y1 > gray.shape[0] or x1 - x0 < 5:
        return None
    z = gray[y0:y1, x0:x1].astype(np.float32)
    paper, dark = float(np.percentile(z, 92)), float(np.percentile(z, 2))
    if paper - dark < 60:
        return None
    k = np.clip((paper - 6 - z) / (paper - 6 - dark), 0, 1)
    b_ = variables.tight(face, e["text"][a:b])
    if not b_:
        return None
    want = _mass(face, e["text"][a:b]) / 255 * (s / 200) ** 2
    return (math.log(float(k.sum()) / want), k) if want > 4 and k.sum() > 4 else None


def cut(texts, gray):
    """글꼴을 정하기 전에: 한 줄 안에서 앞뒤 낱말들의 잉크가 두 무리로 뚜렷이 갈리면(보통 → 굵게) 그 자리에서 나눈다.
    섞인 채로는 어느 글꼴로 그려도 맞지 않는다. 나눈 원래 줄들"""
    out = []
    for e in list(texts):
        t = e["text"]
        W = [(m.start(), m.end()) for m in re.finditer(r"\S+", t)]
        if e.get("rot") or e.get("rise") or e.get("_rev") or e["face"].italic or len(W) < 4 or np.mean(e["bgr"]) > 170 or len(t.replace(" ", "")) < 8:
            continue
        X = edit.char_layout(e)[0]
        R = [_ink(e, X, a, b, gray, e["face"]) for a, b in W]
        if any(r is None for r in R):
            continue
        v, n = np.array([r[0] for r in R]), np.array([len(re.sub(r"[^0-9A-Za-z가-힣]", "", t[a:b])) for a, b in W], float)
        best = None
        for k in range(1, len(W)):
            if n[:k].sum() < 2 or n[k:].sum() < 2:
                continue
            a, b = np.average(v[:k], weights=n[:k] + 0.1), np.average(v[k:], weights=n[k:] + 0.1)
            s = math.sqrt((np.sum((n[:k] + 0.1) * (v[:k] - a) ** 2) + np.sum((n[k:] + 0.1) * (v[k:] - b) ** 2)) / (n.sum() + 0.1 * len(n)))
            if abs(a - b) > 0.26 and (v[k] - v[k - 1]) * (b - a) > 0.28 * abs(b - a) and abs(a - b) > 3 * s and (best is None or abs(a - b) - s > best[0]):
                best = (abs(a - b) - s, k)
        if not best:
            continue
        k = best[1]
        L, r = dict(e, text=t[:W[k - 1][1]], fit=None), dict(e, text=t[W[k][0]:], x=X[W[k][0]][0], fit=None)
        for z in ("id", "ctx"):
            r.pop(z, None)
        i = next(i for i, z in enumerate(texts) if z is e)
        texts[i:i + 1] = [L, r]
        out.append((dict(e), L, r))
    return out


def join(texts, parts):
    """나눠 놓고 보니 같은 글꼴이면 도로 한 줄로. 정말 나뉜 줄 목록"""
    out = []
    for e, a, b in parts:
        i, j = (next((i for i, z in enumerate(texts) if z is q), None) for q in (a, b))
        if i is None or j is None:
            continue
        if a["face"].label != b["face"].label:
            out.append(a["text"][-10:] + " | " + b["text"][:10])
            continue
        n = len(a["text"]) / max(1, len(a["text"]) + len(b["text"]))
        q = dict(e, face=a["face"], size=a["size"] * n + b["size"] * (1 - n), x=a["x"], y=a["y"], wsp=0.0, score=min(a.get("score") or 0, b.get("score") or 0), fit=None)
        q["wsp"] = (edit._right(b) - edit._right(q)) / max(1, q["text"].count(" "))
        texts[i] = q
        texts[:] = [z for z in texts if z is not b]
    return out


def bold(texts, faces, gray):
    """굵게 나눈 낱말 목록"""
    out = []
    for e in list(texts):
        fc, t = e["face"], e["text"]
        if e.get("rot") or e.get("rise") or e.get("_rev") or fc.italic or fc.weight >= 600 or np.mean(e["bgr"]) > 170 or len(t.replace(" ", "")) < 6:
            continue
        hv = next((q for q in faces if q.family == fc.family and q.weight == 700 and not q.italic), None)
        W = [(m.start(), m.end()) for m in re.finditer(r"\S+", t)]
        if hv is None or len(W) < 3:
            continue
        X = edit.char_layout(e)[0]
        R = [_ink(e, X, a, b, gray, fc) for a, b in W]
        v = [(r[0], b - a) for r, (a, b) in zip(R, W) if r]
        if len(v) < 3:
            continue
        whole = float(np.median([r for r, _ in v]))

        def around(i):
            """앞뒤 낱말 넷의 잉크: 줄을 따라 천천히 진해지는 것(초점·그늘)은 강조가 아니다"""
            o = sorted((abs(j - i), R[j][0]) for j in range(len(W)) if j != i and R[j])[:4]
            low = 0.16 if 0 < i < len(W) - 1 else 0.05      # 줄 한가운데의 낱말은 양옆이 다 옅으면 그만큼 낮춰 견준다
            return max(whole - low, float(np.median([r for _, r in o]))) if o else whole
        cut = []
        # 굵은 낱말이 하나 나온 줄은 다른 가운데 낱말도 한 번 더 본다('적경, 세로축은 적위이다': 조금 흐려 문턱에 못 미쳤다)
        for need, (i, ((a, b), r)) in [(z, q) for z in (0.27, 0.19) for q in enumerate(zip(W, R))]:
            if need < 0.27 and (not cut or i in (0, len(W) - 1) or any(p <= a < q for p, q in cut)):
                continue
            base = around(i)
            if r is None or r[0] - base < (0.12 if need > 0.2 else 0.04) or not re.search(r"[가-힣A-Za-z0-9]", t[a:b]):      # 기호(+ → =)만 굵게 쓰지는 않는다
                continue
            best = None
            for k in ends(t[a:b]):
                q = _ink(e, X, a, a + k, gray, fc)
                if q is None:
                    continue
                w = q[0] - base
                tail = _ink(e, X, a + k, b, gray, fc) if k < b - a and re.search(r"[가-힣]", t[a + k:b]) else None
                if w > need and len(re.sub(r"[^가-힣]", "", t[a:a + k])) != 1 and (tail is None or tail[0] - base < 0.14 + 0.02 * k) and (best is None or w > best[0] + 0.03 and tail is not None):
                    best = (w, k)
            if not best:
                continue
            k = best[1]
            s, at = e["size"], variables._scan(gray, X[a][0], X[a + k - 1][1], e["y"] - 0.98 * e["size"], e["y"] + 0.3 * e["size"], 2)
            if at is None:
                continue
            m0, m1 = variables._match(at[0], fc, t[a:a + k]), variables._match(at[0], hv, t[a:a + k])
            if m1 + 0.12 * (best[0] - 0.25) > m0:
                cut.append((a, a + k))
        cut.sort()
        if not cut or sum(b - a for a, b in cut) > 0.5 * len(t.replace(" ", "")):
            continue
        parts, p = [], 0
        for a, b in cut:
            if parts and not t[p:a].strip() and parts[-1][2]:                 # 이어진 굵은 낱말
                parts[-1] = (parts[-1][0], b, True)
            else:
                if t[p:a].strip():
                    parts.append((p, a, False))
                parts.append((a, b, True))
            p = b
        if t[p:].strip():
            parts.append((p, len(t), False))
        new = []
        for a, b, h in parts:
            while t[a] == " ":
                a += 1
            q = dict(e, text=t[a:b].rstrip(), x=X[a][0], fit=None)
            if h:
                right = X[b - 1][1]
                q["face"] = hv
                over = right - edit._right(q)
                n = q["text"].count(" ")
                if n:
                    q["wsp"] = e.get("wsp", 0.0) + over / n
                else:
                    q["x"] += over / 2
                out.append(q["text"])
            for k in ("id", "ctx"):
                q.pop(k, None)
            new.append(q)
        i = next(i for i, z in enumerate(texts) if z is e)
        texts[i:i + 1] = new
    return out


def thin(texts, faces, gray):
    """굵은 토막의 맨 앞·맨 뒤에 딸려 들어온 보통 굵기 낱말('동안 기울어진 방향이…')을 떼어 둘레 본문의 글꼴로. 뗀 낱말 목록"""
    out = []
    for e in list(texts):
        fc, t = e["face"], e["text"]
        W = [(m.start(), m.end()) for m in re.finditer(r"\S+", t)]
        if e.get("rot") or e.get("rise") or e.get("_rev") or fc.weight < 600 or len(W) < 3 or np.mean(e["bgr"]) > 170:
            continue
        near = {}
        for q in texts:                                    # 둘레의 보통 굵기 본문
            if q is not e and q["face"].weight < 600 and not q["face"].italic and len(q["text"]) >= 8 and abs(q["y"] - e["y"]) < 4 * e["size"] and 0.85 < q["size"] / e["size"] < 1.18 \
                    and min(edit._right(q), edit._right(e)) > max(q["x"], e["x"]) - 2 * e["size"]:
                near[q["face"].label] = near.get(q["face"].label, 0) + len(q["text"])
        if not near:
            continue
        body = next(f for f in faces if f.label == max(near, key=near.get))
        X = edit.char_layout(e)[0]
        R = [_ink(e, X, a, b, gray, fc) for a, b in W]
        v = [r[0] for r in R if r]
        if len(v) < 3:
            continue
        mid = float(np.median(v))
        for k in (0, -1):
            a, b = W[k]
            r = R[k]
            if r is None or r[0] - mid > -0.3 or len(re.sub(r"[^가-힣]", "", t[a:b])) < 2:
                continue
            at = variables._scan(gray, X[a][0], X[b - 1][1], e["y"] - 0.98 * e["size"], e["y"] + 0.3 * e["size"], 2)
            if at is None or variables._match(at[0], body, t[a:b]) < variables._match(at[0], fc, t[a:b]) - 0.01:
                continue
            q = dict(e, text=t[a:b], face=body, x=X[a][0], wsp=0.0, fit=None)
            for z in ("id", "ctx"):
                q.pop(z, None)
            i = next(i for i, z in enumerate(texts) if z is e)
            if k == 0:
                rest = W[1][0]
                e.update(text=t[rest:], x=X[rest][0], fit=None)
                texts.insert(i, q)
            else:
                e.update(text=t[:W[-2][1]], fit=None)
                texts.insert(i + 1, q)
            out.append(t[a:b])
            break                                          # 한쪽만: 양쪽이 다 가늘면 굵게 본 것부터 틀렸다
    return out


def strike(texts, gray, u):
    """글자 가운데를 가로지르는 줄 → 취소선. 표시한 글 목록"""
    out = []
    for e in texts:
        s = e["size"]
        if e.get("rot") or e.get("st") or len(e["text"].replace(" ", "")) < 2:
            continue
        X = edit.char_layout(e)[0]
        x0, x1 = max(0, int(X[0][0])), min(gray.shape[1], int(X[-1][1]))
        y0, y1 = int(e["y"] - 0.52 * s), int(e["y"] - 0.2 * s)
        if y0 < 0 or y1 > gray.shape[0] or x1 - x0 < 1.2 * s:
            continue
        z = (gray[y0:y1, x0:x1] < 165).astype(np.uint8)
        # 글자 폭보다 긴 가로획이 줄 전체를 지난다
        run = cv2.morphologyEx(z, cv2.MORPH_OPEN, np.ones((1, int(1.25 * s)), np.uint8))
        rows = run.mean(1)
        # ㅗ·ㅜ·ㅡ로만 된 굵은 낱말은 가로획이 서로 닿아 한 줄로 보인다('충돌들뜸', '쪽은'): 세로 모음이나 받침 없는 글자까지 가로질러야 취소선
        if not [c for c in e["text"] if not c.isspace() and not ("가" <= c <= "힣" and (ord(c) - 0xAC00) // 28 % 21 in (8, 12, 13, 17, 18)) and c not in "-~—–=+"]:
            continue
        if rows.max(initial=0) < 0.5:
            cover = float(cv2.dilate(run, np.ones((int(0.12 * s) | 1, 1), np.uint8)).max(0).mean()) if run.any() else 0.0
        else:
            cover = float(run.max(0).mean())
        thick = float(run.sum() / max(1, run.max(0).sum()))
        if cover > 0.9 and thick < 0.14 * s + 1:
            e["st"] = True
            out.append(e["text"])
    return out


def _depth(e, gray, W, H):
    """획 한가운데가 종이보다 얼마나 진한지(0~255). 못 재면 None"""
    b = [int(v) for v in edit.bbox(e, W, H)]
    z = gray[max(0, b[1] - 2):b[3] + 2, max(0, b[0] - 2):b[2] + 2].astype(np.float32)
    if min(z.shape) < 8:
        return None
    k = float(np.percentile(z, 92)) - z
    m = cv2.blur(k, (3, 3))
    ridge = (m >= cv2.dilate(m, np.ones((3, 3), np.uint8)) - 1e-3) & (k > 0.45 * float(np.percentile(k, 97)))
    return float(np.median(m[ridge])) if ridge.sum() > 7 else None


def _dark(e, gray, W, H):
    """잉크에서 가장 진한 3%가 종이보다 얼마나 진한지. 회색 망점은 굵은 획 속도 끝까지 까매지지 않는다"""
    b = [int(v) for v in edit.bbox(e, W, H)]
    z = gray[max(0, b[1] - 2):b[3] + 2, max(0, b[0] - 2):b[2] + 2].astype(np.float32)
    if min(z.shape) < 8:
        return None
    k = float(np.percentile(z, 92)) - z
    k = k[k > 0.4 * float(np.percentile(k, 97))]
    return float(np.percentile(k, 97)) if len(k) > 39 else None


def _figure(texts, gray, W, H):
    """그림 속에 흩어진 짧은 이름표(성도의 별자리 이름) 가운데 회색인 것: 같은 그림의 진한 이름표와 가장 진한 점을 견준다"""
    L = []
    for e in texts:
        n = len(re.sub(r"\s", "", e["text"]))
        if e.get("rot") or n > 7 or n < 2 or np.mean(e["bgr"]) > 170:
            continue
        s = e["size"]
        if any(q is not e and abs(q["y"] - e["y"]) < 0.25 * s and -s < max(q["x"] - edit._right(e), e["x"] - edit._right(q)) < 3 * s for q in texts):
            continue                                       # 한 줄로 이어진 글
        d = _dark(e, gray, W, H)
        if d:
            L.append((e, d))
    out = []
    for e, d in L:
        s = e["size"]
        near = [p for q, p in L if abs(q["y"] - e["y"]) < 30 * s and abs(q["x"] - e["x"]) < 45 * s]
        if len(near) < 10 or max(e["bgr"]) > 60 or len(re.findall("[가-힣]", e["text"])) < 3:
            continue
        r = d / float(np.percentile(near, 75))
        # 끝말이 같은(백조자리·독수리자리) 이름표가 이미 회색일 때만: 같은 부류는 같은 색이다(교과서 그림의 흐린 이름표는 검정이었다)
        g_ = [p for q, p in L if q is not e and q["text"].strip()[-2:] == e["text"].strip()[-2:] and 60 < np.mean(q["bgr"]) < 170 and abs(q["y"] - e["y"]) < 30 * s and abs(q["x"] - e["x"]) < 45 * s]
        top = float(np.percentile(near, 75))
        if r < 0.9 and g_ and d < 0.4 * float(np.median(g_)) + 0.6 * top:
            e["bgr"] = np.array([95] * 3, np.uint8) if isinstance(e["bgr"], np.ndarray) else type(e["bgr"])([95] * 3)
            out.append(e)
    return out


def pale(texts, gray, W, H):
    """회색으로 인쇄된 줄(쪽 머리말·그림 설명·작은 제목)을 회색으로: 획 한가운데가 둘레 본문과 쪽 전체의 0.72배도 안 되는 것.
    사진의 밝기는 자리마다 달라 가까운 글과 견준다. 우리 프린트로 재면 회색 글 0.51~0.70, 검은 글 0.75 이상. 바꾼 글 목록"""
    R = []
    for e in texts:
        if e.get("rot") or e.get("rise") or np.mean(e["bgr"]) > 170:
            continue
        d = _depth(e, gray, W, H)
        if d:
            R.append((e, d, len(re.sub(r"\s", "", e["text"]))))
    body = [(e, d) for e, d, n in R if n > 5 and e["face"].weight < 600]
    if len(body) < 5:
        return []
    page, out = float(np.median([d for _, d in body])), []
    new = []
    for e, d, n in R:
        if e["face"].weight >= 600 or max(e["bgr"]) > 60 or len(re.findall("[가-힣A-Za-z]", e["text"])) < 2 or n < 5:
            continue
        near = sorted((abs(q["y"] - e["y"]) + 0.5 * abs(q["x"] - e["x"]), i) for i, (q, _) in enumerate(body) if q is not e)[:7]
        r = d / max(1.0, min(page, float(np.median([body[i][1] for _, i in near])))) if near else 1.0
        big = float(np.median([body[i][0]["size"] for _, i in near])) if near else e["size"]
        top = (0.74 if len(re.findall("[가-힣]", e["text"])) > 1 else 0.6) * min(1.0, e["size"] / big) ** 0.3       # 작은 글은 흐려져 더 옅게 찍힌다
        side = any(q is not e and abs(q["y"] - e["y"]) < 0.2 * e["size"] and max(q["x"] - edit._right(e), e["x"] - edit._right(q)) < 1.2 * e["size"] and p > 1.15 * d for q, p, _ in R)
        if r < top and not side:                           # 한 줄의 일부만 옅으면 그 자리가 흐린 것이다
            v = int(round((20 + (1 - r) * 235) / 10) * 10)
            e["bgr"] = np.array([v] * 3, dtype=np.asarray(e["bgr"]).dtype) if isinstance(e["bgr"], np.ndarray) else type(e["bgr"])([v] * 3)
            out.append(e["text"])
            new.append(e)
    # 굵은 회색 제목('가까우면 더 더울까?'): 획이 굵어 진하기로는 못 가린다 → 같은 단의 가장 가까운 줄과 가장 진한 점끼리 견준다(회색 0.64~0.93, 검정 0.96부터)
    K = [(e, _dark(e, gray, W, H)) for e, _ in body]
    ask = []
    for e, _, n in R:
        if e["face"].weight < 600 or n < 4 or max(e["bgr"]) > 60 or len(re.findall("[가-힣]", e["text"])) < 2 or e["size"] > 1.4 * float(np.median([q["size"] for q, _ in body])):
            continue
        d, s = _dark(e, gray, W, H), e["size"]
        far = lambda q: abs(q["y"] - e["y"]) + 0.3 * abs(q["x"] - e["x"])
        col = sorted((far(q), p) for q, p in K if p and abs(q["y"] - e["y"]) < 6 * s and min(edit._right(q), edit._right(e)) - max(q["x"], e["x"]) > -2 * s)[:3]
        any_ = sorted((far(q), p) for q, p in K if p)[:7]
        if not d or not any_:
            continue
        r = d / float(np.median([p for _, p in col])) if len(col) > 1 else d / float(np.median([p for _, p in any_])) + 0.2
        ask.append((e, r))
    for e, r in ask:
        row = [q for k, q in ask if abs(k["y"] - e["y"]) < 0.3 * e["size"]]      # 표의 머리줄은 칸들이 함께 정한다
        num = lambda t: re.match(r"\s*\d{1,2}[.)]\s", t)
        if num(e["text"]):                                                       # '1. 목적' … '6. 더 생각해 볼 점'도 함께 정한다
            kin = [q for k, q in ask if num(k["text"]) and abs(k["size"] / e["size"] - 1) < 0.05 and k["face"].weight == e["face"].weight]
            row = kin if len(kin) > 2 else row
        if r < 0.945 and float(np.median(row)) < 0.945:
            new.append(e)
            out.append(e["text"])
            e["bgr"] = np.array([95] * 3, np.uint8) if isinstance(e["bgr"], np.ndarray) else type(e["bgr"])([95] * 3)
    for e in _figure(texts, gray, W, H):
        new.append(e)
        out.append(e["text"])
    for e in new:
        e["_pale"] = True                                  # 둘레와 견주어 정한 것: 뒤의 ranked.inks가 검정으로 되돌리지 않게
    v = [float(np.mean(e["bgr"])) for e in new]
    if v and max(v) - min(v) < 45:                          # 한 쪽의 회색 글은 대개 한 색이다
        for e in new:
            e["bgr"] = np.array([int(round(np.median(v)))] * 3, np.uint8) if isinstance(e["bgr"], np.ndarray) else type(e["bgr"])([int(round(np.median(v)))] * 3)
    return out
