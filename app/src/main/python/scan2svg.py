#!/usr/bin/env python3
"""scan2svg — 문서 사진을 '편집 가능한' SVG로 재구성하는 프로토타입.

글자는 <text>(글꼴·크기·색이 붙은 진짜 글자), 상자·선·원은 <rect>/<line>/<ellipse>, 손그림 같은 나머지는 베지어 <path>,
사진처럼 벡터로 바꿀 수 없는 부분만 잘라낸 <image>로 남긴다. Inkscape·Illustrator·Figma 등에서 열어 고칠 수 있다.

원리는 전부 "가설을 세우고 → 그려 보고 → 원본과 겹쳐 본다"다.
  1. 용지를 찾아 원근을 펴고, 그림자·색온도를 걷어낸다.
  2. 색 면(팔레트)으로 분할한다. 사진처럼 평탄하지 않은 영역은 이미지 조각으로 남긴다.
  3. 글자를 줄 단위로 쪼개 OCR로 읽고, 줄마다 후보 글꼴로 같은 글을 그려 원본과 겹쳐 본 뒤
     가장 잘 맞는 글꼴·굵기·크기·위치·띄어쓰기를 고른다.
       - 먼저 작게 그려 전체 글꼴을 훑고(1차), 상위 몇 개만 제 크기로 정밀 비교한다(2차)
       - 크기·종류가 비슷한 줄은 묶어서, 대표 줄에서 찾은 글꼴을 나머지 줄에 먼저 대입한다
       - OCR이 미심쩍은 줄은 설정을 바꿔 다시 읽고, 읽은 결과들 중 '그렸을 때 가장 잘 겹치는 것'을 채택한다
       - 겹침이 나쁜 줄은 글자로 바꾸지 않고 원래 모양(경로)으로 둔다. 애매한 곳은 '검토' 레이어에 표시한다
  4. 나머지 연결 요소는 사각형/둥근 사각형/타원/선/격자 가설을 그려 보고
     맞으면 기본 도형으로, 아니면 베지어 곡선 경로로 바꾼다.
  5. 결과를 다시 그려 원본과 비교한다(result_compare.jpg, result_report.json).

필요한 것: Python 3.9+, opencv-python, numpy, pillow, fonttools, pytesseract
          + Tesseract 본체와 언어 데이터(kor, eng). 문서에 쓰인 글꼴이 이 컴퓨터에 깔려 있어야 그 글꼴을 찾는다.
          (Pillow가 Raqm 조판을 지원하면 더 정확하다: python -c "from PIL import features; print(features.check('raqm'))")

사용법:  python scan2svg.py photo.jpg -o result.svg [--fonts 글꼴폴더] [--lang kor+eng] [--debug 폴더]
출력:    result.svg  result_preview.png  result_compare.jpg(원본|재구성|차이)  result_report.json(줄별 글꼴·점수)
SVG 레이어: 종이 / 원본 스캔(숨김, 대조용) / 이미지 조각 / 도형 / 일러스트 / 글자 / 검토 필요(숨김)
"""
from __future__ import annotations

import argparse
import base64
import gc
import json
import math
import os
import pickle
import re
import platform
import sys
import time
import zlib
from collections import defaultdict, OrderedDict
from xml.sax.saxutils import escape, quoteattr

import cv2
import armsafe  # noqa: F401  폰에서만 꺼지던 계산을 바꿔 둔다. 다른 엔진 파일보다 먼저
import numpy as np
import turn
from PIL import Image, ImageDraw, ImageFont, features

os.environ.setdefault("OMP_THREAD_LIMIT", "1")  # Tesseract: 작은 그림은 단일 스레드가 더 빠르고, 여러 개를 동시에 돌리기 좋다
VERBOSE = True
REF = 64  # 글꼴 비교용 기준 렌더 크기(px)
REF_S = 32  # 1차(저해상도) 비교용 렌더 크기. 어차피 26px 높이로 줄여 견주므로 작게 그리는 편이 몇 배 빠르다
try:
    import PIL as _PIL
    _SUBPIXEL_TEXT = tuple(int(v) for v in _PIL.__version__.split(".")[:2]) >= (10, 0)
except Exception:
    _SUBPIXEL_TEXT = False
RAQM = features.check("raqm") and not os.environ.get("SCAN2SVG_BASIC_LAYOUT")
# ↑ Pillow가 HarfBuzz 조판(브라우저·Inkscape와 같은 방식)을 쓸 수 있는가. 없으면(윈도우용 Pillow 기본 설치 등) 글자를 하나씩
#   나란히 놓는 단순 조판만 되므로, SVG에도 '커닝·합자·한국어용 대체를 끄라'고 적어서 화면이 우리가 맞춰 본 모양과 같게 한다


# 다른 프로그램(안드로이드 앱 등)에 넣어 쓸 때 바꿔 끼우는 것들
PROGRESS = None  # fn(0..1, 단계 이름): 진행 막대용
FALLBACK_FONT = False  # True: 맞는 글꼴이 없는 줄도 기본 글꼴(Noto Sans/Serif KR)로 글자를 만든다


_said = [0.0, "", 0.0]  # 마지막으로 알린 진행도·이름·때


def beat():
    """긴 되풀이 안에서 부른다: 10초마다 같은 진행도를 다시 알린다(소식이 4분 없으면 앱이 멈춘 것으로 보고 끊는다 — 1061 신문)"""
    if PROGRESS is not None and time.time() - _said[2] > 10:
        progress(_said[0], _said[1])


STAGES = {}   # 단계마다 걸린 시간(초): 진행 막대의 처음 값을 정할 때 본다(1063)
_stage = ["준비", 0.0]


def progress(frac, label=""):
    t_ = time.time()
    if label != _stage[0]:
        if _stage[1]:
            STAGES[_stage[0]] = round(STAGES.get(_stage[0], 0) + t_ - _stage[1], 2)
            import memory
            memory.stage(_stage[0], label in ("글자 읽기", "문맥 검사", "저장"))
        _stage[:] = [label, t_]
    _said[:] = [frac, label, t_]
    if PROGRESS is not None:
        try:
            PROGRESS(float(min(1.0, max(0.0, frac))), label)
        except Exception:
            pass


# 시간 한도는 안전장치로만 둔다(1065). 12초·10초로는 폰이 여러 쪽을 함께 바꿀 때 신문 여덟 쪽 가운데 여섯 쪽이 도중에 끊겨, 같은 쪽도 바쁠 때 더 나쁘게 나왔다.
# 하는 일의 양은 줄 수·토막 수로 따로 막는다. 흐른 시간이 아니라 이 쪽(프로세스)이 쓴 CPU 시간으로 잰다: 다른 쪽이 함께 돌아도 결과가 같다
_spent = time.process_time
REREAD_BUDGET = 120.0  # 다시 읽기에 쓸 최대 시간(이 쪽이 쓴 CPU 초)
SCRIPT_BUDGET = 120  # 첨자 낱말 읽기에 쓰는 시간(CPU 초). 폰에서 하나에 0.5초쯤
MATH_BACKEND = None  # 수식: find(bgr) -> [(x1,y1,x2,y2,점수,종류)], read(bgr 조각) -> LaTeX, font = 수식 글꼴 경로
LOG_SINK = None     # 진행 메시지를 받을 함수(문자열 하나). 없으면 stderr로 찍는다
DOC_FONTS = None    # 같은 문서의 앞 쪽에서 찾은 글꼴 {"hangul": [[글꼴 이름…], 평균 점수]}(1064). 먼저 견줘 보고 맞으면 처음부터 찾지 않는다
FOUND_FONTS = {}    # 이번 쪽에서 찾은 것(같은 꼴): 다음 쪽에 넘긴다
CACHE_DIR = None    # 글꼴 색인 캐시를 둘 폴더. 없으면 ~/.cache/scan2svg
FONT_NET = None     # 글꼴 고르기 모델(fontnet.FontNet). 없으면 글꼴을 하나씩 그려 견준다
LINE_READER = None  # 둘째 읽기(ppocr.LineReader): read(줄 잉크 0..1) -> dict(words, conf, chars, probs). 없으면 첫 읽기만 쓴다
SECOND_BUDGET = 90.0  # 둘째 읽기에 쓸 최대 시간(CPU 초). 60줄까지의 값이고, 줄이 많으면 budget()이 늘린다


def budget(sec, n):
    """줄이 많은 쪽(신문은 250줄)은 시간도 그만큼 준다: 처음의 10초로는 신문의 줄 절반이 둘째 읽기를 받지 못했다(1061). 네 배까지"""
    return sec * min(4.0, max(1.0, n / 60))
OCR_BACKEND = None  # OCR 엔진. 없으면 Tesseract(pytesseract)를 쓴다.
#   OCR_BACKEND(회색조 uint8 그림, 한_줄인가, lang) -> (단어들, 글자들)
#     단어들: [dict(text, x, y, w, h, conf)]  conf는 0~100
#     글자들: [(글자, 왼쪽 x, 오른쪽 x)]  — 없으면 빈 목록


def log(*a):
    gc.collect(1)                                          # 안쪽 함수의 고리에 걸린 쪽 크기 배열을 그때그때 푼다(몇 ms, 1064)
    if LOG_SINK is not None:
        LOG_SINK(" ".join(str(x) for x in a))
    elif VERBOSE:
        print(*a, file=sys.stderr, flush=True)


# ─────────────────────────────────────────────────────────────────────────────
# 1. 용지 검출 · 원근 보정 · 조명 평탄화
# ─────────────────────────────────────────────────────────────────────────────
def _order_quad(pts):
    pts = np.asarray(pts, np.float32)
    s, d = pts.sum(1), pts[:, 1] - pts[:, 0]
    return np.array([pts[s.argmin()], pts[d.argmin()], pts[s.argmax()], pts[d.argmax()]], np.float32)


def _intersect(l1, l2):
    (p, d), (q, e) = l1, l2
    A = np.array([[d[0], -e[0]], [d[1], -e[1]]], np.float64)
    t = np.linalg.solve(A, np.asarray(q, np.float64) - np.asarray(p, np.float64))
    return np.asarray(p, np.float64) + t[0] * np.asarray(d, np.float64)


def find_page_quad(img, side=900.0, refine=True):
    """용지의 네 꼭짓점 [TL, TR, BR, BL]. 못 찾으면 None.
    후보를 여러 방법으로 만들고(밝기 이진화, 색 없음(종이는 무채색) 이진화, 긴 직선 조합), 네 변이 실제 경계(밝기가
    바뀌는 곳)를 따라가는 정도와 넓이로 점수를 매겨 고른다. 배경이 밝거나 그림자가 져도 버티게 하려는 것."""
    h, w = img.shape[:2]
    k = float(side) / max(h, w)
    small = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if abs(k - 1) > 1e-3 else img
    sh, sw = small.shape[:2]
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)
    L = cv2.GaussianBlur(lab[..., 0], (0, 0), 2)
    chroma = cv2.GaussianBlur(np.hypot(lab[..., 1].astype(np.float32) - 128, lab[..., 2].astype(np.float32) - 128), (0, 0), 3)
    edges = cv2.Canny(L, 10, 30)
    gx = cv2.Sobel(L.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(L.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)

    cands = []
    # 1) 밝기 이진화(오츠)  2) 무채색 이진화: 종이는 색이 거의 없고 책상·바닥은 대개 색이 있다
    masks = []
    _, th = cv2.threshold(L, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    masks.append(th)
    if chroma.max() - chroma.min() > 4:
        c8 = cv2.normalize(chroma, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        _, tc = cv2.threshold(c8, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        masks.append(tc)
        masks.append(cv2.bitwise_and(th, tc))
    otsu_q = None
    for j, m in enumerate(masks):
        q = _mask_quad(m)
        if q is not None:
            if j == 0:
                otsu_q = q
            cands.append(q)
    # 3) 긴 직선 넷의 조합
    cands += _line_quads(edges, sw, sh, chan=L)
    # 4) '종이다움'(밝고 색이 없음) 그림: 밝기가 비슷한 연한 색 책상(하늘색 등) 위의 흰 종이도 경계가 또렷해진다.
    #    가운데(대개 종이)의 색을 기준으로 비슷한 곳을 이어, 가운데에 닿은 덩어리를 종이로 본다
    P = _paperness(lab)
    n_old = len(cands)
    blob = _center_blob(P, sw, sh)
    if blob is not None:
        for q in (_mask_quad(blob, min_frac=0.06), _ransac_quad(blob)):
            if q is not None:
                cands.append(q)
    eP = cv2.Canny(P, 10, 30)
    cands += _line_quads(eP, sw, sh, chan=P)
    gxP = cv2.Sobel(P.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
    gyP = cv2.Sobel(P.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)

    # 점수: 밝기 경계와 '종이다움' 경계 가운데 더 잘 맞는 쪽 × (안쪽이 종이다운 비율)²
    #  — 넓다는 이유로 책상 끝까지 잡은 사각형이 이기지 않게(안에 책상이 들면 깎인다)
    # 거의 같은 후보(긴 직선 조합에서 많이 나온다)는 한 번만 점수를 매긴다
    first = {}   # 같은 꼴 → 처음 나온 후보 번호
    rep = []
    for i, q in enumerate(cands):
        key = tuple(np.round(np.asarray(q, np.float64) / 3.0).astype(np.int64).ravel())
        rep.append(first.setdefault(key, i))
    # 모든 후보를 배열로 한꺼번에 점수 매기기(하나씩 하면 후보가 수천 개라 몇 초씩 걸렸다)
    ids = sorted(set(rep))
    QS = np.array([np.asarray(cands[i], np.float64) for i in ids]).reshape(-1, 4, 2)
    sc = np.zeros(len(ids))
    for s0 in range(0, len(ids), 256):  # 메모리를 아끼려고 256개씩
        sl = slice(s0, s0 + 256)
        sc[sl] = np.maximum(_quad_scores(QS[sl], gx, gy, L, sw, sh), _quad_scores(QS[sl], gxP, gyP, P, sw, sh))
    raw = dict(zip(ids, sc.tolist()))
    scores = [raw[rep[i]] for i in range(len(cands))]
    inside_ok = _paper_inside_fn(P, sw, sh)
    if inside_ok is not None:
        # 안쪽 비율(≤1)을 곱하므로, 점수가 높은 것부터 보며 '지금 최고'보다 낮은 원점수는 볼 필요가 없다(결과는 같고 빠르다)
        order = sorted(range(len(cands)), key=lambda i: -scores[i])
        fin = [0.0] * len(cands)
        top = 0.0
        for i in order:
            s = scores[i]
            if s <= 0 or s <= top:
                fin[i] = s if s <= 0 else 0.0
                continue
            fin[i] = s * inside_ok(cands[i]) ** 2 * _border_side_factor(cands[i], gx, gy, L, sw, sh)
            top = max(top, fin[i])
        if otsu_q is not None and scores[0] > 0 and fin[0] == 0.0:  # 아래 '밝기 이진화 우선' 비교에 쓰인다
            fin[0] = scores[0] * inside_ok(cands[0]) ** 2
        scores = fin
    # 펼친 책: 제본 그늘이나 밝은 책상 때문에 한 쪽만 잡히곤 한다. 가장 나은 후보를 옆으로 늘린 사각형이
    # 경계에 훨씬 잘 맞으면(같은 계산의 점수가 1.15배 넘게) 그것을 후보로 넣는다. 한 장짜리 종이는 늘리면 책상이 들어가 점수가 깎인다
    if scores and max(scores) >= 0.25:
        ext = _spread_sweep(cands[int(np.argmax(scores))], sw, sh)
        if len(ext):
            es = np.zeros(len(ext))
            for s0 in range(0, len(ext), 256):
                sl = slice(s0, s0 + 256)
                es[sl] = np.maximum(_quad_scores(ext[sl], gx, gy, L, sw, sh), _quad_scores(ext[sl], gxP, gyP, P, sw, sh))
            top_e = np.argsort(-es)[:6]
            fe = [es[i] * (inside_ok(ext[i]) ** 2 * _border_side_factor(ext[i], gx, gy, L, sw, sh) if inside_ok is not None else 1.0)
                  for i in top_e]
            j = int(np.argmax(fe))
            if fe[j] > 1.15 * max(scores):
                cands.append(ext[top_e[j]].astype(np.float32))
                scores = list(scores) + [float(fe[j])]
                rep.append(len(cands) - 1)
                raw[len(cands) - 1] = float(es[top_e[j]])
    global _QUAD_DEBUG
    _QUAD_DEBUG = dict(cands=cands, scores=scores, raw=[raw[rep[i]] for i in range(len(cands))], bi=-1, k=k, n_old=n_old)
    if not scores or max(scores) < 0.25:
        return None
    bi = int(np.argmax(scores))
    best = cands[bi]
    # 밝기 이진화(예전 방식)가 거의 같은 점수면 그것을 쓴다 — 잘 되던 사진에서 결과가 흔들리지 않게
    if otsu_q is not None and scores[0] >= 0.9 * max(scores):
        best, bi = otsu_q, 0
    _QUAD_DEBUG["bi"] = bi
    # 꼭짓점은 언제나 왼쪽 위부터 시계 방향으로(1057: 거꾸로 도는 후보가 이기면 쪽이 거울에 비친 듯 뒤집혀 펴졌다)
    c_ = best.mean(0)
    best = best[np.argsort(np.arctan2(best[:, 1] - c_[1], best[:, 0] - c_[0]))]
    best = np.roll(best, -int(np.argmin(best.sum(1))), axis=0)
    if not refine:  # 카메라 미리보기: 빠르게(작은 그림 좌표 그대로)
        return best.astype(np.float32) / k
    return _refine_quad(img, best.astype(np.float32) / k, use_paperness=bi >= n_old)


def _border_side_factor(q, gx, gy, L, sw, sh):
    """사진 가장자리에 걸친 변(종이가 화면을 넘쳤다고 보고 점수를 거저 받는 변)이 진짜인지 본다.
    그 변 바로 안쪽에 나란히, 변 길이 대부분에 걸친 또렷한 종이 경계(안쪽이 밝은 계단)가 있으면 종이는 화면 안에서
    끝난 것이다 → 이 사각형은 책상까지 잡은 것이니 깎는다(1 또는 0.45). 밝은 회색 책상 위 책장에서 오른쪽 책상을
    종이로 붙여 잡았다(교과서 예시)."""
    q = np.asarray(q, np.float64)
    ctr = q.mean(0)
    ts = np.linspace(0.1, 0.9, 40)
    for i in range(4):
        a, b = q[i], q[(i + 1) % 4]
        d = b - a
        ln = float(np.hypot(*d))
        if ln < 20:
            continue
        pts = a[None] + ts[:, None] * d[None]
        on = (pts[:, 0] > 2) & (pts[:, 0] < sw - 3) & (pts[:, 1] > 2) & (pts[:, 1] < sh - 3)
        if on.mean() >= 0.5:
            continue  # 사진 안의 변 — 보통의 점수 매기기로 충분
        nrm = np.array([-d[1], d[0]]) / ln
        if (ctr - a) @ nrm < 0:
            nrm = -nrm  # 안쪽
        reach = 0.3 * abs(float((ctr - a) @ nrm)) * 2   # 마주 보는 변까지 거리의 30%
        for off in np.arange(6.0, max(8.0, reach), 2.0):
            p = pts + off * nrm
            ok = (p[:, 0] >= 8) & (p[:, 0] < sw - 8) & (p[:, 1] >= 8) & (p[:, 1] < sh - 8)
            if ok.mean() < 0.7:
                continue
            p = p[ok]
            gmax = np.zeros(len(p))
            for o in (-2.0, -1.0, 0.0, 1.0, 2.0):
                xx = np.round(p[:, 0] + o * nrm[0]).astype(int)
                yy = np.round(p[:, 1] + o * nrm[1]).astype(int)
                gmax = np.maximum(gmax, gx[yy, xx] * nrm[0] + gy[yy, xx] * nrm[1])
            xi = np.round(p[:, 0] + 6 * nrm[0]).astype(int); yi = np.round(p[:, 1] + 6 * nrm[1]).astype(int)
            xo = np.round(p[:, 0] - 6 * nrm[0]).astype(int); yo = np.round(p[:, 1] - 6 * nrm[1]).astype(int)
            inb = (xi >= 0) & (xi < sw) & (yi >= 0) & (yi < sh) & (xo >= 0) & (xo < sw) & (yo >= 0) & (yo < sh)
            step = np.zeros(len(p), bool)
            step[inb] = L[yi[inb], xi[inb]].astype(int) - L[yo[inb], xo[inb]].astype(int) > 12
            if float(((gmax > 6) & step).mean()) >= 0.75:
                return 0.45
    return 1.0


def _paper_inside_fn(P, sw, sh):
    """사각형 안쪽 가운데 '가운데 종이와 비슷한' 곳의 비율을 재는 함수(글자는 메운 그림으로). 근거가 없으면 None."""
    cy0, cy1, cx0, cx1 = int(sh * 0.35), int(sh * 0.65), int(sw * 0.35), int(sw * 0.65)
    Pc = cv2.morphologyEx(P, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    ref = float(np.percentile(Pc[cy0:cy1, cx0:cx1], 60))
    if ref < 60:
        return None
    pl = (Pc > ref - max(18.0, 0.12 * ref)).astype(np.uint8)
    # 바깥 검사: 종이 테두리라면 변 바로 바깥은 종이가 아니어야 한다(책상). 종이 안의 글자 줄·인쇄된 선을 변으로
    # 잘못 잡은 사각형은 그 변 바깥이 여전히 종이라 걸러진다. 흰 책상처럼 사진 대부분이 '종이 같음'이면 쓰지 않는다
    use_out = float(pl.mean()) < 0.6
    ts = np.linspace(0.1, 0.9, 40)
    offs = np.array([5.0, 9.0, 13.0])

    def outside_factor(q):
        q = np.asarray(q, np.float64)
        ctr = q.mean(0)
        worst = 0.0
        for i in range(4):
            a, b = q[i], q[(i + 1) % 4]
            d = b - a
            L = np.hypot(*d)
            if L < 1:
                continue
            nrm = np.array([-d[1], d[0]]) / L
            if (ctr - a) @ nrm > 0:
                nrm = -nrm  # 바깥쪽
            p = a[None, None] + ts[:, None, None] * d[None, None] + offs[None, :, None] * nrm[None, None]
            x, y = np.round(p[..., 0].copy()).astype(int), np.round(p[..., 1].copy()).astype(int)
            ok = (x >= 0) & (x < sw) & (y >= 0) & (y < sh)
            if ok.mean() < 0.5:
                continue  # 사진 밖 — 종이가 화면을 넘친 변
            worst = max(worst, float(pl[y[ok], x[ok]].mean()))
        return 1.0 - min(0.8, max(0.0, (worst - 0.35) / 0.5))

    def f(q):
        m = np.zeros((sh, sw), np.uint8)
        cv2.fillConvexPoly(m, np.round(q).astype(np.int32), 1)
        a = int(m.sum())
        r = float((pl & m).sum()) / a if a else 0.0
        if use_out:
            r *= math.sqrt(outside_factor(q))  # f()²으로 쓰이므로 바깥 몫은 한 번만 곱해지게
        return r
    return f


def _ransac_quad(mask, iters=200, tol=2.5):
    """덩어리 윤곽에서 네 변을 '가장 많은 윤곽점이 올라앉은 직선'으로 찾는다(RANSAC).
    반사광·옆 물건이 덩어리에 붙어 튀어나와도, 종이의 길고 곧은 변이 이긴다."""
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea).reshape(-1, 2).astype(np.float64)
    n = len(c)
    if n < 80:
        return None
    # 윤곽점마다 접선 방향(앞뒤 6점)
    t = c[(np.arange(n) + 6) % n] - c[(np.arange(n) - 6) % n]
    ang = np.degrees(np.arctan2(t[:, 1], t[:, 0])) % 180
    (_, _), (_, _), ra = cv2.minAreaRect(c.astype(np.float32))
    base = ra % 90
    rel = (ang - base) % 180
    horiz = (rel < 25) | (rel > 155)
    vert = np.abs(rel - 90) < 25
    ctr = c.mean(0)
    rng = np.random.default_rng(7)
    lines = []
    for sel_dir, side_fn in ((horiz, lambda p: p[:, 1] < ctr[1]), (vert, lambda p: p[:, 0] > ctr[0]),
                             (horiz, lambda p: p[:, 1] >= ctr[1]), (vert, lambda p: p[:, 0] <= ctr[0])):
        pts = c[sel_dir]
        pts = pts[side_fn(pts)]
        if len(pts) < 20:
            return None
        best, bi = None, 0
        for _ in range(iters):
            a, b = pts[rng.integers(len(pts))], pts[rng.integers(len(pts))]
            d = b - a
            L = np.hypot(*d)
            if L < 10:
                continue
            nrm = np.array([-d[1], d[0]]) / L
            inl = np.abs((pts - a) @ nrm) < tol
            if inl.sum() > bi:
                bi, best = int(inl.sum()), inl
        if best is None or bi < 15:
            return None
        vx, vy, x0, y0 = cv2.fitLine(pts[best].astype(np.float32), cv2.DIST_L2, 0, 0.01, 0.01).ravel()
        lines.append((np.array([x0, y0]), np.array([vx, vy])))
    # 순서: 위, 오른쪽, 아래, 왼쪽 → 꼭짓점 TL(왼∩위), TR(위∩오른), BR, BL
    try:
        q = np.array([_intersect(lines[3], lines[0]), _intersect(lines[0], lines[1]),
                      _intersect(lines[1], lines[2]), _intersect(lines[2], lines[3])], np.float32)
    except Exception:
        return None
    return q if np.all(np.isfinite(q)) else None


def _paperness(lab):
    """종이다움(0..255): 밝을수록, 색이 없을수록 크다. 흰 종이와 연한 색 책상(하늘색·베이지)을 가른다."""
    L = lab[..., 0].astype(np.float32)
    ch = np.hypot(lab[..., 1].astype(np.float32) - 128, lab[..., 2].astype(np.float32) - 128)
    return cv2.GaussianBlur(np.clip(L - 3.0 * ch, 0, 255), (0, 0), 2).astype(np.uint8)


def _center_blob(P, sw, sh):
    """가운데 둘레(종이가 있을 법한 곳)의 종이다움을 기준으로, 그와 비슷한(글자는 메워서) 이어진 덩어리."""
    cy0, cy1, cx0, cx1 = int(sh * 0.35), int(sh * 0.65), int(sw * 0.35), int(sw * 0.65)
    ref = float(np.percentile(P[cy0:cy1, cx0:cx1], 75))
    if ref < 80:
        return None
    m = (P > ref - max(18.0, 0.12 * ref)).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))  # 글자 메우기
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))    # 가는 다리(반사·옷) 끊기
    n, cc, st, cen = cv2.connectedComponentsWithStats(m, 4)
    if n < 2:
        return None
    # 가운데 칸에 가장 많이 걸친 덩어리
    win = cc[cy0:cy1, cx0:cx1]
    ids, cnt = np.unique(win[win > 0], return_counts=True)
    if not len(ids):
        return None
    j = int(ids[cnt.argmax()])
    if st[j, cv2.CC_STAT_AREA] < 0.06 * sw * sh:
        return None
    return (cc == j).astype(np.uint8) * 255


def _spread_sweep(q, sw, sh):
    """펼친 책인데 한 쪽만 잡혔을 때를 위한 후보들: 잡힌 쪽(세로로 긴 사각형)의 위·아래 변을 옆으로 쪽 폭의 0.75~1.3배만큼
    늘린 사각형. 바깥 두 꼭짓점은 위아래로 조금씩 흔들어 본다(펼친 책은 두 쪽의 윗변이 한 직선이 아니다)."""
    q = np.asarray(q, np.float64)
    TL, TR, BR, BL = q
    wt, wb = TR - TL, BR - BL
    w = 0.5 * (np.linalg.norm(wt) + np.linalg.norm(wb))
    h = 0.5 * (np.linalg.norm(BL - TL) + np.linalg.norm(BR - TR))
    if w < 1 or not 1.1 < h / w < 1.8:
        return np.zeros((0, 4, 2))
    out = []
    dys = np.arange(-0.03, 0.031, 0.01) * h
    for s in np.arange(0.75, 1.31, 0.01):
        for dt in dys:
            for db in dys:
                o = np.array([0.0, dt]), np.array([0.0, db])
                out.append([TL, TR + s * wt + o[0], BR + s * wb + o[1], BL])   # 오른쪽으로
                out.append([TL - s * wt + o[0], TR, BR, BL - s * wb + o[1]])   # 왼쪽으로
    out = np.array(out)
    m = 0.02 * max(sw, sh)
    ok = (out[..., 0].min(1) >= -m) & (out[..., 0].max(1) <= sw - 1 + m) & (out[..., 1].min(1) >= -m) & (out[..., 1].max(1) <= sh - 1 + m)
    return out[ok]


def _mask_quad(th, min_frac=0.2):
    th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, np.ones((21, 21), np.uint8))
    th = cv2.morphologyEx(th, cv2.MORPH_OPEN, np.ones((11, 11), np.uint8))
    cnts, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea)
    if cv2.contourArea(c) < min_frac * th.size:
        return None
    hull = cv2.convexHull(c)
    peri = cv2.arcLength(hull, True)
    quad = None
    for eps in (0.01, 0.02, 0.03, 0.05):
        ap = cv2.approxPolyDP(hull, eps * peri, True)
        if len(ap) == 4:
            quad = _order_quad(ap.reshape(4, 2))
            break
    if quad is None:
        return None
    # 각 변을 윤곽 점들로 다시 직선 적합해서 꼭짓점을 부화소 정밀도로 구한다
    pts = c.reshape(-1, 2).astype(np.float32)
    lines = []
    for i in range(4):
        a, b = quad[i], quad[(i + 1) % 4]
        d = b - a
        n = float(np.linalg.norm(d))
        d = d / n
        rel = pts - a
        t = rel @ d
        dist = np.abs(rel[:, 0] * d[1] - rel[:, 1] * d[0])
        sel = pts[(t > 0.08 * n) & (t < 0.92 * n) & (dist < 6)]
        if len(sel) >= 20:
            vx, vy, x0, y0 = cv2.fitLine(sel, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
            lines.append((np.array([x0, y0]), np.array([vx, vy])))
        else:
            lines.append((a, d))
    return np.array([_intersect(lines[i - 1], lines[i]) for i in range(4)], np.float32)


def _line_quads(edges, sw, sh, per_side=6, chan=None):
    """허프 변환으로 찾은 긴 직선 가운데 위·아래·왼쪽·오른쪽 후보를 몇 개씩 골라 네 변의 조합을 만든다.
    chan(그 경계를 찾은 밝기/종이다움 그림)을 주면, 양쪽 밝기가 같은 직선(종이 안의 글자 줄·인쇄된 선)은 뺀다
    — 긴 글자 줄이 '가장 긴 직선' 자리를 차지해 진짜 종이 테두리가 후보에서 빠지곤 했다."""
    segs = cv2.HoughLinesP(edges, 1, np.pi / 360, threshold=50, minLineLength=int(0.2 * min(sw, sh)), maxLineGap=25)
    if segs is None:
        return []
    side = {"t": [], "b": [], "l": [], "r": []}
    tt = np.linspace(0.05, 0.95, 24)
    for x1, y1, x2, y2 in segs.reshape(-1, 4).astype(np.float32):
        dx, dy = x2 - x1, y2 - y1
        ln = math.hypot(dx, dy)
        ang = abs(math.degrees(math.atan2(dy, dx))) % 180
        p, d = np.array([x1, y1]), np.array([dx, dy]) / ln
        if chan is not None:
            nv = np.array([-d[1], d[0]])
            pts = p[None] + (tt * ln)[:, None] * d[None]
            sa = pts + 6 * nv
            sb = pts - 6 * nv
            ia = np.clip(np.round(sa).astype(int), 0, [sw - 1, sh - 1])
            ib = np.clip(np.round(sb).astype(int), 0, [sw - 1, sh - 1])
            diff = np.abs(chan[ia[:, 1], ia[:, 0]].astype(np.float32) - chan[ib[:, 1], ib[:, 0]].astype(np.float32))
            if float(np.median(diff)) < 5:
                continue
        if ang < 30 or ang > 150:
            side["t" if (y1 + y2) / 2 < sh / 2 else "b"].append((ln, p, d))
        elif 60 < ang < 120:
            side["l" if (x1 + x2) / 2 < sw / 2 else "r"].append((ln, p, d))
    # 같은 직선의 조각은 하나로: 길이순으로 고르되 서로 가까운 것은 건너뛴다
    pick = {}
    for k_, arr in side.items():
        arr.sort(key=lambda t: -t[0])
        chosen = []
        for ln, p, d in arr:
            c = p + d * ln / 2
            if all(abs((c - q[1]) @ np.array([-q[2][1], q[2][0]])) > 8 for q in chosen):
                chosen.append((ln, p, d))
            if len(chosen) >= per_side:
                break
        pick[k_] = chosen
    if not all(pick.values()):
        return []
    out = []
    for t in pick["t"]:
        for r in pick["r"]:
            for b in pick["b"]:
                for l_ in pick["l"]:
                    L4 = [(t[1], t[2]), (r[1], r[2]), (b[1], b[2]), (l_[1], l_[2])]
                    try:
                        q = np.array([_intersect(L4[i - 1], L4[i]) for i in range(4)], np.float32)
                    except Exception:
                        continue
                    if np.all(np.isfinite(q)):
                        out.append(q)  # 순서: TL(=왼쪽∩위), TR, BR, BL
    return out


def _quad_scores(qs, gx, gy, L, sw, sh, n=50):
    """_quad_score를 여러 사각형에 한꺼번에(배열 계산). 결과는 같다. qs: (Q,4,2)"""
    qs = np.asarray(qs, np.float64).reshape(-1, 4, 2)
    Q = len(qs)
    if Q == 0:
        return np.zeros(0)
    nxt = np.roll(qs, -1, axis=1)
    prv = np.roll(qs, 1, axis=1)
    e1 = qs - prv
    e2 = nxt - qs
    cr = e1[..., 0] * e2[..., 1] - e1[..., 1] * e2[..., 0]
    convex = np.all(cr > 0, 1) | np.all(cr < 0, 1)
    x, y = qs[..., 0], qs[..., 1]
    area = 0.5 * np.abs((x * np.roll(y, -1, 1) - y * np.roll(x, -1, 1)).sum(1)) / (sw * sh)
    u, v = prv - qs, nxt - qs
    cosang = (u * v).sum(-1) / (np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1) + 1e-6)
    okang = np.all(np.abs(cosang) <= 0.5, 1)
    inb = ~(np.any(x < -0.05 * sw, 1) | np.any(x > 1.05 * sw, 1) | np.any(y < -0.05 * sh, 1) | np.any(y > 1.05 * sh, 1))
    valid = convex & (area >= 0.06) & (area <= 1.02) & okang & inb
    ctr = qs.mean(1)
    a, b = qs, nxt                                                   # (Q,4,2) 변 i: a→b
    dvec = b - a
    d = dvec / (np.linalg.norm(dvec, axis=-1, keepdims=True) + 1e-6)
    nrm = np.stack([-d[..., 1].copy(), d[..., 0]], -1)
    flip = ((ctr[:, None] - a) * nrm).sum(-1) < 0
    nrm = np.where(flip[..., None], -nrm, nrm)
    ts = np.linspace(0.05, 0.95, n, dtype=np.float32).astype(np.float64)
    pts = a[:, :, None] + ts[None, None, :, None] * dvec[:, :, None]  # (Q,4,n,2)
    px, py = pts[..., 0], pts[..., 1]
    inside = (px > 2) & (px < sw - 3) & (py > 2) & (py < sh - 3)
    nin = inside.sum(-1)
    border_side = inside.mean(-1) < 0.5
    offs = np.arange(-2, 3, dtype=np.float64)
    nx, ny = nrm[..., 0][:, :, None, None], nrm[..., 1][:, :, None, None]
    xx = np.round(px[..., None] + offs * nx).astype(np.int64)
    yy = np.round(py[..., None] + offs * ny).astype(np.int64)
    okp = (xx >= 0) & (xx < sw) & (yy >= 0) & (yy < sh)
    xc, yc = np.clip(xx, 0, sw - 1), np.clip(yy, 0, sh - 1)
    g = gx[yc, xc] * nx + gy[yc, xc] * ny
    # 안쪽이 밝아지는 경계(+)가 바탕이고, 안쪽이 더 어두운 경계(−)도 센다 — 제본 쪽으로 휘어 그늘진 책장은 종이가
    # 책상보다 어둡다(교과서 예시: 왼쪽 변을 못 잡아 종이 안쪽 그늘 끝을 변으로 골랐다). 그런 점은 아래 val에서 반만 친다
    best = np.maximum(np.abs(np.where(okp, g, 0.0)).max(-1), 0.0)
    strong = best > 6.0
    n0, n1 = nrm[..., 0][:, :, None], nrm[..., 1][:, :, None]
    xi = np.round(px + 6 * n0).astype(np.int64); yi = np.round(py + 6 * n1).astype(np.int64)
    xo = np.round(px - 6 * n0).astype(np.int64); yo = np.round(py - 6 * n1).astype(np.int64)
    both = (xo >= 0) & (xo < sw) & (yo >= 0) & (yo < sh) & (xi >= 0) & (xi < sw) & (yi >= 0) & (yi < sh)
    Li = L[np.clip(yi, 0, sh - 1), np.clip(xi, 0, sw - 1)].astype(np.int64)
    Lo = L[np.clip(yo, 0, sh - 1), np.clip(xo, 0, sw - 1)].astype(np.int64)
    val = np.where(both, np.where(Li - Lo > 3, 1.0, 0.5), 1.0)
    hit = (val * strong * inside).sum(-1)
    sup = np.where(border_side, 0.5, hit / np.maximum(1, nin))
    nb = border_side.sum(1)
    score = (0.5 * sup.min(1) + 0.5 * sup.mean(1)) * np.sqrt(np.clip(area, 0, None))
    score = np.where(valid & (nb < 3), score, 0.0)
    return score


def _quad_score(q, gx, gy, L, sw, sh, n=50):
    """네 변이 '안쪽이 밝은 경계'를 따라가는 비율(가장 약한 변 쪽에 무게) × 넓이 비율의 제곱근. 모양이 이상하면 0."""
    q = np.asarray(q, np.float32)
    if not cv2.isContourConvex(q.reshape(-1, 1, 2).astype(np.float32)):
        return 0.0
    area = cv2.contourArea(q) / (sw * sh)
    if area < 0.06 or area > 1.02:  # 멀리서 찍어 종이가 작게 나온 사진도(넓이 6%부터)
        return 0.0
    for i in range(4):
        a, b, c = q[i - 1], q[i], q[(i + 1) % 4]
        u, v = a - b, c - b
        cosang = float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-6))
        if abs(cosang) > 0.5:  # 꼭짓점 각이 60~120도를 벗어남
            return 0.0
    # 화면 밖으로 크게 나간 꼭짓점
    if np.any(q[:, 0] < -0.05 * sw) or np.any(q[:, 0] > 1.05 * sw) or np.any(q[:, 1] < -0.05 * sh) or np.any(q[:, 1] > 1.05 * sh):
        return 0.0
    ctr = q.mean(0)
    sup, border = [], 0
    for i in range(4):
        a, b = q[i], q[(i + 1) % 4]
        d = (b - a) / (np.linalg.norm(b - a) + 1e-6)
        nrm = np.array([-d[1], d[0]], np.float32)
        if (ctr - a) @ nrm < 0:
            nrm = -nrm
        ts = np.linspace(0.05, 0.95, n, dtype=np.float32)
        pts = a[None] + ts[:, None] * (b - a)[None]
        inside = (pts[:, 0] > 2) & (pts[:, 0] < sw - 3) & (pts[:, 1] > 2) & (pts[:, 1] < sh - 3)
        if inside.mean() < 0.5:  # 변이 사진 가장자리에 걸침(용지가 화면을 넘침) — 경계 대신 화면 끝으로 본다
            sup.append(0.5)
            border += 1
            continue
        # (한 점씩 돌던 것을 배열로 한꺼번에 — 결과는 같다)
        P_ = pts[inside].astype(np.float64)
        offs = np.arange(-2, 3, dtype=np.float64)
        xx = np.round(P_[:, 0:1] + offs[None] * nrm[0]).astype(np.int64)
        yy = np.round(P_[:, 1:2] + offs[None] * nrm[1]).astype(np.int64)
        okp = (xx >= 0) & (xx < sw) & (yy >= 0) & (yy < sh)
        xc, yc = np.clip(xx, 0, sw - 1), np.clip(yy, 0, sh - 1)
        g = gx[yc, xc] * nrm[0] + gy[yc, xc] * nrm[1]  # 안쪽으로 밝아지면 +
        best = np.abs(np.where(okp, g, 0.0)).max(1)   # 그늘진 책장처럼 안쪽이 어두운 경계도(_quad_scores와 같게)
        strong = best > 6.0
        # 선(양쪽 밝기가 같음)이 아니라 경계(안쪽이 더 밝음)인지: 몇 픽셀 안팎의 밝기를 견준다
        xi = np.round(P_[:, 0] + 6 * nrm[0]).astype(np.int64)
        yi = np.round(P_[:, 1] + 6 * nrm[1]).astype(np.int64)
        xo = np.round(P_[:, 0] - 6 * nrm[0]).astype(np.int64)
        yo = np.round(P_[:, 1] - 6 * nrm[1]).astype(np.int64)
        both = (xo >= 0) & (xo < sw) & (yo >= 0) & (yo < sh) & (xi >= 0) & (xi < sw) & (yi >= 0) & (yi < sh)
        Li = L[np.clip(yi, 0, sh - 1), np.clip(xi, 0, sw - 1)].astype(np.int64)
        Lo = L[np.clip(yo, 0, sh - 1), np.clip(xo, 0, sw - 1)].astype(np.int64)
        val = np.where(both, np.where(Li - Lo > 3, 1.0, 0.5), 1.0)  # 밝기 차가 없으면 인쇄된 선일 수도 있어 반만
        hit = float((val * strong).sum())
        sup.append(hit / max(1, inside.sum()))
    if border >= 3:  # 사진 테두리 자체 — 용지를 찾은 것이 아니다
        return 0.0
    sup = np.array(sup)
    return float((0.5 * sup.min() + 0.5 * sup.mean()) * math.sqrt(area))


def _refine_quad(img, quad, use_paperness=False):
    """원본 해상도에서 각 변에 수직인 밝기 단면을 떠 '어두움→밝음' 경계를 찾아 직선을 다시 맞춘다.
    use_paperness: 밝기 대신 '종이다움'(밝고 색 없음)으로(연한 색 책상 위의 종이)."""
    if use_paperness:
        gray = cv2.GaussianBlur(_paperness(cv2.cvtColor(img, cv2.COLOR_BGR2LAB)).astype(np.float32), (0, 0), 1.5)
    else:
        gray = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (0, 0), 1.5).astype(np.float32)
    ctr = quad.mean(0)
    R = max(12, int(0.012 * max(img.shape[:2])))
    ts = np.arange(-R, R + 1, dtype=np.float32)
    lines = []
    for i in range(4):
        a, b = quad[i], quad[(i + 1) % 4]
        d = (b - a) / np.linalg.norm(b - a)
        nrm = np.array([-d[1], d[0]], np.float32)
        if (ctr - a) @ nrm < 0:
            nrm = -nrm  # 안쪽을 향하게
        base = a[None] + np.linspace(0.08, 0.92, 60, dtype=np.float32)[:, None] * (b - a)[None]
        gx = base[:, None, 0] + ts[None] * nrm[0]
        gy = base[:, None, 1] + ts[None] * nrm[1]
        prof = cv2.remap(gray, gx, gy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        g = prof[:, 2:] - prof[:, :-2]
        j = g.argmax(1)
        ok = g[np.arange(len(j)), j] > 12
        pts = (base + (ts[j + 1])[:, None] * nrm[None])[ok]
        if len(pts) >= 15:
            vx, vy, x0, y0 = cv2.fitLine(pts.astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
            lines.append((np.array([x0, y0]), np.array([vx, vy])))
        else:
            lines.append((a, d))
    return np.array([_intersect(lines[i - 1], lines[i]) for i in range(4)], np.float32)


def true_aspect(quad, shape, f=None):
    """찍힌 사각형의 실제 세로/가로 비율(Zhang·He의 화이트보드 방법). 사진 가운데를 광축으로 본다.
    f(px)가 없으면 사각형에서 어림하고, 믿을 만하지 않으면 None."""
    try:
        h, w = shape[:2]
        c = np.array(PRINCIPAL if PRINCIPAL is not None else (w / 2.0, h / 2.0))   # 잘라 낸 원본이면 원래 사진의 가운데
        tl, tr, br, bl = [np.r_[np.asarray(p, np.float64) - c, 1.0] for p in quad]
        m1, m2, m3, m4 = tl, tr, bl, br
        k2 = np.dot(np.cross(m1, m4), m3) / np.dot(np.cross(m2, m4), m3)
        k3 = np.dot(np.cross(m1, m4), m2) / np.dot(np.cross(m3, m4), m2)
        n2 = k2 * m2 - m1
        n3 = k3 * m3 - m1
        L = max(h, w)
        if f is None or not (0.3 * L < f < 5 * L):
            if abs(n2[2] * n3[2]) < 1e-9:
                return None  # 거의 정면: 비율은 변 길이 평균으로 충분
            f2 = -(n2[0] * n3[0] + n2[1] * n3[1]) / (n2[2] * n3[2])
            if not (f2 > (0.4 * L) ** 2 and f2 < (3.0 * L) ** 2):
                return None
            f = math.sqrt(f2)
        wv = (n2[0] ** 2 + n2[1] ** 2) / f ** 2 + n2[2] ** 2
        hv = (n3[0] ** 2 + n3[1] ** 2) / f ** 2 + n3[2] ** 2
        if wv <= 0 or hv <= 0:
            return None
        r = math.sqrt(hv / wv)
        return r if 0.2 < r < 5 else None
    except Exception:
        return None


def rectify(img, quad, max_side=2400):
    """네 꼭짓점을 직사각형으로 편다. A4 비율에 가까우면 A4로 맞춘다."""
    tl, tr, br, bl = quad
    wA = (np.linalg.norm(tr - tl) + np.linalg.norm(br - bl)) / 2
    hA = (np.linalg.norm(bl - tl) + np.linalg.norm(br - tr)) / 2
    ratio, page_mm = hA / wA, None
    r3 = true_aspect(quad, img.shape, FOCAL_HINT)  # 비스듬히 찍으면 변 길이 평균은 비율이 틀린다 → 카메라 모형으로
    if r3 is not None:
        ratio = r3
    if abs(ratio / math.sqrt(2) - 1) < 0.08:
        ratio, page_mm = math.sqrt(2), (210.0, 297.0)
    elif abs(ratio * math.sqrt(2) - 1) < 0.08:
        ratio, page_mm = 1 / math.sqrt(2), (297.0, 210.0)
    W = wA
    if max(W, W * ratio) > max_side:
        W = max_side / max(1.0, ratio)
    W, H = int(round(W)), int(round(W * ratio))
    M = cv2.getPerspectiveTransform(np.float32([tl, tr, br, bl]), np.float32([[0, 0], [W, 0], [W, H], [0, H]]))
    shrink = W < wA * 0.9
    return cv2.warpPerspective(img, M, (W, H), flags=cv2.INTER_AREA if shrink else cv2.INTER_CUBIC,
                               borderMode=cv2.BORDER_REPLICATE), page_mm


# ── 내용으로 펴기: 용지 테두리가 사진 밖으로 나갔거나 잘못 잡혔을 때 ─────────────────────────────
# 글자 줄과 인쇄된 긴 선(상자 테두리, 단 나눔 선)은 원래 가로·세로이므로, 사진에서 그것들이 모이는 점(소실점)
# 두 개를 찾으면 원근과 기울기를 되돌릴 수 있다. 용지 네 꼭짓점이 없어도 된다.
def _column(P):
    """한 단의 줄 끝 점들 [(x, y, 줄 높이)]에서 단의 끝이 아닌 것을 뺀다: 앞에 딱지(질문의 Q·A)가 붙은 줄, 들여쓴 줄(1061).
    그대로 이으면 세로선이 딱지마다 한 글자씩 튀어, 펴기가 멀쩡한 단을 기울였다. 단의 끝은 느린 곡선 하나 위에 있다"""
    if len(P) < 6:
        return P
    A = np.array(P, np.float64)
    y = (A[:, 1] - A[0, 1]) / max(1.0, A[-1, 1] - A[0, 1]) * 2 - 1
    best = None
    B = np.vander(y, 3)
    for s in range(0, len(A)):                                    # 어느 줄이 진짜인지 모르니 이웃한 여럿을 돌아가며 믿어 본다
        w = np.exp(-0.5 * ((A[:, 0] - A[s, 0]) / 6) ** 2)
        for _ in range(6):
            q = np.linalg.lstsq(np.vstack([B * w[:, None], np.diag([0.6, 0.15, 0.0])]), np.r_[A[:, 0] * w, 0, 0, 0], rcond=None)[0]
            e = np.abs(B @ q - A[:, 0])
            w = 1 / (1 + (e / 2.0) ** 2)
        n = float(w.sum())
        if best is None or n > best[0]:
            best = n, e
    ok = best[1] < 5
    return [p for p, k in zip(P, ok) if k] if ok.mean() > 0.5 else []


def _ink_segments(img, side=1200, tracks=False, short=False):
    """글자 줄·긴 선의 방향 조각. 돌려주는 값: (조각 배열 [x1,y1,x2,y2,무게,직선인가] (원본 좌표), 잉크 그림, 축소 비율).
    short=True면 짧거나 기운 줄도 받는다(글이 적은 휜 쪽). tracks=True면 대신 (가로 줄 점 목록들, 세로 선 점 목록들)을 돌려준다 — 휜 종이 펴기(dewarp)에 쓴다."""
    h, w = img.shape[:2]
    k = min(1.0, side / max(h, w))
    g = cv2.cvtColor(cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else img, cv2.COLOR_BGR2GRAY)
    sh, sw = g.shape
    # 바탕(종이·그늘)을 크게 닫아서 구하고, 그보다 어두운 곳을 잉크로 본다
    bg = cv2.morphologyEx(g, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    dark = cv2.subtract(bg, g)
    ink = (dark > max(18, int(np.percentile(dark, 99) * 0.25))).astype(np.uint8)
    # 종이 위인지: 바탕 밝기가 종이 밝기에 가까운 곳만(바닥 무늬·책상 모서리 같은 선을 빼려고)
    paper = float(np.percentile(bg, 95))
    on_paper = cv2.erode((bg > 0.8 * paper).astype(np.uint8), np.ones((9, 9), np.uint8))

    def paper_frac(x1, y1, x2, y2):
        t = np.linspace(0, 1, 9)
        xs = np.clip((x1 + t * (x2 - x1)).astype(int), 0, sw - 1)
        ys = np.clip((y1 + t * (y2 - y1)).astype(int), 0, sh - 1)
        return on_paper[ys, xs].mean()

    solid = cv2.dilate((bg < 0.75 * paper).astype(np.uint8), np.ones((9, 9), np.uint8)) if tracks else None
    segs = []
    htr, vtr = [], []
    ends_l, ends_r = [], []
    # 1) 긴 직선(상자·표·단 나눔 선)
    hl = cv2.HoughLinesP(ink * 255, 1, np.pi / 360, threshold=60, minLineLength=int(0.07 * max(sh, sw)), maxLineGap=3)
    if hl is not None:
        for x1, y1, x2, y2 in hl.reshape(-1, 4).astype(np.float32):
            if paper_frac(x1, y1, x2, y2) >= 0.7:
                segs.append((x1, y1, x2, y2, math.hypot(x2 - x1, y2 - y1), 1.0))  # 끝 열: 1=인쇄된 직선, 0=글자 줄
                if tracks:
                    a = abs(math.degrees(math.atan2(y2 - y1, x2 - x1))) % 180
                    t_ = np.linspace(0, 1, 6)[:, None]
                    pts_ = np.array([x1, y1]) + t_ * np.array([x2 - x1, y2 - y1])
                    if a < 15 or a > 165:
                        htr.append(pts_ / k)
                    elif 75 < a < 105:
                        vtr.append(pts_ / k)
    # 2) 글자 줄: 가로로 이어 붙인 덩어리의 긴 축
    xh = max(3, int(0.006 * max(sh, sw)))  # 대략 글자 사이 틈
    blob = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (3 * xh, 1)))
    blob = cv2.morphologyEx(blob, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(blob, 8)
    for i in range(1, n):
        x, y, bw, bh, area = st[i]
        if bw < 0.05 * sw or bh > 0.05 * max(sh, sw) or bw < (2.5 if short else 6) * bh:
            continue
        ys, xs = np.nonzero(lab[y:y + bh, x:x + bw] == i)
        if len(xs) < 50:
            continue
        pts = np.stack([xs + x, ys + y], 1).astype(np.float32)
        vx, vy, x0, y0 = cv2.fitLine(pts, cv2.DIST_L2, 0, 0.01, 0.01).ravel()
        t = (pts - [x0, y0]) @ np.array([vx, vy], np.float32)
        if paper_frac(x0 + t.min() * vx, y0 + t.min() * vy, x0 + t.max() * vx, y0 + t.max() * vy) < 0.7:
            continue
        if short and float(np.ptp(t)) < 3.5 * float(np.ptp(np.percentile((pts - [x0, y0]) @ np.array([-vy, vx], np.float32), (4, 96)))):
            continue
        if tracks:
            # 줄을 짧은 토막으로 나눠 토막마다 가운데 높이(휘어짐을 따라가게)
            cwid = max(10, int(0.02 * sw))
            xs_, ys_ = xs + x, ys + y
            # 진하게 칠한 딱지·막대 안의 점은 글자가 아니다(인쇄 망점): 줄에 붙어 있으면 그 자리만 줄 높이가 튀어, 펼 때 딱지가 비스듬히 늘어났다(1060)
            fine = solid[ys_, xs_] == 0
            if fine.sum() < 50:
                continue
            xs_, ys_ = xs_[fine], ys_[fine]
            tp = []
            for c0 in range(int(xs_.min()), int(xs_.max()) + 1, cwid):
                sel = (xs_ >= c0) & (xs_ < c0 + cwid)
                if sel.sum() >= 8:
                    tp.append((c0 + cwid / 2, float(np.median(ys_[sel]))))
            if len(tp) >= 3:
                htr.append(np.array(tp, np.float64) / k)
                # 줄의 왼쪽·오른쪽 끝(같은 단의 줄들은 같은 x에서 시작·끝난다 → 세로 실마리)
                lsel = xs_ < xs_.min() + cwid
                rsel = xs_ > xs_.max() - cwid
                ends_l.append((float(xs_.min()), float(np.median(ys_[lsel])), float(bh)))
                ends_r.append((float(xs_.max()), float(np.median(ys_[rsel])), float(bh)))
        segs.append((x0 + t.min() * vx, y0 + t.min() * vy, x0 + t.max() * vx, y0 + t.max() * vy, 0.7 * (t.max() - t.min()), 0.0))
    if tracks:
        # 글자도 세로 실마리가 된다: 여러 줄이 같은 왼쪽 끝(들여쓰기 단계)에서 시작하면 그 시작점들은 종이 위 한 세로선.
        # (오른쪽 끝은 양쪽 정렬일 때만 쓸모 있어 더 엄격하게)
        for ends, need_n, tolk in () if short else ((ends_l, 4, 0.012), (ends_r, 6, 0.006)):   # 짧은 줄까지 받으면 끝이 들쭉날쭉하다
            if len(ends) < need_n:
                continue
            E = sorted(ends)
            tol = max(3.0, tolk * sw)
            groups, cur = [], [E[0]]
            for p in E[1:]:
                if p[0] - np.mean([q[0] for q in cur]) <= tol:
                    cur.append(p)
                else:
                    groups.append(cur); cur = [p]
            groups.append(cur)
            for g in groups:
                g = sorted(g, key=lambda p: p[1])
                # 세로로 너무 띄엄띄엄하면(다른 단·다른 글상자) 끊는다
                runs, rc = [], [g[0]]
                for p in g[1:]:
                    if p[1] - rc[-1][1] <= max(0.12 * sh, 6 * p[2]):
                        rc.append(p)
                    else:
                        runs.append(rc); rc = [p]
                runs.append(rc)
                for rc in runs:
                    rc = _column(rc)
                    if len(rc) >= need_n and rc[-1][1] - rc[0][1] >= 0.15 * sh:
                        vtr.append(np.array([(p[0], p[1]) for p in rc], np.float64) / k)
        return htr, vtr
    if not segs:
        return np.zeros((0, 6), np.float32), ink, k
    S = np.array(segs, np.float32)
    S[:, :4] /= k
    return S, ink, k


def _vp_fit(S, ref_ang, tol=20.0, iters=300, inl_deg=1.0, rng=None, min_dist=1.2):
    """방향이 ref_ang(도) ±tol 인 조각들이 모이는 소실점(동차 좌표, 이미 정규화된 좌표계). 못 찾으면 (None, 0, 무게합)."""
    if len(S) == 0:
        return None, 0.0, 0.0
    d = S[:, 2:4] - S[:, 0:2]
    ang = np.degrees(np.arctan2(d[:, 1], d[:, 0]))
    dif = (ang - ref_ang + 90) % 180 - 90
    S = S[np.abs(dif) < tol]
    if len(S) < 3:
        return None, 0.0, float(S[:, 4].sum()) if len(S) else 0.0
    p1 = np.c_[S[:, 0:2], np.ones(len(S))]
    p2 = np.c_[S[:, 2:4], np.ones(len(S))]
    Ls = np.cross(p1, p2)
    Ls /= np.linalg.norm(Ls[:, :2], axis=1, keepdims=True) + 1e-12
    mid = (S[:, 0:2] + S[:, 2:4]) / 2
    dirs = S[:, 2:4] - S[:, 0:2]
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True) + 1e-12
    wts = S[:, 4].astype(np.float64)

    def angerr(v):
        # 조각 방향과 '조각 가운데→소실점' 방향 사이 각(도)
        if abs(v[2]) < 1e-9:
            to = np.broadcast_to(v[:2], mid.shape)
        else:
            to = v[:2] / v[2] - mid
        to = to / (np.linalg.norm(to, axis=1, keepdims=True) + 1e-12)
        c = np.abs(np.sum(to * dirs, 1)).clip(0, 1)
        return np.degrees(np.arccos(c))

    rng = rng or np.random.default_rng(1)
    best, best_w = None, -1.0
    pr = wts / wts.sum()
    for _ in range(iters):
        i, j = rng.choice(len(S), 2, replace=False, p=pr)
        v = np.cross(Ls[i], Ls[j])
        if not np.all(np.isfinite(v)) or np.linalg.norm(v) < 1e-12:
            continue
        v = v / np.linalg.norm(v)
        if abs(v[2]) > 1e-9 and np.linalg.norm(v[:2] / v[2]) < min_dist:
            continue  # 사진 가까이에 모이는 점은 문서 사진에서 나오기 어렵다(잘못 짝지은 것)
        wsum = wts[angerr(v) < inl_deg].sum()
        if wsum > best_w:
            best, best_w = v, wsum
    if best is None:
        return None, 0.0, float(wts.sum())
    v = best
    for _ in range(3):  # 받아들인 조각으로 다시 맞춤(가중 최소제곱)
        inl = angerr(v) < inl_deg
        if inl.sum() < 3:
            break
        A = Ls[inl] * np.sqrt(wts[inl])[:, None]
        v2 = np.linalg.svd(A)[2][-1]
        if abs(v2[2]) > 1e-9 and np.linalg.norm(v2[:2] / v2[2]) < min_dist:
            break
        v = v2
    return v, float(wts[angerr(v) < inl_deg].sum()), float(wts.sum())


def content_vps(img, region=None):
    """글자 줄·긴 선으로 가로·세로 소실점을 구한다. 돌려주는 값: dict 또는 None(근거가 부족함).
    좌표는 (x - cx) / s 로 정규화된 것(cx = 사진 가운데, s = 긴 변).
    region(네 꼭짓점)을 주면 그 안(조금 안쪽)의 조각만 쓴다 — 옆에 놓인 다른 종이·펜에 끌려가지 않게."""
    S, ink, k = _ink_segments(img)
    h, w = img.shape[:2]
    if region is not None and len(S):
        q = np.asarray(region, np.float32)
        q = (q - q.mean(0)) * 0.97 + q.mean(0)
        c = q.reshape(-1, 1, 2)
        keep = [cv2.pointPolygonTest(c, (float(s_[0]), float(s_[1])), False) > 0 and
                cv2.pointPolygonTest(c, (float(s_[2]), float(s_[3])), False) > 0 for s_ in S]
        S = S[np.array(keep, bool)]
    if len(S) < 8:
        return None
    s = float(max(h, w))
    N = S.copy()
    N[:, [0, 2]] = (N[:, [0, 2]] - w / 2) / s
    N[:, [1, 3]] = (N[:, [1, 3]] - h / 2) / s
    N[:, 4] /= s * k  # 무게도 정규화(축소 그림 기준 길이 → 긴 변 비율)
    # 가로 방향의 대표 각: 가장 무거운 각(±45도 안)
    d = N[:, 2:4] - N[:, 0:2]
    ang = np.degrees(np.arctan2(d[:, 1], d[:, 0]))
    a = (ang + 90) % 180 - 90
    hist, edges_ = np.histogram(a, bins=90, range=(-45, 45), weights=N[:, 4])
    href = float(edges_[hist.argmax()] + 1.0)
    vh, wh, _ = _vp_fit(N, href)
    if vh is None or wh < 1.5:  # 가로 근거가 긴 변의 1.5배 길이는 되어야
        return None
    vv, wv, _ = _vp_fit(N, href + 90)
    if vv is None or wv < 0.5:
        vv = None  # 세로 근거가 약하면 가로에 수직(무한원점)이라고 본다
    return dict(vh=vh, vv=vv, wh=wh, wv=wv, s=s, cx=w / 2, cy=h / 2, segs=N)


def _content_H(vp):
    """정규화 좌표에서, 두 소실점을 무한원점(가로=(1,0), 세로=(0,1))으로 보내고 가운데 둘레의 크기는 지키는 3×3 행렬."""
    vh = vp["vh"] / np.linalg.norm(vp["vh"])
    if vp["vv"] is not None:
        vv = vp["vv"] / np.linalg.norm(vp["vv"])
    else:
        dh = vh[:2] if abs(vh[2]) < 1e-9 else vh[:2] / vh[2]  # 가운데→가로 소실점 방향
        vv = np.array([-dh[1], dh[0], 0.0])
    line = np.cross(vh, vv)
    if abs(line[2]) < 1e-9:
        return None
    line = line / line[2]
    Hp = np.array([[1, 0, 0], [0, 1, 0], [line[0], line[1], 1.0]])
    dh = (Hp @ vh)[:2]
    dv = (Hp @ vv)[:2]
    if np.linalg.norm(dh) < 1e-12 or np.linalg.norm(dv) < 1e-12:
        return None
    dh, dv = dh / np.linalg.norm(dh), dv / np.linalg.norm(dv)
    if dh[0] < 0:
        dh = -dh
    if dv[1] < 0:
        dv = -dv
    C = np.c_[dh, dv]
    if abs(np.linalg.det(C)) < 0.5:  # 가로·세로가 60도보다 덜 벌어짐 — 믿기 어려움
        return None
    A = np.eye(3)
    A[:2, :2] = np.linalg.inv(C)
    return A @ Hp


def _H_full(vp):
    """원본 픽셀 좌표 → 편 좌표(가운데 기준, 원본 크기 단위) 행렬. 못 만들면 None."""
    Hn = _content_H(vp)
    if Hn is None:
        return None
    s, cx, cy = vp["s"], vp["cx"], vp["cy"]
    Nm = np.array([[1 / s, 0, -cx / s], [0, 1 / s, -cy / s], [0, 0, 1]])
    return np.linalg.inv(np.diag([1 / s, 1 / s, 1.0])) @ Hn @ Nm


def _warp_pts(H, pts):
    p = np.c_[np.asarray(pts, np.float64), np.ones(len(pts))] @ H.T
    return p[:, :2] / p[:, 2:3], p[:, 2]


def quad_on_border(quad, img_shape):
    """용지 사각형의 어느 변이 사진 가장자리에 붙었나(용지가 화면을 넘침)."""
    h, w = img_shape[:2]
    m = 0.012 * max(h, w)
    for i in range(4):
        mid = (np.asarray(quad[i], np.float64) + np.asarray(quad[(i + 1) % 4], np.float64)) / 2
        if i in (0, 2) and (mid[1] < m or mid[1] > h - m):
            return True
        if i in (1, 3) and (mid[0] < m or mid[0] > w - m):
            return True
    return False


def quad_agrees(quad, vp, img_shape, tol_deg=2.5):
    """용지 사각형의 네 변이 글자·선의 방향(소실점)과 맞는지. 사진 가장자리에 붙은 변(용지가 화면을 넘침)이 있으면 False."""
    h, w = img_shape[:2]
    s, cx, cy = vp["s"], vp["cx"], vp["cy"]
    q = (np.asarray(quad, np.float64) - [cx, cy]) / s
    m = 0.012 * max(h, w)
    for i in range(4):
        a, b = np.asarray(quad[i], np.float64), np.asarray(quad[(i + 1) % 4], np.float64)
        mid = (a + b) / 2
        horiz_edge = i in (0, 2)
        # 사진 가장자리에 붙은 변
        if horiz_edge and (mid[1] < m or mid[1] > h - m):
            return False
        if not horiz_edge and (mid[0] < m or mid[0] > w - m):
            return False
        v = vp["vh"] if horiz_edge else vp["vv"]
        if v is None:
            continue
        qa, qb = q[i], q[(i + 1) % 4]
        dq = (qb - qa) / (np.linalg.norm(qb - qa) + 1e-12)
        qm = (qa + qb) / 2
        to = v[:2] if abs(v[2]) < 1e-9 else v[:2] / v[2] - qm
        to = to / (np.linalg.norm(to) + 1e-12)
        if math.degrees(math.acos(min(1.0, abs(float(dq @ to))))) > tol_deg:
            return False
    return True


def rectify_by_content(img, vp, max_side=2400):
    """소실점으로 편다. 자를 범위는 방향이 맞는 글자 줄·선이 있는 곳(+여백). 돌려주는 값: 편 그림 또는 None."""
    H = _H_full(vp)
    if H is None:
        return None
    h, w = img.shape[:2]
    corners = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float64)
    cw, wz = _warp_pts(H, corners)
    if np.any(wz <= 0):  # 사진 안에 소실선이 지나감 — 너무 심한 원근(잘못 찾은 것)
        return None
    # 내용 범위: 두 소실점 중 하나에 맞는 조각들의 끝점
    N = vp["segs"]
    s, cx, cy = vp["s"], vp["cx"], vp["cy"]
    P = np.r_[N[:, 0:2], N[:, 2:4]] * s + [cx, cy]
    inl = np.zeros(len(N), bool)
    for v in (vp["vh"], vp["vv"]):
        if v is None:
            continue
        mid = (N[:, 0:2] + N[:, 2:4]) / 2
        dirs = N[:, 2:4] - N[:, 0:2]
        dirs = dirs / (np.linalg.norm(dirs, axis=1, keepdims=True) + 1e-12)
        to = np.broadcast_to(v[:2], mid.shape) if abs(v[2]) < 1e-9 else v[:2] / v[2] - mid
        to = to / (np.linalg.norm(to, axis=1, keepdims=True) + 1e-12)
        inl |= np.degrees(np.arccos(np.abs(np.sum(to * dirs, 1)).clip(0, 1))) < 1.5
    if inl.sum() < 6:
        return None
    Pw, _ = _warp_pts(H, P[np.r_[inl, inl]])
    x0, y0 = Pw.min(0)
    x1, y1 = Pw.max(0)
    mgn = 0.05 * max(x1 - x0, y1 - y0)
    # 원본 사진이 덮는 범위 밖으로는 나가지 않게(기울어 생기는 작은 쐐기는 종이색으로 채운다)
    cxw, cyw = cw[:, 0], cw[:, 1]
    x0 = max(x0 - mgn, cxw[[0, 3]].min())
    x1 = min(x1 + mgn, cxw[[1, 2]].max())
    y0 = max(y0 - mgn, cyw[[0, 1]].min())
    y1 = min(y1 + mgn, cyw[[2, 3]].max())
    if x1 - x0 < 0.3 * w or y1 - y0 < 0.3 * h:
        return None
    sc = min(1.0, max_side / max(x1 - x0, y1 - y0))
    W, Ht = int(round((x1 - x0) * sc)), int(round((y1 - y0) * sc))
    T = np.array([[sc, 0, -x0 * sc], [0, sc, -y0 * sc], [0, 0, 1]])
    M = T @ H
    sm = cv2.resize(img, (200, int(200 * h / w)), interpolation=cv2.INTER_AREA).reshape(-1, 3)
    gs = sm.mean(1)
    paper = np.median(sm[gs >= np.percentile(gs, 80)], 0)
    return cv2.warpPerspective(img, M, (W, Ht), flags=cv2.INTER_AREA if sc < 0.9 else cv2.INTER_CUBIC,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=tuple(float(c) for c in paper))


def axis_dev(page):
    """인쇄된 긴 직선들이 가로·세로에서 벗어난 정도(도, 길이 가중 평균). 직선이 적으면 None.
    보정이 실제로 도움이 됐는지 가리는 데 쓴다(글자 줄은 들쭉날쭉해서 빼고 직선만 본다)."""
    S = _ink_segments(page)[0]
    if len(S) == 0:
        return None
    S = S[S[:, 5] > 0.5]
    if len(S) < 4:
        return None
    a = np.degrees(np.arctan2(S[:, 3] - S[:, 1], S[:, 2] - S[:, 0]))
    dev = np.abs((a + 45) % 90 - 45)
    keep = dev < 10
    if keep.sum() < 4:
        return None
    return float(np.average(dev[keep], weights=S[keep, 4]))


def straighten(page, max_tilt=4.0):
    """이미 편 쪽에 남은 작은 기울기·원근(대개 0.2~3도)을 글자 줄·선으로 마저 바로잡는다. 크기는 그대로.
    상자·선이 정확히 가로·세로여야 도형으로 알아보기 쉬워서 한다. 근거가 약하거나 기울기가 크면 그대로 둔다."""
    vp = content_vps(page)
    if vp is None:
        return page, 0.0
    H = _H_full(vp)
    if H is None:
        return page, 0.0
    h, w = page.shape[:2]
    corners = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float64)
    cw, wz = _warp_pts(H, corners)
    if np.any(wz <= 0):
        return page, 0.0
    # 네 모서리가 얼마나 움직이는지로 '작은 보정'인지 본다(가운데는 제자리)
    cw = cw + [w / 2, h / 2]
    move = np.linalg.norm(cw - corners, axis=1).max()
    tilt = math.degrees(math.atan2(move, max(w, h) / 2))
    if tilt < 0.25 or tilt > max_tilt:
        return page, 0.0
    T = np.array([[1, 0, w / 2], [0, 1, h / 2], [0, 0, 1]])
    out = cv2.warpPerspective(page, T @ H, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return out, tilt


# 휜 종이: 가로 줄은 곧고 가로로, 세로 선은 곧고 세로로 되게 하는 부드러운 변위(3차 다항식)를 최소제곱으로 맞춘다.
#   y' = y + P(x, y),  x' = x + Q(x, y)   (P에는 y만의 항, Q에는 x만의 항이 없다 — 그런 항은 줄을 곧게 하는 데 상관없음)
_DW_P = ((1, 0), (2, 0), (1, 1), (3, 0), (2, 1), (1, 2))  # P의 (x 차수, y 차수)
_DW_Q = ((0, 1), (0, 2), (1, 1), (0, 3), (1, 2), (2, 1))


def _dw_phi(u, v, terms):
    return np.stack([u ** a * v ** b for a, b in terms], -1)


def _dw_fit(tracks, coord, terms, s, cx, cy, lam=1e-4):
    """트랙마다 coord(가로 줄이면 y, 세로 선이면 x)가 일정해지게 하는 다항식 계수. 근거가 적으면 None."""
    rows, rhs, wts = [], [], []
    for tr in tracks:
        u = (tr[:, 0] - cx) / s
        v = (tr[:, 1] - cy) / s
        c = v if coord == 1 else u
        ph = _dw_phi(u, v, terms)
        L = float(np.hypot(*(tr[-1] - tr[0]))) / s
        wt = math.sqrt(max(L, 1e-3)) / math.sqrt(len(tr))
        rows.append(ph - ph.mean(0))
        rhs.append(-(c - c.mean()))
        wts.append(np.full(len(tr), wt))
    if len(rows) < 6:
        return None
    A, b, wv = np.vstack(rows), np.concatenate(rhs), np.concatenate(wts)
    keep = np.ones(len(b), bool)
    coef = np.zeros(len(terms))
    for _ in range(3):  # 크게 벗어난 점(잘못 이은 줄 등)을 빼며 다시
        Aw = A[keep] * wv[keep, None]
        bw = b[keep] * wv[keep]
        coef = np.linalg.solve(Aw.T @ Aw + lam * np.eye(len(terms)), Aw.T @ bw)
        r = np.abs(A @ coef - b)
        med = np.median(r[keep]) + 1e-6
        keep = r < max(4 * med, 1.0 / s)
    return coef


def dewarp(page, max_frac=0.03):
    """글자 줄·선의 휘어짐으로 종이를 마저 편다. 돌려주는 값: (그림, 가장 크게 옮긴 거리 px). 근거가 약하면 그대로."""
    htr, vtr = _ink_segments(page, tracks=True)
    h, w = page.shape[:2]
    s, cx, cy = float(max(h, w)), w / 2, h / 2
    cp = _dw_fit(htr, 1, _DW_P, s, cx, cy)
    if cp is None:
        return page, 0.0
    cq = _dw_fit(vtr, 0, _DW_Q, s, cx, cy) if len(vtr) >= 6 else None
    if cq is None:
        cq = np.zeros(len(_DW_Q))
    # 성긴 격자에서 거꾸로 사상(출력 → 입력)을 구해 부드럽게 늘린다
    st = 16
    gx, gy = np.meshgrid(np.arange(0, w + st, st, dtype=np.float64), np.arange(0, h + st, st, dtype=np.float64))
    u0, v0 = (gx - cx) / s, (gy - cy) / s
    u, v = u0.copy(), v0.copy()
    for _ in range(4):  # x = x' - Q(x), y = y' - P(x) 를 몇 번 되풀이
        P = _dw_phi(u, v, _DW_P) @ cp
        Q = _dw_phi(u, v, _DW_Q) @ cq
        u, v = u0 - Q, v0 - P
    du, dv = (u - u0) * s, (v - v0) * s
    move = float(np.sqrt(du ** 2 + dv ** 2).max())
    # 남은 변위가 아주 작으면 할 필요 없음, 너무 크면 잘못 맞춘 것
    if move < 3.0 or move > max_frac * s:
        return page, move if move <= max_frac * s else 0.0
    # 성긴 격자 지도를 픽셀마다로 늘린다(격자 칸 = st px)
    xs = np.arange(w, dtype=np.float32) / st
    ys = np.arange(h, dtype=np.float32) / st
    X, Y = np.meshgrid(xs, ys)
    mx = cv2.remap((u * s + cx).astype(np.float32), X, Y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    my = cv2.remap((v * s + cy).astype(np.float32), X, Y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    out = cv2.remap(page, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return out, move


# ── 입체 펴기: 종이를 한 방향으로 휜 판(원통형 면)으로 보고 편다 ─────────────────────────────
# 반듯하게 편(원근을 없앤) 쪽에서, 종이가 가로 위치 x에 따라 카메라 쪽으로 z(x)만큼 떠 있으면
#   찍힌 높이  y = v + (v − cy)·h(x),   찍힌 가로 위치  x = X + (X − cx)·h(x)     (h = z / 초점거리)
# 이다(v = 펴진 종이에서 그 줄의 높이). 줄마다 v가 다르고 h는 모든 줄이 함께 쓰므로, 여러 줄의 휜 모양에서 h를 푼다.
# 위·아래 줄이 반대로 휘고 가운데 줄은 곧은 '책 펼친 모양'이 이렇게 설명된다. 펼 때는 휜 면을 따라 잰 길이(호의 길이)로
# 가로를 다시 놓아, 휘어 좁게 찍힌 글자 폭도 되살린다. 세로로 휜 종이는 세로 선들로 같은 방법을 한 번 더 쓴다.
def _curl_fit(tracks, cx, cy, s, deg=4, iters=6):
    """줄 트랙들(각 [x, y] 점들)로 h(u) = Σ a_i u^i (i=1..deg, u=(x-cx)/s)를 푼다. 돌려주는 값: (계수, 줄 높이들, 남은 오차 px, 처음 오차 px) 또는 None."""
    trs = [t for t in tracks if len(t) >= 3 and (t[:, 0].max() - t[:, 0].min()) > 0.12 * s]
    if len(trs) < 4:
        return None
    U = [(t[:, 0] - cx) / s for t in trs]
    Y = [t[:, 1] for t in trs]
    v = np.array([float(np.median(y)) for y in Y])
    r0 = float(np.sqrt(np.mean(np.concatenate([(y - y.mean()) ** 2 for y in Y]))))
    if np.ptp(v) < 0.2 * s:  # 줄들이 쪽의 좁은 띠에만 있으면 h를 가를 수 없다
        return None
    a = np.zeros(deg)
    wt = [np.ones(len(y)) for y in Y]
    for _ in range(iters):
        # a를 고정하고 줄마다 v
        for j, (u, y) in enumerate(zip(U, Y)):
            hh = sum(a[i] * u ** (i + 1) for i in range(deg))
            v[j] = float(np.average((y + cy * hh) / (1 + hh), weights=wt[j]))
        # v를 고정하고 a (선형 최소제곱)
        rows, rhs, ww = [], [], []
        for j, (u, y) in enumerate(zip(U, Y)):
            rows.append(np.stack([(v[j] - cy) * u ** (i + 1) for i in range(deg)], 1))
            rhs.append(y - v[j])
            ww.append(wt[j])
        A, b, w_ = np.vstack(rows), np.concatenate(rhs), np.concatenate(ww)
        Aw = A * w_[:, None]
        a = np.linalg.solve(Aw.T @ A + 1e-3 * s * np.eye(deg), Aw.T @ b)
        # 크게 벗어난 점(잘못 이은 줄)은 가볍게
        res = [y - (v[j] + (v[j] - cy) * sum(a[i] * u ** (i + 1) for i in range(deg))) for j, (u, y) in enumerate(zip(U, Y))]
        med = float(np.median(np.abs(np.concatenate(res)))) + 0.3
        wt = [1.0 / (1.0 + (np.abs(r) / (3 * med)) ** 2) for r in res]
    res = np.concatenate(res)
    return a, v, float(np.sqrt(np.mean(res ** 2))), r0


def _curl_maps(a, n_out, n_cross, c0, c1, s, F):
    """h 계수 a로, 출력 좌표(펴진 종이) → 입력 좌표(찍힌 쪽) 사상의 1차원 표. 돌려주는 값: (출력 길이, 가로 표 함수)."""
    deg = len(a)
    xs = np.linspace(-0.2 * n_out, 1.2 * n_out, 4 * n_out + 1)  # 찍힌 가로 위치(넉넉히)
    u = (xs - c0) / s
    hh = sum(a[i] * u ** (i + 1) for i in range(deg))
    Xg = c0 + (xs - c0) / (1 + hh)                     # 바닥(종이 면을 내려다본) 가로 위치
    z = F * hh                                          # 높이(px)
    dX = np.diff(Xg)
    dz = np.diff(z)
    seg = np.sqrt(dX ** 2 + dz ** 2) * np.sign(dX)
    Uarc = np.concatenate([[0.0], np.cumsum(seg)])      # 휜 면을 따라 잰 길이
    # 가운데(c0)는 제자리에 두고, 쪽의 0~n_out 이 펴진 뒤 어디로 가는지
    Uc = float(np.interp(c0, xs, Uarc))
    Uarc = Uarc - Uc + c0
    lo, hi = float(np.interp(0, xs, Uarc)), float(np.interp(n_out, xs, Uarc))
    return xs, Uarc, hh, lo, hi


def curl_flatten(page, max_frac=0.10):
    """글자 줄(과 세로 선)의 휜 모양으로 종이의 높낮이를 구해 편다. 돌려주는 값: (그림, 가장 크게 옮긴 거리 px).
    휘어짐이 작거나(2px 미만) 맞춘 모델이 줄을 별로 곧게 하지 못하면(오차가 30% 넘게 안 줄면) 그대로 둔다."""
    htr, vtr = _ink_segments(page, tracks=True)
    h, w = page.shape[:2]
    s, cx, cy = float(max(h, w)), w / 2.0, h / 2.0
    F = 1.1 * math.hypot(w, h)  # 초점거리 어림(px). 호의 길이 보정에만 쓰여 조금 틀려도 영향이 작다
    fx = _curl_fit(htr, cx, cy, s)
    fy = _curl_fit([t[:, ::-1] for t in vtr], cy, cx, s) if len(vtr) >= 4 else None
    # 받아들임: 줄이 눈에 띄게 곧아질 때(오차가 0.7px 넘게, 15% 넘게 줄어듦). 글자 줄 자체의 들쭉날쭉(바닥 오차)이 있어
    # 비율만으로는 작은 휨(종이 끝만 말림)을 놓친다
    def good(f):
        return f is not None and f[3] - f[2] > 0.7 and f[2] < 0.85 * f[3]
    use_x, use_y = good(fx), good(fy)
    if fx is not None:
        log(f"    (입체 펴기 가로 모델: 오차 {fx[3]:.2f}→{fx[2]:.2f}px)")
    if not use_x and not use_y:
        return page, 0.0
    # 가로 방향(가로 줄이 휨): 출력 (X, Y) → 입력 x = Xinv(X), y = cy + (Y − cy)(1 + h(x))
    if use_x:
        xs, Ua, hh, lo, hi = _curl_maps(fx[0], w, h, cx, cx, s, F)
        Wn = int(round(hi - lo))
    else:
        Wn = w
    if use_y:
        ys_, Va, gg, lo_y, hi_y = _curl_maps(fy[0], h, w, cy, cy, s, F)
        Hn = int(round(hi_y - lo_y))
    else:
        Hn = h
    if Wn < 0.5 * w or Wn > 1.5 * w or Hn < 0.5 * h or Hn > 1.5 * h:
        return page, 0.0
    st = 8
    gxo = np.arange(0, Wn + st, st, dtype=np.float64)
    gyo = np.arange(0, Hn + st, st, dtype=np.float64)
    if use_x:
        xin = np.interp(gxo + lo, Ua, xs)               # 펴진 가로 → 찍힌 가로
        hx = np.interp(xin, xs, hh)
    else:
        xin, hx = gxo.copy(), np.zeros_like(gxo)
    if use_y:
        yin = np.interp(gyo + lo_y, Va, ys_)
        gy_ = np.interp(yin, ys_, gg)
    else:
        yin, gy_ = gyo.copy(), np.zeros_like(gyo)
    # 펴진 세로 위치는 v. 찍힌 y = cy + (v − cy)(1 + h(x)), 찍힌 x = cx + (u − cx)(1 + g(y))
    Yv = (yin[:, None] if use_y else gyo[:, None] + (cy - (Hn / 2.0)) * 0)  # 세로가 펴진 경우 yin이 이미 찍힌 세로
    MX = np.repeat(xin[None, :], len(gyo), 0)
    MY = np.repeat(Yv, len(gxo), 1).astype(np.float64)
    if use_x:
        MY = cy + (MY - cy) * (1 + hx[None, :])
    if use_y:
        MX = cx + (MX - cx) * (1 + gy_[:, None])
    # 옮김 크기(같은 자리 기준)
    base_x = np.repeat(gxo[None, :] * w / max(1, Wn), len(gyo), 0)
    base_y = np.repeat(gyo[:, None] * h / max(1, Hn), len(gxo), 1)
    move = float(np.max(np.hypot(MX - base_x, MY - base_y)))
    if abs(math.log((Wn / Hn) / (w / h))) > 0.14:   # 구김을 휨으로 잘못 보면 쪽이 옆으로 늘어났다(1057)
        return page, 0.0
    if move < 2.0 or move > max_frac * s:
        return page, 0.0 if move > max_frac * s else move
    X, Yg = np.meshgrid(np.arange(Wn, dtype=np.float32) / st, np.arange(Hn, dtype=np.float32) / st)
    mx = cv2.remap(MX.astype(np.float32), X, Yg, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    my = cv2.remap(MY.astype(np.float32), X, Yg, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    out = cv2.remap(page, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    log(f"    입체 펴기: 줄 휨 오차 " + (f"가로 {fx[3]:.1f}→{fx[2]:.1f}px " if use_x else "") +
        (f"세로 {fy[3]:.1f}→{fy[2]:.1f}px " if use_y else "") + f"(최대 {move:.0f}px 옮김, {w}x{h}→{Wn}x{Hn})")
    return out, move


def _runs(on, maxgap):
    """참인 구간들 [(시작, 끝)] — maxgap 이하의 틈은 이어 본다."""
    idx = np.flatnonzero(on)
    if len(idx) == 0:
        return []
    br = np.flatnonzero(np.diff(idx) > maxgap + 1)
    starts = np.r_[idx[0], idx[br + 1]]
    ends = np.r_[idx[br], idx[-1]] + 1
    return list(zip(starts.tolist(), ends.tolist()))


def straighten_lines(flat, u):
    """살짝 기울거나 휜 가는 선(휜 종이를 찍은 상자·표 괘선·단 나눔 선)을 곧은 자리로 옮긴 그림을 돌려준다(글자는 그대로).
    extract_rules는 똑바른 구간만 알아본다: 전에는 선 하나가 여러 토막으로 나뉘고 남은 토막이 새 선 옆에 겹쳐 보였다(1051).
    선마다 길을 따라가(동적 계획) 그 띠의 픽셀을 가운데 자리로 옮기고, 만나는 선끼리는 끝을 새 자리에 맞춘다."""
    H, W = flat.shape[:2]
    gray = cv2.cvtColor(flat, cv2.COLOR_BGR2GRAY).astype(np.float32)
    dark = np.clip(float(np.percentile(gray, 90)) - gray, 0, 255)
    maxw = max(3.0, 5.5 * u)
    P = []
    for horiz in (True, False):
        D = dark if horiz else np.ascontiguousarray(dark.T)
        nD = D.shape[0]
        th = cv2.morphologyEx(D, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (1, int(3 * maxw) | 1)))
        bw = (cv2.blur(th, (5, 1)) > 18).astype(np.uint8)
        bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, np.ones((1, 5), np.uint8))
        bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((1, max(15, int(24 * u))), np.uint8))
        bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, np.ones((3, 9), np.uint8))
        n, cc, st, _ = cv2.connectedComponentsWithStats(bw, 8)
        for i in range(1, n):
            x, y, w, h, area = st[i]
            if w < 0.05 * W or h > 0.12 * w + 3 * maxw:
                continue
            m = (cc[y:y + h, x:x + w] == i) * th[y:y + h, x:x + w]
            p, mT, BT = m[:, 0].copy(), np.ascontiguousarray(m.T), np.zeros((w, h), np.int8)
            up, dn = np.full(h, -1e9, m.dtype), np.full(h, -1e9, m.dtype)
            for c in range(1, w):   # 칸마다 위·그대로·아래에서 온 것 가운데 가장 좋은 길(같으면 위 → 그대로 → 아래)
                up[1:] = p[:-1] - 6
                dn[:-1] = p[1:] - 6
                b_ = np.maximum(up, p)
                a = np.where(up >= p, -1, 0)
                a[dn > b_] = 1
                p = np.maximum(b_, dn) + mT[c]
                BT[c] = a
            B = BT.T
            r = int(p.argmax())
            path = np.empty(w)
            for c in range(w - 1, -1, -1):
                path[c] = r
                r += B[r, c]
            xs = np.arange(w)
            if (m[path.astype(int), xs] > 0).mean() < 0.9:
                continue
            pr = np.clip(path.astype(int) + y, 0, nD - 1)
            R = int(maxw) + 3
            prof = np.stack([D[np.clip(pr + d, 0, nD - 1), xs + x] for d in range(-R, R + 1)])
            pm = np.median(prof, 1)
            md = float(pm[R - 1:R + 2].max())
            tw = int((pm > md / 2).sum())
            if md < 25 or tw > maxw:
                continue
            # 글자·취소선은 길이 울퉁불퉁하고 위아래에 잉크가 붙어 있다. 진짜 선은 매끈한 길이고 옆이 비어 있다
            t = np.linspace(-1, 1, w)
            fit = np.polyval(np.polyfit(t, path, 5), t)
            rough = float(np.abs(path - fit).mean())
            side = np.maximum(prof[:R - tw // 2 - 1].max(0) if R - tw // 2 - 1 > 0 else 0, prof[R + tw // 2 + 2:].max(0)) > 0.5 * md
            weak = float(np.percentile(prof[R - 1:R + 2].max(0), 6)) / md
            if rough > 0.75 or float(side.mean()) > 0.34 or weak < 0.35:
                continue
            k = max(9, int(30 * u)) | 1
            k = min(k, (w // 2) * 2 - 1)
            ys = np.convolve(np.pad(path, k // 2, "edge"), np.ones(k) / k, "valid") + y
            P.append(dict(h=horiz, a=int(x), b=int(x + w), y=ys, tw=tw, dev=float(ys.max() - ys.min()), c=float(np.median(ys))))
    if not any(1.2 < p["dev"] for p in P):
        return flat, P
    lim = max(16 * u, 10.0)
    keep = [p for p in P if p["dev"] <= max(lim, 0.035 * (p["b"] - p["a"]))
            and abs(p["y"][-1] - p["y"][0]) <= 5 * u + 0.035 * (p["b"] - p["a"])]      # 짧은데 뚜렷이 기운 선은 정말 비스듬한 선이다(성도의 별자리 선이 곧추섰다, 1061)
    # 같은 선이 끊어져 둘로 잡혔으면 같은 자리로, 거의 같은 자리의 이웃 선끼리도
    for horiz in (True, False):
        g = sorted((p for p in keep if p["h"] == horiz), key=lambda p: p["a"])
        for i, p in enumerate(g):
            for q in g[:i]:
                if 0 <= p["a"] - q["b"] < 40 * u and abs(p["y"][0] - q["y"][-1]) < 4 * u:
                    p["c"] = q["c"]
    # 만나는 선: 끝이 상대 선의 예전 자리에 닿아 있으면 상대의 새 자리까지
    for p in keep:
        p["na"], p["nb"] = p["a"], p["b"]
        for q in keep:
            if q["h"] == p["h"]:
                continue
            for e, end, at in (("na", p["a"], p["y"][0]), ("nb", p["b"], p["y"][-1])):
                if q["a"] - 6 * u <= at <= q["b"] + 6 * u:
                    qy = float(q["y"][int(np.clip(at - q["a"], 0, len(q["y"]) - 1))])
                    if abs(end - qy) <= 5 * u + q["tw"]:
                        p[e] = int(round(q["c"])) + (0 if e == "na" else 1)
    out = flat.copy()
    paper = np.percentile(flat.reshape(-1, 3), 90, axis=0).astype(np.uint8)
    mv = [p for p in keep if p["dev"] > 1.2 or p["na"] != p["a"] or p["nb"] != p["b"]]
    strips = []
    for p in mv:
        src = flat if p["h"] else flat.transpose(1, 0, 2)
        dst = out if p["h"] else out.transpose(1, 0, 2)
        dk = dark if p["h"] else dark.T
        nD = src.shape[0]
        r = p["tw"] // 2 + 2
        xs = np.arange(p["a"], p["b"])
        ln = [src[np.clip(np.round(p["y"]).astype(int) + d, 0, nD - 1), xs] for d in range(-r, r + 1)]
        strips.append((p, r, np.stack(ln)))
        md = np.median(np.stack([dk[np.clip(np.round(p["y"]).astype(int) + d, 0, nD - 1), xs] for d in (-1, 0, 1)]).max(0))
        ex = max(3, int(5 * u))   # 끝의 모서리 조각까지
        for d in range(-r, r + 1):
            yy = np.clip(np.round(np.pad(p["y"], ex, "edge")).astype(int) + d, 0, nD - 1)
            xx = np.arange(p["a"] - ex, p["b"] + ex)
            ok = (xx >= 0) & (xx < src.shape[1])
            yy, xx = yy[ok], xx[ok]
            soft = dk[yy, xx] < md + 35     # 선보다 훨씬 진한 것(위에 얹힌 글씨)은 남긴다
            dst[yy[soft], xx[soft]] = paper
    for p, r, s in strips:
        dst = out if p["h"] else out.transpose(1, 0, 2)
        c = int(round(p["c"]))
        med = np.median(s, axis=1).astype(np.uint8)   # 선의 단면(가운데값): 얹힌 글씨가 함께 옮겨지지 않게
        for j, d in enumerate(range(-r, r + 1)):
            if 0 <= c + d < dst.shape[0] and p["nb"] > p["na"]:
                row = dst[c + d, max(0, p["na"]):p["nb"]]
                np.minimum(row, med[j], out=row)
    return out, P


def as_scanned(im, x, y, before, after):
    """사진으로 남길 조각 im에서, 선을 곧게 옮기며 바뀐 픽셀을 원래 스캔으로 되돌린다(1061: 기운 화살표가 흰 띠로 잘렸다).
    조각 밖까지 이어진 선(테두리·괘선)은 따로 그려지므로 그대로 둔다"""
    h, w = im.shape[:2]
    a, b = before[y:y + h, x:x + w], after[y:y + h, x:x + w]
    d = (a != b).any(2).astype(np.uint8)
    if a.shape != im.shape or not d.any():
        return im
    # 조각의 끝에 걸친 둥근 상자의 테두리도 이 그림의 것이다: 몇 px 넓혀 보고 그 안에서 끝나면 되돌린다(벌집 그림의 귀가 끊겼다)
    m = max(6, before.shape[1] // 110)
    M = max(m, before.shape[1] // 8)
    X, Y = max(0, x - M), max(0, y - M)
    D = (before[Y:y + h + M, X:x + w + M] != after[Y:y + h + M, X:x + w + M]).any(2).astype(np.uint8)
    n, cc, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(D, np.ones((3, 3), np.uint8)), connectivity=8)
    near = cc[max(0, y - Y - m):y - Y + h + m, max(0, x - X - m):x - X + w + m]
    # 지시선 하나가 밖으로 나간 비커처럼 거의 다 안에 있는 덩어리도 이 그림의 것이다
    ok = np.bincount(near.ravel(), minlength=n) >= 0.75 * np.bincount(cc.ravel(), minlength=n)
    ok[0] = False
    cc = cc[y - Y:y - Y + h, x - X:x - X + w]
    return np.where((ok[cc] & (d > 0))[..., None], a, im)


def extract_rules(flat, u):
    """곧은 가로·세로 선(상자 테두리, 표 괘선, 밑줄, 단 나눔 선, 모눈)을 먼저 찾아 도형으로 만들고 그림에서 지운다.
    - 옅은 선은 사진에서 흐려져 종이색과 섞이므로 색 면 분할로는 점선 조각·작은 점이 되어 버린다.
    - 진한 선도 같은 방법으로 찾는다: 같은 상자의 변이 진하기에 따라 서로 다른 길로 가면 상자가 조각나기 때문.
    - 네 변의 끝이 서로 만나면 <rect> 하나로 합친다. 짧은 변(점수 칸 등)은 위·아래 선의 끝을 이어 찾아 낸다.
    돌려주는 값: (선·상자 목록, 선을 지운 그림). 상자와 진한 선에는 shape=True(도형 층으로 간다)."""
    H, W = flat.shape[:2]
    gray = cv2.cvtColor(flat, cv2.COLOR_BGR2GRAY).astype(np.float32)
    paper_g = float(np.percentile(gray, 90))
    dark = np.clip(paper_g - gray, 0, 255)
    Lmin = int(max(60, 0.045 * W))
    maxw = max(3.0, 5.5 * u)
    tol = max(4.0, 4 * u)
    thin_col = max(4.0, 4.5 * u)   # 이보다 가는(반높이 너비) 색 선은 여기서 선으로 잡는다
    found = []  # dict(h=가로인가, c=중심 좌표, a, b=시작·끝, tw, sw, g, col)

    def along(horiz, ci, a0, b0):
        """선 중심(정수 ci) ±2 픽셀 중 가장 어두운 값을 선 방향으로 — 1픽셀 남짓 기운 선도 끊기지 않게."""
        if horiz:
            return gray[max(0, ci - 2):min(H, ci + 3), a0:b0].min(0)
        return gray[a0:b0, max(0, ci - 2):min(W, ci + 3)].min(1)

    def line_color(horiz, ci, a, b, mn):
        cpx = flat[ci, a:b] if horiz else flat[a:b, ci]
        # 가운데 진하기(30~70%)의 색: 가장 진한 곳은 선 위에 얹힌 글자일 수 있다(상자 윗변을 지나는 제목)
        sel = cpx[(mn >= np.percentile(mn, 30)) & (mn <= np.percentile(mn, 70))]
        return np.median(sel, axis=0) if len(sel) else np.array([mn.min()] * 3, np.float32)

    for horiz in (True, False):
        # 가는 선만 남기기(두꺼운 면·글자 덩어리 제거) → 선 방향으로 흐리게 해 잡음·끊김을 메움 → 이진화 → 긴 것만
        tk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, int(3 * maxw) | 1) if horiz else (int(3 * maxw) | 1, 1))
        th = cv2.morphologyEx(dark, cv2.MORPH_TOPHAT, tk)
        sm = cv2.blur(th, (15, 1) if horiz else (1, 15))
        bw = (sm > 7).astype(np.uint8)
        bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 1) if horiz else (1, 9)))
        bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (Lmin, 1) if horiz else (1, Lmin)))
        n, lab_, st, _ = cv2.connectedComponentsWithStats(bw, 8)
        boxes_ = []
        for i in range(1, n):
            x, y, w, h, area = st[i]
            length, thick = (w, h) if horiz else (h, w)
            if length < Lmin:
                continue
            if thick > 3 * maxw:
                # 선 위에 글자가 얹혀(상자 윗변을 지나는 제목) 한 덩어리로 굵어진 것: 거의 온 길이에 걸친 줄(행)만 선으로 본다
                sub = (lab_[y:y + h, x:x + w] == i) if horiz else (lab_[y:y + h, x:x + w] == i).T
                cov = sub.mean(1)
                for ra, rb in _runs(cov >= 0.85, 0):
                    if rb - ra <= 3 * maxw:
                        boxes_.append((x, y + ra, w, rb - ra) if horiz else (x + ra, y, rb - ra, h))
                continue
            boxes_.append((x, y, w, h))
        for x, y, w, h in boxes_:
            length, thick = (w, h) if horiz else (h, w)
            # 선의 위치·굵기: 선을 가로지르는 평균 단면에서
            pad = int(maxw) + 2
            if horiz:
                y0, y1 = max(0, y - pad), min(H, y + h + pad)
                prof = dark[y0:y1, x:x + w].mean(1)
            else:
                y0, y1 = max(0, x - pad), min(W, x + w + pad)
                prof = dark[y:y + h, y0:y1].mean(0)
            pk = int(prof.argmax())
            peak = float(prof[pk])
            if peak < 6:
                continue
            half = prof > peak / 2
            lo = pk
            while lo > 0 and half[lo - 1]:
                lo -= 1
            hi = pk
            while hi < len(prof) - 1 and half[hi + 1]:
                hi += 1
            tw = hi - lo + 1
            if tw > maxw:
                continue
            band = prof[max(0, lo - 1):hi + 2]
            ctr = y0 + float((np.arange(max(0, lo - 1), max(0, lo - 1) + len(band)) * band).sum() / max(band.sum(), 1e-6)) + 0.5
            ci = int(min(max(ctr, 0), (H if horiz else W) - 1))
            # 선 방향으로 실제 잉크가 이어진 구간만(끝을 정확히, 틈에서 나눔). 흐림 때문에 덩어리가 조금 길어졌을 수 있다
            s0, s1 = (x, x + w) if horiz else (y, y + h)
            a0, b0 = max(0, s0 - 12), min(W if horiz else H, s1 + 12)
            mn = along(horiz, ci, a0, b0)
            g_all = float(np.percentile(mn[s0 - a0:s1 - a0], 20))
            on = (paper_g - mn) > max(6.0, 0.4 * (paper_g - g_all))
            for ra, rb in _runs(on, 3):
                if not horiz:                              # 단 나눔 선 바로 아래의 쪽 번호 1까지 한 선으로 이었다(1061): 틈 뒤의 짧은 토막에 받침이 있으면 글자다
                    z_ = np.nonzero(~on[max(ra, rb - int(45 * u)):rb])[0]
                    e_ = max(ra, rb - int(45 * u)) + int(z_[-1]) + 1 if len(z_) else rb
                    if len(z_) >= 2 and rb - e_ >= 12 * u:
                        r_ = int(30 * u)
                        foot = ((paper_g - gray[max(0, a0 + rb - int(5 * u)):a0 + rb, max(0, ci - r_):ci + r_]) > max(6.0, 0.4 * (paper_g - g_all))).any(0)
                        m_ = min(ci, r_)
                        l_, q_ = m_, m_
                        while l_ > 0 and foot[l_ - 1]:
                            l_ -= 1
                        while q_ < len(foot) - 1 and foot[q_ + 1]:
                            q_ += 1
                        if tw + 4 * u <= q_ - l_ + 1 <= 24 * u:
                            rb = max(ra, rb - int(45 * u)) + int(z_[0])
                if rb - ra < 0.9 * Lmin or on[ra:rb].mean() < 0.9:
                    continue
                seg_mn = mn[ra:rb]
                g = float(np.percentile(seg_mn, 20))
                col = line_color(horiz, ci, a0 + ra, a0 + rb, seg_mn)
                # 굵은 색 선(빨간 밑줄, 초록 상자 테두리)은 기존 방식(색 면 나누기)으로. 가는 색 선(1~3px 파란 상자 테두리)은
                # 색 면 나누기에서 제 색 무리가 안 생겨 검정으로 뭉개지고 점선처럼 끊겼다(교과서 예시 탐구 칸) → 여기서 선으로
                if float(col.max() - col.min()) > 24 and tw > thin_col:
                    continue
                # 글자 속 가로획('동쪽에'의 ㅗ 획들이 번져 이어진 것)은 선 바로 위와 아래 양쪽에 잉크가 함께 붙어 있다(ㄷ·ㅇ·ㅉ·ㄱ).
                # 진짜 선(밑줄·상자 변·표 괘선)은 위아래가 대부분 비어 있고 양쪽에 다 붙는 곳은 교차점뿐이다
                d1 = int(tw / 2) + 3
                both = None
                for d in (d1, d1 + 2):
                    if horiz:
                        up = gray[max(0, ci - d), a0 + ra:a0 + rb] if ci - d >= 0 else None
                        dn = gray[min(H - 1, ci + d), a0 + ra:a0 + rb] if ci + d < H else None
                    else:
                        up = gray[a0 + ra:a0 + rb, max(0, ci - d)] if ci - d >= 0 else None
                        dn = gray[a0 + ra:a0 + rb, min(W - 1, ci + d)] if ci + d < W else None
                    if up is None or dn is None:
                        continue
                    thr_ = max(6.0, 0.4 * (paper_g - g))
                    bb = ((paper_g - up) > thr_) & ((paper_g - dn) > thr_)
                    both = bb if both is None else (both | bb)
                if both is not None and both.mean() > 0.3:
                    continue
                # 짧은 선: 글자 밑줄기('프로모'의 ㅡ·ㅗ·ㅁ 바닥이 나란한 것)는 글자 사이에서 옅어진다(진짜 선은 0.9 이상)
                ln_ = dark[max(0, ci - 1):ci + 2, a0 + ra:a0 + rb].max(0) if horiz else dark[a0 + ra:a0 + rb, max(0, ci - 1):ci + 2].max(1)
                even_ = float(np.percentile(ln_, 6)) / max(1.0, float(np.median(ln_)))
                if horiz and rb - ra < 1.6 * Lmin and even_ < 0.8:
                    continue
                sw = float(np.clip(float(band.sum()) / max(paper_g - g, 1.0), 0.8, max(1.0, tw)))
                found.append(dict(h=horiz, c=ctr, a=float(a0 + ra), b=float(a0 + rb), tw=tw, sw=sw, g=g, col=col))

    hs = [f for f in found if f["h"]]
    vs = [f for f in found if not f["h"]]

    def ov(a1, b1, a2, b2):
        return max(0.0, min(b1, b2) - max(a1, a2))

    def cover(m_, thr):
        """가장 길게 이어진 잉크 구간(3px 이하 틈은 이어 봄)이 차지하는 비율."""
        rs = _runs((paper_g - m_) > thr, 3)
        if not rs:
            return 0.0
        return max(rb - ra for ra, rb in rs) / max(1, len(m_))

    ext = 3 * tol  # 모서리 잉크가 조금 빠져 선 끝이 안쪽에서 끝나도 같은 모서리로 본다

    # 짧은 변 채우기: 끝이 맞는 두 평행선 사이에 수직으로 잉크가 이어져 있으면 그 변을 더한다(점수 칸처럼 Lmin보다 짧은 변)
    def complete(par, perp, horiz_par):
        add = []
        par = sorted(par, key=lambda f: f["c"])
        for i, t in enumerate(par):
            for bt in par[i + 1:]:
                gap = bt["c"] - t["c"]
                if gap < 8 * u:
                    continue
                if gap > 0.6 * (H if horiz_par else W):
                    break
                for end in ("a", "b"):
                    if abs(t[end] - bt[end]) > ext:
                        continue
                    q0, q1 = min(t[end], bt[end]) - tol, max(t[end], bt[end]) + tol
                    if any(q0 - tol <= p["c"] <= q1 + tol and ov(p["a"], p["b"], t["c"], bt["c"]) >= 0.85 * gap
                           for p in perp + add):
                        continue
                    lo_, hi_ = int(t["c"] + 1), int(bt["c"])
                    thr = max(6.0, 0.4 * (paper_g - max(t["g"], bt["g"])))
                    best = None
                    for q in range(int(q0), int(q1) + 1):
                        if not (1 <= q < (W if horiz_par else H) - 1):
                            continue
                        m_ = along(not horiz_par, q, lo_, hi_)
                        fr = cover(m_, thr) if len(m_) else 0.0
                        if best is None or fr > best[0]:
                            best = (fr, q, m_)
                    if best and best[0] >= 0.9:
                        col = line_color(not horiz_par, best[1], lo_, hi_, best[2])
                        if float(col.max() - col.min()) > 24 and t["tw"] > thin_col:
                            continue
                        add.append(dict(h=not horiz_par, c=best[1] + 0.5, a=t["c"], b=bt["c"], tw=t["tw"],
                                        sw=(t["sw"] + bt["sw"]) / 2, g=float(np.percentile(best[2], 20)), col=col))
        return add

    vs += complete(hs, vs, True)
    hs += complete(vs, hs, False)

    # 상자 만들기: 위·아래 선과, 그 양 끝 가까이에서 위부터 아래까지 이어진 세로 선 둘이 있으면 <rect>
    rects, used, sides, arcs = [], set(), [], []
    hs_sorted = sorted(range(len(hs)), key=lambda k: hs[k]["c"])
    for ii, ti in enumerate(hs_sorted):
        t = hs[ti]
        for bi in hs_sorted[ii + 1:]:
            bt = hs[bi]
            gap = bt["c"] - t["c"]
            if gap < 8 * u:
                continue
            if gap > 0.6 * H:
                break
            if ov(t["a"], t["b"], bt["a"], bt["b"]) < 0.85 * max(t["b"] - t["a"], bt["b"] - bt["a"]):
                continue

            def reach(v):
                """세로선이 위·아래 선까지 닿는가. 표 위에 떨어져 있는 제목 줄은 끝이 나란해도 그 사이가 빈 종이다
                (긴 표에서는 그 틈이 전체의 15%도 안 돼, 제목 줄과 표를 없는 선으로 이었다, 1055)"""
                for p, q in ((t["c"], v["a"]), (v["b"], bt["c"])):
                    if q - p > max(ext, 16 * u):
                        m_ = along(False, int(min(max(v["c"], 0), W - 1)), int(p + tol), int(q))
                        if len(m_) and float((paper_g - m_ > max(6.0, 0.3 * (paper_g - v["g"]))).mean()) < 0.5:
                            return False
                return True

            def side(ends):
                # 둥근 모서리면 위·아래 선이 모서리보다 반지름만큼 안에서 끝난다 → 조금 더 멀리까지 본다
                cs = [k for k, v in enumerate(vs) if min(abs(v["c"] - e) for e in ends) <= max(ext, 24 * u)
                      and ov(v["a"], v["b"], t["c"], bt["c"]) >= 0.85 * gap and reach(v)]
                return min(cs, key=lambda k: min(abs(vs[k]["c"] - e) for e in ends)) if cs else None
            li, ri = side((t["a"], bt["a"])), side((t["b"], bt["b"]))
            if li is None or ri is None or li == ri:
                continue
            l_, r_ = vs[li], vs[ri]

            def inner(f):
                """상자보다 조금 좁은 안쪽 표의 윗줄·아랫줄인가: 한 끝이라도 상자 옆변에 못 미치고, 거기 다른 세로선이 닿아 있다
                (상자 속 표의 윗줄을 상자의 변으로 보아 표 줄이 상자 끝까지 튀어나갔다, 1053)"""
                def stops(e, s_):
                    return abs(e - s_["c"]) > ext and any(v is not s_ and abs(v["c"] - e) <= ext and v["a"] - ext <= f["c"] <= v["b"] + ext for v in vs)
                return stops(f["a"], l_) or stops(f["b"], r_)
            if inner(t) or inner(bt):
                continue
            wd = r_["c"] - l_["c"]
            # 한 변은 80%만 이어져도 된다(윗변 왼쪽을 '탐구' 같은 딱지가 덮는다)
            c_t, c_b = ov(t["a"], t["b"], l_["c"], r_["c"]) / wd if wd > 0 else 0, ov(bt["a"], bt["b"], l_["c"], r_["c"]) / wd if wd > 0 else 0
            if wd < 8 * u or min(c_t, c_b) < 0.8 or max(c_t, c_b) < 0.85:
                continue
            four = (t, bt, l_, r_)
            sw = float(np.mean([f["sw"] for f in four]))
            col = np.median([f["col"] for f in four], axis=0)
            # 둥근 모서리: 변들이 모서리 앞에서 같은 만큼 일찍 끝나면 그 거리가 반지름이다(덮인 변 끝 등 튀는 값은 가운데값으로 거름)
            ins = [t["a"] - l_["c"], r_["c"] - t["b"], bt["a"] - l_["c"], r_["c"] - bt["b"],
                   l_["a"] - t["c"], bt["c"] - l_["b"], r_["a"] - t["c"], bt["c"] - r_["b"]]
            rx = float(np.median(ins))
            if not (rx >= max(5.0, 6 * u, 2.5 * sw) and sum(abs(v - rx) <= max(3.0, 0.35 * rx) for v in ins) >= 5):
                rx = 0.0
            if rx:   # 모서리 잉크가 옅게 찍혀 변이 일찍 끝난 각진 상자가 많다 → 꼭짓점이 비고 호 위에 잉크가 있는 모서리가 셋은 돼야 둥글다
                full_ = paper_g - float(np.median([f["g"] for f in four]))
                n_ = 0
                for cx_, cy_, sx_, sy_ in ((l_["c"], t["c"], 1, 1), (r_["c"], t["c"], -1, 1), (l_["c"], bt["c"], 1, -1), (r_["c"], bt["c"], -1, -1)):
                    def ink_at(d_, w_):
                        yy, xx = int(cy_ + sy_ * d_), int(cx_ + sx_ * d_)
                        w_ = dark[max(0, yy - w_):yy + w_ + 1, max(0, xx - w_):xx + w_ + 1]
                        return float(w_.max()) if w_.size else 0.0
                    w = 1 + int(min(3, 0.1 * rx))
                    n_ += ink_at(0, max(1, int(0.12 * rx))) < 0.45 * full_ and ink_at(0.293 * rx, w) >= 0.5 * full_
                if n_ < 3:
                    rx = 0.0
            rx = min(rx, 0.5 * min(wd, gap))
            rects.append(dict(type="rect", x=l_["c"], y=t["c"], w=wd, h=gap, rx=round(rx, 1),
                              sw=round(sw, 2), bgr=np.clip(col, 0, 255).astype(np.uint8), stroke=1, rule=True,
                              shape=True))
            if rx > 0:
                g_ = float(np.median([f["g"] for f in four]))
                tw_ = max(f["tw"] for f in four)
                for cx_, cy_ in ((l_["c"] + rx, t["c"] + rx), (r_["c"] - rx, t["c"] + rx),
                                 (l_["c"] + rx, bt["c"] - rx), (r_["c"] - rx, bt["c"] - rx)):
                    arcs.append((cx_, cy_, rx, tw_, dict(g=g_, col=col)))
            # 지울 곳: 상자 네 변 전체(모서리에 빠진 잉크 조각까지)
            # (찾은 선 끝에서 ext까지만 늘려 지운다 — 모서리까지 무조건 지우면 변을 덮은 딱지('탐구')에 흰 줄이 났다.
            #  둥근 모서리는 아래 arcs가 지운다)
            sides += [dict(t, a=max(l_["c"], t["a"] - ext), b=min(r_["c"], t["b"] + ext)),
                      dict(bt, a=max(l_["c"], bt["a"] - ext), b=min(r_["c"], bt["b"] + ext)),
                      dict(l_, a=max(t["c"], l_["a"] - ext), b=min(bt["c"], l_["b"] + ext)),
                      dict(r_, a=max(t["c"], r_["a"] - ext), b=min(bt["c"], r_["b"] + ext))]
            box = (l_["c"] - ext, t["c"] - ext, r_["c"] + ext, bt["c"] + ext)
            for kind, k_, f in (("h", ti, t), ("h", bi, bt), ("v", li, l_), ("v", ri, r_)):
                # 상자 밖으로 이어지는 선(표의 괘선, 단 나눔 선)은 선으로도 남긴다
                if f["h"] and f["a"] >= box[0] and f["b"] <= box[2] or not f["h"] and f["a"] >= box[1] and f["b"] <= box[3]:
                    used.add((kind, k_))
            break  # 위 선 하나에 가장 가까운 아래 선 하나만(표의 칸은 칸마다 상자)

    out, kill = [], np.zeros((H, W), np.uint8)

    def killable(ys, xs, f):
        """선 띠 안에서 지울 픽셀: 선보다 밝거나(번진 가장자리·종이), 선과 색이 비슷한 것.
        선 위에 얹힌 다른 색(상자 윗변을 덮은 파란 딱지, 제목 글자)은 남긴다 — 예전엔 '선보다 30 넘게 진하지 않으면'
        지워서 딱지 가운데에 흰 줄이 났다."""
        reg = gray[ys, xs]
        col_ = np.asarray(f["col"], np.float32)
        lg = float(col_ @ np.array([0.114, 0.587, 0.299], np.float32))
        near = (np.linalg.norm(flat[ys, xs].astype(np.float32) - col_, axis=-1) < 30) & (reg > lg - 20)
        return ((reg > lg + 8) | near | (reg > f["g"] - 30) & (lg < 100)).astype(np.uint8)

    def erase(f):
        c, a, b = f["c"], max(0, int(f["a"]) - 2), int(f["b"]) + 3
        lo_, hi_ = int(c - f["tw"] / 2 - 1.5), int(c + f["tw"] / 2 + 2.5)
        if f["h"]:
            sl = (slice(max(0, lo_), hi_), slice(a, b))
        else:
            sl = (slice(a, b), slice(max(0, lo_), hi_))
        kill[sl] |= killable(sl[0], sl[1], f)

    for f in sides:
        erase(f)
    # 둥근 모서리의 호(곧은 변을 지울 때 남는 부분): 모서리 쪽 사분면의 고리 띠만
    for cx_, cy_, r_, tw_, fa in arcs:
        m_ = int(r_ + tw_ + 4)
        x0_, y0_ = max(0, int(cx_) - m_), max(0, int(cy_) - m_)
        x1_, y1_ = min(W, int(cx_) + m_ + 1), min(H, int(cy_) + m_ + 1)
        yy_, xx_ = np.mgrid[y0_:y1_, x0_:x1_].astype(np.float32)
        dd_ = np.hypot(xx_ - cx_, yy_ - cy_)
        band_ = (dd_ >= r_ - tw_ / 2 - 4) & (dd_ <= r_ + tw_ / 2 + 4.5)   # 반지름 어림이 몇 px 틀려도
        # 사분면: 상자 가운데에서 멀어지는 쪽(이 모서리)
        rc =[(r["x"] + r["w"] / 2, r["y"] + r["h"] / 2) for r in rects
              if r["x"] - 1 <= cx_ <= r["x"] + r["w"] + 1 and r["y"] - 1 <= cy_ <= r["y"] + r["h"] + 1]
        if not rc:
            continue
        qx = (xx_ - cx_) * np.sign(cx_ - rc[0][0]) >= -1
        qy = (yy_ - cy_) * np.sign(cy_ - rc[0][1]) >= -1
        sel_ = band_ & qx & qy & (killable(slice(y0_, y1_), slice(x0_, x1_), fa) > 0)
        kill[y0_:y1_, x0_:x1_] |= sel_.astype(np.uint8)
    for kind, arr in (("h", hs), ("v", vs)):
        for k_, f in enumerate(arr):
            c, a, b = f["c"], f["a"], f["b"]
            if (c < 4 or c > (H if f["h"] else W) - 4):  # 용지 가장자리
                continue
            erase(f)
            if (kind, k_) in used:
                continue
            seg = dict(type="line", x1=a, y1=c, x2=b, y2=c) if f["h"] else dict(type="line", x1=c, y1=a, x2=c, y2=b)
            seg.update(sw=round(f["sw"], 2), bgr=np.clip(f["col"], 0, 255).astype(np.uint8), stroke=True, rule=True,
                       shape=f["g"] < 95)
            out.append(seg)
    out = rects + out
    if not out:
        return [], flat
    cleaned = flat.copy()
    paper = np.percentile(flat.reshape(-1, 3), 90, axis=0).astype(np.uint8)
    cleaned[kill > 0] = paper
    return out, cleaned


def flatten_illumination(img):
    """그림자·색온도 제거. 타일별 '종이 밝기'를 구해 부드러운 면으로 만들고 나눈다.
    색이 있는 타일(연노랑 상자 등)과 너무 어두운 타일은 종이가 아니라고 보고 건너뛰므로 색 면은 보존된다."""
    h, w = img.shape[:2]
    t = max(12, int(round(w / 80)))
    gh, gw = h // t, w // t
    small = cv2.resize(img[:gh * t, :gw * t], (gw * 6, gh * 6), interpolation=cv2.INTER_AREA)
    tiles = np.percentile(small.reshape(gh, 6, gw, 6, 3).astype(np.float32), 85, axis=(1, 3))
    lum = tiles.mean(2)
    yy, xx = np.mgrid[0:gh, 0:gw].astype(np.float32)
    x, y = xx.ravel() / gw * 2 - 1, yy.ravel() / gh * 2 - 1
    A = np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], 1)
    v, wgt = lum.ravel(), np.ones(gh * gw, np.float32)
    for _ in range(8):  # 위쪽 포락선(=종이)을 향해 가는 강건 적합
        coef, *_ = np.linalg.lstsq(A * wgt[:, None], v * wgt, rcond=None)
        r = v - A @ coef
        s = 1.4826 * np.median(np.abs(r[wgt > 0.5])) + 0.5
        wgt = (r > -2.5 * s).astype(np.float32)
    S0 = (A @ coef).reshape(gh, gw)
    chroma = tiles / np.maximum(lum, 1)[..., None]
    pch = np.median(chroma.reshape(-1, 3)[wgt > 0.5], axis=0)
    dev = np.abs(chroma - pch).max(2)
    paper = ((lum > 0.6 * S0) & (dev < 0.05)).astype(np.float32)
    num = cv2.GaussianBlur(tiles * paper[..., None], (0, 0), 2.5)
    den = cv2.GaussianBlur(paper, (0, 0), 2.5)
    a = np.clip(den / 0.2, 0, 1)[..., None]
    bg = num / np.maximum(den, 1e-3)[..., None] * a + (S0[..., None] * pch) * (1 - a)
    bg = cv2.resize(bg, (w, h), interpolation=cv2.INTER_CUBIC)
    out = cv2.divide(img.astype(np.float32), cv2.max(bg.astype(np.float32), 1.0), scale=255 * 1.03)
    return np.clip(out, 0, 255, out=out).astype(np.uint8)


def even(img):
    """종이가 이미 고르게 흰가: 다른 앱이 보정한 스캔이나 글로 만든 PDF(사용자, 1064: "색 변환이나 크기 맞추기는 다른 앱들도 거치는 과정이니")"""
    h, w = img.shape[:2]
    gw, gh = 80, max(20, int(80 * h / w))
    s = cv2.resize(img, (gw * 6, gh * 6), interpolation=cv2.INTER_AREA).reshape(gh, 6, gw, 6, 3).transpose(0, 2, 1, 3, 4).reshape(gh, gw, 36, 3)
    t = np.percentile(s, 85, axis=2)                       # 칸마다 글자 사이의 바탕 밝기
    pale = (t.min(2) > 205) & (np.ptp(t, axis=2) < 10)     # 종이로 보이는 데(옅은 그늘까지)
    return bool(pale.mean() > 0.4 and (t.min(2)[pale] >= 251).mean() > 0.97)


def light_flat(img):
    """이미 편 그림(불러온 PDF)의 조명 고르기(1063). 종이가 흰 데는 사진과 똑같이 고르지만, 꾸민 바탕(노란 머리말, 전면 사진)은
    그대로 둔다: 바탕색을 그늘로 보고 나누면 노랑이 하얗게 날아가며 글자까지 가늘어졌다"""
    import backdrop
    if even(img):
        return img.copy()
    h, w = img.shape[:2]
    k = min(1.0, 1000 / w)
    s = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    px = s.reshape(-1, 3)[::7].astype(np.float32)
    pale = px[(px.min(1) > 170) & (np.ptp(px, axis=1) < 26)]                        # 종이색: 밝고 색 기운 없는 것
    paper = np.percentile(pale, 75, axis=0) if len(pale) > 0.03 * len(px) else np.float32([255, 255, 255])
    v = s.shape[1] / 1654.0
    z = np.clip(s / np.maximum(paper, 1) * 255, 0, 255).astype(np.uint8)
    keep = backdrop.region(z, backdrop._base(z, v), v, 16)
    if keep is None:
        return flatten_illumination(img)
    if 1 - keep.mean() < 0.12:
        return img.copy()
    a = np.clip(cv2.GaussianBlur(cv2.dilate(keep, np.ones((3, 3), np.uint8)).astype(np.float32), (0, 0), 1.5), 0, 1)
    a = cv2.resize(a, (w, h), interpolation=cv2.INTER_LINEAR)[..., None]
    rest = img.copy()                                                            # 종이 밝기는 흰 데에서만 잰다
    m = cv2.resize(cv2.dilate(keep, np.ones((5, 5), np.uint8)), (w, h), interpolation=cv2.INTER_NEAREST) > 0
    rest[m] = np.clip(paper, 0, 255).astype(np.uint8)
    own = np.clip(img.astype(np.float32) / np.maximum(paper, 1) * 255, 0, 255)      # 사진의 흰 데가 둘레의 흰 종이와 이어지게
    return np.clip(flatten_illumination(rest).astype(np.float32) * (1 - a) + own * a, 0, 255).astype(np.uint8)


# ─────────────────────────────────────────────────────────────────────────────
# 2. 색 면 분할
# ─────────────────────────────────────────────────────────────────────────────
def to_lab(bgr):
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab[..., 0] *= 100.0 / 255.0
    lab[..., 1:] -= 128.0
    return lab


def lab_to_bgr(c):
    px = np.array([[[c[0] * 255 / 100, c[1] + 128, c[2] + 128]]], np.float32)
    return cv2.cvtColor(np.clip(px, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)[0, 0]


def to_hex(bgr):
    return "#%02x%02x%02x" % (int(bgr[2]), int(bgr[1]), int(bgr[0]))


WHITE = np.array([100.0, 0.0, 0.0], np.float32)


def _find_palette(px, min_count, r_in=6.0, r_out=13.0, sharp=0.5, kmax=24):
    """평탄 픽셀들의 Lab 분포에서 '뾰족한' 봉우리만 팔레트로 뽑는다.
    단색 면은 좁게 뭉치고, 사진·그라디언트는 넓게 퍼지므로 후자는 걸러진다."""
    if len(px) == 0:
        return []
    BIN = 4.0
    dims = (27, 66, 66)
    q = np.floor((px + np.float32([0, 128, 128])) / BIN).astype(np.int64)
    q = np.clip(q, 0, np.array(dims) - 1)
    idx = np.ravel_multi_index(q.T, dims)
    rem = np.ones(len(px), bool)
    pal = []
    for _ in range(80):
        hist = np.bincount(idx[rem], minlength=int(np.prod(dims))).astype(np.float32).reshape(dims)
        for ax in range(3):  # [1,2,1] 평활
            hist = (2 * hist + np.roll(hist, 1, ax) + np.roll(hist, -1, ax)) / 4
        if hist.max() * 3 < min_count:
            break
        c = (np.array(np.unravel_index(hist.argmax(), dims), np.float32) + 0.5) * BIN - np.float32([0, 128, 128])
        for _ in range(3):
            d = np.linalg.norm(px - c, axis=1)
            m = rem & (d < r_in)
            if m.sum() == 0:
                break
            c = px[m].mean(0)
        d = np.linalg.norm(px - c, axis=1)
        n_in, n_out = int((rem & (d < r_in)).sum()), int((rem & (d < r_out)).sum())
        if n_in >= min_count and n_in / max(1, n_out) >= sharp and len(pal) < kmax:
            pal.append(c)
        rem &= d >= r_out
        if rem.sum() < min_count:
            break
    return pal


def picture_boxes(fg, photo, lab, u):
    """종이 위에 꽉 찬 네모로 놓인 사진의 상자들(1057, 사용자: "사진 같은 거를 하나로 처리 안하는 것 같아").
    밤하늘처럼 천천히 어두워지는 사진은 색 몇 개로 설명돼 버려, 물결 진 색 면 수십 조각이 되었다
    → 속이 꽉 찬 네모이고 색이 이쪽 끝에서 저쪽 끝까지 끊기는 데 없이 이어져 변하면(또는 사진 조각을 품었으면) 통째로 사진 한 장이다."""
    n, _, st, _ = cv2.connectedComponentsWithStats(fg.astype(np.uint8), connectivity=4)
    out = []
    for i in range(1, n):
        x, y, w, h, area = (int(v) for v in st[i])
        if min(w, h) < 70 * u or area < 0.86 * w * h:
            continue
        m = fg[y:y + h, x:x + w]
        r0, c0 = np.flatnonzero(m.mean(1) > 0.6), np.flatnonzero(m.mean(0) > 0.6)
        if not len(r0) or not len(c0):
            continue
        x, y, w, h = x + int(c0[0]), y + int(r0[0]), int(c0[-1] - c0[0]) + 1, int(r0[-1] - r0[0]) + 1
        if min(w, h) < 70 * u or fg[y:y + h, x:x + w].mean() < 0.93:   # 네 변이 곧은 네모(색칠한 원·별은 귀퉁이가 빈다)
            continue
        k = int(4 * u) + 2
        q = lab[y + k:y + h - k, x + k:x + w - k]
        gy, gx = max(6, min(24, q.shape[0] // 8)), max(6, min(24, q.shape[1] // 8))
        B = np.array([[np.median(c.reshape(-1, 3), 0) for c in np.array_split(r, gx, 1)] for r in np.array_split(q, gy, 0)], np.float32)
        P = B.reshape(-1, 3)
        c = P - P.mean(0)
        t = np.sort(c @ np.linalg.svd(c, full_matrices=False)[2][0])
        n_all = len(t)
        t = max(np.split(t, np.flatnonzero(np.diff(t) > 3.0) + 1), key=len)   # 사진 속의 뚜렷한 것(목성)은 빼고, 이어져 변하는 색만
        lo, hi = float(t[0]), float(t[-1])
        slope = hi - lo > 9 and len(t) > max(20, 0.65 * n_all)
        # 한 가지 색이 대부분이면(글이 든 노란 상자) 칠한 면이다
        slope = slope and max(np.searchsorted(t, v + 0.2 * (hi - lo)) - k_ for k_, v in enumerate(t)) < 0.5 * len(t)
        # 이웃 칸끼리는 조금씩만 달라야 이어진 색이다(표처럼 색 칸이 늘어선 것은 뚝뚝 끊긴다)
        step = np.concatenate([np.linalg.norm(np.diff(B, axis=0), axis=2).ravel(), np.linalg.norm(np.diff(B, axis=1), axis=2).ravel()])
        slope = slope and float(np.percentile(step, 85)) < 0.3 * (hi - lo) and (step > 0.12 * (hi - lo) / max(gx, gy)).mean() > 0.25
        if slope or (photo[y:y + h, x:x + w] > 0).mean() > 0.06:
            out.append((x, y, w, h))
    return out


def seamless(fg, lab, lbl, pal, u):
    """색이 나뉜 경계에 실제로는 경계가 없는 덩어리들(1060, 사용자: 목성 사진이 "항상 위아래로 2개로 쪼개졌거든. 그 그라데이션 때문인 것 같은데").
    칠한 도형은 두 색이 만나는 자리에서 색이 뚝 바뀌지만, 이어져 변하는 사진은 팔레트의 색만 바뀌고 그 자리의 색은 거의 그대로다.
    그런 '없는 경계'가 덩어리 크기에 견주어 길면 사진 한 장이다. [(덩어리 가면, x, y, w, h, 네모인가)]"""
    n, cc, st, _ = cv2.connectedComponentsWithStats(fg.astype(np.uint8), connectivity=4)
    big = [i for i in range(1, n) if min(st[i][2], st[i][3]) >= 60 * u and st[i][4] >= (60 * u) ** 2 and st[i][4] > 0.45 * st[i][2] * st[i][3]]
    if not big or len(pal) < 2:
        return []
    P = np.array([np.asarray(c, np.float32) for c in pal])
    D = np.linalg.norm(P[:, None] - P[None], axis=2)
    d, out = max(4, int(round(6 * u))), []
    for i in big:
        x, y, w, h, area = (int(v) for v in st[i])
        m, L = cc[y:y + h, x:x + w] == i, lbl[y:y + h, x:x + w]
        in_ = cv2.erode(m.astype(np.uint8), np.ones((2 * d + 1, 2 * d + 1), np.uint8)) > 0      # 가장자리의 번짐은 뺀다
        B = cv2.blur(lab[y:y + h, x:x + w].astype(np.float32), (d, d))
        fake = real = 0
        used = np.zeros(len(pal) + 1, np.int64)
        for a, b in ((np.s_[:, :-d], np.s_[:, d:]), (np.s_[:-d], np.s_[d:])):
            la, lb = L[a], L[b]
            at = in_[a] & in_[b] & (la != lb) & (la > 0) & (lb > 0)
            if not at.any():
                continue
            la, lb = la[at], lb[at]
            far = D[la - 1, lb - 1]
            step = np.linalg.norm(B[a][at] - B[b][at], axis=1)
            f_ = (step < 0.4 * far) & (far > 7)
            fake += int(f_.sum())
            real += int(((step > 0.6 * far) & (far > 7)).sum())
            used += np.bincount(la[f_], minlength=len(used)) + np.bincount(lb[f_], minlength=len(used))
        k = [v - 1 for v in np.flatnonzero(used > 0.05 * used.sum())] if fake else []
        # 경계 길이 = 어긋난 쌍 수 / 간격. 덩어리 폭의 반은 넘고, 진짜 경계보다 너무 적지 않아야 한다
        if len(k) >= 2 and fake / d > 0.5 * math.sqrt(area) and fake > 0.3 * real:
            out.append((m, x, y, w, h, area > 0.93 * w * h))
    return out


def segment(flat, u):
    """페이지를 라벨 맵으로 분할. 0=종이, k≥1=팔레트 색. 사진 같은 영역은 별도 마스크로 떼어 낸다.

    두꺼운 면과 가는 획을 따로 다룬다. 면은 안쪽의 균일한 픽셀(씨앗)에서 색을 얻고,
    획은 흐림 때문에 제 색이 안 나오므로 요소마다 '가장 진한 쪽'을 잉크색으로 본다.
    경계의 혼합색 픽셀은 마지막에 양쪽 색 중 가까운 쪽(=50% 경계)으로 보낸다.
    """
    den = cv2.medianBlur(flat, 3)
    lab = to_lab(den)
    dW = np.linalg.norm(lab - WHITE, axis=2)
    fg = dW > 9
    b = max(4, int(round(10 * u)))
    fg[:b] = fg[-b:] = False
    fg[:, :b] = fg[:, -b:] = False
    H, W = fg.shape
    k5 = np.ones((5, 5), np.uint8)
    ke = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    min_count = max(60, int(120 * u * u))

    # (a) 두꺼운 면의 안쪽(씨앗): 5x5 이웃이 균일한 픽셀
    rng = (cv2.dilate(den, k5).astype(np.int16) - cv2.erode(den, k5)).max(2)
    seeds = fg & (rng < 30)

    def palette_of(mask):
        spx = lab[mask]
        sub = spx[:: max(1, len(spx) // 400000)]
        pal = _find_palette(sub, max(20, int(min_count * len(sub) / max(1, len(spx)))))
        lbl = np.zeros((H, W), np.int32)
        unexp = np.zeros((H, W), bool)
        ys, xs = np.nonzero(mask)
        if len(ys) and pal:
            D = np.stack([np.linalg.norm(spx - c, axis=1) for c in pal], 1)
            ok = D.min(1) < 16
            lbl[ys[ok], xs[ok]] = D.argmin(1)[ok] + 1
            unexp[ys[~ok], xs[~ok]] = True
        elif len(ys):
            unexp[ys, xs] = True
        return pal, lbl, unexp

    # (b) 사진 영역: 평탄한데 어느 '뾰족한' 색으로도 설명되지 않는 픽셀이 넓게 뭉친 곳
    pal0, lbl0, unexplained = palette_of(seeds)
    photo = np.zeros((H, W), np.uint8)
    n, cc, st, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(unexplained.astype(np.uint8), cv2.MORPH_CLOSE, ke), 8)
    for i in range(1, n):
        if st[i][4] >= (40 * u) ** 2:
            photo[cc == i] = 1
    photos, boxes = [], picture_boxes(fg, photo, lab, u)
    for m_, x, y, w, h, sq in seamless(fg, lab, lbl0, pal0, u):
        if sq:
            boxes.append((x, y, w, h))
        else:
            photo[y:y + h, x:x + w][m_] = 1
    for x, y, w, h in boxes:
        photo[y:y + h, x:x + w] = 1
    if photo.any():  # 사진이 꽤(15%↑) 섞인 덩어리는 통째로 사진으로 본다. 단색 그림은 거의 100% 팔레트로 설명되므로
        # 이만큼 설명이 안 되면 사진·그라디언트다(사진 안의 밋밋한 부분이 색 면으로 잘못 떨어져 나가는 것을 막는다)
        n, cc, st, _ = cv2.connectedComponentsWithStats((fg | (photo > 0)).astype(np.uint8), 8)
        for i in np.unique(cc[photo > 0]):
            x, y, w, h, area = st[i]
            m = cc[y:y + h, x:x + w] == i
            if i and any(bx <= x + 4 and by <= y + 4 and x + w <= bx + bw + 4 and y + h <= by + bh + 4 for bx, by, bw, bh in boxes):
                continue
            if i == 0 or (photo[y:y + h, x:x + w][m] > 0).mean() < 0.15:
                m = m & (photo[y:y + h, x:x + w] > 0)
            photo[y:y + h, x:x + w][m] = 1
        cn, _ = cv2.findContours(photo, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(photo, cn, -1, 1, cv2.FILLED)
        photo = cv2.dilate(photo, np.ones((3, 3), np.uint8))
        for x, y, w, h in boxes:   # 네모난 사진은 귀퉁이까지 반듯하게
            photo[max(0, y - 1):y + h + 1, max(0, x - 1):x + w + 1] = 1
        photos = [cv2.boundingRect(c) for c in cn if cv2.contourArea(c) >= (40 * u) ** 2]
        photos = [(max(0, x - 1), max(0, y - 1), min(W, x + w + 1) - max(0, x - 1), min(H, y + h + 1) - max(0, y - 1))
                  for x, y, w, h in photos]
    pm = photo.astype(bool)
    fg &= ~pm

    # (a') 사진을 뺀 나머지로 팔레트를 다시 뽑는다(사진 속 색이 팔레트를 오염시키지 않게)
    pal, labels, unexplained = palette_of(seeds & ~pm)
    n_thick = len(pal)  # 여기까지는 두꺼운 면에서 얻은 색, 이후 추가분은 가는 획에서 추정한 색
    local = np.zeros((H, W, 3), np.float32)  # 라벨이 붙은 픽셀의 '그 자리 색'
    if pal:
        sm = labels > 0
        local[sm] = np.array(pal, np.float32)[labels[sm] - 1]

    def neighbors(ry, rx, r=7):
        """(ry, rx) 픽셀마다 r x r 안에 있는 라벨 k와 그 라벨의 그 자리 평균색을 차례로 내준다."""
        for k in range(1, len(pal) + 1):
            on_ = (labels == k).astype(np.uint8)
            bx, by, bw, bh = cv2.boundingRect(on_)
            if not bw:
                continue
            # 그 색이 있는 네모(와 둘레 r)만 본다: 색 면은 대개 쪽의 일부뿐인데 쪽 전체를 색마다 훑느라 오래 걸렸다(1054)
            X0, Y0, X1, Y1 = max(0, bx - r), max(0, by - r), min(W, bx + bw + r), min(H, by + bh + r)
            q = np.nonzero((ry >= Y0) & (ry < Y1) & (rx >= X0) & (rx < X1))[0]
            if not len(q):
                continue
            mk = on_[Y0:Y1, X0:X1].astype(np.float32)
            yy, xx = ry[q] - Y0, rx[q] - X0
            cnt = cv2.boxFilter(mk, -1, (r, r), normalize=False, borderType=cv2.BORDER_CONSTANT)[yy, xx]
            s = np.nonzero(cnt > 0.5)[0]
            if len(s):
                col = cv2.boxFilter(local[Y0:Y1, X0:X1] * mk[..., None], -1, (r, r), normalize=False, borderType=cv2.BORDER_CONSTANT)[yy[s], xx[s]]
                yield k, q[s], col / cnt[s, None]

    # (c) 면 가장자리의 번짐: '이웃 면의 색과 종이색을 섞은 색'으로 설명되는 픽셀은 섞인 비율 50%를 기준으로 면/종이에 붙인다.
    #     그렇게 설명되지 않는 픽셀(노란 면 옆의 검은 외곽선 등)만 다음 단계의 '획' 후보로 남는다.
    fringe = np.zeros((H, W), bool)
    # 단, 흐려진 가는 획(명조의 가로획)은 번짐이 아니다: 어느 한 방향으로 양옆(2px)보다 진한 '마루'면 섞인 비율이 50%보다
    # 낮아도 잉크로 둔다(1051: 옅게 찍힌 시험지에서 굵은 세로획 옆의 가로획이 모두 번짐으로 지워져 글자가 끊어졌다)
    ds = cv2.GaussianBlur(dW, (3, 3), 0)
    ridge = np.zeros((H, W), bool)
    for dy, dx in ((0, 2), (2, 0), (2, 2), (2, -2)):
        sh = lambda sy, sx: cv2.warpAffine(ds, np.float32([[1, 0, sx], [0, 1, sy]]), (W, H), borderMode=cv2.BORDER_REPLICATE)
        ridge |= ds - np.maximum(sh(dy, dx), sh(-dy, -dx)) > 5
    dark_pal = lambda k: np.linalg.norm(np.array(pal, np.float32)[k - 1] - WHITE, axis=-1) > 35
    it = 0
    while pal and it < 4:  # 7x7로 세 번까지, 마지막 한 번은 넓게(굵은 흰 글자 속 좁은 틈처럼 면에서 조금 떨어진 번짐까지)
        r = 7 if it < 3 else 17
        ry, rx = np.nonzero(fg & (labels == 0) & ~unexplained & ~fringe)
        if not len(ry):
            break
        px = lab[ry, rx] - WHITE
        best_r = np.full(len(ry), 12.0, np.float32)
        best_k, best_t = np.zeros(len(ry), np.int32), np.zeros(len(ry), np.float32)
        for k, idx, col in neighbors(ry, rx, r):
            v = col - WHITE
            t = (px[idx] * v).sum(1) / np.maximum((v * v).sum(1), 1e-6)
            resid = np.linalg.norm(px[idx] - np.clip(t, 0, 1)[:, None] * v, axis=1)
            upd = resid < best_r[idx]
            best_r[idx[upd]], best_k[idx[upd]], best_t[idx[upd]] = resid[upd], k, t[upd]
        on = (best_k > 0) & (best_t >= 0.5)
        on |= (best_k > 0) & (best_t >= 0.2) & ridge[ry, rx] & dark_pal(np.maximum(best_k, 1))
        off = (best_k > 0) & ~on
        changed = bool(on.any() or off.any())
        if changed:
            labels[ry[on], rx[on]] = best_k[on]
            local[ry[on], rx[on]] = np.array(pal, np.float32)[best_k[on] - 1]
            fringe[ry[off], rx[off]] = True
        it = it + 1 if changed else (4 if r == 17 else 3)  # 더 바뀔 게 없으면 바로 넓은 반경으로
    fg &= ~fringe

    # (d) 가는 구조(글자 획·선): 요소마다 '바탕에서 가장 먼 색'을 잉크색으로 본다.
    #     바탕은 요소를 둘러싼 것 — 보통은 종이지만, 색 면 위에 놓인 글자(남색 띠 위의 노란 글자)는 그 면이 바탕이다
    thin = fg & (labels == 0) & ~unexplained
    n, cc, st, _ = cv2.connectedComponentsWithStats(thin.astype(np.uint8), 8)
    comp_ink, comp_w = np.zeros((n, 3), np.float32), np.zeros(n, np.float32)
    comp_bg, comp_kb = np.tile(WHITE, (n, 1)), np.zeros(n, np.int32)
    pal_arr = np.array(pal, np.float32).reshape(-1, 3)
    for i in range(1, n):
        x, y, w, h, area = st[i]
        if area < 4:
            continue
        X0, Y0, X1, Y1 = max(0, x - 2), max(0, y - 2), min(W, x + w + 2), min(H, y + h + 2)
        m = (cc[Y0:Y1, X0:X1] == i).astype(np.uint8)
        ring = labels[Y0:Y1, X0:X1][cv2.dilate(m, k5) > m]
        if len(ring) and len(pal_arr):
            kb = int(np.bincount(ring, minlength=len(pal_arr) + 1).argmax())
            if kb > 0 and (ring == kb).mean() > 0.6:
                comp_bg[i], comp_kb[i] = pal_arr[kb - 1], kb
        px = lab[Y0:Y1, X0:X1][m > 0]
        d = np.linalg.norm(px - comp_bg[i], axis=1)
        comp_ink[i] = np.median(px[d >= np.percentile(d, 70)], axis=0)
        comp_w[i] = area

    def cdist(a, c, bg, wa=0.6):
        """색 차이. 단, '잉크 c가 바탕 bg 쪽으로 섞이는 방향'의 차이는 wa배로 덜 센다(가는 획은 흐려져 그 방향으로 끌려간다).
        흰 종이 위의 검은 글자라면 그 방향이 곧 밝기 축이다."""
        v = c - bg
        uhat = v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-6)
        d = a - c
        along = (d * uhat).sum(-1, keepdims=True)
        return np.sqrt((wa * along[..., 0]) ** 2 + ((d - along * uhat) ** 2).sum(-1))

    comp_label = np.zeros(n, np.int32)
    todo = comp_w > 0
    far = np.linalg.norm(comp_ink - comp_bg, axis=1)  # 바탕에서 얼마나 먼가(=얼마나 진한가)

    noise = todo & (comp_kb > 0) & (far < 25)  # 색 면 안의, 면과 거의 같은 색 조각 = 압축 잡음·얼룩 → 면의 일부
    comp_label[noise] = comp_kb[noise]
    todo &= ~noise
    if pal:
        # 같은 잉크라면 팔레트 색이 관측색보다 바탕에서 더(적어도 비슷하게) 멀어야 한다. 이 조건이 없으면
        # 회색 글자가 근처의 더 옅은 분홍 면과 같은 색으로 묶인다. 후보가 여럿이면 '섞이는 방향에서 벗어난 정도'가
        # 작은 쪽을 고른다(흐려진 검은 글자는 무채색 그대로다 → 남색 면이 아니라 검정)
        P = np.array(pal, np.float32)
        ok = np.stack([(np.linalg.norm(c - comp_bg, axis=1) >= far - 6) & (cdist(comp_ink, c, comp_bg) < 24) for c in P], 1)
        rank = np.where(ok, np.stack([cdist(comp_ink, c, comp_bg, 0.25) for c in P], 1), 1e9)
        hit = todo & ok.any(1)
        comp_label[hit] = rank.argmin(1)[hit] + 1
        todo &= ~hit
    while todo.any():
        i = int(np.argmax(np.where(todo, comp_w, 0)))
        if comp_w[todo].sum() < 0.5 * min_count and pal:
            D = np.stack([cdist(comp_ink, c, comp_bg) for c in np.array(pal, np.float32)], 1)
            comp_label[todo] = D.argmin(1)[todo] + 1
            break
        near = todo & (cdist(comp_ink, comp_ink[i], comp_bg) < 24)
        # 흐려진 가는 획보다 실제 잉크가 더 진하다: 군집에서 진한(바탕에서 먼) 쪽 대표값
        dark = near & (far >= (far[near] * comp_w[near]).sum() / comp_w[near].sum())
        c = (comp_ink[dark] * comp_w[dark, None]).sum(0) / comp_w[dark].sum()
        pal.append(c)
        comp_label[near] = len(pal)
        todo &= ~near
    ty, tx = np.nonzero(thin)
    ci = cc[ty, tx]
    ink, px = comp_ink[ci], lab[ty, tx]
    core = (comp_label[ci] > 0) & (np.linalg.norm(px - ink, axis=1) < 0.6 * np.linalg.norm(px - comp_bg[ci], axis=1))
    labels[ty[core], tx[core]] = comp_label[ci][core]  # 확실한 잉크(약 60% 이상)만 먼저, 나머지는 (e)에서
    local[ty[core], tx[core]] = ink[core]

    # (e) 남은 혼합색 픽셀: 7x7 안에 있는 라벨들의 '그 자리 색'과 종이 중 가장 가까운 쪽으로(=50% 경계).
    #     몇 번 반복해 좁은 틈(별 꼭지 안쪽 등)까지 이웃 색이 번져 들어가게 한다
    for _ in range(3 if pal else 0):
        ry, rx = np.nonzero(fg & (labels == 0))
        if not len(ry):
            break
        px = lab[ry, rx]
        best_d = np.linalg.norm(px - WHITE, axis=1)
        best = np.zeros(len(ry), np.int32)
        for k, idx, col in neighbors(ry, rx):
            d = np.linalg.norm(px[idx] - col, axis=1)
            upd = d < best_d[idx]
            best[idx[upd]], best_d[idx[upd]] = k, d[upd]
        got = best > 0
        if not got.any():
            break
        labels[ry[got], rx[got]] = best[got]
        local[ry[got], rx[got]] = np.array(pal, np.float32)[best[got] - 1]
    # 최종 색이 같은 항목(예: 두꺼운 검정과, 가는 획에서 추정한 '거의 검정')은 한 라벨로 합친다
    palette = np.array(pal, np.float32).reshape(-1, 3)
    bgr = [snap_color(c, i >= n_thick) for i, c in enumerate(palette)]
    remap, keep = np.zeros(len(pal) + 1, np.int32), []
    for i, c in enumerate(bgr):
        j = next((jj for jj, kk in enumerate(keep) if np.abs(bgr[kk].astype(int) - c.astype(int)).max() <= 6), None)
        if j is None:
            keep.append(i)
            j = len(keep) - 1
        remap[i + 1] = j + 1
    labels = remap[labels]
    thick = np.array([k < n_thick for k in keep], bool)
    return labels, palette[keep], [bgr[k] for k in keep], thick, photos, photo, lab


def estimate_blur(lab, labels, palette):
    """스캔의 흐림 정도(가우시안 σ, px)를 두꺼운 색 면의 가장자리에서 잰다.
    흐려진 계단 경계의 최대 기울기는 (색 차이)/(σ·√2π) 이므로 기울기를 재면 σ가 나온다. 잴 곳이 없으면 None."""
    dW = np.linalg.norm(lab - WHITE, axis=2)
    gx, gy = cv2.Sobel(dW, cv2.CV_32F, 1, 0, ksize=1) / 2, cv2.Sobel(dW, cv2.CV_32F, 0, 1, ksize=1) / 2
    g = cv2.dilate(np.hypot(gx, gy), np.ones((3, 3), np.uint8))
    k7, k3, est = np.ones((7, 7), np.uint8), np.ones((3, 3), np.uint8), []
    for k, c in enumerate(palette, 1):
        delta = float(np.linalg.norm(c - WHITE))
        if delta < 40:
            continue
        R = (labels == k).astype(np.uint8)
        T = cv2.dilate(cv2.erode(R, k7), k7) & R  # 폭 7px 이상인 부분만
        edge = (T > 0) & (cv2.dilate((labels == 0).astype(np.uint8), k3) > 0)  # 종이와 맞닿은 경계
        edge &= cv2.dilate(((labels != 0) & (labels != k)).astype(np.uint8), k7) == 0  # 다른 색이 근처에 없는 곳
        v = g[edge]
        if len(v) >= 200:
            est.append((len(v), delta / (np.median(v) * 2.5066)))
    if not est:
        return None
    w = np.array([e[0] for e in est], np.float64)
    return float(np.clip((np.array([e[1] for e in est]) * w).sum() / w.sum(), 0.3, 3.0))


def is_ghost_color(c):
    """옅은 회색(종이의 그늘·뒷면 비침·지운 글자 자국)인가. c는 Lab."""
    return bool(np.linalg.norm(c - WHITE) < 20 and math.hypot(c[1] - WHITE[1], c[2] - WHITE[2]) < 7)


def reclaim_faint(labels, palette, flat):
    """옅은 회색으로 묶인 자리 안의 번진 획을 잉크로 되돌린다(제자리에서 고치고, 되돌린 픽셀 수를 돌려준다).
    획이 촘촘한 글자('를', '률')는 흐린 스캔에서 획(밝기 155~185)과 그 사이(200~215)가 한 덩이로 보여 통째로 옅은 회색이 되고,
    그 덩이를 얼룩으로 여겨 지우면 획이 빠졌다(1051). 옆에 있는 잉크색과 종이의 가운데보다 진하거나, 가운데보다 조금 옅어도 양옆(2px)보다 진한 '마루'면 잉크로 본다.
    색 나누기에 쓴 그림은 중간값 필터로 가는 획이 옅어져 있으므로 원래 픽셀(flat)로 잰다."""
    if not len(palette):
        return 0
    P = np.asarray(palette, np.float32)
    ghost = [k + 1 for k, c in enumerate(P) if is_ghost_color(c)]
    inks = [k + 1 for k, c in enumerate(P) if c[0] < 60 and math.hypot(c[1] - WHITE[1], c[2] - WHITE[2]) < 14]   # 검정·회색 잉크만
    if not ghost or not inks:
        return 0
    g = np.isin(labels, ghost).astype(np.uint8)
    cnt = np.bincount(labels.ravel(), minlength=len(P) + 1)
    main = max(inks, key=lambda k: cnt[k])
    n, cc, st, _ = cv2.connectedComponentsWithStats(g, 8)
    k3, moved = np.ones((3, 3), np.uint8), 0
    H, W = labels.shape
    dark = 255.0 - cv2.GaussianBlur(cv2.cvtColor(flat, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 0.6)
    ridge = np.zeros((H, W), bool)
    for dy, dx in ((0, 2), (2, 0), (2, 2), (2, -2)):
        sh = lambda sy, sx: cv2.warpAffine(dark, np.float32([[1, 0, sx], [0, 1, sy]]), (W, H), borderMode=cv2.BORDER_REPLICATE)
        ridge |= dark - np.maximum(sh(dy, dx), sh(-dy, -dx)) > 10
    full = [255.0 - float(cv2.cvtColor(lab_to_bgr(c).reshape(1, 1, 3), cv2.COLOR_BGR2GRAY)[0, 0]) for c in P]   # 색마다 종이에서 얼마나 진한가
    ok = np.isin(np.arange(len(P) + 1), inks)
    for i in range(1, n):
        x, y, w, h, area = st[i]
        X0, Y0, X1, Y1 = max(0, x - 1), max(0, y - 1), x + w + 1, y + h + 1
        m = cc[Y0:Y1, X0:X1] == i
        lr = labels[Y0:Y1, X0:X1]
        ring = lr[(cv2.dilate(m.astype(np.uint8), k3) > 0) & ~m]
        c = np.bincount(ring, minlength=len(P) + 1) * ok
        k = int(c.argmax()) if c.any() else main
        t = dark[Y0:Y1, X0:X1] / max(1.0, full[k - 1])
        hit = m & ((t > 0.5) | (ridge[Y0:Y1, X0:X1] & (t > 0.32)))
        if hit.any():
            lr[hit] = k
            moved += int(hit.sum())
    return moved


def mark_reversed(labels, n_pal, u):
    """색 면 안에 갇힌 종이색 조각을 별도 라벨(n_pal+1, '흰 잉크')로 바꾼다 → 어두운 바탕의 흰 글자·무늬를 요소로 다룰 수 있다.
    조각을 둘러싼 색 덩어리가 조각보다 훨씬 넓고 두꺼운 '면'일 때만 해당한다(넓은 면 위의 흰 글자).
    테두리만 있는 상자의 안쪽이나 글자 속 빈 곳('ㅇ'의 속)은 둘러싼 것이 가는 획이므로 그대로 종이다."""
    H, W = labels.shape
    n, cc, st, _ = cv2.connectedComponentsWithStats((labels == 0).astype(np.uint8), 4)
    k3, hit, planes = np.ones((3, 3), np.uint8), False, {}
    for i in range(1, n):
        x, y, w, h, area = st[i]
        if area < 6 * u * u or h > 0.09 * H or w > 0.3 * W or x < 2 or y < 2 or x + w > W - 2 or y + h > H - 2:
            continue
        X0, Y0, X1, Y1 = x - 2, y - 2, x + w + 2, y + h + 2
        reg = labels[Y0:Y1, X0:X1]
        isl = (cc[Y0:Y1, X0:X1] == i).astype(np.uint8)
        rm = cv2.dilate(isl, k3) > isl
        ring = reg[rm]
        k = int(np.bincount(ring, minlength=n_pal + 2)[:n_pal + 1].argmax())
        if k == 0 or (ring == k).mean() < 0.8:
            continue
        if k not in planes:
            planes[k] = (*cv2.connectedComponentsWithStats((labels == k).astype(np.uint8), 8)[1:3], {})
        pcc, pst, thick = planes[k]
        j = int(np.bincount(pcc[Y0:Y1, X0:X1][rm & (reg == k)]).argmax())
        if pst[j][4] < max((6 if pst[j][4] >= (40 * u) ** 2 else 3) * area, (32 * u) ** 2):
            continue
        if j not in thick:  # 둘러싼 덩어리가 '면'인가(획이 아니라): 안쪽으로 12u 이상 들어갈 수 있어야 한다
            jx, jy, jw, jh = pst[j][:4]
            pm_ = cv2.copyMakeBorder((pcc[jy:jy + jh, jx:jx + jw] == j).astype(np.uint8), 1, 1, 1, 1, cv2.BORDER_CONSTANT)
            r_ = float(cv2.distanceTransform(pm_, cv2.DIST_L2, 3).max())
            thick[j] = r_ >= 12 * u and pst[j][4] >= (40 * u) ** 2
            if not thick[j] and r_ >= 5 * u and jh >= 28 * u and 0.85 * jh <= jw:
                # 문제 번호 상자(갈색 네모 속 흰 '70')는 숫자가 꽉 차 둘레가 얇다: 겉이 꽉 찬 네모이고 뚫린 데가 셋 중 하나가 안 되면 면이다
                # (흰 숫자를 못 보면 상자째 글자 '70'으로 읽어 바탕이 사라졌다, 1053)
                full = np.zeros_like(pm_)
                cv2.drawContours(full, cv2.findContours(pm_, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], -1, 1, -1)
                thick[j] = full.sum() >= 0.88 * jw * jh and pst[j][4] >= 0.7 * full.sum()
                if not thick[j] and jw >= 1.2 * jh and full.sum() >= 0.76 * jw * jh and pst[j][4] >= 0.6 * full.sum():
                    # 둥근 이름표(갈색 알약 속 흰 '교훈', 1061): 볼록하고 옆으로 길며 구멍이 둘 이상. 글자(O·D·B)는 옆으로 길지 않다
                    hull = np.zeros_like(pm_)
                    cv2.fillConvexPoly(hull, cv2.convexHull(cv2.findNonZero(pm_)), 1)
                    holes = cv2.connectedComponentsWithStats(((full > 0) & (pm_ == 0)).astype(np.uint8), 8)[2][1:, 4]
                    thick[j] = full.sum() >= 0.95 * hull.sum() and (holes >= 6 * u * u).sum() >= 2
        if not thick[j]:
            continue
        reg[isl > 0] = n_pal + 1
        hit = True
    return hit


def plates(comps, cmap, white, u):
    """흰 잉크(라벨 white) 조각을 속에 담은 꽉 찬 네모 덩어리의 번호들."""
    out = []
    ws = comps[comps[:, 0] == white]
    for i in np.nonzero((comps[:, 0] > 0) & (comps[:, 0] != white) & (comps[:, 4] >= 24 * u) & (comps[:, 3] >= 20 * u))[0]:
        _, x, y, w, h, a = [int(v) for v in comps[i]]
        if not len(ws) or not ((ws[:, 1] > x) & (ws[:, 2] > y) & (ws[:, 1] + ws[:, 3] < x + w) & (ws[:, 2] + ws[:, 4] < y + h)).any():
            continue
        m = (cmap[y:y + h, x:x + w] == i).astype(np.uint8)
        full = np.zeros_like(m)
        cv2.drawContours(full, cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], -1, 1, -1)
        if full.sum() >= 0.8 * w * h and a >= 0.5 * full.sum():
            out.append(int(i))
    return out


def snap_color(c, thin=False):
    """거의 검정이면 순수 검정으로. 가는 획은 흐려져 바탕색이 섞이므로 기준을 넓게 잡는다."""
    if c[0] < (34 if thin else 30) and math.hypot(c[1], c[2]) < (24 if thin else 12):
        return np.array([0, 0, 0], np.uint8)
    return lab_to_bgr(c)


def keep_dots(labels, gray, rej, min_area):
    """윤곽으로 남길 줄에 딸린 마침표·가운뎃점이 '너무 작은 조각'으로 버려지지 않게 한 겹 키운다(1056: '계산한다.'의 점이 사라졌다).
    홀로 떨어져 있고 속이 줄의 잉크만큼 진한 것만. 키운 점의 수를 돌려준다."""
    H, W = labels.shape
    n_ = 0
    for f in rej:
        if len(f.ids) < 4:
            continue
        x0, y0, x1, y1 = max(0, f.x0), max(0, f.y0), min(W, int(f.x0 + f.W + 0.8 * f.H)), min(H, int(f.y0 + 1.05 * f.H))
        lb = labels[y0:y1, x0:x1]
        n, cc, st, _ = cv2.connectedComponentsWithStats((lb > 0).astype(np.uint8), connectivity=8)
        ink = float(np.percentile(gray[y0:y1, x0:x1], 3))
        for i in range(1, n):
            x, y, w, h, a = st[i]
            if not 4 <= a < min_area or max(w, h) > 2 * min(w, h) or x < 2 or y < 2 or x + w > cc.shape[1] - 2 or y + h > cc.shape[0] - 2:
                continue
            sl = np.s_[y - 2:y + h + 2, x - 2:x + w + 2]
            m = cc[sl] == i
            if (cc[sl] > 0).sum() > m.sum() or float(gray[y0:y1, x0:x1][sl][m].min()) > ink + 45:
                continue
            g = cv2.dilate(m.astype(np.uint8), np.ones((2, 2), np.uint8)) > 0
            lb[sl][g] = int(np.bincount(lb[sl][m]).argmax())
            n_ += 1
    return n_


def label_components(labels, n_labels, min_area):
    """라벨별 연결 요소. 전역 id 맵과 (label, x, y, w, h, area) 표를 돌려준다."""
    cmap = np.zeros(labels.shape, np.int32)
    rows = [(0, 0, 0, 0, 0, 0)]
    for k in range(1, n_labels + 1):
        n, cc, st, _ = cv2.connectedComponentsWithStats((labels == k).astype(np.uint8), 8)
        base = len(rows) - 1
        keep = st[:, 4] >= min_area
        keep[0] = False
        remap = np.zeros(n, np.int32)
        ids = np.nonzero(keep)[0]
        remap[ids] = base + 1 + np.arange(len(ids))
        m = cc > 0
        cmap[m] = remap[cc[m]]
        for i in ids:
            rows.append((k, *st[i][:5]))
    return cmap, np.array(rows, np.int64)


# ─────────────────────────────────────────────────────────────────────────────
# 3. 글꼴 목록
# ─────────────────────────────────────────────────────────────────────────────
# 글꼴 파일에서 읽어 낸 것(어떤 글자가 들었나, 글자마다의 폭)은 파일이 그대로면 늘 같다. 변환할 때마다 글꼴 목록을 새로 만들면서
# 이것까지 버려 쪽마다 5초쯤을 다시 읽는 데 썼다(1054) → 앱이 떠 있는 동안 (파일, 번호)마다 하나를 같이 쓴다
_CMAPS, _ADVS = {}, {}


class _GlyphTable:
    """글꼴에 든 글자 번호들과 글자마다의 폭. fontTools는 글자 이름까지 만들어 글꼴마다 50ms쯤, 글자 폭을 크게 그려 재는 것은
    글자마다 1ms쯤(기기) 걸린다 → 글꼴 파일의 표(cmap 형식 4·12, hmtx)만 바로 읽는다. 모르는 꼴이면 ValueError(→ 옛 방식으로)."""
    __slots__ = ("code", "gid", "width", "upm")

    def __init__(self, path, index):
        import struct
        with open(path, "rb") as fh:
            head, base = fh.read(12), 0
            if head[:4] == b"ttcf":
                if index >= struct.unpack(">I", head[8:12])[0]:
                    raise ValueError("글꼴 번호")
                fh.seek(12 + 4 * index)
                base = struct.unpack(">I", fh.read(4))[0]
                fh.seek(base)
                head = fh.read(12)
            fh.seek(base + 12)
            recs = fh.read(16 * struct.unpack(">H", head[4:6])[0])
            at = {recs[k:k + 4]: struct.unpack(">II", recs[k + 8:k + 16]) for k in range(0, len(recs), 16)}

            def table(tag):
                if tag not in at:
                    raise ValueError(tag)
                fh.seek(at[tag][0])
                return fh.read(at[tag][1])
            t, hm = table(b"cmap"), table(b"hmtx")
            self.upm = float(struct.unpack(">H", table(b"head")[18:20])[0])
            nh = struct.unpack(">H", table(b"hhea")[34:36])[0]
        self.width = np.frombuffer(hm, ">u2", 2 * nh)[::2].astype(np.uint16)
        subs = {}
        for k in range(struct.unpack(">H", t[2:4])[0]):
            p, e, o = struct.unpack(">HHI", t[4 + 8 * k:12 + 8 * k])
            subs.setdefault((p, e), o)
        o = next((subs[k] for k in ((3, 10), (0, 6), (0, 4), (3, 1), (0, 3), (0, 2), (0, 1), (0, 0)) if k in subs), None)   # fontTools와 같은 차례
        fmt = struct.unpack(">H", t[o:o + 2])[0] if o is not None else -1
        if fmt == 12:
            n = struct.unpack(">I", t[o + 12:o + 16])[0]
            start, end, g0 = np.frombuffer(t, ">u4", 3 * n, o + 16).reshape(-1, 3).astype(np.int64).T
        elif fmt == 4:
            n = struct.unpack(">H", t[o + 6:o + 8])[0] // 2
            end = np.frombuffer(t, ">u2", n, o + 14).astype(np.int64)
            start, delta, roff = (np.frombuffer(t, ">u2", n, o + 16 + 2 * n * j).astype(np.int64) for j in (1, 2, 3))
        else:
            raise ValueError("cmap")
        ln = np.maximum(end - start + 1, 0)   # 구간이 수천 개인 한글 글꼴이 많아 한꺼번에 편다
        i = np.repeat(np.arange(n), ln)
        j = np.arange(len(i)) - np.repeat(np.cumsum(ln) - ln, ln)
        c = start[i] + j
        if fmt == 12:
            g = g0[i] + j
        else:
            words = np.frombuffer(t, ">u2", (len(t) - o) // 2, o).astype(np.int64)
            k = (16 + 6 * n) // 2 + i + roff[i] // 2 + j
            g = np.where(k < len(words), words[np.minimum(k, len(words) - 1)], 0)
            g = np.where(roff[i] == 0, (c + delta[i]) & 0xFFFF, np.where(g != 0, (g + delta[i]) & 0xFFFF, 0))
        ok = (g != 0) & ((c != 0xFFFF) | (fmt == 12))
        q = np.argsort(c[ok], kind="stable")
        self.code, self.gid = c[ok][q].astype(np.uint32), g[ok][q].astype(np.uint32)

    def find(self, ch):
        o = ord(ch)
        k = int(self.code.searchsorted(np.uint32(o)))
        return k if k < len(self.code) and self.code[k] == o else -1

    def __contains__(self, o):
        return self.find(chr(o)) >= 0

    def adv(self, ch):
        k = self.find(ch)
        return float(self.width[min(int(self.gid[k]), len(self.width) - 1)]) / self.upm if k >= 0 else None


def _glyph_table(path, index):
    t = _CMAPS.get((path, index))
    if t is None:
        try:
            t = _GlyphTable(path, index)
        except Exception:
            from fontTools.ttLib import TTFont
            try:
                tt = TTFont(path, fontNumber=index, lazy=True)
                try:
                    t = set(tt.getBestCmap())
                finally:
                    tt.close()
            except Exception:
                t = set()
        _CMAPS[(path, index)] = t
    return t


class Face:
    def __init__(self, d):
        self.__dict__.update(d)
        self._cache, self._cmap, self._gs = {}, None, None
        self._adv = _ADVS.setdefault((self.path, self.index, tuple(self.var or ())), {})

    def __getstate__(self):  # 편집용 저장(pickle): 글꼴 파일에서 다시 열 수 있는 것만
        d = {k: v for k, v in self.__dict__.items() if k not in ("_cache", "_cmap", "_gs", "_has")}
        d["_adv"] = dict(self._adv)
        return d

    def __setstate__(self, d):
        self.__dict__.update(d)
        self._cache, self._cmap, self._gs = {}, None, None
        self.__dict__.setdefault("_adv", {})

    def adv(self, ch):
        """글자 하나의 폭(em 단위, 반올림 없는 값). 아주 크게 놓고 재서 픽셀 반올림 오차를 없앤다."""
        a = self._adv.get(ch)
        if a is None:
            if self.var:
                a = self._var_adv(ch)
            else:   # 글꼴 파일에 적힌 폭(크게 그려 재면 1000분의 1로 반올림되고 훨씬 느리다)
                t = _glyph_table(self.path, self.index)
                a = t.adv(ch) if isinstance(t, _GlyphTable) else None
            if a is None:
                a = self.pil(1000.0).getlength(ch) / 1000.0
            self._adv[ch] = a
        return a

    def _var_adv(self, ch):
        """가변 글꼴의 글자 폭은 글꼴 파일의 표에서 직접 계산한다.
        옛 FreeType(안드로이드용 Pillow의 2.9.1)은 일부 가변 글꼴의 폭을 0에 가깝게 돌려줘서 글자가 한자리에 겹친다."""
        if self._gs is None:
            try:
                from fontTools.ttLib import TTFont
                tt = TTFont(self.path, fontNumber=self.index, lazy=True)
                axes = [a.axisTag for a in tt["fvar"].axes]
                self._gs = (tt.getGlyphSet(location=dict(zip(axes, self.var))), tt.getBestCmap(), float(tt["head"].unitsPerEm), tt)
            except Exception:
                self._gs = False
        if not self._gs:
            return None
        try:
            name = self._gs[1].get(ord(ch))
            return float(self._gs[0][name].width) / self._gs[2] if name else None
        except Exception:
            return None

    def supports(self, ch):
        """이 글꼴에 그 글자가 들어 있는가."""
        if self._cmap is None:
            self._cmap, self._has = _glyph_table(self.path, self.index), {}
        r = self._has.get(ch)
        if r is None:
            r = self._has[ch] = ord(ch) in self._cmap
        return r

    def pil(self, size=REF):
        key = round(min(20000.0, max(1.0, float(size))), 2) if size == size else 1.0      # 0에 가까운 크기는 FreeType이 'invalid ppem value'로 멈춘다(신문 1면이 통째로 실패)
        f = self._cache.get(key)
        if f is None:
            lay = getattr(ImageFont, "Layout", None)  # Pillow 9.1 이전에는 상수 이름이 달랐다
            eng = (lay.RAQM if RAQM else lay.BASIC) if lay else (ImageFont.LAYOUT_RAQM if RAQM else ImageFont.LAYOUT_BASIC)
            try:
                f = ImageFont.truetype(self.path, key, index=self.index, layout_engine=eng)
            except TypeError:  # Pillow 10.1 이전에는 글자 크기가 정수여야 했다 → 가장 가까운 정수 크기로 그린다
                f = ImageFont.truetype(self.path, max(1, int(round(key))), index=self.index, layout_engine=eng)
            if self.var:
                try:
                    f.set_variation_by_axes(self.var)
                except Exception:  # 가변 글꼴을 못 다루는 FreeType: 기본 굵기로 그려진다
                    pass
            f.face, f.px = self, key  # px: 조판에 쓰는 크기(소수 포함)
            if len(self._cache) > 9:
                self._cache.pop(next(k for k in self._cache if k not in (float(REF), float(REF_S), 1000.0)))
            self._cache[key] = f
        return f

    @property
    def label(self):
        return f"{self.family} {self.style}".strip()


def default_font_dirs():
    home = os.path.expanduser("~")
    s = platform.system()
    if s == "Windows":
        return [os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts"),
                os.path.join(os.environ.get("LOCALAPPDATA", ""), "Microsoft", "Windows", "Fonts")]
    if s == "Darwin":
        return ["/System/Library/Fonts", "/Library/Fonts", home + "/Library/Fonts"]
    return ["/usr/share/fonts", "/usr/local/share/fonts", home + "/.fonts", home + "/.local/share/fonts",
            "/usr/share/texmf/fonts/opentype", "/system/fonts", "/product/fonts", "/system_ext/fonts"]  # 뒤 셋은 안드로이드


def _name(tt, ids):
    nm = tt["name"]
    for i in ids:
        for plat, enc, lang in ((3, 1, 0x409), (1, 0, 0), (3, 10, 0x409)):
            r = nm.getName(i, plat, enc, lang)
            if r:
                return str(r)
    for i in ids:
        r = nm.getDebugName(i)
        if r:
            return r
    return ""


def _scan_font_file(path):
    from fontTools.ttLib import TTCollection, TTFont
    out = []
    n = 1
    if path.lower().endswith((".ttc", ".otc")):
        col = TTCollection(path, lazy=True)
        n = len(col.fonts)
        col.close()
    for i in range(n):
        tt = TTFont(path, fontNumber=i, lazy=True)
        try:
            out += _scan_face(tt, path, i)
        finally:
            tt.close()
    return out


def _scan_face(tt, path, i):
    out = []
    cmap = tt.getBestCmap() or {}
    # 한글 확인 글자는 자주 쓰는 2350자 안에서 고른다: 앱 글꼴 대부분은 크기를 줄이려고 2350자만 남겼다
    # (예전에 '힣'(2350자 밖)으로 확인해서, 그런 글꼴 30여 개가 한글 줄에 한 번도 쓰이지 못했다)
    scripts = [s for s, probe in (("latin", "AaZz09"), ("hangul", "가한글"), ("kana", "あア"), ("han", "漢字"))
               if all(ord(ch) in cmap for ch in probe)]
    if not scripts:
        return out
    os2 = tt["OS/2"] if "OS/2" in tt else None
    base = dict(path=path, index=i, family=_name(tt, (16, 1)), style=_name(tt, (17, 2)),
                weight=int(os2.usWeightClass) if os2 else 400,
                italic=bool(os2 and os2.fsSelection & 1) or bool(tt["post"].italicAngle),
                psname=_name(tt, (6,)), scripts=scripts, var=None,
                hangul_full=sum(1 for c in cmap if 0xAC00 <= c <= 0xD7A3) >= 11000)
    if "fvar" in tt:  # 가변 글꼴: 이름 붙은 인스턴스마다 후보로
        axes = [a.axisTag for a in tt["fvar"].axes]
        for inst in tt["fvar"].instances:
            d = dict(base)
            d["style"] = tt["name"].getDebugName(inst.subfamilyNameID) or base["style"]
            d["var"] = [float(inst.coordinates[a]) for a in axes]
            if "wght" in inst.coordinates:
                d["weight"] = int(round(inst.coordinates["wght"]))
            out.append(d)
    else:
        out.append(base)
    return out


_FONT_KEYS = {}


def load_fonts(dirs, cache_path=None):
    """글꼴 폴더를 훑어 후보 목록을 만든다(글꼴 파일별 결과는 캐시)."""
    # 이름의 v2: 한글 확인 방법을 바꿔서 예전 색인은 버리고 새로 훑는다
    cache_path = cache_path or os.path.join(CACHE_DIR or os.path.join(os.path.expanduser("~"), ".cache", "scan2svg"), "fonts_v3.json")
    try:
        with open(cache_path, encoding="utf-8") as fh:
            cache = json.load(fh)
    except Exception:
        cache = {}
    faces, dirty = [], False
    for d in dirs:
        if not d or not os.path.isdir(d):
            continue
        for root, _, files in os.walk(d):
            for fn in sorted(files):
                if not fn.lower().endswith((".ttf", ".otf", ".ttc", ".otc")):
                    continue
                p = os.path.join(root, fn)
                # 파일의 날짜는 앱을 업데이트할 때마다 바뀌어 글꼴 326개를 다시 훑게 된다 → 크기와 머리(표마다의 검사값이 든 곳)로 알아본다
                with open(p, "rb") as fh:
                    key = f"{p}|{zlib.crc32(fh.read(1024)):08x}|{os.path.getsize(p)}"
                if key not in cache:
                    try:
                        cache[key] = _scan_font_file(p)
                    except Exception as e:  # 깨진 글꼴은 건너뜀
                        cache[key] = []
                    dirty = True
                if _FONT_KEYS.get(p, key) != key:   # 글꼴 파일이 바뀌었다(앱 업데이트) → 기억해 둔 것을 버린다
                    for m_ in (_CMAPS, _ADVS):
                        for k_ in [k_ for k_ in list(m_) if k_[0] == p]:
                            m_.pop(k_, None)
                _FONT_KEYS[p] = key
                faces += cache[key]
    if dirty:
        try:
            os.makedirs(os.path.dirname(cache_path), exist_ok=True)
            tmp = f"{cache_path}.{os.getpid()}"           # 일꾼 프로세스 여럿이 함께 쓴다(1064)
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump(cache, fh, ensure_ascii=False)
            os.replace(tmp, cache_path)
        except Exception:
            pass
    _GLYPH_ROOM[0] = 48 << 20   # 그려 둔 글자는 글꼴 객체에 달려 있어 목록을 새로 만들면 함께 사라진다
    seen, out = set(), []
    for f in faces:
        k = (f["family"], f["style"], f["weight"], f["italic"])
        if k not in seen and f["family"]:
            seen.add(k)
            out.append(Face(f))
    return out


def lang_of(text):
    """줄의 언어 태그. 글꼴에 따라 언어별로 조판이 달라진다(예: Noto Sans CJK KR은 한국어일 때 띄어쓰기 폭이 넓어진다).
    SVG에 같은 태그(lang)를 적고 여기서도 같은 태그로 그려야, 우리가 맞춰 본 모양과 실제 화면이 일치한다."""
    for ch in text:
        o = ord(ch)
        if 0xAC00 <= o <= 0xD7A3 or 0x1100 <= o <= 0x11FF or 0x3130 <= o <= 0x318F:
            return "ko"
        if 0x3040 <= o <= 0x30FF:
            return "ja"
    return None


# 한국어 문서의 조판 방식은 두 가지가 섞여 있다. 본고딕·본명조(Noto CJK KR) 같은 글꼴은 '한국어용 글리프 대체' 기능
# (OpenType locl·calt)을 갖고 있어서, 이를 쓰는 프로그램(웹 브라우저 등)에서는 쌍점·괄호·쉼표의 모양과 자리,
# 띄어쓰기 폭이 조금 달라진다. 쓰지 않는 프로그램에서 만든 문서도 많다. 어느 쪽인지는 문서 전체를 보고 정하고
# (decide_locl), SVG에도 같은 설정(font-feature-settings)을 적어서 우리가 맞춰 본 모양과 실제 화면이 같게 한다.
KO_LOCL = True


def _kw(lang):
    if not lang or not RAQM:
        return {}
    return {"language": lang} if KO_LOCL or lang != "ko" else {"language": lang, "features": ["-locl", "-calt"]}


def _is_hangul(ch):
    return 0xAC00 <= ord(ch) <= 0xD7A3


_SIGNS = re.compile("[\u0370-\u03ff\u2150-\u218b\u2190-\u22ff\u3131-\u314e]")


def has_signs(fc, text):
    """줄에 든 기호(④·㉠, φ·δ, Ⅲ, →, ≤, ㄱ)가 그 글꼴에 다 있나. 없는 글꼴로 맞추면 빈 네모가 찍힌다(1060의 ④, 1061의 φ·δ)"""
    return all(fc.supports(ch) for ch in set(text) if _enclosed(ch) or _SIGNS.match(ch))


# 도트 글꼴은 획이 네모라 '1.'이나 'C' 한두 글자에는 아무 글꼴보다도 잘 겹친다(받은 스캔의 영어·숫자 540줄에서 73줄을 이겼는데 64줄이 1~3자, 1066)
PIXEL = {"Monun Arcade", "Monun Dot", "Monun Terminal"}


def phone_font(fc):
    """휴대 전화에 들어 있는 글꼴. 앱에 같은 글꼴(본고딕·본명조·로보토)이 있거나 문서에 쓰일 일이 없는 것(다른 나라 문자용·제조사 화면용)이라,
    앱의 글꼴로 그릴 수 있는 줄에서는 견주지 않는다. 드문 글자를 그릴 때만 쓴다(받은 스캔에서 '헨타이가나'용 명조가 26쪽에 뽑혔다)."""
    return str(fc.path).replace("\\", "/").startswith(("/system/", "/product/", "/system_ext/"))


def face_ok(fc, need, text):
    """글꼴이 그 줄을 그릴 수 있는가: 문자 체계가 맞고, 2350자만 남긴 한글 글꼴이면 그 줄의 한글을 모두 가졌는가."""
    if not need <= set(fc.scripts):
        return False
    if not has_signs(fc, text):
        return False
    if fc.family in PIXEL and sum(ch.isalnum() for ch in text) < 12:
        return False
    return getattr(fc, "hangul_full", True) or all(fc.supports(ch) for ch in text if _is_hangul(ch))


# 글자를 놓는 방법은 두 가지다.
#  - Raqm이 있으면 Pillow(HarfBuzz)에 맡긴다: 커닝·합자·언어별 대체까지 브라우저와 같다.
#  - 없으면 '단순 조판'을 직접 한다: 글자를 하나씩, 글꼴에 적힌 폭만큼(반올림 없이) 옮겨 가며 놓는다.
#    Pillow의 기본 조판은 글자 폭을 정수 픽셀로 반올림해서 줄이 길수록 어긋나므로 쓰지 않는다.
#    SVG에도 커닝·합자를 끄라고 적어 두므로(svg_text) 브라우저가 그린 결과가 이 단순 조판과 일치한다.
def t_len(f, text, lang=None):
    """글자열의 폭(px)."""
    if RAQM:
        return f.getlength(text, **_kw(lang))
    return f.px * sum(f.face.adv(ch) for ch in text)


def t_draw(d, xy, text, f, fill=255, lang=None):
    """글자열을 그린다. xy = 첫 글자의 원점(왼쪽·기준선)."""
    if RAQM:
        d.text(xy, text, font=f, fill=fill, anchor="ls", **_kw(lang))
        return
    x = xy[0]
    for ch in text:
        if not ch.isspace():  # 예전 Pillow는 소수 좌표를 버림하므로 미리 반올림해 준다
            d.text((x, xy[1]) if _SUBPIXEL_TEXT else (int(round(x)), int(round(xy[1]))), ch, font=f, fill=fill, anchor="ls")
        x += f.px * f.face.adv(ch)


def t_bbox(f, text, lang=None):
    """글자열이 그려질 범위 (왼쪽, 위, 오른쪽, 아래) — 원점 기준. 그릴 도화지 크기를 정하는 데 쓴다."""
    if RAQM:
        return f.getbbox(text, anchor="ls", **_kw(lang))
    asc, desc = f.getmetrics()
    return -0.25 * f.px, -asc - 0.15 * f.px, t_len(f, text) + 0.35 * f.px, desc + 0.15 * f.px


def space_adv(f, a, b, lang=None):
    """글자 a와 b 사이에 놓인 공백 하나의 폭. 앞뒤 글자·언어에 따라 달라지는 글꼴이 있어 통째로 재서 뺀다."""
    return t_len(f, a + " " + b, lang) - t_len(f, a + b, lang)


def word_starts(f, words, lang=None):
    """각 단어가 시작하는 x(글자 원점 기준). 공백 폭이 앞뒤 글자·언어에 따라 달라지는 글꼴이 있어 통째로 잰다."""
    out, s = [], ""
    for w in words:
        s = w if not s else s + " " + w
        out.append(t_len(f, s, lang) - t_len(f, w, lang))
    return out


def scripts_of(text):
    need = set()
    for ch in text:
        o = ord(ch)
        if 0xAC00 <= o <= 0xD7A3 or 0x1100 <= o <= 0x11FF or 0x3130 <= o <= 0x318F:
            need.add("hangul")
        elif 0x3040 <= o <= 0x30FF:
            need.add("kana")
        elif 0x4E00 <= o <= 0x9FFF:
            need.add("han")
        elif ch.isalnum() and o < 0x250:
            need.add("latin")
    return need


# ─────────────────────────────────────────────────────────────────────────────
# 4. OCR + 줄 단위 글꼴 매칭
# ─────────────────────────────────────────────────────────────────────────────
def find_text_lines(cmap, comps, cand, H, W, u, white=0):
    """글자 후보 요소들을 줄로 묶는다. 각 요소를 좌우로 넉넉히, 위아래로 조금 부풀려 서로 닿으면 같은 줄."""
    ids = np.nonzero(cand)[0]
    for _ in range(3):
        grow = np.zeros((H, W), np.uint8)
        for i in ids:
            _, x, y, w, h, _ = comps[i]
            s = max(w, h, 8 * u)
            cv2.rectangle(grow, (int(x - 0.55 * s), int(y - 0.10 * s)), (int(x + w + 0.55 * s), int(y + h + 0.10 * s)), 1, -1)
        _, cc = cv2.connectedComponents(grow, 8)
        groups = defaultdict(list)
        for i in ids:
            _, x, y, w, h, _ = comps[i]
            # 검은 상자 속 흰 글자(라벨 white)는 바로 옆의 검은 제목과 다른 줄이다('양식3 | 연구노트 양식', 1056)
            groups[int(cc[min(H - 1, y + h // 2), min(W - 1, x + w // 2)]), bool(white) and comps[i][0] == white].append(i)
        # 글자들 사이에 낀 훨씬 큰 요소(옆의 그림 조각, 물결선)는 글자가 아니다. 이런 요소는 넓게 부풀어 서로 무관한 것들을
        # 한 줄로 이어 버리므로, 빼고 다시 묶는다
        drop = []
        for g in groups.values():
            if len(g) >= 4:
                g = np.array(g)
                hm = float(np.median(comps[g, 4]))
                # 높이는 줄의 큰 글자(75% 분위)와 견준다: 한글은 자모가 따로 떨어진 작은 조각이 많아 가운데값이 낮다.
                # 흐린 사진에서 '동쪽'처럼 두 글자가 붙은 조각(폭 52·높이 28)을 그림 조각으로 빼 줄이 둘로 끊겼었다(기기 교과서 예시)
                ht = max(hm, float(np.percentile(comps[g, 4], 75)))
                drop += list(g[(np.maximum(comps[g, 3], comps[g, 4]) > 3.0 * hm) & (comps[g, 4] > 1.6 * ht)])
        if not drop:
            break
        ids = np.setdiff1d(ids, drop)
    lines = []
    for g in groups.values():
        g = np.array(g)
        y0, y1 = comps[g, 2].min(), (comps[g, 2] + comps[g, 4]).max()
        x0, x1 = comps[g, 1].min(), (comps[g, 1] + comps[g, 3]).max()
        parts = [g]
        if len(g) >= 6 and (x1 - x0) > 3 * (y1 - y0) / 2:  # 두 줄이 붙었으면 빈 가로띠에서 나눈다
            rows = np.isin(cmap[y0:y1, x0:x1], g).any(1)
            edges = np.flatnonzero(np.diff(np.concatenate([[0], rows.astype(np.int8), [0]])))
            bands = [(a, b) for a, b in zip(edges[::2], edges[1::2])]
            tall = max(b - a for a, b in bands)
            major = [bd for bd in bands if bd[1] - bd[0] >= 0.55 * tall]
            if len(major) >= 2:
                mid = np.array([(a + b) / 2 for a, b in major])
                cyc = comps[g, 2] + comps[g, 4] / 2 - y0
                near = np.abs(cyc[:, None] - mid[None]).argmin(1)
                parts = [g[near == j] for j in range(len(major)) if (near == j).any()]
        for part in parts:
            py0, py1 = comps[part, 2].min(), (comps[part, 2] + comps[part, 4]).max()
            px0, px1 = comps[part, 1].min(), (comps[part, 1] + comps[part, 3]).max()
            if py1 - py0 >= 10 * u and px1 - px0 >= 6 * u:
                lines.append(dict(ids=part, box=(int(px0), int(py0), int(px1), int(py1))))
    # 같은 높이대에 나란히 놓인 묶음은 한 줄로 합친다(고정폭 글꼴처럼 띄어쓰기가 넓은 줄). 더 합칠 게 없을 때까지 반복
    changed = True
    while changed and len(lines) > 1:
        changed = False
        lines.sort(key=lambda l: l["box"][0])
        for a in range(len(lines)):
            if lines[a] is None:
                continue
            for b in range(a + 1, len(lines)):
                if lines[b] is None:
                    continue
                ax0, ay0, ax1, ay1 = lines[a]["box"]
                bx0, by0, bx1, by1 = lines[b]["box"]
                ha, hb = ay1 - ay0, by1 - by0
                if bx0 - ax1 > 0.2 * W:
                    break
                ov = min(ay1, by1) - max(ay0, by0)
                if white and (comps[lines[a]["ids"][0], 0] == white) != (comps[lines[b]["ids"][0], 0] == white):
                    continue
                if bx0 - ax1 <= 1.2 * max(ha, hb) and ov >= 0.6 * min(ha, hb) and 0.45 < ha / hb < 2.2:
                    lines[a] = dict(ids=np.concatenate([lines[a]["ids"], lines[b]["ids"]]),
                                    box=(min(ax0, bx0), min(ay0, by0), max(ax1, bx1), max(ay1, by1)))
                    lines[b] = None
                    changed = True
        lines = [l for l in lines if l is not None]
    # 줄에 끼지 못한 작은 조각(i의 점, 악센트, 쉼표, 따옴표)을 줄 상자 바로 위·아래에서 찾아 붙인다
    used = np.zeros(len(comps), bool)
    for l in lines:
        used[l["ids"]] = True
    for i in ids:
        if used[i]:
            continue
        _, x, y, w, h, _ = comps[i]
        cx, cy, best = x + w / 2, y + h / 2, None
        for li, l in enumerate(lines):
            x0, y0, x1, y1 = l["box"]
            lh = y1 - y0
            if max(w, h) > 0.5 * lh or not (x0 - 0.3 * lh < cx < x1 + 0.5 * lh):
                continue
            if white and (comps[l["ids"][0], 0] == white) != (comps[i, 0] == white):
                continue
            above, below = y0 - cy, cy - y1  # 줄 위쪽은 넉넉히(점·악센트), 아래쪽은 조금만(쉼표)
            if above <= 0.4 * lh and below <= 0.25 * lh:
                d = max(above, below, 0) + (0.1 * lh if below > 0 else 0)
                if best is None or d < best[0]:
                    best = (d, li)
        if best:
            l = lines[best[1]]
            x0, y0, x1, y1 = l["box"]
            l["ids"] = np.append(l["ids"], i)
            l["box"] = (int(min(x0, x)), int(min(y0, y)), int(max(x1, x + w)), int(max(y1, y + h)))
    lines.sort(key=lambda l: ((l["box"][1] + l["box"][3]) / 2, l["box"][0]))
    return lines


def _is_cjk(ch):
    o = ord(ch)
    return 0xAC00 <= o <= 0xD7A3 or 0x3040 <= o <= 0x30FF or 0x4E00 <= o <= 0x9FFF or 0x3130 <= o <= 0x318F


_OCR_FIX = str.maketrans({"ı": "i", "ȷ": "j", "ſ": "s", "ʼ": "'", "‘": "'", "’": "'", "“": '"', "”": '"', "ǀ": "l"})


def _ocr(img, single_line, lang):
    """OCR 한 번. 돌려주는 값: (단어들 [dict(text, x, y, w, h, conf 0~100)], 글자들 [(글자, 왼쪽 x, 오른쪽 x)])"""
    if OCR_BACKEND is not None:
        ws, chars = OCR_BACKEND(img, single_line, lang)
        for w in ws:  # ML Kit이 가끔 내놓는, 글꼴에 거의 없는 닮은 글자(점 없는 ı 등)는 흔한 글자로
            w["text"] = w["text"].translate(_OCR_FIX)
        return ws, chars
    if single_line:
        return _tess(img, lang, 7)
    import pytesseract
    d = pytesseract.image_to_data(Image.fromarray(img), lang=lang, config="--psm 6", output_type=pytesseract.Output.DICT)
    return [dict(text=t.strip(), x=float(d["left"][i]), y=float(d["top"][i]), w=float(d["width"][i]), h=float(d["height"][i]),
                 conf=float(d["conf"][i])) for i, t in enumerate(d["text"]) if t.strip() and float(d["conf"][i]) >= 0], []


SHEET_MAX = 10000   # 한 장에 쌓는 높이의 한계(px): 신문의 249줄을 쌓은 22,944px 그림에서는 ML Kit이 한 낱말도 돌려주지 않았다(1061)


def ocr_rows(softs, lang, target=48):
    """줄 그림들을 읽는다. 줄이 많으면 여러 장으로 나누고, 여러 줄을 쌓았는데 한 낱말도 못 받으면 반으로 나눠 다시 읽는다.
    돌려주는 값: (줄마다 낱말들, 읽힌 그림 — 여러 장이면 첫 장)"""
    parts, y = [[]], 40
    for i, sft in enumerate(softs):
        k = target / sft.shape[0]
        h = (int(round(sft.shape[0] * k)) if abs(k - 1) > 0.15 else sft.shape[0]) + 44
        if parts[-1] and y + h > SHEET_MAX:
            parts.append([])
            y = 40
        parts[-1].append(i)
        y += h
    out, first = [[] for _ in softs], None
    while parts:
        p = parts.pop(0)
        got, sheet = _ocr_rows([softs[i] for i in p], lang, target)
        first = sheet if first is None else first
        if len(p) >= 24 and not any(got):
            parts[:0] = [p[:len(p) // 2], p[len(p) // 2:]]
            continue
        for i, g in zip(p, got):
            out[i] = g
    return out, first


def _ocr_rows(softs, lang, target=48):
    """줄 그림(잉크 0..1)들을 같은 글자 높이로 맞춰 세로로 쌓고 OCR을 한 번만 부른다.
    줄 찾기를 OCR 엔진에 맡기지 않으므로 줄 앞머리가 잘리는 일이 줄고, 글자 크기가 달라도 인식이 고르다."""
    rows, y, gap, mx = [], 40, 44, 40
    for sft in softs:
        k = target / sft.shape[0]
        im = _resize(sft, k) if abs(k - 1) > 0.15 else sft
        k = im.shape[0] / sft.shape[0]
        rows.append((y, im, k))
        y += im.shape[0] + gap
    sheet = np.full((y, max(r[1].shape[1] for r in rows) + 2 * mx), 255, np.uint8)
    for ry, im, _ in rows:
        sheet[ry:ry + im.shape[0], mx:mx + im.shape[1]] = (255 * (1 - im)).astype(np.uint8)
    tops = np.array([r[0] for r in rows])
    out = [[] for _ in rows]
    for w in _ocr(sheet, False, lang)[0]:
        cyw = w["y"] + w["h"] / 2
        j = int(np.abs(tops + target / 2 - cyw).argmin())
        if abs(tops[j] + rows[j][1].shape[0] / 2 - cyw) > rows[j][1].shape[0]:
            continue
        k = rows[j][2]
        out[j].append(dict(text=w["text"], x=(w["x"] - mx) / k, w=w["w"] / k, conf=w["conf"]))
    return [merge_words(ws, softs[j]) for j, ws in enumerate(out)], sheet


def merge_words(ws, soft):
    """Tesseract는 한글 음절 사이를 자주 띄운다. 두 단어 경계 근처의 실제 빈칸 폭이 좁으면 붙인다."""
    ws = sorted(ws, key=lambda w: w["x"])
    h = soft.shape[0]
    empty = soft.max(0) < 0.25  # 잉크가 없는 세로줄
    merged = []
    for w in ws:
        if merged:
            m = merged[-1]
            latin = not _is_cjk(m["text"][-1]) and not _is_cjk(w["text"][0])
            a, b = int(max(0, m["x"] + 0.5 * m["w"])), int(min(len(empty), w["x"] + 0.5 * w["w"]))
            run = best = 0
            for e in empty[a:b]:
                run = run + 1 if e else 0
                best = max(best, run)
            if not latin and best < 0.2 * h:
                m["text"] += w["text"]
                m["w"] = w["x"] + w["w"] - m["x"]
                m["conf"] = min(m["conf"], w["conf"])
                continue
        merged.append(dict(w))
    return merged


def _tess(img, lang, psm):
    """Tesseract를 한 번 실행해 단어(신뢰도 포함)와 글자별 상자를 함께 얻는다."""
    import subprocess
    import tempfile
    import pytesseract
    with tempfile.TemporaryDirectory() as td:
        ip, op = os.path.join(td, "l.png"), os.path.join(td, "o")
        Image.fromarray(img).save(ip)
        subprocess.run([pytesseract.pytesseract.tesseract_cmd, ip, op, "-l", lang, "--psm", str(psm), "tsv", "makebox"],
                       capture_output=True, timeout=120, check=True)
        words, chars = [], []
        for ln in open(op + ".tsv", encoding="utf-8").read().splitlines()[1:]:
            c = ln.split("\t")
            if len(c) >= 12 and c[11].strip() and float(c[10]) >= 0:
                words.append(dict(text=c[11].strip(), x=float(c[6]), y=float(c[7]), w=float(c[8]), h=float(c[9]), conf=float(c[10])))
        if os.path.exists(op + ".box"):
            for ln in open(op + ".box", encoding="utf-8").read().splitlines():
                c = ln.rsplit(" ", 5)
                if len(c) == 6 and c[0].strip():
                    chars.append((c[0], float(c[1]), float(c[3])))
    return words, chars


def ocr_variants(softs, lang):
    """줄마다 따로, 설정(언어 조합·확대 배율)을 바꿔 가며 다시 읽는다.
    어느 설정이 맞을지는 줄마다 다르다(한글 줄은 kor만 쓸 때, 영문 줄은 eng만 쓸 때 더 잘 읽히곤 한다).
    그래서 여기서는 후보만 모으고, 어느 것이 맞는지는 나중에 '그려 보고' 정한다.
    줄별로 [dict(words=단어 목록, conf=평균 신뢰도, chars=[(글자, 왼쪽 x, 오른쪽 x)]), ...]"""
    from concurrent.futures import ThreadPoolExecutor
    parts = lang.split("+")
    if OCR_BACKEND is not None:  # 언어 설정이 따로 없는 엔진: 확대 배율만 바꿔 본다
        confs = [(lang, 40), (lang, 56), (lang, 72)]
    else:
        confs = [(lang, 40), (lang, 56)] + ([(p_, 56 if p_ == "eng" else 48) for p_ in parts] if len(parts) > 1 else [(lang, 72)])
    pad = 20

    def one(job):
        sft, lg, target = job
        k = target / sft.shape[0]
        im = _resize(sft, k)
        k = im.shape[0] / sft.shape[0]
        sheet = np.full((im.shape[0] + 2 * pad, im.shape[1] + 2 * pad), 255, np.uint8)
        sheet[pad:pad + im.shape[0], pad:pad + im.shape[1]] = (255 * (1 - im)).astype(np.uint8)
        try:
            ws, chars = _ocr(sheet, True, lg)
        except Exception:
            return dict(words=[], conf=0.0, chars=[])
        ws = [dict(w, x=(w["x"] - pad) / k, w=w["w"] / k) for w in ws]
        return dict(words=[w["text"] for w in merge_words(ws, sft)], conf=float(np.mean([w["conf"] for w in ws])) if ws else 0.0,
                    chars=[(ch, (xa - pad) / k, (xb - pad) / k) for ch, xa, xb, *_ in chars])

    if OCR_BACKEND is not None and getattr(OCR_BACKEND, "char_y", False):
        # 기기 OCR은 부르는 횟수가 시간을 좌우한다: 줄들을 쌓은 한 장씩, 설정마다 몇 번만 부른다
        res = [[None] * len(confs) for _ in softs]
        for ci, (lg, tg) in enumerate(confs):
            for c0 in range(0, len(softs), 16):
                part = softs[c0:c0 + 16]
                for j, v in enumerate(_ocr_stack(part, lg, tg)):
                    res[c0 + j][ci] = v
        return res
    jobs = [(sft, lg, tg) for sft in softs for lg, tg in confs]
    if OCR_BACKEND is not None:
        res = [one(j) for j in jobs]
    else:
        with ThreadPoolExecutor(max_workers=max(2, min(8, os.cpu_count() or 2))) as ex:
            res = list(ex.map(one, jobs))
    n = len(confs)
    return [res[i * n:(i + 1) * n] for i in range(len(softs))]


def _ocr_stack(softs, lang, target):
    """줄 그림들을 같은 글자 높이로 쌓아 OCR 한 번 → 줄마다 dict(words, conf, chars). 글자 상자의 세로 위치가 필요하다
    (OCR_BACKEND가 char_y=True이고 글자를 (글자, 왼쪽, 오른쪽, 세로 중심)으로 돌려줄 때)."""
    rows, y, gap, mx = [], 40, 48, 40
    for sft in softs:
        k = target / sft.shape[0]
        im = _resize(sft, k)
        k = im.shape[0] / sft.shape[0]
        rows.append((y, im, k))
        y += im.shape[0] + gap
    sheet = np.full((y, max(r[1].shape[1] for r in rows) + 2 * mx), 255, np.uint8)
    for ry, im, _ in rows:
        sheet[ry:ry + im.shape[0], mx:mx + im.shape[1]] = (255 * (1 - im)).astype(np.uint8)
    centers = np.array([r[0] + r[1].shape[0] / 2 for r in rows])

    def row_of(cy):
        j = int(np.abs(centers - cy).argmin())
        return j if abs(centers[j] - cy) <= rows[j][1].shape[0] * 0.75 else -1

    try:
        ws, chars = OCR_BACKEND(sheet, False, lang)
    except Exception:
        return [dict(words=[], conf=0.0, chars=[]) for _ in softs]
    per_w = [[] for _ in rows]
    per_c = [[] for _ in rows]
    for w in ws:
        j = row_of(w["y"] + w["h"] / 2)
        if j >= 0:
            k = rows[j][2]
            per_w[j].append(dict(w, x=(w["x"] - mx) / k, w=w["w"] / k))
    for c in chars:
        if len(c) < 4:
            continue
        j = row_of(c[3])
        if j >= 0:
            k = rows[j][2]
            per_c[j].append((c[0], (c[1] - mx) / k, (c[2] - mx) / k))
    out = []
    for j, sft in enumerate(softs):
        w_ = per_w[j]
        out.append(dict(words=[w["text"] for w in merge_words(w_, sft)],
                        conf=float(np.mean([w["conf"] for w in w_])) if w_ else 0.0, chars=per_c[j]))
    return out


_GLYPH_ROOM = [48 << 20]   # 그려 둔 글자가 쓸 수 있는 메모리(넘으면 더 모으지 않고 그때그때 그린다)


def _glyph(f, ch):
    """글자 하나를 원점에 그린 그림 (uint8 배열, 원점에서 왼쪽 위까지의 x, y). 잉크가 없으면 None."""
    keep = f.__dict__.setdefault("_glyphs", {})
    if ch in keep:
        return keep[ch]
    try:   # ImageDraw.text가 안에서 하는 일만 바로(도화지를 만들고 찍는 시간을 줄인다)
        mask, off = f.getmask2(ch, "L", anchor="ls")
        g = (np.array(Image.Image()._new(mask)), int(off[0]), int(off[1])) if mask.size[0] and mask.size[1] else None
    except Exception:
        p = int(1.6 * f.px) + 4
        im = Image.new("L", (int(2 * p + f.px * max(1.0, f.face.adv(ch))) + 4, 2 * p + 4), 0)
        ImageDraw.Draw(im).text((p, p), ch, font=f, fill=255, anchor="ls")
        bb = im.getbbox()
        g = (np.array(im.crop(bb)), bb[0] - p, bb[1] - p) if bb else None
    size = g[0].nbytes + 200 if g else 100
    if _GLYPH_ROOM[0] >= size:
        _GLYPH_ROOM[0] -= size
        keep[ch] = g
    return g


def render_ref(face, text, lang=None, size=REF):
    """기준 크기로 한 줄을 그린다. (잉크 배열 0..1, 배열 원점의 '글자 원점(왼쪽·기준선)' 기준 좌표)"""
    if turn._busy:
        turn.breathe()
    f = face.pil(size)
    l, t, r, b = t_bbox(f, text, lang)
    if r - l < 2 or b - t < 2:
        return None
    m = 3
    w_, h_ = int(r - l) + 2 * m, int(b - t) + 2 * m
    if RAQM:
        im = Image.new("L", (w_, h_), 0)
        t_draw(ImageDraw.Draw(im), (m - l, m - t), text, f, 255, lang)
        im = np.asarray(im)
    else:
        # 글자마다 한 번만 그려 두고 옮겨 찍는다: 글꼴을 고를 때 같은 글자를 같은 글꼴로 수없이 다시 그렸다(1054).
        # 자리는 앱(옛 Pillow)의 t_draw처럼 정수로 반올림한다
        im = np.zeros((h_, w_), np.uint8)
        x, oy = m - l, int(round(m - t))
        for ch in text:
            if not ch.isspace():
                g = _glyph(f, ch)
                if g is not None:
                    a, dx, dy = g
                    X, Y = int(round(x)) + dx, oy + dy
                    X0, Y0, X1, Y1 = max(0, X), max(0, Y), min(w_, X + a.shape[1]), min(h_, Y + a.shape[0])
                    if X1 > X0 and Y1 > Y0:
                        s_ = im[Y0:Y1, X0:X1]
                        np.maximum(s_, a[Y0 - Y:Y1 - Y, X0 - X:X1 - X], out=s_)
            x += f.px * f.face.adv(ch)
    on = im > 51
    ys, xs = np.flatnonzero(on.any(axis=1)), np.flatnonzero(on.any(axis=0))
    if len(ys) == 0:
        return None
    x0, x1, y0, y1 = xs[0], xs[-1] + 1, ys[0], ys[-1] + 1
    # 먼저 자르고 바꾼다: 바꾼 뒤에 자르면 잘린 조각이 큰 그림을 붙들어, 보관함(REF_KEEP)이 센 것의 두 배가 남았다(1064)
    return im[y0:y1, x0:x1].astype(np.float32) / 255.0, (l - m + x0, t - m + y0)


def space_cuts(face, words, lang=None, size=REF):
    """단어 사이 공백의 가운데 x좌표들(기준 크기, 글자 원점 기준)."""
    f = face.pil(size)
    st = word_starts(f, words, lang)
    return [(st[i] + t_len(f, words[i], lang) + st[i + 1]) / 2 for i in range(len(words) - 1)]


def spread(arr, off, cuts, delta, scale=1.0):
    """기준 크기 줄 그림을 scale배로 맞춘 뒤, 공백마다 delta(기준 크기 px)만큼 벌리거나 좁힌 배열.
    크기를 먼저 맞추고 벌리므로 단어 위치의 반올림 오차가 스캔 기준 0.5px을 넘지 않는다."""
    if abs(scale - 1.0) > 1e-6:
        arr = _resize(arr, scale)
    if not cuts or abs(delta) < 0.25:
        return arr
    h, w = arr.shape
    dd = delta * scale
    edges = [0] + [int(round(min(max((c - off[0]) * scale, 0), w))) for c in cuts] + [w]
    out = np.zeros((h, max(8, int(math.ceil(w + dd * len(cuts))) + 2)), np.float32)
    for i in range(len(edges) - 1):
        a, b = edges[i], edges[i + 1]
        if b <= a:
            continue
        x = int(round(a + i * dd))
        if x < 0:
            a, x = a - x, 0
        b2 = min(b, a + out.shape[1] - x)
        if b2 > a:
            np.maximum(out[:, x:x + b2 - a], arr[:, a:b2], out=out[:, x:x + b2 - a])
    return out


def _resize(a, fx):
    w, h = max(2, int(round(a.shape[1] * fx))), max(2, int(round(a.shape[0] * fx)))
    return cv2.resize(a, (w, h), interpolation=cv2.INTER_AREA if fx < 1 else cv2.INTER_LINEAR)


def _match(scan_pad, s2, templ, cos=False):
    """templ을 scan_pad 안에서 밀어 보며 가장 잘 겹치는 위치와 일치도(soft Dice = 2ΣST / (ΣS² + ΣT²)).
    정규화 상관과 달리 '얼마나 진한가'까지 맞아야 점수가 높다. 가는 글꼴+흐림과 굵은 글꼴을 구별하기 위함.
    단, 잉크의 진하기를 모르는 줄(회색 글자처럼 가는 획에서만 관측된 색)은 진하기를 맞출 기준이 없으므로
    cos=True로 모양만 견준다(ΣST / √(ΣS²·ΣT²)): 굵은 글꼴은 흐려져도 획의 폭이 넓다."""
    H, W = scan_pad.shape
    h, w = templ.shape
    t2 = float((templ * templ).sum())  # 잘려 나간 부분도 불일치로 센다
    if h > H:
        templ, h = templ[(h - H) // 2:(h - H) // 2 + H], H
    if w > W:
        templ, w = templ[:, :W], W
    if t2 < 1e-6:
        return -1.0, (0, 0)
    res = cv2.matchTemplate(scan_pad, np.ascontiguousarray(templ), cv2.TM_CCORR)
    _, mx, _, loc = cv2.minMaxLoc(res)
    return float(mx / math.sqrt(s2 * t2) if cos else 2 * mx / (s2 + t2)), loc


def _near(scan, t, starts, lim=None, moves=14):
    """자리를 대강 알 때: 그 둘레를 한 칸씩 옮겨 가며 가장 잘 겹치는 자리를 찾는다 (ΣST, (x, y)). 줄 전체를 다 밀어 보는 것보다 몇 배 빠르다(1064).
    lim=(왼쪽, 위, 오른쪽, 아래): 왼쪽 위 모서리가 놓일 수 있는 범위"""
    h, w = t.shape
    X1, Y1 = scan.shape[1] - w, scan.shape[0] - h
    if X1 < 0 or Y1 < 0:
        return None
    x0, y0, x1, y1 = (0, 0, X1, Y1) if lim is None else (max(0, lim[0]), max(0, lim[1]), min(X1, lim[2]), min(Y1, lim[3]))
    if x1 < x0 or y1 < y0:
        return None
    seen = {}

    def v(x, y):
        k = (x, y)
        if k not in seen:
            seen[k] = float(np.vdot(scan[y:y + h, x:x + w], t)) if x0 <= x <= x1 and y0 <= y <= y1 else -1.0
        return seen[k]
    at = max({(min(max(int(round(x)), x0), x1), min(max(int(round(y)), y0), y1)) for x, y in starts}, key=lambda k: v(*k))
    for _ in range(moves):
        x, y = at
        n = max(((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)), key=lambda k: v(*k))
        if v(*n) <= v(*at):
            n = max(((x - 1, y - 1), (x + 1, y + 1), (x + 1, y - 1), (x - 1, y + 1), (x - 2, y), (x + 2, y)), key=lambda k: v(*k))
            if v(*n) <= v(*at):
                break
        at = n
    return v(*at), at


def _blur(a, sigma):
    return cv2.GaussianBlur(a, (0, 0), sigma) if sigma > 0.25 else a


class InkMap:
    """글꼴을 견줄 때 쓰는 잉크 그림: 종이에서 얼마나 어두운가를 **쪽 전체가 같은 자**(그 쪽에서 가장 진한 검정이 1)로 잰다(1055).
    흐려진 획은 옅어지는 대신 넓어져 어두움의 합은 그대로다 → 정답 글꼴로 그리면 합의 비가 어느 줄에서나 1 ± 0.05이다.
    색 나누기에서 나온 soft는 줄마다 자가 달라서(가는 글씨가 '회색 잉크'로 잡히면 그 회색이 1) 같은 굵기가 0.7~1.2배로 재졌고,
    보통 글씨가 굵은 글꼴로, 굵은 제목이 보통 글꼴로 뒤집히고, 이웃 줄 맞추기가 맞게 고른 글꼴까지 버렸다."""

    def __init__(self, flat, boxes):
        self.rgb = flat.copy()                            # 줄마다 그 자리만 실수로 바꾼다: 쪽 전체를 실수로 들면 74MB(1064)
        self.g = cv2.cvtColor(flat, cv2.COLOR_BGR2GRAY)
        self.paper = float(np.percentile(self.g[::5, ::5], 85))
        lows = []
        self.lines = []   # (높이, 줄에서 가장 진한 곳의 밝기, 무채색인가)
        for x0, y0, x1, y1 in boxes:
            c = self.g[y0:y1, x0:x1].astype(np.float32)
            if c.shape[0] < 9 or c.shape[1] < 4:
                continue
            v = float(np.percentile(c, 2))
            q = self.rgb[y0:y1, x0:x1][c <= v + 6].astype(np.float32)
            neu = float(np.ptp(np.median(q, 0))) < 40 if len(q) else True
            self.lines.append((y1 - y0, v, neu))
            if neu:
                lows.append(v)
        lows.sort()
        self.black = float(np.mean(lows[:max(1, min(3, len(lows) // 6))])) if lows else 30.0
        if self.black < 90:   # 가는 글씨뿐인 쪽은 획이 흐려져 검정이 옅게 재진다. 인쇄한 검정은 대개 15~40이다
            self.black = min(self.black, 42.0)

    def usual(self, h):
        """비슷한 크기의 글자 줄에서 가장 진한 곳은 보통 얼마나 진한가(0~1)"""
        v = [(self.paper - d) / max(1.0, self.paper - self.black) for q, d, neu in self.lines if neu and 0.8 < q / max(1, h) < 1.25]
        return float(np.clip(np.percentile(v, 92), 0.7, 1.0)) if len(v) >= 3 else 0.85

    def line(self, soft, x0, y0):
        """(줄의 잉크 그림, 그 줄의 잉크가 쪽의 검정과 같은가). 어두운 바탕의 밝은 글자처럼 이 자로 못 재면 None"""
        h, w = soft.shape
        H, W = self.g.shape
        p = max(4, int(0.25 * h))
        ya, yb, xa, xb = max(0, y0 - p), min(H, y0 + h + p), max(0, x0 - p), min(W, x0 + w + p)
        if y0 < 0 or x0 < 0 or y0 + h > H or x0 + w > W or h < 6 or w < 2:
            return None
        ink = np.zeros((yb - ya, xb - xa), np.uint8)
        ink[y0 - ya:y0 - ya + h, x0 - xa:x0 - xa + w] = soft > 0.12
        reg = self.g[ya:yb, xa:xb].astype(np.float32)
        out_ = cv2.dilate(ink, np.ones((5, 5), np.uint8)) == 0
        c = self.rgb[y0:y0 + h, x0:x0 + w].astype(np.float32)
        core = soft >= max(0.3, 0.85 * float(np.percentile(soft, 98)))
        if out_.sum() < 20 or core.sum() < 3:
            return None
        lim = np.percentile(reg[out_], 40)   # 옆 글자·선을 뺀 바탕
        bg = np.median(self.rgb[ya:yb, xa:xb][out_ & (reg >= lim)].astype(np.float32), 0)
        q = c[core]
        dk = q[np.argsort(q.sum(1))[:max(3, len(q) // 4)]].mean(0)
        gb, gd = float(bg @ (0.114, 0.587, 0.299)), float(dk @ (0.114, 0.587, 0.299))
        if gb - gd < 40:
            return None
        e = self.usual(h)
        near = cv2.dilate((soft > 0.15).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        neu = float(np.ptp(dk - bg * float(gd / max(gb, 1.0)))) < 40
        if neu:
            s = (gb - self.g[y0:y0 + h, x0:x0 + w].astype(np.float32)) / max(1.0, gb - self.black)
            d = (gb - gd) / max(1.0, gb - self.black)
            same = d >= 0.58 * e   # 작고 가는 검은 글씨도 0.6~0.7까지 옅어진다. 그보다 옅으면 회색으로 찍은 것
            if not same:   # 회색으로 찍은 글자: 비슷한 크기의 검은 줄만큼 진해지게
                s = s * (e / d)
        else:   # 색 글자: 제 색 방향으로 재고, 가장 진한 곳을 비슷한 크기의 검은 줄만큼으로
            v = bg - dk
            s, same = ((bg - c) @ v) / float(v @ v) * e, False
        s = np.clip(s, 0, 1)
        s[(s < 0.04) | ~near] = 0
        return s.astype(np.float32), same


class LineFit:
    """한 줄(스캔 잉크 마스크 + OCR 글자)에 글꼴을 대입해 점수를 매긴다."""
    inkmap = None  # 이 쪽의 InkMap(변환하는 동안만)
    sigma = 1.0  # 스캔의 흐림 정도(px). 렌더한 글자에도 같은 흐림을 입혀야 굵기를 공정하게 비교할 수 있다
    amp_free = False  # True: 잉크의 진하기를 모르는 줄 → 모양만 견준다(_match 참조)
    # 기준 그림 보관함(모든 줄이 같이 쓴다). 줄마다 글꼴 300여 개의 그림을 다 쌓아 두면 한 쪽에 1.5GB까지 늘어
    # 메모리가 적은 기기에서 앱이 꺼졌다 → 최근에 쓴 것만 남긴다(지워진 것은 다시 그리면 된다)
    _lru, _lru_bytes, REF_KEEP = OrderedDict(), 0, 96 << 20

    def __init__(self, text, words, soft, x0, y0):
        self.text, self.words, self.lang = text, words, lang_of(text)
        self.soft = soft.astype(np.float32)  # 잉크 0..1, 딱 맞게 자른 줄(글자를 나누고 자르는 데)
        self.x0, self.y0 = x0, y0
        m = LineFit.inkmap.line(self.soft, int(x0), int(y0)) if LineFit.inkmap is not None else None
        self.mat, self.black = m if m is not None else (self.soft, None)   # 글꼴을 견주는 데 쓰는 그림
        self.H, self.W = soft.shape
        self.nsp = max(0, len(words) - 1)
        self.pad = max(3, int(round(0.18 * self.H)))
        self.scan_pad = cv2.copyMakeBorder(self.mat, self.pad, self.pad, self.pad, self.pad, cv2.BORDER_CONSTANT)
        self.c = min(1.0, 26.0 / self.H)  # 1차 비교용 축소 비율
        self.scan_small = _resize(self.scan_pad, self.c) if self.c < 1 else self.scan_pad
        self.s2, self.s2_small = float((self.scan_pad ** 2).sum()), float((self.scan_small ** 2).sum())
        self._ref = {}
        self.q = 20.0 / self.H      # 크기를 어림할 때의 더 작은 그림(1064). 처음 쓸 때 만든다
        self.tiny = self.s2_tiny = None

    def _tiny(self):
        """크기를 어림할 작은 그림이 쓸모 있으면(줄이 충분히 크면) 만들어 두고 True"""
        if self.q > 0.82:
            return False
        if self.tiny is None:
            self.tiny = _resize(self.scan_pad, self.q)
            self.s2_tiny = float((self.tiny ** 2).sum())
        return True

    def ref(self, face, size=REF, cuts=True):
        """이 줄의 글을 그 글꼴로 그린 기준 그림 (잉크 배열, 원점 좌표, 공백 위치). 공백 위치는 필요할 때만 잰다."""
        r = self._ref.get((id(face), size))
        if r is None:
            rr = render_ref(face, self.text, self.lang, size)
            r = [rr[0], rr[1], None] if rr else False
            self._ref[(id(face), size)] = r
            if r:
                C = LineFit
                C._lru[(id(self._ref), id(face), size)] = (self._ref, r[0].nbytes)
                C._lru_bytes += r[0].nbytes
                while C._lru_bytes > C.REF_KEEP and len(C._lru) > 1:
                    (_, fid, sz), (dd, nb) = C._lru.popitem(last=False)
                    dd.pop((fid, sz), None)
                    C._lru_bytes -= nb
        elif r and (id(self._ref), id(face), size) in LineFit._lru:
            LineFit._lru.move_to_end((id(self._ref), id(face), size))
        if r and cuts and r[2] is None:
            r[2] = space_cuts(face, self.words, self.lang, size)
        return r

    def _delta(self, arr, s, unit=REF):
        """폭 차이를 공백에 고르게 나눈 값(기준 크기 px). 공백이 없으면 0."""
        if not self.nsp:
            return 0.0
        d = (self.W / s - arr.shape[1]) / self.nsp
        return float(np.clip(d, -0.12 * unit, 0.8 * unit))

    def set_words(self, words):
        self.words, self.text, self.nsp, self._ref = list(words), " ".join(words), max(0, len(words) - 1), {}
        self._topw = -1.0
        self.lang = lang_of(self.text)

    @staticmethod
    def _penalty(d, unit=REF):
        """띄어쓰기를 손봐야만 맞는 가설은 조금 불리하게(글꼴 본래 간격으로 맞는 글꼴이 우선)."""
        return 0.06 * min(1.0, abs(d) / (0.3 * unit))

    def _eval(self, arr, off, cuts, s, d, small=False, sigma=None, penalize=True, unit=REF, near=None):
        """near=(앞서 찾은 자리, 그때의 그림 크기): 크기만 조금 바꾼 것이면 그 둘레에서만 찾는다"""
        sigma = self.sigma if sigma is None else sigma
        c = self.q if small == "tiny" else self.c if small else 1.0
        t = _blur(spread(arr, off, cuts, d, s * c), sigma * c)
        self._shape = t.shape
        if near is not None:
            (lx, ly), (h, w) = near
            dx, y = w - t.shape[1], ly + (h - t.shape[0]) / 2
            q, t2 = _near(self.scan_pad, t, ((lx, y), (lx + dx / 2, y), (lx + dx, y))), float(np.vdot(t, t))
            if q is not None and t2 > 1e-6:
                sc = q[0] / math.sqrt(self.s2 * t2) if self.amp_free and self.black is None else 2 * q[0] / (self.s2 + t2)
                return sc - (self._penalty(d, unit) if penalize else 0.0), q[1]
        pic, s2 = (self.tiny, self.s2_tiny) if small == "tiny" else (self.scan_small, self.s2_small) if small else (self.scan_pad, self.s2)
        sc, loc = _match(pic, s2, t, self.amp_free and self.black is None)
        return sc - (self._penalty(d, unit) if penalize else 0.0), loc

    def coarse(self, face, small=True):
        """1차 비교(한 글꼴당 한두 번만 그려 본다). 저해상도 비교는 글자도 작게(REF_S) 그려서 쓴다."""
        beat()
        unit = REF_S if small else REF
        r = self.ref(face, unit, cuts=False)
        if not r:
            return -1.0
        arr, off = r[0], r[1]
        sh, sw = self.H / arr.shape[0], self.W / arr.shape[1]
        best = -1.0
        if sw < sh or abs(math.log(sw / sh)) < 0.25:  # 가설 1: 글꼴 본래 간격 그대로 → 줄 폭으로 크기를 정한다(높이보다 훨씬 정확)
            best = self._eval(arr, off, None, sw, 0.0, small, unit=unit)[0]
        if self.nsp and sw > 1.03 * sh:  # 가설 2: 공백이 늘어난 줄(양쪽 정렬 등) → 높이로 크기, 남는 폭은 공백에
            cuts = self.ref(face, unit)[2]
            best = max(best, self._eval(arr, off, cuts, sh, self._delta(arr, sh, unit), small, unit=unit)[0])
        return best

    def fine(self, face, sigma=None):
        """정밀 비교: 크기를 조금씩 바꿔 보며 최고점을 찾는다."""
        sigma = self.sigma if sigma is None else sigma
        r = self.ref(face)
        if not r:
            return None
        arr, off, cuts = r
        sh, sw = self.H / arr.shape[0], self.W / arr.shape[1]
        # 높이로 정한 크기가 줄보다 넓어지면 높이가 부푼 것이다(비스듬한 줄, 옆줄의 획): 교과서 11쪽의 본문이 1.5배로 커졌다(1063) → 폭으로
        s0 = sw if (not self.nsp or sw < sh or abs(math.log(sw / sh)) < 0.08) else sh
        # 시작점은 두 군데: 폭으로 정한 크기와 높이로 정한 크기. 한쪽만 보면 양쪽 정렬한 줄에서 엉뚱한 봉우리에 갇혀
        # 맞는 글꼴의 점수가 .5로 나오고(제자리는 .75) 그 줄만 다른 글꼴이 됐다
        first = [s0 * (1 + 0.03 * q) for q in (-2, -1, 0, 1, 2)]
        if self.nsp and sw > 0.9 * sh:
            for q in (-1, 0, 1):
                s = (sh if s0 == sw else sw) * (1 + 0.03 * q)
                if min(abs(math.log(s / v)) for v in first) > 0.012:
                    first.append(s)
        best = near = None

        def gap(s):
            d = self._delta(arr, s)
            return 0.0 if abs(d) < 0.035 * REF else d
        # 시작점은 작은 그림으로 고른다. 제 크기 그림은 그 둘레에서만 견준다(1064). 짧은 줄(문항 번호, 머리글)은 아낄 것이 없고
        # 0.01 차이로 글꼴이 뒤집히므로 예전처럼 모두 견준다
        quick = self.W > 7 * self.H and self._tiny()
        if quick:
            rank = sorted(((self._eval(arr, off, cuts, s, gap(s), "tiny", sigma, penalize=False)[0], s) for s in first), reverse=True)
            first = [s for v, s in rank[:2] if v > rank[0][0] - 0.02]
        for step, rel in ((0.0, first), (0.01, (-1, 1, -2, 2, -3, 3, -4, 4) if quick else (-2, -1, 1, 2)), (0.004, (-1, 1, -2, 2) if quick else (-2, -1, 1, 2))):
            base = best[1] if best else s0
            for kk in rel:
                if quick and step and abs(kk) > 1 and best[1] != base * (1 + (abs(kk) - 1) * (1 if kk > 0 else -1) * step):
                    continue                             # 한 걸음 옮겨 나아진 쪽으로만 한 걸음 더
                s = base * (1 + kk * step) if step else kk
                d = gap(s)
                sc, loc = self._eval(arr, off, cuts, s, d, False, sigma, penalize=False, near=near)  # 크기는 겹침만 보고 고른다
                if best is None or sc > best[0]:
                    best, at_ = (sc, s, d, loc), (loc, self._shape)
            near = at_ if quick else None
        sc, s, d, loc = best
        sc -= self._penalty(d)
        if self.wordy and sc < 0.86:
            w = self.by_words(face)
            if w is not None and w["score"] > sc:
                return w
        return dict(score=sc, face=face, size=REF * s, wsp=d * s,
                    x=self.x0 - self.pad + loc[0] - s * off[0], y=self.y0 - self.pad + loc[1] - s * off[1], s=s, d=d)

    wordy = False   # 참이면 줄을 통째로가 아니라 낱말마다 맞춘 자리로 놓는다(by_words)

    def by_words(self, face, s=None):
        """낱말마다 찾은 자리에서 줄의 시작·크기·띄어쓰기를 되짚는다(글자는 여전히 곧은 한 줄, 고른 띄어쓰기). 못 하면 None.
        휘었던 종이는 줄 안의 낱말이 몇 px씩 밀려 있어, 통째로 맞추면 맞는 글·맞는 글꼴도 점수가 .4가 되고 활자로 바뀌지 못했다(1056)."""
        if self.nsp < 1:
            return None
        pl, ys = [], []
        q = self.wfine(face, pl, ys, s)
        if q is None or len(pl) != len(self.words):
            return None
        i = np.arange(len(pl), dtype=np.float64)
        off_ = np.array([a - x for a, _, x in pl], np.float64)
        # 첫 낱말과 끝 낱말을 제자리에(문단의 왼쪽·오른쪽 끝이 다른 줄과 맞는다). 가운데 낱말이 크게 어긋나면 틈이 고르지 않은 줄이다
        k, b = (off_[-1] - off_[0]) / (len(pl) - 1), off_[0]
        if np.abs(off_ - (b + k * i)).max() > 0.45 * self.H or k < -0.15 * REF * q[1] or k > 1.2 * REF * q[1]:
            return None
        off = self.ref(face)[1]
        return dict(score=q[0], face=face, size=REF * q[1], wsp=float(k), s=q[1], d=float(k / q[1]),
                    x=self.x0 + float(b) - q[1] * off[0], y=self.y0 + float(np.median(ys)) - q[1] * off[1])

    def wfine(self, face, places=None, tops=None, size=None):
        """글꼴 고르기용 점수: 줄을 통째로가 아니라 **낱말마다** 제자리 근처에서 맞춘다. (점수, 크기 배율) 또는 None.
        찍은 종이는 줄이 고르지 않게 늘어나 있어서, 줄 전체를 한 번에 맞추면 뒤쪽 낱말이 몇 px씩 밀려 맞는 글꼴도 .6~.7이 되고
        엉뚱한 글꼴과 차이가 안 난다. 낱말마다 맞추면 맞는 글꼴은 .9 안팎, 다른 글꼴은 .8 안팎으로 갈린다(1051)."""
        key = (id(face), self.text)
        if not hasattr(self, "_w"):
            self._w = {}
        if key in self._w and places is None:
            return self._w[key]
        r = self.ref(face)
        if not r or not r[2]:
            q = self.fine(face)
            self._w[key] = (q["score"], q["s"]) if q else None
            return self._w[key]
        arr, off, cuts = r
        scan, P, W = self.scan_pad, self.pad, self.W
        e = [0] + [int(round(min(max(c - off[0], 0), arr.shape[1]))) for c in cuts] + [arr.shape[1]]
        ws = []
        for a, b in zip(e[:-1], e[1:]):
            xs = np.nonzero(arr[:, a:b].max(0) > 0.2)[0] if b > a else ()
            if len(xs):
                ws.append((a + int(xs[0]), arr[:, a + xs[0]:a + xs[-1] + 1]))
        R, q = int(0.45 * self.H) + 2, 3

        def at(s, pos=None):
            k = (W - arr.shape[1] * s) / max(1, len(ws) - 1)   # 남는 폭은 낱말 사이에 고르게
            dot = n1 = shift = 0.0
            for i, (x, g) in enumerate(ws):
                t = _blur(cv2.copyMakeBorder(_resize(g, s), q, q, q, q, cv2.BORDER_CONSTANT), self.sigma)
                n1 += float((t * t).sum())
                x0 = P + x * s + k * i - q + shift
                a, b = int(max(0, x0 - R)), int(min(scan.shape[1], x0 + t.shape[1] + R))
                c, d = max(0, P - q - 3), min(scan.shape[0], P - q + t.shape[0] + 4)
                if b - a < t.shape[1] or d - c < t.shape[0]:
                    continue
                if turn._busy:
                    turn.breathe()
                _, v, _, loc = cv2.minMaxLoc(cv2.matchTemplate(scan[c:d, a:b], np.ascontiguousarray(t), cv2.TM_CCORR))
                dot += v
                shift += 0.5 * (a + loc[0] - x0)   # 앞 낱말이 밀린 만큼 다음 낱말도 밀렸다고 본다
                if pos is not None:   # 낱말마다 찾은 자리(줄 그림 좌표)와 제 폭, 글꼴대로라면 놓였을 자리
                    pos.append((a + loc[0] + q - P, g.shape[1] * s, x * s))
                    if tops is not None:
                        tops.append(c + loc[1] + q - P)
            if n1 <= 0:
                return -1.0
            return float(dot / math.sqrt(n1 * self.s2) if self.amp_free and self.black is None else 2 * dot / (n1 + self.s2))

        sh, best = self.H / arr.shape[0], None
        if size is not None:
            return at(size, places), size
        first = [sh * (1 + kk * 0.03) for kk in range(-4, 3)]
        if self.H >= 22 and len(ws) > 1:
            # 크기의 어림은 절반 그림에서 고른다(넓이 1/4). 제 크기 그림은 그 둘레의 둘만(1065: 폰에서 가장 오래 걸리던 곳)
            if not hasattr(self, "_half"):
                self._half = cv2.resize(scan, (max(1, scan.shape[1] // 2), max(1, scan.shape[0] // 2)), interpolation=cv2.INTER_AREA)
            hs, kx, ky = self._half, self._half.shape[1] / scan.shape[1], self._half.shape[0] / scan.shape[0]
            s2_, small = float((hs * hs).sum()), []
            for s in first:
                k = (W - arr.shape[1] * s) / max(1, len(ws) - 1)
                dot = n1 = shift = 0.0
                for i, (x, g) in enumerate(ws):
                    t = _blur(cv2.copyMakeBorder(_resize(g, s * 0.5), 2, 2, 2, 2, cv2.BORDER_CONSTANT), self.sigma * 0.5)
                    n1 += float((t * t).sum())
                    x0 = (P + x * s + k * i + shift) * kx - 2
                    a, b = int(max(0, x0 - R // 2)), int(min(hs.shape[1], x0 + t.shape[1] + R // 2))
                    c = max(0, int(P * ky) - 5)
                    d = min(hs.shape[0], c + t.shape[0] + 6)
                    if b - a < t.shape[1] or d - c < t.shape[0]:
                        continue
                    _, v, _, loc = cv2.minMaxLoc(cv2.matchTemplate(hs[c:d, a:b], np.ascontiguousarray(t), cv2.TM_CCORR))
                    dot += v
                    shift += 0.5 * (a + loc[0] - x0) / kx
                small.append((-1.0 if n1 <= 0 else float(dot / math.sqrt(n1 * s2_) if self.amp_free and self.black is None else 2 * dot / (n1 + s2_)), s))
            small.sort(reverse=True)
            first = [s for v, s in small[:3] if v > small[0][0] - 0.03][:3 if len(self.text) < 14 else 2]
            low = small[0]
            if places is None and low[0] < getattr(self, "_topw", -1.0) - 0.07:
                # 절반 그림에서 이미 뚜렷이 지는 글꼴은 그 점수로 둔다(제 크기로 재어도 뒤집히지 않는다)
                self._w[key] = low
                return low
        for s in first:
            v = at(s)
            if best is None or v > best[0]:
                best = (v, s)
        b0 = best[1]
        for kk in (-1, 1):
            v = at(b0 * (1 + kk * 0.01))
            if v > best[0]:
                best = (v, b0 * (1 + kk * 0.01))
        self._w[key] = best
        if best is not None:
            self._topw = max(getattr(self, "_topw", -1.0), best[0])
        if places is not None and best is not None:
            at(best[1], places)
        return best

    def word_fits(self):
        """줄 그림을 낱말로 잘라 낱말 하나짜리 LineFit으로. 낱말 사이가 글자 사이보다 뚜렷이 넓을 때만(아니면 빈 목록)."""
        n = len(self.words)
        col = self.soft.max(0) > 0.25
        gaps, x, W = [], 0, self.W
        while x < W:
            if not col[x]:
                e = x
                while e < W and not col[e]:
                    e += 1
                if x > 0 and e < W:
                    gaps.append((e - x, x, e))
                x = e
            else:
                x += 1
        gaps.sort(reverse=True)
        if n < 2 or len(gaps) < n - 1 or (len(gaps) >= n and gaps[n - 2][0] < 1.4 * gaps[n - 1][0]):
            return []
        cut = sorted(gaps[:n - 1], key=lambda g: g[1])
        xs = [0] + [v for g in cut for v in g[1:]] + [W]
        out = []
        for w, a, b in zip(self.words, xs[0::2], xs[1::2]):
            c = self.soft[:, a:b]
            ys, xx = np.nonzero(c > 0.25)
            if len(ys):
                f = LineFit(w, [w], c[ys.min():ys.max() + 1, xx.min():xx.max() + 1], self.x0 + a + int(xx.min()), self.y0 + int(ys.min()))
                f.amp_free = self.amp_free
                out.append(f)
        return out

    def implied_delta(self, face, s):
        """크기를 s로 놓았을 때 줄 폭이 맞으려면 공백 하나가 얼마나 달라져야 하는가(기준 크기 px)."""
        r = self.ref(face)
        return self._delta(r[0], s) if r else 0.0

    def refit(self, face, s, d):
        """크기 s와 공백 보정 d를 정해 놓고 위치만 다시 맞춘다."""
        r = self.ref(face)
        if not r:
            return None
        arr, off, cuts = r
        sc, loc = self._eval(arr, off, cuts, s, d, False)
        if self.wordy and sc < 0.86:
            w = self.by_words(face, s)
            if w is not None and w["score"] > sc:
                return w
        return dict(score=sc, face=face, size=REF * s, wsp=d * s,
                    x=self.x0 - self.pad + loc[0] - s * off[0], y=self.y0 - self.pad + loc[1] - s * off[1], s=s, d=d)

    def mass_off(self, fit):
        """그린 글자의 잉크 양이 스캔과 다른 만큼의 벌점(±5%까지는 0). 맞는 글꼴이 없어 글자 자리가 밀린 줄은
        굵은 글꼴일수록 우연히 더 겹쳐 점수가 오른다(1051: 보통 굵기 학습지가 잉크 1.4배인 굵은 글꼴로 바뀌었다)."""
        r = self.ref(fit["face"], cuts=False)
        ink = float(self.mat.sum())
        if not r or self.amp_free and self.black is None or ink < 1:
            return 0.0
        k = abs(math.log(max(1e-3, float(r[0].sum()) * fit["s"] ** 2 / ink)))
        return 0.6 * min(0.4, max(0.0, k - 0.05))

    def cells(self, fit):
        """맞춘 결과를 글자 칸 하나하나로 나눠 다시 비교한다. 줄 전체 점수는 높아도 한 글자가 틀렸을 수 있다.
        돌려주는 값: [(글에서의 위치 j, 칸 왼쪽 x, 칸 오른쪽 x, 겹침 점수, 잉크양)] — x는 줄 그림 좌표."""
        arr, off, cuts = self.ref(fit["face"])
        s, d = fit["s"], fit["d"]
        t = _blur(spread(arr, off, cuts, d, s), self.sigma)
        lx = int(round(fit["x"] + s * off[0] - self.x0))
        ly = int(round(fit["y"] + s * off[1] - self.y0))
        canvas = np.zeros_like(self.soft)
        ya, yb = max(0, ly), min(self.H, ly + t.shape[0])
        xa, xb = max(0, lx), min(self.W, lx + t.shape[1])
        if yb > ya and xb > xa:
            canvas[ya:yb, xa:xb] = t[ya - ly:yb - ly, xa - lx:xb - lx]
        f, kw, ox = fit["face"].pil(REF), _kw(self.lang), fit["x"] - self.x0
        out, j = [], 0
        for k, (w, st) in enumerate(zip(self.words, word_starts(f, self.words, self.lang))):
            for c in range(len(w)):
                a = ox + s * (st + k * d + t_len(f, w[:c], self.lang))
                b = ox + s * (st + k * d + t_len(f, w[:c + 1], self.lang))
                ia, ib = int(max(0, round(a) - 1)), int(min(self.W, round(b) + 1))
                sc, mass = 1.0, 0.0
                if ib - ia >= 3:
                    p, q = self.mat[:, ia:ib].ravel(), canvas[:, ia:ib].ravel()
                    mass = float(p @ p + q @ q)
                    sc = float(2 * (p @ q) / (mass + 1e-6))
                out.append((j, a, b, sc, mass))
                j += 1
            j += 1
        return out

    def weak_cells(self, fit):
        """다른 칸들보다 눈에 띄게 안 맞는 글자 칸 [(j, 왼쪽, 오른쪽, 점수)].
        잉크가 적은 칸(마침표·쌍점 같은 문장부호)은 1px만 어긋나도 점수가 출렁이므로 아주 안 맞을 때만 꼽는다."""
        cs = self.cells(fit)
        if not cs:
            return []
        med = float(np.median([c[3] for c in cs]))
        big = float(np.median([c[4] for c in cs]))
        return [c[:4] for c in cs if c[4] > 2.0 and c[3] < (min(0.80, med - 0.12) if c[4] > 0.35 * big else 0.5)]

    def word_scores(self, fit):
        """맞춘 결과를 단어 구간별로 다시 비교(검토 표시용)."""
        arr, off, cuts = self.ref(fit["face"])
        t = _blur(spread(arr, off, cuts, fit["d"], fit["s"]), self.sigma)
        lx = int(round(fit["x"] + fit["s"] * off[0] - self.x0))
        ly = int(round(fit["y"] + fit["s"] * off[1] - self.y0))
        canvas = np.zeros_like(self.soft)
        ya, yb = max(0, ly), min(self.H, ly + t.shape[0])
        xa, xb = max(0, lx), min(self.W, lx + t.shape[1])
        if yb > ya and xb > xa:
            canvas[ya:yb, xa:xb] = t[ya - ly:yb - ly, xa - lx:xb - lx]
        edges = [0] + [int(round(lx + (c - off[0] + i * fit["d"]) * fit["s"])) for i, c in enumerate(cuts, 1)] + [self.W]
        out = []
        for i in range(len(edges) - 1):
            a, b = max(0, edges[i]), min(self.W, edges[i + 1])
            if b - a < 3:
                out.append(0.0)
                continue
            p, q = self.mat[:, a:b].ravel(), canvas[:, a:b].ravel()
            out.append(float(2 * (p @ q) / (p @ p + q @ q + 1e-6)))
        return out, edges


REGION = {"hangul": " KR", "kana": " JP"}
DOC_REGION = None  # 문서에 한글(또는 가나)이 있으면 그 지역판. 로마자만 있는 줄의 동점 처리에 쓴다


SERIF_HINT = ("serif", "myeongjo", "batang", "명조", "바탕", "times", "tinos", "stix", "garamond", "merriweather",
              "lora", "hahmlet", "song", "georgia", "caladea", "crimson", "baskerville", "playfair", "maruburi")


def is_serif(face):
    n = (face.family + " " + face.style).lower()
    return any(h in n for h in SERIF_HINT) and "sans" not in n


MONO_HINT = ("mono", "coding", "code", "courier", "cousine", "consol")


def is_mono(face):
    n = (face.family or "").lower()
    return any(h in n for h in MONO_HINT)


def default_face(faces, like=None, weight=None, kind=None):
    """기본 글꼴: 닮은 쪽(명조/고딕/고정폭)의 Noto Serif KR / Noto Sans KR / 고정폭 글꼴 가운데 굵기가 가장 가까운 것.
    kind로 'serif'·'sans'·'mono'를 직접 고를 수도 있다."""
    if kind is None:
        kind = "mono" if like is not None and is_mono(like) else "serif" if like is not None and is_serif(like) else "sans"
    w = weight if weight is not None else like.weight if like is not None else 400
    fams = {"serif": ("Noto Serif KR", "Noto Serif CJK KR"), "sans": ("Noto Sans KR", "Noto Sans CJK KR"),
            "mono": ("DejaVu Sans Mono", "Noto Sans Mono", "Cousine", "NanumGothicCoding", "Nanum Gothic Coding")}[kind]
    for fam in fams + (("Noto Sans KR", "Noto Sans CJK KR") if kind != "sans" else ()):
        c = [f for f in faces if f.family == fam and not f.italic]
        if c:
            return min(c, key=lambda f: abs(f.weight - w))
    return None


_ODD = set("|[]{}%©@#$^&~\\¦«»ㆍ") | {chr(c) for c in range(0x3131, 0x3164)}


def readable(text):
    """OCR 결과가 글로 읽히는가(기본 글꼴로 바꿔 넣어도 되는가). 손글씨·그림이 섞여 엉뚱하게 읽힌 줄을 거른다.
    - 이상한 기호가 2개 이상이면 아니다
    - 한글이 주인 줄: 한글 낱말의 60% 이상이 사전에 있고, 두 글자 이상 로마자 덩어리가 한 개 이하
    - 로마자 줄: 낱말의 대부분이 모음을 품은 보통 낱말꼴"""
    t = text.strip()
    # 시험지의 [3점]과 보기 고르기(ㄱ, ㄴ, ㄷ)·글머리(ㄱ.)는 이상한 기호가 아니다(1060: 멀쩡한 줄이 이것 때문에 윤곽으로 남았다)
    t = re.sub(r"\[\s*\d+(\.\d+)?\s*점\s*\]|(?<![ㄱ-ㅎ])[ㄱ-ㅎ](?=\s*[.,)]|\s*$)|(?<=\d)\s*%", " ", t).strip() or "가"
    if sum(ch in _ODD for ch in t) >= 2:
        return False
    hang = sum("가" <= ch <= "힣" for ch in t)
    lat = sum(ch.isascii() and ch.isalpha() for ch in t)
    if hang >= lat:
        try:
            import korean_lm
            L = korean_lm.lexicon()
            ws = [w for _, _, w in korean_lm.words_of(t) if len(w) >= 2]
        except Exception:
            return True
        if ws and sum(L.known(w) for w in ws) < 0.5 * len(ws):
            return False
        # 한글 줄 속 로마자는 수식 기호(A, AUB 같은 대문자 몇 자)만 받는다: 'Seb', 'aca'처럼 읽힌 건 대개 손글씨다
        return all(c.isupper() and len(c) <= 4 for c in re.findall(r"[A-Za-z]{2,}", t))
    words = re.findall(r"[A-Za-z]+", t)
    ok = [w for w in words if len(w) == 1 or re.search(r"[aeiouyAEIOUY]", w)]
    return len(ok) >= 0.6 * len(words)


def line_ink_color(img, f):
    """줄 잉크의 진한 쪽(밝기 하위 30%) 색"""
    mh, mw = f.mask.shape
    patch = img[f.y0:f.y0 + mh, f.x0:f.x0 + mw]
    m = f.mask[:patch.shape[0], :patch.shape[1]]
    px = patch[m]
    if len(px) < 8:
        return np.uint8([60, 60, 60])
    lum = px.astype(np.float32) @ np.float32([0.114, 0.587, 0.299])
    sel = px[lum <= np.percentile(lum, 30)]
    return np.median(sel, axis=0).astype(np.uint8)


def prune_regional(cands, need):
    """한글(또는 가나)만 쓰는 줄에서는 같은 글꼴 모음(.ttc) 안의 다른 지역판(JP/SC/TC/HK)이 똑같이 그려진다.
    해당 언어판만 남겨 비교 횟수를 줄인다. 로마자·숫자만 있는 줄도 지역판끼리 똑같이 그려지므로 문서의 언어판을 따른다
    (그러지 않으면 한국어 문서의 영문 줄에 '… CJK TC' 같은 엉뚱한 지역판 이름이 붙는다)."""
    tag = next((REGION[s] for s in ("hangul", "kana") if s in need), None) or DOC_REGION
    if not tag or "han" in need:
        return cands
    keep_keys = {(fc.path, fc.weight, "Mono" in fc.family) for fc in cands if tag in fc.family + " "}
    return [fc for fc in cands if tag in fc.family + " " or (fc.path, fc.weight, "Mono" in fc.family) not in keep_keys]


def _adj(score, face, need):
    """동점 처리용 미세 보정(사전 확률). 한글 줄에서는 고정폭판보다 일반판,
    이웃한 굵기끼리 점수가 거의 같으면(예: DemiLight 350 vs Regular 400) 흔한 굵기인 Regular·Bold 쪽.
    사진의 흐림 속에서 굵기 한 단계 차이는 점수 0.01 안팎이라, 그 정도 차이는 증거로 보지 않는다."""
    return (score - (0.002 if "hangul" in need and "Mono" in face.family else 0.0)
            - (0.0 if face.weight in (400, 700) else 0.012) - (0.05 if face.family in PIXEL else 0.0))


def respace(fit, face):
    """띄어쓰기를 글꼴 치수로 다시 정한다. OCR은 한글 음절 사이를 자주 잘못 띄우거나 붙인다.
    글꼴을 알면 두 글자 사이 빈틈이 '붙여 썼을 때'와 '띄어 썼을 때' 각각 몇 px이어야 하는지 계산할 수 있으므로,
    스캔에서 잰 빈틈이 어느 쪽에 가까운지로 판정한다. 로마자 단어 속(글자끼리 닿아 빈틈이 없다)은 건드리지 않는다."""
    r = fit.ref(face)
    chars = "".join(fit.words)
    if not r or len(chars) < 2:
        return False
    s = fit.H / r[0].shape[0]  # 줄 높이로 잰 크기(띄어쓰기 오류의 영향을 받지 않는다)
    f, kw = face.pil(REF), _kw(fit.lang)
    memo = {}

    def ink(t):
        """글자열을 스캔과 같은 조건(크기·흐림)으로 그렸을 때 잉크가 '보이는' 가로 범위(스캔 px, 글자 원점 기준).
        빈틈을 재는 것과 같은 문턱(0.25)을 쓴다 — 명조체의 가는 삐침은 흐려지면 문턱 아래로 사라지기 때문이다."""
        if t not in memo:
            rr = render_ref(face, t, fit.lang)
            memo[t] = (0.0, t_len(f, t, fit.lang) * s)
            if rr:
                m = int(3 * LineFit.sigma) + 2
                img = cv2.copyMakeBorder(_resize(rr[0], s), 0, 0, m, m, cv2.BORDER_CONSTANT)
                cols = np.nonzero(_blur(img, LineFit.sigma).max(0) >= 0.25)[0]
                if len(cols):
                    memo[t] = (rr[1][0] * s - m + cols[0], rr[1][0] * s - m + cols[-1] + 1)
        return memo[t]
    empty = np.concatenate([fit.soft.max(0) < 0.25, [False]])
    starts, lens, st = [], [], None
    for i, e in enumerate(empty):
        if e and st is None:
            st = i
        elif not e and st is not None:
            starts.append(st)
            lens.append(i - st)
            st = None
    if not starts:
        return False
    starts, lens = np.array(starts, np.float32), np.array(lens, np.float32)
    rec = []   # (자리, 빈틈 − 붙여 썼을 때의 빈틈, 띄어쓰기 폭, 다시 맞춘 뒤인가, 한글이 낀 자리인가)
    had, n = set(), 0
    for w in fit.words[:-1]:
        n += len(w)
        had.add(n - 1)
    spaces, cursor, seg0, sure, resynced = set(), 0.0, 0, set(), False
    for j in range(len(chars) - 1):
        a, b = chars[j], chars[j + 1]
        both, either = _is_cjk(a) and _is_cjk(b), _is_cjk(a) or _is_cjk(b)
        # 문장 부호 뒤에 바로 한글이 오는 곳(돈다.그래서)도 본다
        # 기호 뒤의 한글(※ 수요일, # 방문한), 숫자와 단위 사이(80 °C, 4 g)도
        unit = a.isdigit() and (b.isalpha() and b.isascii() or b in "°℃%")
        if j not in had and not both and not (a in ".,!?※#▲■●·:" and _is_cjk(b)) and not (a.isdigit() and _is_cjk(b) or _is_cjk(a) and b.isdigit()) and not unit:
            continue
        seg = chars[seg0:j + 1]  # 마지막으로 위치를 확인한 빈틈 이후의 글자들
        l0, r1 = ink(seg)
        edge = cursor + r1 - l0  # 이 글자의 잉크가 끝날 것으로 예상되는 자리
        i = int(np.abs(starts - edge).argmin())
        if abs(starts[i] - edge) > max(2.5, 0.10 * REF * s):  # 예상한 자리에 빈틈이 없다: 판정할 근거가 없으니 그대로 둔다
            if j in had:
                spaces.add(j)
                # OCR이 빠뜨린 글자(23.5°의 °)·다른 글꼴 조각 때문에 예상 자리가 밀렸을 수 있다: OCR이 띄운 자리 가까이(0.6글자 안)에
                # 띄어쓰기만 한 빈틈이 있으면 거기로 다시 맞춘다. 안 그러면 줄 끝까지 판정을 못 해 붙은 낱말(위치에따라)이 그대로 남는다
                # 단, 띄어쓰기 폭만 한 빈틈이 가까이(0.45글자 안) 있을 때만. 다시 맞춘 뒤로는 OCR이 띄운 곳을 지우지 않는다
                # (OCR이 글자를 빠뜨리면 엉뚱한 빈틈에 맞춰 줄 끝까지 띄어쓰기가 한 글자씩 밀렸다: 둘레 일 → 둘레일 년 에)
                g0_ = t_len(f, seg, fit.lang) * s - r1 + ink(b)[0]
                sp_w = space_adv(f, a, b, fit.lang) * s
                if abs(starts[i] - edge) <= 0.45 * REF * s and lens[i] >= g0_ + 0.75 * sp_w:
                    cursor, seg0 = float(starts[i] + lens[i]), j + 1
                    resynced = True
            continue
        g_no = t_len(f, seg, fit.lang) * s - r1 + ink(b)[0]
        rec.append((j, float(lens[i]) - g_no, space_adv(f, a, b, fit.lang) * s, resynced, either or unit))
        cursor, seg0 = float(starts[i] + lens[i]), j + 1
    # 글꼴이 원본과 조금 달라도(더 넓은 글꼴이면 빈틈이 다 좁아 보인다) 틀리지 않게, 그 줄의 빈틈끼리 견준다(사용자: "띄어쓰기는 오류가
    # 많네", 1053 — 처음 읽기는 맞았는데 여기서 '직선 위를'을 '직선위를'로 지웠다): 붙은 자리들과 띄운 자리들의 가운데값이 잣대다
    no_ = [e for j, e, sp, rs, ei in rec if ei and j not in had]
    yes_ = [e for j, e, sp, rs, ei in rec if ei and j in had]
    for j, e, sp, rs, ei in rec:
        lo, hi = 0.0, sp
        if len(no_) >= 4:
            lo = min(max(float(np.median(no_)), -0.6 * sp), 0.3 * sp)
            hi = lo + sp
        if len(yes_) >= 3 and float(np.median(yes_)) - lo >= 0.4 * sp:
            hi = float(np.median(yes_))
        v = (e - lo) / max(1.0, hi - lo)   # 0 = 붙여 쓴 만큼, 1 = 띄어 쓴 만큼
        # OCR이 띄운 곳은 0.4만 넘으면 그대로, 새로 띄우는 것은 3/4을 넘을 때만(둘레를 → 둘레 를: 받침 글자 앞 빈틈이 넓어 보인다)
        if ei and j in had and v >= 0.4 or v >= 0.75 and ei:
            sure.add(j)
        if (rs or v >= 0.4 if j in had else v >= 0.75) if ei else j in had:
            spaces.add(j)
    fit.sp_sure = sure   # 잉크 빈틈으로 확인한 띄어쓰기(fix_spaces가 그려 보고 다시 붙이지 않게)
    if spaces == had:
        return False
    words, cur = [], ""
    for j, ch in enumerate(chars):
        cur += ch
        if j in spaces:
            words.append(cur)
            cur = ""
    words.append(cur)
    fit.set_words([w for w in words if w])
    return True


_SP_KEEP = "·~-–—:=+×÷/→←<>≥≤"


def gap_spaces(soft, words, adv, em):
    """사진에 보이는 넓은 빈틈의 개수와 자리에 글자를 나눠 맞춰 띄어쓰기를 정한다(사용자: "띄어쓰기는 오류가 많네", 1053).
    글꼴로 그려 견주던 방식은 고른 글꼴이 원본과 조금만 달라도 맞던 띄어쓰기를 지웠다(예시 세트의 어려운 줄 154개: 처음 읽기 44곳,
    그려 견주기 85곳, 이 방식 34곳 틀림). 문턱을 여러 가지로 놓아 보고, 빈틈 사이 잉크 폭이 글자 수와 가장 잘 맞는 나눔을 고른다.
    soft: 줄 잉크(0~1), adv: 글자마다 폭, em: '가'의 폭 → 띄어 쓸 글자 번호(그 글자 뒤)의 집합, 확실하지 않으면 None"""
    ch = "".join(words)
    n = len(ch)
    if n < 3 or sum(map(_is_hangul, ch)) < 0.4 * sum(c.isalnum() for c in ch):
        return None
    had, k = set(), 0
    for w in words[:-1]:
        k += len(w)
        had.add(k - 1)
    on = np.nonzero(soft.max(0) >= 0.25)[0]
    if len(on) < 5:
        return None
    c_ = np.nonzero(np.diff(on) > 1)[0]
    gs, ge, x0, x1 = on[c_] + 1, on[c_ + 1], on[0], on[-1] + 1
    P = np.concatenate([[0], np.cumsum(adv)]) / em
    E = (x1 - x0) / max(0.5, P[-1] + 0.3 * len(had) - 0.08)   # 한 글자 폭(px)
    g = (ge - gs) / E
    v = np.sort(g)
    lim = np.concatenate([[0.0], v, [1.0]])
    D = P[None, :] - P[:, None] - 0.09                         # 글자 i..j-1의 잉크 폭 어림(글자 폭 단위)
    tri = np.tril_indices(n + 1)
    pen = np.zeros(n + 1)
    for j in range(1, n):
        pen[j] = 0.08 if ch[j] in ".,)]?!%" or ch[j - 1] in "([" else 0.0 if j - 1 in had else 0.006
    best = None
    for a_, b_ in zip(lim, lim[1:]):
        a_, b_ = max(a_, 0.13), min(b_, 0.34)                  # 0.13글자보다 좁으면 붙은 것, 0.34보다 넓으면 띈 것
        if b_ - a_ <= 0.004:
            continue
        t = (a_ + b_) / 2
        w = np.nonzero(g > t)[0]
        K = len(w)
        if K >= n:
            continue
        S = (np.concatenate([gs[w], [x1]]) - np.concatenate([[x0], ge[w]])).astype(float)
        e, got = E, None
        for _ in range(3):
            dp, bk = np.full((K + 2, n + 1), 1e9), np.zeros((K + 2, n + 1), int)
            dp[0, 0] = 0
            for q in range(K + 1):
                C = dp[q][:, None] + (D - S[q] / e) ** 2
                C[tri] = 1e9
                if q < K:
                    C = C + pen[None, :]
                dp[q + 1], bk[q + 1] = C.min(0), C.argmin(0)
            at = [n]
            for q in range(K + 1, 0, -1):
                at.append(int(bk[q, at[-1]]))
            at = at[::-1]
            nat = np.array([P[at[i + 1]] - P[at[i]] - 0.09 for i in range(K + 1)])
            if (nat <= 0).any():
                break
            e2 = float((S * nat).sum() / (nat * nat).sum())
            if abs(e2 / E - 1) > 0.12:
                break
            got = (at, np.abs(nat - S / e2))
            if abs(e2 - e) < 0.002 * e:
                break
            e = e2
        if got is None:
            continue
        lo, hi, new = v[v <= t], v[v > t], {c - 1 for c in got[0][1:-1]}
        cost = float((got[1] ** 2).mean()) + 0.02 * len(new ^ had) / max(1, len(had))
        if len(lo) and len(hi):
            cost += 0.03 * max(0.0, 1.5 - hi[0] / max(lo[-1], 0.08))
        if best is None or cost < best[0]:
            best = (cost, float(got[1].max()), new)
    if best is None or best[1] > 0.28 or best[0] > 0.012:
        return None
    keep = lambda j: ch[j] in _SP_KEEP or ch[j + 1] in _SP_KEEP or ch[j + 1] in ".,)]?!"   # 이런 기호 옆은 읽은 대로
    return {j for j in range(n - 1) if (j in had if keep(j) else j in best[2])}


def fix_spaces(fit, face):
    """OCR이 잘못 넣거나 빠뜨린 띄어쓰기를 바로잡는다. 먼저 글꼴 치수로 판정하고(respace),
    남은 것은 '그려 보고' 지운다: 공백 하나를 뺀 문장을 같은 글꼴로 그렸을 때 원본과 더 잘 맞으면 그 공백은 가짜다."""
    def questionable(a, b):
        return _is_cjk(a[-1]) or _is_cjk(b[0])
    fit.sp_sure, fit.sp_gap = set(), False
    chars = "".join(fit.words)
    if sum(map(_is_hangul, chars)) >= 0.4 * max(1, sum(c.isalnum() for c in chars)) and len(chars) >= 3:
        f_ = face.pil(REF)
        old = list(fit.words)
        sp = gap_spaces(fit.soft, old, [t_len(f_, c, fit.lang) for c in chars], max(1.0, t_len(f_, "가", fit.lang)))
        if sp is None:   # 빈틈이 또렷하지 않으면 처음 읽은 대로(그려 견주면 더 틀린다)
            fit.sp_sure = set(int(v) - 1 for v in np.cumsum([len(w) for w in old[:-1]]))
            return False
        fit.sp_sure, fit.sp_gap = sp, True
        new = "".join(c + (" " if j in sp else "") for j, c in enumerate(chars)).split(" ")
        if new == old:
            return False
        fit.set_words(new)
        return True
    changed = respace(fit, face)
    sure = getattr(fit, "sp_sure", set())
    words = list(fit.words)
    base = fit.coarse(face, small=False)
    while len(words) > 1:
        best = (base + 0.004, None)
        for k in range(len(words) - 1):
            if not questionable(words[k], words[k + 1]):
                continue
            if sum(len(w) for w in words[:k + 1]) - 1 in sure:   # 잉크 빈틈이 '띄어 씀'으로 확인된 곳은 붙이지 않는다
                continue
            fit.set_words(words[:k] + [words[k] + words[k + 1]] + words[k + 2:])
            sc = fit.coarse(face, small=False)
            if sc > best[0]:
                best = (sc, k)
        if best[1] is None:
            break
        k = best[1]
        words = words[:k] + [words[k] + words[k + 1]] + words[k + 2:]
        base, changed = best[0], True
    fit.set_words(words)
    return changed


# ───────── 글꼴 나무: 닮은 글꼴끼리 묶어 위에서부터 내려가며 비교(하나씩 모두 견주지 않는다) ─────────
import fontgroups
FONT_GROUPS = not os.environ.get("SCAN2SVG_NO_GROUPS")   # 대표 글꼴 → 묶음(fontgroups.py)
FONT_TREE = not os.environ.get("SCAN2SVG_NO_TREE")   # 끄고 견줘 볼 때: SCAN2SVG_NO_TREE=1
_TREE_PROBE = {"hangul": "한글 가나다 읽기 국민은행 Ag", "latin": "Hamburgefonstiv Qg 0123"}
_TREE_CACHE = {}


def _face_sig(fc, kind):
    """글꼴의 생김새 지문: 시험 글을 그려 높이 20px로 맞추고 고정 폭으로 늘인 회색조 + 글 폭 비율."""
    try:
        f = fc.pil(40)
        txt = _TREE_PROBE[kind]
        bb = f.getbbox(txt)
        w, h = max(1, bb[2] - bb[0]), max(1, bb[3] - bb[1])
        im = Image.new("L", (w + 4, h + 4), 0)
        ImageDraw.Draw(im).text((2 - bb[0], 2 - bb[1]), txt, font=f, fill=255)
        a = np.asarray(im.resize((120, 20), Image.BILINEAR), np.float32) / 255.0
        a = cv2.GaussianBlur(a, (3, 3), 0.8)
        v = a.ravel()
        v = v - v.mean()
        v /= (np.linalg.norm(v) + 1e-6)
        return np.concatenate([v, [0.6 * math.log(w / h)]]).astype(np.float32)
    except Exception:
        return None


def _kmeans(X, k, iters=12, seed=1):
    rng = np.random.default_rng(seed)
    C = X[rng.choice(len(X), k, replace=False)]
    for _ in range(iters):
        d = ((X[:, None, :] - C[None]) ** 2).sum(-1)
        lab = d.argmin(1)
        for j in range(k):
            if (lab == j).any():
                C[j] = X[lab == j].mean(0)
    return ((X[:, None, :] - C[None]) ** 2).sum(-1).argmin(1)


def _build_tree(idx, X, leaf=8, k=6):
    """글꼴 번호 idx를 닮은 것끼리 나눠 나무로. 마디: {"rep": 대표 글꼴들(가운데에 가까운 순), "kids": […]} 또는 {"leaf": […]}"""
    cen = X[idx].mean(0)
    rep = [idx[j] for j in np.argsort(((X[idx] - cen) ** 2).sum(-1))]
    if len(idx) <= leaf:
        return {"rep": rep, "leaf": list(idx)}
    lab = _kmeans(X[idx], min(k, len(idx)))
    kids = [list(np.asarray(idx)[lab == j]) for j in range(lab.max() + 1) if (lab == j).any()]
    if len(kids) == 1:   # 더 나눠지지 않음
        return {"rep": rep, "leaf": list(idx)}
    return {"rep": rep, "kids": [_build_tree(c, X) for c in kids]}


def _faces_key(faces):
    """글꼴 목록의 지문: 목록·차례·파일이 모두 그대로일 때만 같다."""
    import hashlib
    h = hashlib.sha1(b"tree1")
    for fc in faces:
        h.update(repr((_FONT_KEYS.get(fc.path, fc.path), fc.index, fc.var, fc.style, fc.scripts)).encode("utf-8"))
    return h.hexdigest()


def font_tree(faces, kind):
    """kind('hangul'/'latin')에 맞는 글꼴들의 나무(한 번 만들어 두고 다시 쓴다)."""
    key = (kind, _faces_key(faces))
    if key in _TREE_CACHE:
        return _TREE_CACHE[key]
    # 나무는 글꼴 목록이 그대로면 늘 같다 → 파일로도 남겨 앱을 새로 켠 뒤에도 다시 만들지 않는다(1054)
    path = os.path.join(CACHE_DIR, f"font_tree_{kind}.pkl") if CACHE_DIR else None
    if path:
        try:
            with open(path, "rb") as fh:
                k_, t = pickle.load(fh)
            if k_ == key:
                _TREE_CACHE[key] = t
                return t
        except Exception:
            pass
    pool = [i for i, fc in enumerate(faces) if kind in fc.scripts]
    sigs = {i: _face_sig(faces[i], kind) for i in pool}
    pool = [i for i in pool if sigs[i] is not None]
    if len(pool) < 12:
        _TREE_CACHE[key] = None
        return None
    X = np.zeros((len(faces), len(sigs[pool[0]])), np.float32)
    for i in pool:
        X[i] = sigs[i]
    t = _build_tree(pool, X)
    t["X"], t["pool"] = X, np.asarray(pool)
    _TREE_CACHE[key] = t
    if path:
        try:
            tmp = f"{path}.{os.getpid()}"
            with open(tmp, "wb") as fh:
                pickle.dump((key, t), fh, pickle.HIGHEST_PROTOCOL)
            os.replace(tmp, path)
        except Exception:
            pass
    return t


def tree_scan(fit, faces, tree, allowed, adj, beam=4, near=10):
    """나무를 위에서부터 내려가며 비교: 마디마다 대표 글꼴(허용된 것 중 가운데에 가장 가까운 것)만 그려 보고
    점수가 높은 마디 beam개로만 내려간다. 잎에서는 모두 견준다. 돌려주는 값: [(점수, 글꼴)…], 비교 횟수."""
    scored = {}

    def score(i):
        if i not in scored:
            scored[i] = adj(fit.coarse(faces[i]), faces[i])
        return scored[i]

    frontier = [tree]
    while frontier:
        nxt = []
        for node in frontier:
            if "leaf" in node:
                for i in node["leaf"]:
                    if faces[i] in allowed:
                        score(i)
                continue
            opts = []
            for kid in node["kids"]:
                r = next((i for i in kid["rep"] if faces[i] in allowed), None)
                if r is not None:
                    opts.append((score(r), kid))
            opts.sort(key=lambda t: -t[0])
            nxt += [kid for _, kid in opts[:beam]]
        frontier = nxt
    # 가지 경계에서 놓친 글꼴 줍기: 지금까지 상위 3개와 생김새(지문)가 가장 가까운 글꼴 near개씩도 견준다
    # (Poppins가 다른 가지로 갈라져 Raleway에 졌던 일 — diag10)
    X, pool = tree.get("X"), tree.get("pool")
    if X is not None and pool is not None and len(pool):
        top = sorted(scored.items(), key=lambda kv: -kv[1])[:3]
        for i, _ in top:
            d = ((X[pool] - X[i]) ** 2).sum(1)
            k = 0
            for j in pool[np.argsort(d)]:
                j = int(j)
                if j == i or faces[j] not in allowed:
                    continue
                score(j)
                k += 1
                if k >= near:
                    break
    out = sorted(((s, faces[i]) for i, s in scored.items()), key=lambda t: -t[0])
    return out, len(scored)


_EXT = ("jpg|jpeg|png|gif|svg|pdf|py|txt|md|html|htm|css|js|ts|json|csv|xml|zip|docx|xlsx|pptx|hwp|c|h|cpp|java|kt|sh|exe|apk")


def _fix_code_spacing(t):
    """로마자·코드 줄에서 OCR이 파일 이름 안에 넣은 띄어쓰기를 뺀다: 'scan2svg .py' → 'scan2svg.py',
    'photo. jpg'·'photo.j pg' → 'photo.jpg'. 아는 확장자이거나 점 뒤가 1~4글자일 때만(영어 문장의 '. 다음 문장'은 그대로)."""
    if not t or sum(ch.isascii() for ch in t) < 0.9 * len(t):
        return t
    t2 = re.sub(r"(\w) \.([A-Za-z0-9]{1,4})(?=\s|$)", r"\1.\2", t)
    t2 = re.sub(rf"(\w)\. ?({_EXT})(?=\s|$)", r"\1.\2", t2, flags=re.I)
    t2 = re.sub(r"(\w)\.([a-z]) ([a-z]{1,3})(?=\s|$)",
                lambda m: f"{m.group(1)}.{m.group(2)}{m.group(3)}" if re.fullmatch(_EXT, m.group(2) + m.group(3), re.I) else m.group(0), t2)
    return _fix_code_brackets(t2)


def _bal(t):
    """괄호 짝이 안 맞는 정도(0이면 다 맞음)"""
    st, bad = [], 0
    pair = {")": "(", "]": "[", "}": "{"}
    for ch in t:
        if ch in "([{":
            st.append(ch)
        elif ch in pair:
            if st and st[-1] == pair[ch]:
                st.pop()
            else:
                bad += 1
    return bad + len(st)


def _fix_code_brackets(t):
    """코드 줄의 빈 괄호 오독: 'order = [)' → '[]', '6: [I}' → '6: []}'. ML Kit는 ']'를 ')'·'I'·'|'·'l'로 읽곤 한다.
    괄호 짝이 더 잘 맞게 될 때만 바꾼다(코드가 아닌 글·짝이 이미 맞는 줄은 그대로)."""
    if "[" not in t and "(" not in t:
        return t
    b0 = _bal(t)
    if b0 == 0:
        return t
    for pat, rep in ((r"\[\)", "[]"), (r"\[[I|l1](?=[\]\)\},:\s]|$)", "[]"), (r"\[[I|l]\]", "[]"), (r"\(\]", "()"),
                     (r"\([I|l](?=[\)\]\},:\s]|$)", "()")):
        t2 = re.sub(pat, rep, t)
        if t2 != t and _bal(t2) < b0:
            t, b0 = t2, _bal(t2)
    return t


_MIRROR = {"[": "]", "]": "["}


def _ch_w(ch):
    """글자 하나의 대강 폭(em). 낱말 상자 안에서 글자 자리를 어림할 때 쓴다"""
    if ch in "()[]{}.,:;'|!lIij":
        return 0.33
    return (0.6 if ch.isupper() or ch.isdigit() else 0.52) if ch.isascii() else 1.0


def _close_like(P):
    """잉크 조각이 ']' 꼴인가: 좁고 길며, 줄마다 획이 하나고, 위아래 끝이 가운데보다 왼쪽으로 나와 있다"""
    h, w = P.shape
    if h < 10 or not 0.1 <= w / h <= 0.5:
        return False
    B = P > 0.5
    on = B.any(axis=1)
    if on.mean() < 0.95:
        return False
    B = B[on]
    L_, R_ = B.argmax(axis=1), w - 1 - B[:, ::-1].argmax(axis=1)
    if (B.sum(axis=1) < 0.85 * (R_ - L_ + 1)).mean() > 0.1:   # 한 줄에 획이 둘(0, B 등)
        return False
    n = len(B)
    e = max(2, int(0.16 * n))
    mid = slice(int(0.3 * n), int(0.7 * n) + 1)
    lm = float(np.median(L_[mid]))
    return bool(lm - L_[:e].min() >= 0.25 * w and lm - L_[-e:].min() >= 0.25 * w and np.median(R_[mid]) >= 0.8 * (w - 1))


def _edge_open(S_):
    """줄 맨 왼쪽이 '[' 꼴인가. 옆 글자와 살짝 붙어 조각으로 떼지 못할 때 쓴다: 줄 높이를 다 채우는 세로획 하나에
    아래 발이 오른쪽으로 나와 있고, 그 발이 옆 글자의 밑보다 아래까지 내려온다(E·L·ㄷ은 옆 글자와 밑이 나란하다)"""
    B = S_ > 0.5
    H, W = B.shape
    if H < 16 or W < 1.2 * H:
        return False
    mid = B[int(0.35 * H):int(0.75 * H)]
    t = 0
    while t < 0.3 * H and mid[:, t].mean() >= 0.9:
        t += 1
    x0 = 0
    if t == 0:   # 맨 왼쪽 한두 칸은 번진 가장자리일 수 있다
        while x0 < 3 and mid[:, x0].mean() < 0.9:
            x0 += 1
        t = x0
        while t < 0.3 * H and mid[:, t].mean() >= 0.9:
            t += 1
    sw = t - x0
    if not 0.04 * H <= sw <= 0.25 * H or B[:, x0:t].any(axis=1).mean() < 0.95:
        return False
    if mid[:, t:t + 2].mean() > 0.35:   # 세로획 바로 오른쪽은 비어 있어야 한다
        return False
    foot = B[int(0.88 * H):].any(axis=0)
    e = x0
    while e < W and foot[e]:
        e += 1
    return bool(1.4 * sw <= e - x0 <= 0.45 * H and not B[int(0.93 * H):, e:e + int(0.6 * H)].any())


def lost_brackets(ws, soft, need=0.94, dbg=None):
    """글자 인식이 빠뜨린 대괄호 짝: '학습자료영A]' → '학습자료[영A]'. 남은 쪽의 잉크를 좌우로 뒤집어 같은 줄에서 찾고,
    찾은 자리로 몇 번째 글자 앞(뒤)인지 정한다. 잉크에서 뚜렷이 찾지 못하면 그대로 둔다.
    소괄호는 다루지 않는다: 1) 가) 번호나 다음 줄에서 닫히는 괄호처럼 한 줄에 짝이 없는 게 맞는 때가 많고, C·S 같은 글자와 닮았다."""
    text = " ".join(w["text"] for w in ws)
    if not any(c in text for c in "[]") or any("x" not in w or "w" not in w for w in ws):
        return ws
    st, lone = [], []   # 짝 없는 괄호 (낱말, 글자)
    for i, w in enumerate(ws):
        for j, ch in enumerate(w["text"]):
            if ch == "[":
                st.append((i, j, ch))
            elif ch == "]":
                if st:
                    st.pop()
                else:
                    lone.append((i, j, ch))
    lone += st
    if len(lone) != 1:   # 여럿이면 어느 것의 짝인지 헷갈린다
        return ws
    i, j, ch = lone[0]
    flip = ch == "["   # 여는 괄호만 남은 줄은 뒤집어서 같은 식으로 푼다
    S_ = (soft[:, ::-1] if flip else soft).astype(np.float32)
    H, W = S_.shape
    items = []   # (글자, 낱말, 글자 번호, 왼쪽, 오른쪽): 어림한 자리
    for a, w in enumerate(ws):
        t = w["text"]
        cw = [_ch_w(c) for c in t]
        k, x = float(w["w"]) / max(sum(cw), 1e-6), float(w["x"])
        for b, c in enumerate(cw):
            items.append((t[b], a, b, x, x + c * k))
            x += c * k
    if flip:
        items = [(c, a, b, W - x1, W - x0) for c, a, b, x0, x1 in items][::-1]
    q = next(n for n, it in enumerate(items) if it[1:3] == (i, j))
    em = 0.9 * H
    # 남은 괄호의 잉크
    n_cc, _, stt, _ = cv2.connectedComponentsWithStats((S_ > 0.5).astype(np.uint8), connectivity=8)
    cx = (items[q][3] + items[q][4]) / 2
    best = None
    for c in range(1, n_cc):
        x, y, w, h, _ = stt[c]
        if h >= 0.4 * H and abs(x + w / 2 - cx) < 1.2 * em and _close_like(S_[y:y + h, x:x + w]):
            if best is None or abs(x + w / 2 - cx) < abs(best[0] + best[2] / 2 - cx):
                best = (x, y, w, h)
    left = items[:q]
    if not left:
        return ws

    def put(a, b, swap=False):
        t, out = ws[a]["text"], list(ws)
        out[a] = dict(ws[a], text=t[:b] + _MIRROR[ch] + t[b + 1:] if swap else
                      t[:b + 1] + _MIRROR[ch] + t[b + 1:] if flip else t[:b] + _MIRROR[ch] + t[b:])
        return out
    if left[0][0] not in "[]()" and _edge_open(S_):
        return put(left[0][1], left[0][2])
    if best is None:
        return ws
    x, y, w, h = best
    m = max(1, int(round(0.03 * h)))
    T_ = cv2.copyMakeBorder(S_[y:y + h, x:x + w][:, ::-1], m, m, 0, max(2, int(0.35 * w)), cv2.BORDER_CONSTANT)
    dy = max(2, int(0.12 * h))
    y0, y1 = y - m - dy, y + h + m + dy
    G = cv2.copyMakeBorder(S_, max(0, -y0), max(0, y1 - H), 2, 0, cv2.BORDER_CONSTANT)[y0 + max(0, -y0):y1 + max(0, -y0), :max(x, 0) + 2]
    if G.shape[1] <= T_.shape[1] or G.shape[0] < T_.shape[0]:
        return ws
    g = max(0.6, 0.02 * h)
    R = cv2.matchTemplate(cv2.GaussianBlur(G, (0, 0), g), cv2.GaussianBlur(T_, (0, 0), g), cv2.TM_CCOEFF_NORMED).max(axis=0)
    ink = np.convolve(G.sum(axis=0), np.ones(T_.shape[1]), "valid")   # 빈 자리는 겹침이 1.0으로 나온다(0 나누기 0)
    R = np.where((ink > 0.6 * T_.sum()) & np.isfinite(R), R, -1.0)
    px = int(R.argmax())
    top = float(R[px])
    if dbg is not None:
        R2 = R.copy()
        R2[max(0, px - w):px + w] = -1
        dbg.append((text, ch, round(top, 3), round(float(R2.max()), 3), px, W))
    if top < min(need, 0.86):
        return ws
    c0 = px - 2 + w / 2   # 찾은 짝의 가운데
    # 어느 글자 앞인가: 그 자리에 이미 닮은 글자로 읽혔으면(l·I·1·L·소괄호) 바꾸고, 아니면 끼운다
    for c, a, b, xa, xb in left:
        if c in ("lI|1L![(" if not flip else "lI|1J!])") and abs((xa + xb) / 2 - c0) < 0.3 * em:
            return ws if c in "[]" else put(a, b, True)
    if top < need:
        return ws
    n = min(range(len(left)), key=lambda n: abs(left[n][3] - c0))   # 왼쪽 가장자리가 가장 가까운 글자 앞에
    return put(left[n][1], left[n][2]) if abs(left[n][3] - c0) <= 0.6 * em else ws


def net_img(f):
    """글꼴 모델에 줄 줄 그림: 스캔의 농담 그대로(배울 때와 같은 꼴), 없으면 잉크"""
    return next((q for q in (getattr(f, "gray_img", None), f.soft) if q is not None))


def match_fonts(fits, faces, stats, blur=None):
    """줄 단위 글꼴 매칭.
    1) 크기가 비슷한 줄끼리 묶고, 묶음마다 글자 수가 많은 대표 줄 2개만 전체 글꼴과 비교(저해상도)
    2) 거기서 추린 소수 후보만 나머지 줄에 정밀 대입. 점수가 낮은 줄만 전체 비교로 되돌아감
    3) 같은 묶음 안에서는 가능한 한 같은 글꼴로 합의
    """
    global DOC_REGION
    t0 = time.time()
    for f in fits:   # 파일 이름 속 엉뚱한 띄어쓰기는 글꼴을 견주기 전에 뺀다(고정폭 글꼴에서는 한 칸이 밀려 점수가 크게 깎인다)
        t2 = _fix_code_spacing(f.text)
        if t2 != f.text:
            log(f"    띄어쓰기 고침(파일 이름): {f.text!r} → {t2!r}")
            f.set_words(t2.split(" "))
    need = [scripts_of(f.text) for f in fits]
    seen_scripts = set().union(*need) if need else set()
    DOC_REGION = next((REGION[s] for s in ("hangul", "kana") if s in seen_scripts), None)
    script = [tuple(sorted(n - {"latin"})) or ("latin",) for n in need]  # 숫자·영문이 섞인 한글 줄도 한글 줄로 본다
    ink = [0 if f.black else getattr(f, "ink_label", 0) for f in fits]   # 같은 검정인 줄은 색 나누기의 칸이 달라도 한 묶음
    order = sorted(range(len(fits)), key=lambda i: (script[i], ink[i], fits[i].H))
    clusters = []
    for i in order:  # 같은 문자 체계 + 같은 글자색 + 비슷한 글자 높이 (색이 다른 줄은 제목처럼 글꼴도 다르기 쉽다)
        if (clusters and script[i] == script[clusters[-1][0]] and ink[i] == ink[clusters[-1][0]]
                and fits[i].H <= 1.22 * fits[clusters[-1][0]].H):
            clusters[-1].append(i)
        else:
            clusters.append([i])
    cand = [prune_regional([fc for fc in faces if face_ok(fc, need[i], fits[i].text)], need[i]) for i in range(len(fits))]
    cand = [[fc for fc in c if not phone_font(fc)] or c for c in cand]
    cand_set = [set(c) for c in cand]
    n_coarse = n_fine = 0
    table = [dict() for _ in fits]  # 줄별 {face: fit}
    full_scanned = set()

    n_tree = 0

    def by_net(L, n):
        """학습한 모델이 고른 글꼴 n개(L: 같은 글꼴로 여겨지는 줄들). 사용자가 넣은 글꼴은 대표값이 없으니 늘 넣는다. 못 쓰면 None"""
        if FONT_NET is None:
            return None
        try:
            got = FONT_NET.rank([net_img(fits[i]) for i in L], [fc for fc in faces if any(fc in cand_set[i] for i in L)])
        except Exception as e:
            log(f"    ! 글꼴 모델 실패({type(e).__name__}: {str(e)[:80]})")
            return None
        if len(got) < 5:
            return None
        known_ = {id(fc) for _, fc in got}
        return [fc for _, fc in got[:n]] + [fc for i in L[:1] for fc in cand[i] if id(fc) not in known_]

    def full_scan(i, top=6):
        nonlocal n_coarse, n_tree
        full_scanned.add(i)
        few = by_net([i], 24)
        if few is not None:
            few = [fc for fc in few if fc in cand_set[i]]
            sc = sorted(((fits[i].coarse(fc), fc) for fc in few), key=lambda t: -_adj(t[0], t[1], need[i]))
            n_coarse += len(sc)
            return [fc for s, fc in sc[:top] if s > 0]
        # 후보가 많으면 대표 글꼴들과 먼저 견주고 닮은 묶음 안에서 고른다(1066, 사용자 설계). 최고점이 낮으면 글꼴 나무로, 그래도 낮으면 하나씩 모두
        if FONT_GROUPS and len(cand[i]) > 40:
            sc, n = fontgroups.scan(lambda fc: _adj(fits[i].coarse(fc), fc, need[i]), cand[i])
            n_coarse += n
            if sc and sc[0][0] >= 0.6:
                n_tree += 1
                return [fc for s, fc in sc[:top] if s > 0]
        kind = "hangul" if "hangul" in need[i] else "latin"
        tree = font_tree(faces, kind) if FONT_TREE and len(cand[i]) > 40 else None
        if tree is not None:
            sc, n = tree_scan(fits[i], faces, tree, cand_set[i], lambda s, fc: _adj(s, fc, need[i]))
            n_coarse += n
            if sc and sc[0][0] >= 0.4:
                n_tree += 1
                return [fc for s, fc in sc[:top] if s > 0]
        sc = [(fits[i].coarse(fc), fc) for fc in cand[i]]
        n_coarse += len(sc)
        sc.sort(key=lambda t: -_adj(t[0], t[1], need[i]))
        return [fc for s, fc in sc[:top] if s > 0]

    def fine(i, fcs):
        nonlocal n_fine
        for fc in fcs:
            if fc not in table[i] and fc in cand_set[i]:
                r = fits[i].wfine(fc)   # 고를 때는 낱말 맞춤 점수로. 자리·크기(fine)는 고른 글꼴에만 잰다
                n_fine += 1
                if r:
                    table[i][fc] = dict(score=r[0], face=fc)

    known = defaultdict(list)   # 문자 체계 → [(앞 묶음에서 찾은 글꼴들, 그 점수)]
    FOUND_FONTS.clear()
    weight_of, by_label = {}, {fc.label: fc for fc in faces} if DOC_FONTS else {}
    for k_, (names, m) in (DOC_FONTS or {}).items():
        got_ = [by_label[n] for n in names if n in by_label]
        if got_:
            known[tuple(k_.split("+"))].append((got_, m))
    seeded = {k_ for k_ in known}

    def found(L, top, m):
        """이 쪽에서 글자가 가장 많은 묶음의 글꼴을 남긴다"""
        n, k_ = sum(len(fits[i].text) for i in L), script[L[0]]
        if n > weight_of.get(k_, 0):
            weight_of[k_] = n
            FOUND_FONTS["+".join(k_)] = [[fc.label for fc in top[:3]], round(float(m), 4)]

    def kin_of(i):
        """이 쪽에서 이미 찾은 글꼴과 그 가족의 다른 굵기들"""
        fcs = [fc for t_, _ in known[script[i]] for fc in t_]
        fam = {(fc.family, fc.italic) for fc in fcs}
        return list(dict.fromkeys(fcs + [fc for fc in cand[i] if (fc.family, fc.italic) in fam]))

    def from_known(L):
        """크기나 색만 다른 묶음은 대개 앞 묶음과 같은 글꼴이다. 이미 찾은 글꼴이 앞에서만큼 잘 맞으면 처음부터 다시 찾지 않는다(1054)."""
        if not known[script[L[0]]]:
            return None
        base = max(m for _, m in known[script[L[0]]])
        pool = kin_of(L[0])
        for i in L:
            fine(i, pool)
        mean = {fc: float(np.mean([_adj(table[i][fc]["score"], fc, need[i]) if fc in table[i] else 0.0 for i in L])) for fc in pool}
        top = sorted(pool, key=lambda fc: -mean[fc])[:5]
        return (top, mean[top[0]]) if top and mean[top[0]] >= max(0.78 if script[L[0]] in seeded else 0.86, base - 0.02) else None

    def page_scan(cl, nsample=4):
        """같은 묶음(본문)이 5줄 이상이면 대표 줄 몇 개를 **모든** 글꼴과 견줘 그 묶음의 글꼴 후보를 정한다(1051).
        나무로 가지를 치면 맞는 글꼴이 든 가지를 통째로 놓칠 수 있고(기기에서 함초롬바탕이 후보에도 못 들었다),
        줄마다 따로 찾으면 우연히 점수가 높은 글꼴이 줄마다 달라진다. 여러 줄의 평균은 우연에 덜 흔들린다.
        돌려주는 값: (글꼴 후보, 대표 줄들의 최고 글꼴 평균 점수) 또는 None"""
        nonlocal n_coarse
        L = [i for i in cl if 12 <= len(fits[i].text) <= 90]
        if len(L) < 5 or len(faces) <= 40:
            return None
        tot, pool_ = defaultdict(float), set().union(*[cand_set[i] for i in L])
        # 견주는 것은 줄이 아니라 줄에서 잘라 낸 낱말들이다(짧아서 빠르고, 줄이 늘어나 뒤쪽이 밀리는 일이 없다)
        L = sorted(L, key=lambda i: abs(len(fits[i].text) - 45))
        W_ = []
        for i in L[:12]:
            k = [f for f in fits[i].word_fits() if (sum(map(_is_hangul, f.text)) >= 3 or 5 <= sum(c.isascii() and c.isalpha() for c in f.text)) and len(f.text) <= 14]
            W_ += [(i, f) for f in sorted(k, key=lambda f: -len(f.text))[:2]]
            if len(W_) >= 12:
                break
        L = L[:nsample]
        got = from_known(L)
        if got is not None:
            found(cl, *got)
            return got
        few = by_net([i for i in cl if len(fits[i].text) >= 6][:10], 20)
        if few is not None:
            pool_ &= set(few)
        if FONT_GROUPS and few is None and len(pool_) > 40:     # 대표 글꼴들과 먼저, 그다음 닮은 묶음 안에서(낱말들의 평균으로). 전체 견주기와 39번 중 37번 같고 나머지도 0.006 안
            E_ = W_ or [(i, fits[i]) for i in L]

            def word_mean(fc):
                return float(np.mean([_adj(f.coarse(fc), fc, need[i]) if fc in cand_set[i] else 0.25 for i, f in E_]))
            sc, n = fontgroups.scan(word_mean, [fc for fc in faces if fc in pool_], keep=4)
            n_coarse += n * len(E_)
            pool_ = {fc for _, fc in sc}
            for s, fc in sc:
                tot[fc] = s
        else:
            for q_, (i, f) in enumerate(W_ or [(i, fits[i]) for i in L]):
                if q_ == 4 and len(pool_) > 90:   # 네 낱말만으로도 뚜렷이 처지는 글꼴은 나머지 낱말에서 견주지 않는다(1054)
                    pool_ = set(sorted(pool_, key=lambda fc: -tot[fc])[:80])
                sc = {fc: _adj(f.coarse(fc), fc, need[i]) for fc in cand[i] if fc in pool_}
                n_coarse += len(sc)
                low = min(sc.values(), default=0.0)
                for fc in pool_:
                    tot[fc] += sc.get(fc, low)   # 이 줄의 글자가 없는 글꼴은 꼴찌 점수로
        top = sorted(pool_, key=lambda fc: -tot[fc])[:12]
        for i in L:
            fine(i, top)
        mean = {fc: float(np.mean([_adj(table[i][fc]["score"], fc, need[i]) if fc in table[i] else 0.0 for i in L])) for fc in top}
        top.sort(key=lambda fc: -mean[fc])
        known[script[L[0]]].append((top[:3], mean[top[0]]))
        found(cl, top, mean[top[0]])
        return top[:5], mean[top[0]]

    # 0) 스캔 흐림: 면 가장자리에서 잰 값이 있으면 그것을 쓰고, 없으면(글자뿐인 문서) 가장 긴 줄 몇 개에
    #    상위 후보 글꼴을 흐림을 바꿔 가며 입혀 보고 점수가 가장 높은 값을 쓴다
    if blur is not None:
        LineFit.sigma = blur
    else:
        probe = sorted(range(len(fits)), key=lambda i: -len(fits[i].text))[:4]
        tops = {i: full_scan(i, 3) for i in probe}
        sig_score = {}
        for sg in (0.0, 0.5, 0.8, 1.1, 1.4, 1.8, 2.3):
            best = [max((r["score"] for r in (fits[i].fine(fc, sg) for fc in tops[i]) if r), default=0) for i in probe]
            sig_score[sg] = float(np.mean(best)) if best else 0
        LineFit.sigma = max(sig_score, key=sig_score.get)
        full_scanned.clear()
    stats["blur_sigma"] = round(LineFit.sigma, 2)
    stats["blur_from"] = "edges" if blur is not None else "text"

    for cl in clusters:
        reps = sorted(cl, key=lambda i: -len(fits[i].text))[:2]
        short = []
        pg = page_scan(cl)
        for i in reps if pg is None else ():
            got = from_known([i]) if len(fits[i].text) >= 4 else None
            for fc in full_scan(i) if got is None else got[0]:
                if fc not in short:
                    short.append(fc)
        if pg is not None:
            short = list(pg[0])
        rep_best = []
        for i in reps:
            fine(i, short)
            rep_best.append(max((r["score"] for r in table[i].values()), default=0))
        thr = min(0.92, max(0.80, min(rep_best) - 0.03))
        if pg is not None:   # 본문 글꼴을 아는 묶음: 본문보다 뚜렷이 안 맞는 줄(다른 글꼴로 쓴 줄)만 따로 찾는다
            thr = min(thr, pg[1] - 0.08)
        for i in cl:
            fine(i, short)
            best = max((r["score"] for r in table[i].values()), default=-1)
            if best < 0.95 and table[i] and (fits[i].nsp or fits[i].lang):  # 점수가 아쉬운 줄: 띄어쓰기 오인식부터 의심
                top = max(table[i].items(), key=lambda kv: kv[1]["score"])[0]
                if fix_spaces(fits[i], top):
                    table[i].clear()
                    need[i] = scripts_of(fits[i].text)
                    fine(i, short)
                    best = max((r["score"] for r in table[i].values()), default=-1)
            if best < thr and i not in full_scanned:  # 묶음 후보로 설명이 안 되는 줄만 전체 비교
                if len(fits[i].text) < 4 or from_known([i]) is None:
                    fine(i, full_scan(i))
            if table[i]:  # 가장 잘 맞은 글꼴 가족의 다른 굵기들도 확인(굵기는 저해상도 비교로 가리기 어렵다)
                top = max(table[i].items(), key=lambda kv: kv[1]["score"])[0]
                fine(i, [fc for fc in cand[i] if fc.family == top.family and fc.italic == top.italic])
        # 합의: 묶음에서 총점이 가장 높은 글꼴을 고르고, 그 글꼴로도 충분히 설명되는 줄(자기 최고점과 근소한 차이)에 배정.
        # 설명 안 되는 줄들만 남겨 같은 일을 반복한다 → 본문은 Regular, 머리글은 Bold처럼 소수의 글꼴로 정리된다
        left = [i for i in cl if table[i]]
        own = {i: max(_adj(r["score"], fc, need[i]) for fc, r in table[i].items()) for i in left}
        while left:
            tot = defaultdict(float)
            for i in left:
                for fc, r in table[i].items():
                    tot[fc] += max(0.0, _adj(r["score"], fc, need[i])) * len(fits[i].text)
            pick = max(tot.items(), key=lambda kv: (kv[1], id(kv[0])))[0]
            got = [i for i in left if pick in table[i] and _adj(table[i][pick]["score"], pick, need[i])
                   >= own[i] - (0.012 + 0.03 / math.sqrt(max(1, len(fits[i].text))))]  # 짧은 줄은 증거가 약하다
            if not got:  # 합의 불가 → 각자 최고점
                for i in left:
                    fits[i].result = max(table[i].items(), key=lambda kv: _adj(kv[1]["score"], kv[0], need[i]))[1]
                break
            for i in got:
                fits[i].result = table[i][pick]
            left = [i for i in left if i not in got]
        for i in cl:
            res = getattr(fits[i], "result", None)
            if res is not None and "s" not in res:
                fits[i].result = fits[i].fine(res["face"])
            if table[i]:
                fits[i].runner_up = sorted(((r["score"], fc.label) for fc, r in table[i].items()), reverse=True)[:4]
    stats.update(font_candidates=len(faces), coarse_evals=n_coarse, fine_evals=n_fine,
                 full_scans=len(full_scanned), tree_scans=n_tree, lines=len(fits), font_match_sec=round(time.time() - t0, 2))


def _hangul_2350():
    """KS X 1001 완성형 한글 2,350자(일상 문서에 나오는 음절은 거의 다 여기 있다)."""
    out = []
    for c in range(0xAC00, 0xD7A4):
        try:
            chr(c).encode("euc-kr")
            out.append(chr(c))
        except UnicodeEncodeError:
            pass
    return out


_ALPHA = {}
SYMBOLS = [chr(c) for c in range(33, 127)] + list("·•※–—‘’“”…°×→")


def glyph_fix(f, limit=4):
    """잘 맞은 줄에서 유독 안 맞는 글자 칸에 다른 글자를 '대입'해 본다 — 글꼴·크기·위치를 이미 알고 있으므로
    후보 글자를 같은 자리에 그려 겹침을 재기만 하면 된다. 한글 칸에는 완성형 2,350자를, 그 밖에는 기호·영문·숫자를 넣어 본다.
    폭이 같은 글자는 그 칸만 보고 바꾸고, 폭이 다른 글자(뒤 글자들이 밀린다)는 줄 전체를 다시 맞춰 봐서 더 나을 때만 바꾼다.
    바꾼 글자 수를 돌려준다."""
    r = f.result
    if not RAQM:
        # 단순 조판은 커닝을 흉내 내지 못해 칸이 1~2px씩 어긋날 수 있고, 그 정도 어긋남이면 닮은 글자가 더 잘 맞아 보이기도 한다
        # (T→7, i→I). 칸 단위 판정을 믿을 수 없으므로 하지 않는다
        return 0
    weak = f.weak_cells(r)
    n_ch = len(f.text.replace(" ", ""))
    if len(weak) > max(limit, 0.2 * n_ch):  # 너무 많이 틀렸으면 글자 대입으로 고칠 일이 아니다
        return 0
    if r["score"] < 0.97:
        # 문장부호는 잉크가 적어 칸 점수로는 틀린 줄 모른다(가운뎃점을 붙임표로 읽어도 줄 점수는 거의 그대로다).
        # 대신 폭이 달라 뒤 글자들이 조금씩 밀리므로, 줄이 완벽히 맞지 않을 때는 문장부호 칸도 후보로 올려 줄 전체로 검증한다
        seen = {c[0] for c in weak}
        weak = weak + [c[:4] for c in f.cells(r) if c[0] not in seen and not f.text[c[0]].isalnum() and c[3] < 0.9][:6]
    if not weak:
        return 0
    if "hangul" not in _ALPHA:
        _ALPHA["hangul"] = _hangul_2350()
    face = r["face"]
    fixed = 0
    for j, a, b, sc in sorted(weak, key=lambda c: -c[0]):  # 뒤에서부터: 앞 글자의 위치가 바뀌지 않게
        r = f.result
        font, kw, base_y = face.pil(r["size"]), _kw(f.lang), r["y"] - f.y0
        ch, adv = f.text[j], b - a
        cands = [c for c in (_ALPHA["hangul"] if _is_hangul(ch) else SYMBOLS) if c != ch and face.supports(c)]
        if not cands:
            continue
        advs = np.array([t_len(font, c, f.lang) for c in cands])
        ia = int(max(0, round(a) - 2))
        ib = int(min(f.W, round(a + max(adv, float(advs.max()))) + 2))
        tiles = []
        for c in cands:
            im = Image.new("L", (ib - ia, f.H), 0)
            t_draw(ImageDraw.Draw(im), (a - ia, base_y), c, font, 255, f.lang)
            tiles.append(np.asarray(im, np.float32) / 255.0)
        T_ = np.stack(tiles)
        if f.sigma > 0.3:
            k = max(3, int(2 * round(3 * f.sigma) + 1))
            T_ = np.stack([cv2.GaussianBlur(t_, (k, k), f.sigma) for t_ in T_])
        win = f.mat[:, ia:ib]
        # 각 후보를 '자기 칸'(펜 위치부터 자기 폭까지)에서만 견준다
        cols = np.arange(ib - ia)[None, :]
        own = ((cols >= round(a) - 2 - ia) & (cols < np.round(a + np.minimum(advs, adv))[:, None] + 2 - ia)).astype(np.float32)[:, None, :]
        num = 2 * (T_ * win[None] * own).sum((1, 2))
        dice = num / ((win[None] * win[None] * own).sum((1, 2)) + (T_ * T_ * own).sum((1, 2)) + 1e-6)
        dice[(T_.reshape(len(cands), -1).max(1) < 0.2)] = -1  # 글꼴에 그림이 없는 글자
        same = np.abs(advs - adv) <= max(1.0, 0.04 * adv)
        need = sc + (0.10 if sc >= 0.5 else 0.25)
        i = int(np.where(same, dice, -1).argmax())
        if same[i] and dice[i] > need and dice[i] >= 0.82:  # 폭이 같은 글자: 이 칸만 보고 결정
            f.set_words((f.text[:j] + cands[i] + f.text[j + 1:]).split(" "))
            f.result = f.fine(face) or r
            fixed += 1
            continue
        best = (r["score"] + 0.012, None, None)  # 폭이 다른 글자: 잘 맞는 몇 개만 줄 전체로 검증(확실히 나아질 때만)
        keep = list(f.words)
        for i in np.argsort(-np.where(same, -1, dice))[:3]:
            if dice[i] < 0.5:
                break
            f.set_words((f.text[:j] + cands[i] + f.text[j + 1:]).split(" "))
            r2 = f.fine(face)
            if r2 and r2["score"] > best[0]:
                best = (r2["score"], list(f.words), r2)
            f.set_words(keep)
        if best[1]:
            f.set_words(best[1])
            f.result = best[2]
            fixed += 1
    return fixed


def splice(f, variants):
    """안 맞는 구간을 다른 OCR 결과의 같은 자리 글자들로 바꿔 끼워 본다(예: 한글은 kor 결과가, 'PDF'는 eng 결과가 맞는 줄).
    바꿔 그렸을 때 원본과 더 잘 겹치면 채택한다."""
    changed = 0
    for _ in range(4):
        r = f.result
        weak = f.weak_cells(r)
        if not weak:
            break
        spans = []  # 이웃한 칸은 한 구간으로
        for j, a, b, sc in weak:
            if spans and j - spans[-1][1] <= 2:
                spans[-1][1], spans[-1][3] = j, b
            else:
                spans.append([j, j, a, b])
        best = (r["score"] + 0.01, None, None)
        for j0, j1, xa, xb in spans:
            cur = f.text[j0:j1 + 1].replace(" ", "")
            for v in variants:
                rep = "".join(ch for ch, ca, cb in v["chars"] if min(cb, xb) - max(ca, xa) > 0.6 * (cb - ca))
                if not rep or rep == cur:
                    continue
                words = (f.text[:j0] + rep + f.text[j1 + 1:]).split()
                keep = list(f.words)
                f.set_words(words)
                r2 = f.fine(r["face"])
                if r2 and r2["score"] > best[0]:
                    best = (r2["score"], words, r2)
                f.set_words(keep)
        if best[1] is None:
            break
        f.set_words(best[1])
        f.result = best[2]
        changed += 1
    return changed


class _PreRead:
    """둘째 엔진의 줄 읽기를 글꼴을 고르는 동안 옆에서 미리 해 둔다(1054). 읽기는 줄 그림만 보므로 글꼴 결과를 기다릴 까닭이 없다.
    엔진은 한 번에 한 줄만 읽는다: 옆일이 먼저 읽고, 본일은 필요한 줄의 결과를 기다린다."""
    def __init__(self, fits):
        import threading
        self.got, self.cv, self.stop, self.err = {}, threading.Condition(), False, None
        self.todo = [f for f in fits if f.text or len(f.ids) >= 2]
        self.ids = {id(f) for f in self.todo}
        self.th = threading.Thread(target=self._run, daemon=True)
        self.th.start()

    def _run(self):
        try:
            for f in self.todo:
                if self.stop:
                    break
                v = getattr(f, "read1", None) or LINE_READER.read(getattr(f, "ocr_img", f.soft))
                with self.cv:
                    self.got[id(f)] = v
                    self.cv.notify_all()
        except Exception as e:
            self.err = e
        with self.cv:
            self.stop = True
            self.cv.notify_all()

    def read(self, f):
        if id(f) in self.ids:
            with self.cv:
                while id(f) not in self.got and not self.stop:
                    self.cv.wait(1.0)
                if id(f) in self.got:
                    return self.got[id(f)]
            if self.err is not None:
                raise self.err
        return LINE_READER.read(getattr(f, "ocr_img", f.soft))

    def close(self):
        self.stop = True
        self.th.join(20)


def _cell_ink(gray, box, u):
    """표 칸 안쪽의 글자 잉크(0..1)와 그 자리 (x0, y0, x1, y1). 칸 선·얼룩·작은 점은 뺀다. 글자가 없으면 None."""
    m = 3 + int(round(2 * u))
    x0, y0, x1, y1 = int(box[0]) + m, int(box[1]) + m, int(math.ceil(box[2])) - m, int(math.ceil(box[3])) - m
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    g = gray[y0:y1, x0:x1].astype(np.float32)
    bg, lo = float(np.percentile(g, 75)), float(np.percentile(g, 0.5))
    if bg - lo < 45:   # 빈칸(종이 결·옅은 칸 색의 얼룩)
        return None
    s = np.clip((bg - 0.12 * (bg - lo) - g) / (0.8 * (bg - lo)), 0, 1)
    n, lb, st, _ = cv2.connectedComponentsWithStats((s > 0.35).astype(np.uint8), 8)
    H_, W_ = s.shape
    keep = []
    for i in range(1, n):
        x, y, w, h, a = st[i]
        edge = x == 0 or y == 0 or x + w == W_ or y + h == H_
        if edge and (w > 0.6 * W_ or h > 0.8 * H_ or min(w, h) <= 3 + 2 * u):   # 칸 선이 남은 것
            continue
        if a >= max(4, 5 * u * u) and float(s[lb == i].max()) > 0.6:
            keep.append(i)
    if not keep:
        return None
    k = np.array(keep)
    if st[k, 3].max() < 7 * u:
        return None
    bx0, by0 = int(st[k, 0].min()), int(st[k, 1].min())
    bx1, by1 = int((st[k, 0] + st[k, 2]).max()), int((st[k, 1] + st[k, 3]).max())
    mask = np.isin(lb, k)[by0:by1, bx0:bx1]
    soft = s[by0:by1, bx0:bx1] * cv2.dilate(mask.astype(np.uint8), np.ones((5, 5), np.uint8))
    return soft.astype(np.float32), mask, (x0 + bx0, y0 + by0, x0 + bx1, y0 + by1), [st[i, :4].tolist() for i in keep]


_NUM_HEAD = re.compile(r"^(\(?\d{1,2}[.)])([가-힣(<\[].*)$")


def mark_spaces(f):
    """문장 부호 뒤의 띄어쓰기: 두 번째 글자 읽기는 '쓰시오.(2)7번', '태양,달,지구가', '약5°기울어져'처럼 부호 옆 칸을 자주 빠뜨린다(1058).
    한꺼번에 띄워 그려 보고, 하나씩 다시 붙여 보아 가장 잘 맞는 것으로. 고쳤으면 True"""
    r, w0 = f.result, list(f.words)
    at = []
    for k, w in enumerate(w0):
        for p in range(1, len(w)):
            a, b = w[p - 1], w[p]
            if a in ",.?!:;" and not a == b and not (b.isdigit() and w[max(0, p - 2)].isdigit()) and b not in ",.)]?!'\"’”" \
                    or b == "(" and a in ".)" or a in ")]" and b.isalnum() and w[:p].lstrip("([").rstrip(")]").isalnum() and p <= 4 \
                    or a in "°℃%" and _is_hangul(b) or b.isdigit() and _is_hangul(a):
                at.append((k, p))
    if not at or len(at) > 8:
        return False

    def words(on):
        out = []
        for k, w in enumerate(w0):
            e = [0] + [p for q, p in on if q == k] + [len(w)]
            out += [w[a:b] for a, b in zip(e, e[1:])]
        return out

    def score(on):
        f.set_words(words(on))
        q = f.fine(r["face"])
        return q if q is not None else dict(score=0.0)

    best = (r, [])
    q = score(at)
    if q["score"] > best[0]["score"]:
        best = (q, at)
    for c in at if len(at) > 1 else ():
        on = [x for x in best[1] if x != c] if c in best[1] else sorted(best[1] + [c])
        q = score(on)
        if q["score"] > best[0]["score"] + 0.004:
            best = (q, on)
    if best[1] and best[0]["score"] >= r["score"] + 0.02:
        f.set_words(words(best[1]))
        f.result, f.ctx = best[0], []
        log(f"    부호 뒤 띄어쓰기({r['score']:.2f} → {best[0]['score']:.2f}): {f.text}")
        return True
    f.set_words(w0)
    return False


def split_gaps(fits_all, comps, stats):
    """한 줄 안의 띄어쓰기가 고르지 않으면(굵은 '3.' 뒤의 넓은 틈, '(가) 발산형   (나) 수렴형', '1학년  반  번   이름') 한 글꼴·한 간격으로 그린
    줄은 뒤쪽 글자가 통째로 밀린다: 글꼴은 맞는데도 겹침이 0.6~0.78에 머물러 글자로 못 들어가거나 엉뚱한 글꼴로 바뀌었다(1055, 시험지 3번).
    낱말마다 찾은 자리로 보아 유난히 넓은 틈에서 줄을 나눠 토막마다 따로 맞춘다. 토막들이 뚜렷이 더 잘 맞을 때만 받아들인다."""
    use = defaultdict(int)
    for f in fits_all:
        if f.text and f.result is not None and f.result["score"] >= 0.85:
            use[f.result["face"]] += len(f.text)
    doc = [fc for fc, _ in sorted(use.items(), key=lambda kv: -kv[1])[:5]]
    out, n, n_sp, nums = [], 0, 0, []
    queue = list(reversed(fits_all))
    while queue:
        f = queue.pop()
        r = f.result
        if not f.text or r is None or r["score"] >= 0.9 or not _is_hangul_any(f.text):
            out.append(f)
            continue
        if mark_spaces(f):
            r = f.result
            if r["score"] >= 0.9:
                out.append(f)
                continue
        keep = list(f.words)
        m = _NUM_HEAD.match(f.words[0])
        if m:
            f.set_words([m.group(1), m.group(2)] + f.words[1:])
        faces_ = [r["face"]] + [fc for fc in doc if fc is not r["face"]][:2]
        best = None
        for fc in faces_:
            if len(f.words) < 2 or not all(fc.supports(ch) for ch in f.text if ch != " "):
                continue
            pl = []
            q = f.wfine(fc, pl)
            if q and len(pl) == len(f.words) and (best is None or q[0] > best[0] + (0.02 if best[2] is faces_[0] else 0)):
                best = (q[0], pl, fc)
        segs = None
        if best is not None and best[0] >= max(0.7, r["score"] + 0.05):
            pl, fc = best[1], best[2]
            # 문장 가운데가 벌어진 것은 대개 띄어쓰기를 놓친 것이다(두 공A, → 두 공 A, · 직선위를 → 직선 위를): 한 칸씩 넣어 보고 줄 전체가 맞으면 끝
            ex = [(b[0] - a[0]) - (b[2] - a[2]) for a, b in zip(pl, pl[1:])]
            head = bool(re.fullmatch(r"\(?\d{1,2}[.)]|[①-⑳]", f.words[0])) and len(ex) > 1 and ex[0] - float(np.median(ex[1:])) > 0.17 * f.H
            far = [] if head else sorted(range(len(ex)), key=lambda i: -ex[i])[:2]
            trial, w0 = None, list(f.words)
            # 띄어 쓸 자리는 사진에도 비어 있어야 한다(1058): 두 칸 띄운 '시간표  1학년'을 '1 학년'으로 띄워 줄을 맞춘 척했다
            em_, blank = float(np.median([q_[1] / max(1, len(w_)) for q_, w_ in zip(pl, w0)])), f.soft.max(0) < 0.3
            on_ = np.diff(np.r_[0, blank.astype(np.int8), 0])
            holes = list(zip(np.nonzero(on_ == 1)[0], np.nonzero(on_ == -1)[0]))
            wide_ = max(0.24 * em_, 1.6 * float(np.median([b_ - a_ for a_, b_ in holes])) if len(holes) > 5 else 0)   # 글자 사이 틈보다 뚜렷이 넓어야
            holes = [(a_, b_) for a_, b_ in holes if b_ - a_ >= wide_
                     and not any(a_ < q1_[0] + 0.3 * em_ and b_ > q0_[0] + q0_[1] - 0.3 * em_ for q0_, q1_ in zip(pl, pl[1:]))]   # 이미 띄운 틈은 뺀다
            for wi in dict.fromkeys(j for i in far for j in (i + 1, i)):
                w_ = w0[wi]
                for p in range(1, len(w_)) if 3 <= len(w_) <= 8 else ():
                    if w_[p] in ".,)]!?%" or w_[p - 1] in "([<" or w_[p - 1].isdigit() and w_[p].isdigit():
                        continue
                    at_ = pl[wi][0] + pl[wi][1] * p / len(w_)
                    if not any(a_ - 0.6 * em_ <= at_ <= b_ + 0.6 * em_ for a_, b_ in holes):
                        continue
                    f.set_words(w0[:wi] + [w_[:p], w_[p:]] + w0[wi + 1:])
                    rr = f.fine(fc)
                    if rr is not None and (trial is None or rr["score"] > trial[0]["score"]):
                        trial = (rr, list(f.words))
            f.set_words(w0)
            if trial is not None and trial[0]["score"] >= max(0.86, r["score"] + 0.05):
                f.set_words(trial[1])
                f.result, f.ctx = trial[0], []
                log(f"    놓친 띄어쓰기({r['score']:.2f} → {trial[0]['score']:.2f}): {f.text}")
                n_sp += 1
                out.append(f)
                continue
            ex = [(b[0] - a[0]) - (b[2] - a[2]) for a, b in zip(pl, pl[1:])]
            base = float(np.clip(np.median(ex) if len(ex) >= 4 else min(ex), -0.1 * f.H, 0.25 * f.H))
            cut = [i + 1 for i, e in enumerate(ex) if e - base > 0.17 * f.H and pl[i + 1][0] > pl[i][0] + pl[i][1]]
            if head:   # 번호부터 떼고, 나머지 글은 따로 한 번 더 살핀다
                cut = [1]
            if cut and len(cut) <= 6:
                segs, e, off = [], [0] + cut + [len(pl)], 0
                for a, b in zip(e[:-1], e[1:]):
                    x0 = 0 if a == 0 else int(round((pl[a - 1][0] + pl[a - 1][1] + pl[a][0]) / 2))
                    x1 = f.W if b == len(pl) else int(round((pl[b - 1][0] + pl[b - 1][1] + pl[b][0]) / 2))
                    c = f.soft[:, x0:x1]
                    ys, xs = np.nonzero(c > 0.25)
                    if len(xs) < 4:
                        segs = None
                        break
                    ya, yb, xa, xb = int(ys.min()), int(ys.max()) + 1, x0 + int(xs.min()), x0 + int(xs.max()) + 1
                    g = LineFit(" ".join(f.words[a:b]), f.words[a:b], f.soft[ya:yb, xa:xb], f.x0 + xa, f.y0 + ya)
                    g.amp_free, g.text_off = f.amp_free, off
                    off += len(g.text) + 1
                    tries = [fc] + ([k for k in doc if k is not fc] if len(g.text) <= 4 else [])
                    tries += [k for k in (stats.get("_bold") or ()) if k not in tries] if len(g.text) <= 4 else []
                    g.result = None
                    for k in tries:
                        if all(k.supports(ch) for ch in g.text if ch != " "):
                            rr = g.fine(k)
                            if rr is not None and (g.result is None or rr["score"] > g.result["score"] + (0.03 if g.result["face"] is fc else 0)):
                                g.result = rr
                    if g.result is None:
                        segs = None
                        break
                    g.cut = (xa, xb, ya, yb)
                    segs.append(g)
        if segs:
            w = [float(g.soft.sum()) for g in segs]
            sc = float(np.dot(w, [g.result["score"] for g in segs]) / max(1e-6, sum(w)))
            if sc < r["score"] + 0.04 or min(g.result["score"] for g in segs) < 0.45:
                segs = None
        if not segs:
            f.set_words(keep)
            out.append(f)
            continue
        ids = np.asarray(f.ids, np.int64)
        cx = comps[ids, 1] + comps[ids, 3] / 2 - f.x0 if len(ids) else np.zeros(0)
        lim = [-1e9] + [(a.cut[1] + b.cut[0]) / 2 for a, b in zip(segs, segs[1:])] + [1e9]
        for k, g in enumerate(segs):
            xa, xb, ya, yb = g.cut
            g.ids = ids[(cx >= lim[k]) & (cx < lim[k + 1])]
            g.bg, g.ink_label, g.conf, g.mask = f.bg, f.ink_label, max(f.conf, 60.0), f.mask[ya:yb, xa:xb]
            g.ocr_img = f.ocr_img[ya:yb, xa:xb]
            g.spans = [(a - xa, b - xa) for a, b in getattr(f, "spans", []) if a < xb and b > xa]
            g.second, g.pre_ctx, g.runner_up = None, [], list(getattr(f, "runner_up", []) or [])
            o = g.text_off
            g.ctx = [(a - o, b - o) + tuple(z) for a, b, *z in (getattr(f, "ctx", None) or []) if a >= o and b <= o + len(g.text)] if not m else []
            g.option_line = True   # 짧은 토막(3.)도 줄 전체가 맞은 것으로 확인됐다
            if k == 0 or not head:
                out.append(g)
            else:
                queue.append(g)
        if re.fullmatch(r"\d{1,2}[.)]", segs[0].text):
            nums.append(segs[0])
        log(f"    넓은 틈에서 나눔({r['score']:.2f} → {sc:.2f}): " + " | ".join(g.text for g in segs))
        n += 1
    # 문항 번호(1. 2. 3.)는 글자가 둘뿐이라 하나씩 고르면 굵은 것과 보통이 섞인다 → 모두에게 가장 잘 맞는 글꼴 하나로
    if len(nums) >= 2:
        T_ = {}
        for fc in dict.fromkeys([g.result["face"] for g in nums] + doc[:3] + list(stats.get("_bold") or ())):
            rs = [g.fine(fc) if all(fc.supports(c) for c in g.text) else None for g in nums]
            if all(rs):
                T_[fc] = (float(np.mean([q["score"] for q in rs])) - 0.4 * float(np.mean([g.mass_off(q) for g, q in zip(nums, rs)])), rs)
        if T_:
            fc = max(T_, key=lambda k: T_[k][0])
            for g, q in zip(nums, T_[fc][1]):
                g.result = q
                g.lock_face = True
            log(f"    문항 번호 {len(nums)}개의 글꼴: {fc.label} ({T_[fc][0]:.2f})")
    stats["gap_split"], stats["gap_spaced"] = n, n_sp
    return out


def split_emphasis(fits_all, comps, faces, flat, stats):
    """줄 안의 한 부분만 굵거나 색이 다른 것(핵심 낱말을 굵게, 빨갛게 쓴 문서)을 그 토막만 따로 맞춘다(1055, 사용자).
    줄을 한 글꼴·한 색으로 맞추면 강조가 사라졌다. 글자마다 '스캔 잉크 ÷ 맞춘 글꼴로 그린 잉크'와 획의 색을 재서, 줄의 가운데값과
    뚜렷이 다른 글자가 두 자 넘게 이어지는 자리에서 나눈다. 굵은 쪽은 같은 가족의 굵은 글꼴로 그려 실제로 더 잘 맞을 때만 받아들인다."""
    out, n_b, n_c = [], 0, 0
    fam = defaultdict(list)
    for fc in faces:
        fam[(fc.family, bool(fc.italic))].append(fc)
    bolds = [fc for fc, k in Counter_(f.result["face"] for f in fits_all if f.text and f.result and f.result["score"] >= 0.85 and f.result["face"].weight >= 600)][:3]
    for f in fits_all:
        r = f.result
        chars = sum(1 for c in f.text if c != " ")
        if not f.text or r is None or r["score"] < 0.6 or chars < 5 or f.H < 14 or getattr(f, "cell_box", None):
            out.append(f)
            continue
        fc, pl = r["face"], []
        q = f.wfine(fc, pl) if f.nsp else None
        if f.nsp and (not q or len(pl) != len(f.words)):
            out.append(f)
            continue
        s = q[1] if q else r["s"]
        pf, C, j = fc.pil(REF), [], 0
        crop = to_lab(flat[f.y0:f.y0 + f.H, f.x0:f.x0 + f.W]).astype(np.float32)
        for wi, w in enumerate(f.words):
            rr = render_ref(fc, w, f.lang, REF)
            if rr is None:
                C = []
                break
            g = _blur(cv2.copyMakeBorder(_resize(rr[0], s), 3, 3, 3, 3, cv2.BORDER_CONSTANT), f.sigma).sum(0)
            left = pl[wi][0] if pl else r["x"] + s * rr[1][0] - f.x0     # 이 낱말 잉크의 왼쪽(줄 그림 좌표)
            for c in range(len(w)):
                a, b = (s * (t_len(pf, w[:k], f.lang) - rr[1][0]) for k in (c, c + 1))
                ia, ib = int(max(0, round(left + a))), int(min(f.W, round(left + b)))
                want = float(g[int(max(0, round(a) + 3)):int(max(0, round(b) + 3))].sum())
                got = float(f.soft[:, ia:ib].sum()) if ib > ia else 0.0
                col = None
                if ib - ia >= 3:
                    sp, lb = f.soft[:, ia:ib], crop[:, ia:ib]
                    core = sp >= max(0.3, float(np.percentile(sp, 97)) * 0.8)
                    if core.sum() >= 4 and lb.shape[:2] == core.shape:
                        col = np.median(lb[core], 0)
                C.append(dict(j=j, a=left + a, b=left + b, k=got / want if want > 4 else None, col=col, ok=w[c].isalnum()))
                j += 1
            j += 1
        ks = [c["k"] for c in C if c["k"] is not None and c["ok"]]
        if len(ks) < 5:
            out.append(f)
            continue
        m0 = float(np.median(ks))
        cols = np.float32([c["col"] for c in C if c["col"] is not None and c["ok"]])
        c0 = np.median(cols, 0) if len(cols) >= 5 else None
        for c in C:
            v = math.log(max(1e-3, c["k"]) / m0) if c["k"] is not None and c["ok"] else None
            d = c["col"] - c0 if c0 is not None and c["col"] is not None else None
            c["heavy"], c["hue"] = v, d if d is not None and math.hypot(d[1], d[2]) > 15 else None
        # 글자 하나하나는 출렁인다: 이웃 셋의 가운데값으로 굵은 구간을 고른다(양쪽 어느 쪽이 본문이든)
        hv = [c["heavy"] for c in C]
        sm = []
        for i in range(len(C)):
            nb = [hv[k] for k in range(max(0, i - 1), min(len(C), i + 2)) if hv[k] is not None]
            sm.append(float(np.median(nb)) if nb else 0.0)
        kind = [("색" if c["hue"] is not None else "") or ("굵" if h > 0.2 and (c["heavy"] is None or c["heavy"] > 0.1) else "얇" if fc.weight >= 600 and h < -0.2 and (c["heavy"] is None or c["heavy"] < -0.1) else "") for c, h in zip(C, sm)]
        for i, c in enumerate(C):   # 문장 부호는 앞 글자를 따른다
            if not c["ok"] and i:
                kind[i] = kind[i - 1]
        runs, i = [], 0
        while i < len(C):
            k = i
            while k + 1 < len(C) and kind[k + 1] == kind[i]:
                k += 1
            runs.append([i, k + 1, kind[i]])
            i = k + 1
        import emphasis
        word_ = {}                                          # 글자 → (낱말의 첫 글자 번호, 끝 번호)
        for i, c in enumerate(C):
            word_.setdefault(f.text.count(" ", 0, c["j"]), []).append(i)
        at_ = {i: (v[0], v[-1] + 1) for v in word_.values() for i in v}
        for n_, q_ in enumerate(runs):   # 굵은 강조는 낱말 첫머리에서 시작해 낱말 끝이나 조사 앞에서 끝난다('모 | 으기위 | 해')(1061)
            if q_[2] in ("굵", "얇"):
                txt = "".join(f.text[c["j"]] for c in C)
                a0, z1 = at_[q_[0]][0], at_[q_[1] - 1]
                a_ = a0 if q_[0] - a0 <= 1 else at_[q_[0]][1] if at_[q_[0]][1] - q_[0] <= 1 else None
                ok_ = [z1[0] + k for k in emphasis.ends(txt[z1[0]:z1[1]])] + [z1[0]]
                b_ = min(ok_, key=lambda v: abs(v - q_[1]))
                if a_ is None or abs(b_ - q_[1]) > 1 or b_ <= a_:
                    q_[2] = ""
                    continue
                if n_ and runs[n_ - 1][1] == q_[0] and a_ > runs[n_ - 1][0]:
                    runs[n_ - 1][1] = q_[0] = a_
                if n_ + 1 < len(runs) and b_ < runs[n_ + 1][1]:
                    runs[n_ + 1][0] = q_[1] = b_
        runs = [q_ for q_ in runs if q_[1] > q_[0]]
        for q_ in runs:   # 한 글자짜리 강조는 재는 오차로 본다
            if q_[2] and sum(C[i]["ok"] for i in range(q_[0], q_[1])) < 2:
                q_[2] = ""
        merged = []
        for q_ in runs:
            if merged and merged[-1][2] == q_[2]:
                merged[-1][1] = q_[1]
            else:
                merged.append(q_)
        if len(merged) < 2 or len(merged) > 9:
            out.append(f)
            continue
        ink, segs = f.soft.max(0), []
        cutx = [0]
        for a_, b_ in zip(merged[:-1], merged[1:]):   # 나누는 자리: 두 글자 사이에서 잉크가 가장 옅은 세로줄
            m_ = (C[a_[1] - 1]["b"] + C[b_[0]]["a"]) / 2
            lo, hi = int(max(cutx[-1] + 2, m_ - 0.14 * f.H)), int(min(f.W - 2, m_ + 0.14 * f.H))
            cutx.append(lo + int(np.argmin(f.soft[:, lo:hi].sum(0))) if hi > lo else int(m_))
        cutx.append(f.W)
        for (a_, b_, k_), xa, xb in zip(merged, cutx[:-1], cutx[1:]):
            t = f.text[C[a_]["j"]:C[b_ - 1]["j"] + 1]
            c = f.soft[:, xa:xb]
            ys, xs = np.nonzero(c > 0.25)
            if len(xs) < 4 or not t.strip():
                segs = None
                break
            ya, yb, x0, x1 = int(ys.min()), int(ys.max()) + 1, xa + int(xs.min()), xa + int(xs.max()) + 1
            g = LineFit(t, t.split(" "), f.soft[ya:yb, x0:x1], f.x0 + x0, f.y0 + ya)
            g.amp_free, g.cut, g.kind, g.text_off = f.amp_free, (x0, x1, ya, yb), k_, C[a_]["j"]
            base = g.fine(fc)
            g.result = base
            if base is not None and k_ in ("굵", "얇"):   # 색이 다르면 진하기로 굵기를 견줄 수 없다 → 색 토막은 본문 글꼴 그대로
                kin = [k for k in fam[(fc.family, bool(fc.italic))] if k is not fc and (k.weight > fc.weight) == (k_ == "굵")]
                for k in kin + (bolds if k_ == "굵" else []):
                    if all(k.supports(ch) for ch in t if ch != " "):
                        rr = g.fine(k)
                        if rr is not None and rr["score"] - 0.5 * g.mass_off(rr) > g.result["score"] - 0.5 * g.mass_off(g.result) + (0.004 if g.result is not base else 0.012):
                            g.result = rr
                g.gain = g.result is not base
            if g.result is None or g.result["score"] < 0.5:
                segs = None
                break
            segs.append(g)
        if segs:   # 굵은 글꼴로도 나아지지 않은 토막은 강조가 아니다. 색 토막은 색만으로 충분하다
            real = [g for g in segs if g.kind == "색" or g.kind and g.gain]
            w = [float(g.soft.sum()) for g in segs]
            sc = float(np.dot(w, [g.result["score"] for g in segs]) / max(1e-6, sum(w)))
            if len(real) != sum(bool(g.kind) for g in segs) or sc < r["score"] - 0.01:
                segs = None
        if not segs:
            out.append(f)
            continue
        ids = np.asarray(f.ids, np.int64)
        cx = comps[ids, 1] + comps[ids, 3] / 2 - f.x0 if len(ids) else np.zeros(0)
        for g, xa, xb in zip(segs, cutx[:-1], cutx[1:]):
            x0, x1, ya, yb = g.cut
            # 두 토막에 걸친 조각(붙어 버린 글자)은 양쪽에 모두 준다: 덮인 만큼만 지워진다
            g.ids = ids[(cx >= xa) & (cx < xb)] if len(ids) else ids
            g.bg, g.ink_label, g.conf, g.mask = f.bg, f.ink_label, max(f.conf, 60.0), f.mask[ya:yb, x0:x1]
            g.ocr_img = f.ocr_img[ya:yb, x0:x1]
            g.spans, g.second, g.pre_ctx, g.runner_up, g.option_line, g.lock_face = [], None, [], [], True, bool(g.kind)
            o = g.text_off
            g.ctx = [(a - o, b - o) + tuple(z) for a, b, *z in (getattr(f, "ctx", None) or []) if a >= o and b <= o + len(g.text)]
            if g.kind == "색":
                px = flat[f.y0 + ya:f.y0 + yb, f.x0 + x0:f.x0 + x1][g.soft >= 0.88 * float(np.percentile(g.soft, 98))]
                g.run_bgr = np.median(px, 0).astype(np.uint8) if len(px) >= 6 else None
                n_c += 1
            elif g.kind:
                n_b += 1
            out.append(g)
        log("    줄 안의 강조: " + " | ".join(f"[{g.kind}] {g.text}" if g.kind else g.text for g in segs))
    stats["emph_bold"], stats["emph_color"] = n_b, n_c
    return out


def Counter_(it):
    from collections import Counter
    return Counter(it).most_common()


def _is_hangul_any(t):
    return any(_is_hangul(c) for c in t)


def column_words(tables, fits_all, stats):
    """표의 한 단에 '1교시, 2교시, 3교시…'처럼 숫자만 다른 말이 이어지면, 한 글자만 다르게 읽힌 칸(4교사)을 많은 쪽에 맞춘다.
    그 글자로 그려 봐서 겹침이 뚜렷이 나빠지면 그대로 둔다."""
    n = 0
    for T_ in tables:
        col = defaultdict(list)
        for c in T_["cells"]:
            for f in fits_all:
                if f.result is not None and f.text and c[0] <= f.x0 + f.W / 2 <= c[2] and c[1] <= f.y0 + f.H / 2 <= c[3]:
                    m = re.fullmatch(r"(\d+) ?([가-힣]{1,5})", f.text)
                    if m:
                        col[round(c[0])].append((f, m.group(1), m.group(2)))
        for v in col.values():
            cnt = defaultdict(int)
            for _, _, t in v:
                cnt[t] += 1
            best = max(cnt, key=cnt.get)
            if cnt[best] < 3:
                continue
            for f, num, t in v:
                if t == best or len(t) != len(best) or sum(a != b for a, b in zip(t, best)) != 1 or cnt[t] >= cnt[best]:
                    continue
                keep, r = list(f.words), f.result
                f.set_words(f.text[:len(f.text) - len(t)].split() + [best] if " " in f.text else [num + best])
                rr = f.fine(r["face"])
                if rr is not None and rr["score"] >= r["score"] - 0.03:
                    f.result = rr
                    n += 1
                else:
                    f.set_words(keep)
    stats["column_words"] = n
    return n


def read_cells(tables, fits_all, gray, labels, rules, pal_bgr, pal_thick, faces, doc_faces, u, stats):
    """표는 칸마다 글이 하나씩 든다. 글자로 읽히지 않은 칸(가는 막대로 남은 '1'·'11')과 겹침이 낮은 칸(엉뚱하게 읽은 '음악'→'이407')은
    칸 안쪽만 잘라 다시 읽어 그 칸의 글로 넣는다. 돌려주는 값: (새로 만든 줄들, 버릴 줄들의 id 집합, 고친 칸 수)"""
    new, drop, n_fix = [], set(), 0
    pal_l = [0.114 * float(c[0]) + 0.587 * float(c[1]) + 0.299 * float(c[2]) for c in pal_bgr]

    def sc(f):
        return f.result["score"] if f.result is not None and f.text else 0.0
    for T_ in tables:
        inside = {}
        for ci, c in enumerate(T_["cells"]):
            inside[ci] = [f for f in fits_all if c[0] <= f.x0 + f.W / 2 <= c[2] and c[1] <= f.y0 + f.H / 2 <= c[3]]
        if sum(any(sc(f) >= 0.6 for f in v) for v in inside.values()) < 2:
            continue
        good = [f for v in inside.values() for f in v if sc(f) >= 0.8]
        use = defaultdict(int)
        for f in good:
            use[f.result["face"]] += len(f.text)
        kin = [fc for fc, _ in sorted(use.items(), key=lambda kv: -kv[1])[:4]]
        kin += [fc for fc in doc_faces if fc not in kin]
        size = float(np.median([f.result["size"] for f in good])) if good else None
        for ci, c in enumerate(T_["cells"]):
            fs = inside[ci]
            if fs and min(sc(f) for f in fs) >= 0.82 or any(f.W > c[2] - c[0] + 4 for f in fs):
                continue
            ink = _cell_ink(gray, c, u)
            if ink is None:
                continue
            soft, mask, (x0, y0, x1, y1), parts = ink
            rows = soft.max(1) > 0.3   # 두 줄 넘게 든 칸은 그대로 둔다
            runs = int(np.sum(np.diff(np.r_[0, rows.astype(np.int8), 0]) == 1))
            if size and (y1 - y0) > 1.9 * size or runs > 2:
                continue
            old = max(fs, key=sc) if fs else None
            cands = {}
            if LINE_READER is not None:
                try:
                    v = LINE_READER.read(soft)
                    t = " ".join(v["words"])
                    if t:
                        cands[re.sub(r"(?<=\d) ?['’`]C", " °C", t)] = v["conf"]
                except Exception:
                    pass
            # 같은 열·행의 칸이 숫자인데 곧은 세로 막대뿐이면 1이다(가는 막대 하나는 어떤 엔진도 글자로 읽지 않는다)
            if all(h >= 2.2 * w for _, _, w, h in parts) and max(h for *_, h in parts) < 1.3 * min(h for *_, h in parts):
                mates = [f.text for cj, d in enumerate(T_["cells"]) if cj != ci and (abs(d[0] - c[0]) < 4 or abs(d[1] - c[1]) < 4)
                         for f in inside[cj] if sc(f) >= 0.6]
                if any(re.fullmatch(r"[\d.,%\- ]+", t) for t in mates):
                    cands = {"1" * len(parts): 95.0}
            if old is not None and old.text:
                cands.setdefault(old.text, old.conf)
            nf, best = None, None
            for t, conf in cands.items():
                if conf < 50 and (old is None or t != old.text):
                    continue
                f = LineFit(t, t.split(), soft, x0, y0)
                f.amp_free = False
                for fc in kin or [default_face(faces, None)]:
                    if fc is None or not all(fc.supports(ch) for ch in t if not ch.isspace()):
                        continue
                    r = f.fine(fc)
                    if r is None:
                        continue
                    # 같은 표의 글자 크기와 크게 다르면 덜 믿는다
                    off = abs(math.log(r["size"] / size)) if size else 0.0
                    v_ = r["score"] - 0.35 * max(0.0, off - 0.08) + 0.0012 * (min(conf, 95.0) - 60)
                    if best is None or v_ > best[0]:
                        best, nf = (v_, r, conf), f
            if best is None or best[1]["score"] < 0.5 or old is not None and nf.text == old.text and best[1]["score"] < sc(old) + 0.03:
                continue
            nf.result, nf.conf = best[1], max(best[2], 60.0)
            cell_lb = labels[y0 - 2:y1 + 2, x0 - 2:x1 + 2]
            bg = int(np.bincount(labels[int(c[1]) + 4:int(c[3]) - 3, int(c[0]) + 4:int(c[2]) - 3].ravel()).argmax())
            lbs = np.bincount(labels[y0:y1, x0:x1][mask], minlength=len(pal_bgr) + 1)
            lum = float(np.percentile(gray[y0:y1, x0:x1][mask], 15))
            if old is not None:
                il = old.ink_label
            elif good:
                il = max(set(f.ink_label for f in good), key=[f.ink_label for f in good].count)
            else:
                il = 1 + min(range(len(pal_l)), key=lambda k: abs(pal_l[k] - lum) - 0.01 * float(lbs[k + 1]))
            nf.ids, nf.bg, nf.ink_label, nf.mask = np.zeros(0, np.int64), bg, il, mask
            nf.ocr_img, nf.spans, nf.second, nf.ctx, nf.pre_ctx = soft, [], None, [], []
            nf.runner_up, nf.cell_box = [], (int(c[0]) + 4, int(c[1]) + 4, int(c[2]) - 3, int(c[3]) - 3)
            log(f"    칸 다시 읽기: {[f.text for f in fs]} → {nf.text!r} (일치 {best[1]['score']:.2f}, 확신 {best[2]:.0f})")
            new.append(nf)
            drop |= {id(f) for f in fs}
            n_fix += 1
    stats["cells_read"] = n_fix
    return new, drop, n_fix


def second_read(fits, stats, pre=None):
    """둘째 엔진(한국어 PP-OCRv5)으로 줄을 다시 읽어, 첫 읽기(ML Kit)와 다른 글자만 골라 고친다.
    둘은 잘하는 것이 다르다: 둘째는 글자(옳/옮, 량/랑, 렴/렵)를, 첫째는 띄어쓰기·동그라미 숫자·끝 마침표를 더 잘 읽는다.
    그래서 줄을 통째로 바꾸지 않고, 다른 자리만 바꿔 같은 글꼴로 그려 봐서 원본과 겹침이 나빠지지 않을 때만 받아들인다.
    글자로 읽히지 않은 줄에는 f.second로 남겨 rescue가 후보로 쓴다."""
    for f in fits:
        f.second = None
    if LINE_READER is None:
        return
    t0, c0 = time.time(), _spent()
    try:
        import korean_lm
        L = korean_lm.lexicon()
    except Exception:
        L = None

    def sc(f):
        return f.result["score"] if getattr(f, "result", None) else -1.0
    hs = [f.H for f in fits if sc(f) >= 0.85]
    hmax = 2.5 * max(hs) if hs else 1e9
    todo = [f for f in fits if (f.text or len(f.ids) >= 2) and f.H <= hmax]
    # 시간이 모자랄 때를 대비해 한글 줄, 그 가운데서도 덜 미더운 줄부터
    todo.sort(key=lambda f: (bool(f.text) and not any(_is_hangul(c) for c in f.text), f.conf))
    use = defaultdict(float)
    for f in fits:
        if sc(f) >= 0.85:
            use[f.result["face"]] += len(f.text)
    doc = [fc for fc, _ in sorted(use.items(), key=lambda kv: -kv[1])[:4]]
    n = n_fix = 0
    for f in todo:
        if _spent() - c0 > budget(SECOND_BUDGET, len(todo)):
            stats["second_cut"] = True
            break
        try:
            v = pre.read(f) if pre is not None else LINE_READER.read(getattr(f, "ocr_img", f.soft))
        except Exception as e:
            log(f"    ! 둘째 읽기 실패({type(e).__name__}: {str(e)[:80]})")
            break
        n += 1
        if v["conf"] >= 60 and v["words"]:
            # 둘째 엔진은 °를 모른다: 숫자 뒤의 'C는 도(°C)다(실험 보고서 표의 20 'C, 1054)
            w_ = v["words"]
            v["words"] = [re.sub(r"^['’`]C", "°C", w) if k and w_[k - 1][-1:].isdigit() else re.sub(r"(?<=\d)['’`]C", "°C", w) for k, w in enumerate(w_)]
            f.second = v
            if f.text and f.result:
                n_fix += _merge_second(f, v, L, doc[:3])
    # 첫 읽기가 못 읽은 줄: 둘째 읽기를 문서에서 확인된 글꼴로 그려 보고 맞으면 바로 쓴다(①ㄱ 같은 짧은 선지 등)
    options = _option_page(fits)
    n_new = 0
    for f in todo:
        if f.second is None or sc(f) >= 0.6 or f.second["conf"] < 70:
            continue
        keep, best = list(f.words), None
        for w in _second_variants(f, options):
            text = " ".join(w["words"])
            if sum(ch.isalnum() for ch in text) < 2:
                continue
            f.set_words(w["words"])
            for fc in doc:
                r = f.fine(fc) if all(fc.supports(ch) for ch in text if ch != " ") else None
                if r and (best is None or r["score"] > best[0]["score"]):
                    best = (r, w)
        if best and best[0]["score"] >= max(0.62, sc(f) + 0.05):
            f.set_words(best[1]["words"])
            f.result, f.conf = best[0], best[1]["conf"]
            f.option_line = bool(options and _OPTION.match("".join(f.second["words"])))
            n_new += 1
        else:
            f.set_words(keep)
    n_fix += n_new
    stats["second_lines"], stats["second_fixed"], stats["second_sec"] = n, n_fix, round(time.time() - t0, 2)
    log(f"    둘째 읽기: {n}줄 → {n_fix}곳 고침 ({stats['second_sec']}s)")


def _merge_second(f, v, L, doc=(), tol=0.004):
    """첫 읽기 f와 둘째 읽기 v가 다른 곳을 하나씩: 글자 바꾸기, 그다음 띄어쓰기. 고친 곳 수를 돌려준다."""
    import difflib

    def try_text(text, need, resize=False, faces=()):
        """text로 그려 봐서 겹침이 need 이상 좋아지면(음수면 그만큼까지 나빠져도) 받아들인다."""
        keep, r = list(f.words), f.result
        if not all(r["face"].supports(ch) for ch in text if not ch.isspace()):
            return False
        f.set_words(text.split())
        rr = f.fine(r["face"]) if resize else f.refit(r["face"], r["s"], r["d"])
        for fc in faces:   # 잘못 읽은 글에 맞춰 고른 글꼴일 수 있다 → 문서의 다른 줄에서 확인된 글꼴로도
            if fc is not r["face"] and all(fc.supports(ch) for ch in text if not ch.isspace()):
                r3 = f.fine(fc)
                if r3 is not None and (rr is None or r3["score"] > rr["score"]):
                    rr = r3
        if rr is not None and rr["score"] - r["score"] >= need:
            f.result = rr
            return True
        f.set_words(keep)
        return False

    def known(text, a, b):
        """[a, b)에 걸친 낱말이 모두 아는 낱말인가. 볼 낱말이 없으면 None"""
        import korean_lm
        ws = [w for x, y, w in korean_lm.words_of(text) if x < b and y > a and len(w) >= 2]
        return all(L.known(w) for w in ws) if ws else None

    def hangul(s):
        return any(_is_hangul(c) for c in s)

    b_, pr = "".join(c[0] for c in v["chars"]), v["probs"]
    b_sp, k = set(), 0   # 둘째 읽기에서 띄어쓴 자리(앞에 온 글자 수)
    for w in v["words"][:-1]:
        k += len(w)
        b_sp.add(k)
    n = 0
    a_ = f.text.replace(" ", "")
    ops = difflib.SequenceMatcher(None, a_, b_, autojunk=False).get_opcodes()
    diff = [o for o in ops if o[0] != "equal"]
    if sum(max(o[2] - o[1], o[4] - o[3]) for o in diff) > max(3, 0.4 * len(a_)):
        return 0   # 절반 가까이 다르면 자리 맞추기를 믿을 수 없다(통째 후보는 rescue가 본다)
    # 0) 다른 곳을 한꺼번에 고친 줄. 여러 곳이 틀린 줄은 하나씩 고치면 나머지 때문에 자리가 안 맞아 모두 거절된다
    a_sp, k = set(), 0
    for w in f.text.split()[:-1]:
        k += len(w)
        a_sp.add(k)
    out = []   # (글자, 앞에서 띄우나)
    for tag, i1, i2, j1, j2 in ops:
        old, new = a_[i1:i2], b_[j1:j2]
        if tag == "equal":
            for q, ch in enumerate(old):
                sa, sb = i1 + q in a_sp, j1 + q in b_sp
                pair = i1 + q > 0 and _is_hangul(a_[i1 + q - 1]) and _is_hangul(ch)
                out.append((ch, sb if pair and q > 0 else sa or sb))
        elif not any(c in _CIRC for c in old + new) and (
                tag == "replace" and max(len(old), len(new)) <= 4 or tag == "delete" and all(_is_hangul(c) for c in old)
                or tag == "insert" and hangul(new)):
            out += [(ch, j1 + q in b_sp or q == 0 and i1 in a_sp) for q, ch in enumerate(new)]
        else:
            out += [(ch, i1 + q in a_sp) for q, ch in enumerate(old)]
    whole = "".join((" " if sp and q else "") + ch for q, (ch, sp) in enumerate(out))
    if whole != f.text and hangul(whole) and try_text(whole, 0.003, resize=True, faces=doc if f.result["score"] < 0.85 else ()):
        return max(1, len(diff))
    # 1) 빠진 띄어쓰기: 둘 다 같게 읽은 글자 사이에서 둘째만 띄어 쓴 곳
    for tag, i1, i2, j1, j2 in ops:
        if tag != "equal":
            continue
        for q in range(0, i2 - i1):
            i, j = i1 + q, j1 + q
            if j not in b_sp or i == 0 or not (_is_hangul(a_[i - 1]) or _is_hangul(a_[i])):
                continue
            pos = [k for k, ch in enumerate(f.text) if ch != " "]
            if f.text[pos[i] - 1] != " ":
                n += try_text(f.text[:pos[i]] + " " + f.text[pos[i]:], 0.0, resize=True)
    # 2) 다른 글자(뒤에서부터: 앞자리 번호가 밀리지 않게)
    for tag, i1, i2, j1, j2 in reversed(diff):
        old, new = a_[i1:i2], b_[j1:j2]
        if max(len(old), len(new)) > 4 or any(c in _CIRC for c in old + new):
            continue
        pos = [k for k, ch in enumerate(f.text) if ch != " "]
        if tag == "insert":   # 첫 읽기가 빠뜨린 한글
            if not hangul(new) or i1 == 0 or i1 >= len(pos):
                continue
            p0 = p1 = pos[i1]
        else:
            if tag == "delete" and not all(_is_hangul(c) for c in old):
                continue   # 둘째는 끝 마침표 같은 작은 기호를 잘 빠뜨린다
            p0, p1 = pos[i1], pos[i2 - 1] + 1
        seg = f.text[p0:p1]
        if len(old) == len(new):   # 띄어쓰기는 첫 읽기 그대로
            it = iter(new)
            seg2 = "".join(ch if ch == " " else next(it) for ch in seg)
        else:
            seg2 = new
        text = f.text[:p0] + seg2 + f.text[p1:]
        need = 0.004
        if tag == "replace" and len(old) == len(new) and all(_is_hangul(c) for c in old + new) and min(pr[j1:j2]) >= 0.8:
            k0 = k1 = None
            if L is not None:
                k0, k1 = known(f.text, p0, p1), known(text, p0, p0 + len(seg2))
            if k0 and k1 is False:   # 아는 낱말을 모르는 낱말로 바꾸려면 잉크가 뚜렷이 더 맞아야 한다
                need = 0.01
            elif k1 or min(pr[j1:j2]) >= 0.95:
                need = -tol
            else:
                need = 0.0
        elif tag == "replace" and len(old) == len(new) and all(_is_hangul(c) for c in old + new) and L is not None \
                and known(text, p0, p0 + len(seg2)):
            need = 0.0
        n += try_text(text, need, resize=len(old) != len(new))
    # 3) 잘못 든 띄어쓰기(보 존형): 글자가 같아진 줄에서, 둘째는 붙여 쓴 곳을 붙여 본다
    if f.text.replace(" ", "") == b_ and hangul(b_):
        for k in range(len(b_) - 1, 0, -1):
            pos = [q for q, ch in enumerate(f.text) if ch != " "]
            if k not in b_sp and k - 1 not in getattr(f, "sp_sure", ()) and _is_hangul(b_[k - 1]) and _is_hangul(b_[k]) and pos[k] - pos[k - 1] > 1:
                n += try_text(f.text[:pos[k - 1] + 1] + f.text[pos[k]:], 0.0, resize=True)
    return n


_OPTION = re.compile(r"^([①②③④⑤])([7Lㄱㄴㄷㄹ](?:,[7Lㄱㄴㄷㄹ])*)$")


def _option_page(fits):
    """보기 고르기 선지(①ㄱ, ②ㄴ, ③ㄱ,ㄴ …)가 모인 쪽인가"""
    ms = [_OPTION.match("".join(f.second["words"])) for f in fits if getattr(f, "second", None)]
    ms = [m for m in ms if m]
    return len(ms) >= 3 and any(c in m.group(2) for m in ms for c in "ㄴㄷㄹ")


def _second_variants(f, options):
    """둘째 읽기를 rescue의 후보로. 보기 고르기 선지(①ㄱ, ③ㄱ,ㄴ)는 ㄱ을 7로, ㄴ을 L로 읽곤 한다 → 그런 줄이 모인 쪽에서만 고친 후보도."""
    v = f.second
    if not v:
        return []
    m = _OPTION.match("".join(v["words"]))
    if m and options:
        mark = m.group(2).replace("7", "ㄱ").replace("L", "ㄴ").split(",")
        ws = [m.group(1)] + [c + "," for c in mark[:-1]] + mark[-1:]
        return [dict(v, words=ws, chars=[], conf=v["conf"] + 1)]
    return [v]


def rescue(fits, faces, lang, stats, good=0.93):
    """첫 OCR이 미덥지 않은 줄을 바로잡는다. OCR은 후보를 내는 역할만 하고, 채택은 '그려 본 것과 원본의 겹침'이 결정한다.
      1) 줄을 다른 설정으로 다시 읽어, 읽은 결과들을 하나씩 그려 보고 가장 잘 겹치는 것을 고른다(글꼴은 문서에서 확인된 것부터)
      2) 그래도 안 맞는 구간은 다른 OCR 결과의 같은 자리 글자들로 바꿔 끼워 본다
      3) 마지막으로 안 맞는 글자 칸에 폭이 비슷한 다른 글자를 대입해 본다"""
    t0, c0 = time.time(), _spent()

    def sc(f):
        return f.result["score"] if getattr(f, "result", None) else -1.0

    hs = [f.H for f in fits if sc(f) >= 0.85]
    hmax = 2.5 * max(hs) if hs else 1e9  # 글자로 확인된 줄보다 훨씬 큰 덩어리는 그림일 가능성이 높다 → 다시 읽지 않는다
    weak = {id(f): bool(f.weak_cells(f.result)) for f in fits if sc(f) >= 0.78}
    todo = [f for f in fits if (sc(f) < good or f.conf < 60 or weak.get(id(f))) and (f.text or (len(f.ids) >= 2 and f.H <= hmax))]

    def settled(f):
        """더 볼 것 없는 줄: 두 엔진이 똑같이 읽었거나, 이미 잘 겹친다. 25쪽에서 재 보니 이런 줄은 다시 읽어도 거의 그대로였고
        (두 엔진이 같은 162줄에서 3줄, 0.9가 넘는 88줄에서 0줄) 바뀐 것은 오히려 틀렸다(forager → fora레er) (1054)"""
        v = getattr(f, "second", None)
        if not v or not f.text:
            return False
        return sc(f) >= 0.9 or (sc(f) >= 0.6 and "".join(v["words"]).replace(" ", "") == f.text.replace(" ", ""))
    stats["reread_settled"] = sum(map(settled, todo))
    todo = [f for f in todo if not settled(f)]
    # 시간 안에 끝내지 못할 수 있으니, 이미 글자로 거의 맞는 줄(고치면 바로 채택될 줄)부터
    todo = sorted(todo, key=lambda f: -(sc(f) + (0.2 if f.text else 0)))[:40]
    stats.update(reread_lines=len(todo), reread_changed=0, chars_fixed=0)
    if not todo:
        return
    use = defaultdict(float)
    for f in fits:
        if sc(f) >= good:
            use[f.result["face"]] += len(f.text)
    doc = [fc for fc, _ in sorted(use.items(), key=lambda kv: -kv[1])[:8]]
    try:
        variants = ocr_variants([getattr(f, "ocr_img", f.soft) for f in todo], lang)
    except Exception as e:
        log(f"    ! 다시 읽기 실패({type(e).__name__})")
        return
    options = _option_page(fits)
    for k_, (f, vs) in enumerate(zip(todo, variants)):
        vs = list(vs) + (_second_variants(f, options) if getattr(f, "second", None) else [])
        progress(0.62 + 0.18 * k_ / max(1, len(todo)), "다시 읽기")
        if _spent() - c0 > REREAD_BUDGET:  # 느린 기기에서 끝없이 붙들지 않게: 남은 줄은 첫 결과대로
            stats["reread_cut"] = True
            break
        cur, text0 = getattr(f, "result", None), f.text
        best = (sc(f), list(f.words), cur, f.conf)
        seen, cands = {f.text}, []
        for v in sorted(vs, key=lambda v: -v["conf"]):
            text = " ".join(v["words"])
            if text and text not in seen and any(ch.isalnum() for ch in text):
                seen.add(text)
                cands.append(v)
        scans = 0
        for v in cands:
            f.set_words(v["words"])
            need = scripts_of(f.text)
            ok = [fc for fc in faces if face_ok(fc, need, f.text)]
            short = [fc for fc in dict.fromkeys(([cur["face"]] if cur else []) + doc) if face_ok(fc, need, f.text)]
            rs = [r for r in (f.fine(fc) for fc in short) if r]
            if max((r["score"] for r in rs), default=-1) < 0.85 and scans < 2:  # 이미 쓰인 글꼴로는 설명이 안 됨 → 전체 글꼴과 비교
                scans += 1
                pool = prune_regional(ok, need)
                tree = font_tree(faces, "hangul" if "hangul" in need else "latin") if FONT_TREE and len(pool) > 40 else None
                if tree is not None:   # 글꼴 나무로(하나씩 모두 견주는 것의 절반)
                    rank = [(s_, fc) for s_, fc in tree_scan(f, faces, tree, set(pool), lambda s, fc: s)[0][:6]]
                else:
                    rank = sorted(((f.coarse(fc), fc) for fc in pool), key=lambda t: -t[0])[:6]
                rs += [r for r in (f.fine(fc) for s_, fc in rank if s_ > 0) if r]
            if not rs:
                continue
            top = max(rs, key=lambda r: _adj(r["score"], r["face"], need))
            if (f.nsp or f.lang) and top["score"] < 0.95 and fix_spaces(f, top["face"]):
                top = f.fine(top["face"]) or top
            sib = [fc for fc in ok if fc.family == top["face"].family and fc.italic == top["face"].italic and fc is not top["face"]]
            rs = [top] + [r for r in (f.fine(fc) for fc in sib) if r]
            top = max(rs, key=lambda r: _adj(r["score"], r["face"], need))
            if top["score"] > best[0] + 0.01:
                best = (top["score"], list(f.words), top, v["conf"])
                f.runner_up = sorted(((r["score"], r["face"].label) for r in rs), reverse=True)[:4]
        f.set_words(best[1])
        f.result, f.conf = best[2], best[3]
        if f.result and f.result["score"] >= 0.78:
            splice(f, vs)
            stats["chars_fixed"] += glyph_fix(f)
        if f.text != text0:
            stats["reread_changed"] += 1
    stats["reread_sec"] = round(time.time() - t0, 2)


CONTEXT_CHECK = True  # 낱말 사전으로 문맥 검사(모르는 낱말을 닮은 글자로 고쳐 보고, 그려 겹쳐 본 뒤 바꾼다)


def context_fix(fits, stats, low_res=False):
    """글자 줄마다 한글 어절을 사전에 비춰 보고, 모르는 낱말은 닮은 글자 하나를 바꾼 후보 가운데
    (1) 아는 낱말이면서 (2) 그 글꼴로 그려 원본과 겹쳐 봤을 때 원래 읽기만큼(거의) 맞는 것으로 바꾼다.
    고친 것·못 고친 것은 f.ctx에 [(시작, 끝, 원래, 바꾼 것 또는 None, 후보들)]로 남긴다."""
    if not CONTEXT_CHECK:
        return
    try:
        import korean_lm
        L = korean_lm.lexicon()
    except Exception as e:
        log(f"    ! 문맥 검사를 건너뜀({type(e).__name__}: {e})")
        return
    t0 = time.time()
    tol = 0.008 if low_res else 0.004
    n_fix = n_unk = 0
    from collections import Counter
    # 띄어쓰기부터(대양혹 점의 → 대양 혹점의): 낱말 경계가 바로 서야 아래 낱말 고치기가 제 낱말을 본다
    n_lat0, n_sp0 = _latin_and_spacing_fix(fits, L, tol)
    # 문서 안에서 여러 번 나온 낱말(같은 낱말이 다른 줄에서는 바르게 읽혔을 수 있다)
    doc = Counter(w for f in fits if getattr(f, "result", None) is not None for _, _, w in korean_lm.words_of(f.text))
    for f in fits:
        r = getattr(f, "result", None)
        f.ctx = list(getattr(f, "pre_ctx", []))   # 글꼴 맞추기 전에 고친 선지 번호(_marker_run_fix(refit=False))
        if r is None or not any(_is_hangul(c) for c in f.text):
            continue
        for a, b, w in korean_lm.words_of(f.text):
            if len(w) < 2:
                continue
            # 아는 낱말이라도 아는 체언 둘을 붙여야만 풀리면(해량과 = 해+량, 란소와 = 란+소) 약하게 안다:
            # 사전에 그대로 있고 실제로 쓰이는(빈도표·학교 용어) 낱말 후보만(해령과, 탄소와), 잉크가 나빠지지 않을 때만 바꾼다
            # (일벌이다 → 일발이다 같은 것은 막는다)
            weak = L.known(w)
            if weak and (L.solid(w) or w in doc and doc[w] > 1):
                continue
            # 문서의 다른 곳에 나온 후보를 앞으로
            cands = sorted(L.candidates(w), key=lambda t: -(t[0] + 2.0 * min(3, doc.get(t[1], 0))))[:10]
            if weak:
                cands = [t for t in cands if L.solid(t[1]) and L.backed(t[1])][:5]
                if not cands:
                    continue
            best, tried = None, []
            text0 = f.text
            for lm, c, i in cands:
                t2 = text0[:a] + c + text0[b:]
                f.set_words(t2.split(" "))
                rr = f.refit(r["face"], r["s"], r["d"])
                if rr is None:
                    continue
                dv = rr["score"] - r["score"]
                tried.append((round(dv, 4), c))
                if dv >= (0.0 if weak else -tol) and (best is None or lm + 40 * dv > best[0]):
                    best = (lm + 40 * dv, c, rr, t2)
            if best is not None:
                f.set_words(best[3].split(" "))
                f.result = r = best[2]
                f.ctx.append((a, b, w, best[1], [c for _, c in sorted(tried, reverse=True)[:3]]))
                n_fix += 1
            elif weak:
                f.set_words(text0.split(" "))
                continue
            else:
                f.set_words(text0.split(" "))
                f.ctx.append((a, b, w, None, [c for _, c in sorted(tried, reverse=True)[:3]]))
                n_unk += 1
    n_fix += _marker_fix(fits, tol)
    n_fix += _rival_fix(fits, L, tol, doc)
    n_lat, n_sp = _latin_and_spacing_fix(fits, L, tol)
    n_lat, n_sp = n_lat + n_lat0, n_sp + n_sp0
    stats["context_fixed"], stats["context_unknown"] = n_fix, n_unk
    stats["context_latin"], stats["context_spacing"] = n_lat, n_sp
    stats["context_sec"] = round(time.time() - t0, 2)
    if n_fix or n_unk or n_lat or n_sp:
        log(f"    문맥 검사: 낱말 {n_fix}개 고침, 확인이 필요한 낱말 {n_unk}개, 로마자 {n_lat}개, 띄어쓰기 {n_sp}곳 ({stats['context_sec']}s)")


_CIRC = "①②③④⑤⑥⑦⑧⑨⑩"
_CIRC_LIKE = set("0Oo@©®◎QD")
_JAMO_MARK = re.compile(r"^(그|L|ㄱ|ㄴ|ㄷ|ㄹ|C|c|드|느|르|니|디|z)\.(.*)$")   # 숫자(2. 7.)는 문항 번호가 훨씬 흔해 뺀다


def _keep_score(rr, r):
    """글머리만 바꾼 줄: 글꼴에 ①·ㄱ 같은 글자가 없거나 모양이 달라 점수가 떨어져도, 나머지 글자는 그대로라
    줄을 '글자로 확정'에서 빼면 안 된다 → 점수는 원래 것 이상으로."""
    if rr is not None and r is not None and rr["score"] < r["score"]:
        rr = dict(rr, score=r["score"])
    return rr


def _marker_fix(fits, tol):
    """줄 맨 앞 글머리의 오독. 보기 글머리(ㄱ. → 그.·L.·니., 그.A와처럼 뒤에 붙은 것도)는 줄지은 것끼리 ㄱㄴㄷ 차례로,
    홀로 있는 것은 후보를 같은 글꼴로 그려 잉크가 뚜렷이 더 맞을 때만. 동그라미 숫자는 줄 순서로(_marker_run_fix)."""
    n = _jamo_run_fix(fits)
    for f in fits:
        r = getattr(f, "result", None)
        if r is None or not f.text.strip():
            continue
        if not hasattr(f, "ctx"):
            f.ctx = []
        toks = f.text.split(" ")
        tok, rest = toks[0], toks[1:]
        m = _JAMO_MARK.match(tok)
        if not m or not (rest or m.group(2)) or m.group(1) in _JAMO_SEQ:
            continue
        tail = [m.group(2)] if m.group(2) else []
        text0, best = f.text, None
        for c in _JAMO_SEQ:
            t2 = " ".join([c + "."] + tail + rest)
            f.set_words(t2.split(" "))
            rr = f.refit(r["face"], r["s"], r["d"])
            if rr is not None and (best is None or rr["score"] > best[0]["score"]):
                best = (rr, t2, c)
        if best is not None and best[0]["score"] - r["score"] > 0.001:
            f.set_words(best[1].split(" "))
            f.result = _keep_score(best[0], r)
            f.ctx.append((0, 2 + (1 if tail else 0), tok[:len(m.group(1)) + 1], best[2] + "." + (" " if tail else ""), []))
            n += 1
        else:
            f.set_words(text0.split(" "))
    return n + _marker_run_fix(fits)


_JAMO_SEQ = "ㄱㄴㄷㄹㅁ"


def _line_chains(live):
    """같은 왼쪽 끝·0.5~2.2줄 높이 간격으로 위아래 이어진 줄들의 사슬(위에서 아래로)."""
    prev = {}
    for f in live:
        best = None
        for g in live:
            h = max(f.H, g.H)
            dy = f.y0 - g.y0
            if g is not f and abs(f.x0 - g.x0) < 0.6 * h and 0.5 * h < dy <= 2.2 * h and abs(f.H - g.H) < 0.35 * h:
                if best is None or dy < f.y0 - best.y0:
                    best = g
        if best is not None:
            prev[id(f)] = best
    nxt = {}
    for x in live:
        if id(x) in prev:
            nxt.setdefault(id(prev[id(x)]), x)
    out = []
    for f in live:
        if id(f) in prev:
            continue
        chain, g = [f], f
        while id(g) in nxt and len(chain) < 16:
            g = nxt[id(g)]
            chain.append(g)
        out.append(chain)
    return out


def _seq_base(known, n_items, n_max):
    """[(줄 차례, 번호)]에서 가장 많이 맞는 '번호 - 차례'를 골라 첫 줄 번호를 정한다. 못 정하면 None."""
    if not known:
        return 1
    from collections import Counter
    cnt = Counter(v - i for i, v in known)
    (off, c), = cnt.most_common(1)
    if c * 2 < len(known) or (len(known) >= 2 and c < 2):
        return None
    base = off
    if base < 1 or base + n_items - 1 > n_max:
        return None
    return base


def _jamo_run_fix(fits, refit=True):
    """<보기>의 ㄱ. ㄴ. ㄷ.처럼 같은 왼쪽 끝에 줄지은 글머리를 차례로 맞춘다(그. L. ㄷ. → ㄱ. ㄴ. ㄷ., 니. → ㄴ.).
    제대로 읽힌 자모 글머리가 하나 이상 있을 때만."""
    live = [f for f in fits if (getattr(f, "result", None) is not None or not refit) and f.text.strip()]

    def mark(f):
        tok = f.text.split(" ")[0]
        m = _JAMO_MARK.match(tok)
        if not m or not (m.group(2) or len(f.text.split(" ")) > 1):
            return None
        return m
    n = 0
    for chain in _line_chains(live):
        for x, y in zip(chain, chain[1:]):   # 바로 아래 줄이 'ㄴ.'인 '7.'은 문항 번호가 아니라 'ㄱ.'
            m7 = re.match(r"^7\.(.*)$", x.text.split(" ")[0])
            if m7 and y.text.startswith("ㄴ."):
                r, text0 = getattr(x, "result", None), x.text
                x.set_words(["ㄱ."] + ([m7.group(1)] if m7.group(1) else []) + x.text.split(" ")[1:])
                rr = x.refit(r["face"], r["s"], r["d"]) if refit else None
                if refit and rr is None:
                    x.set_words(text0.split(" "))
                    continue
                if refit:
                    x.result = _keep_score(rr, r)
                if not hasattr(x, "ctx"):
                    x.ctx = []
                x.ctx.append((0, 2, "7.", "ㄱ.", []))
                n += 1
        ms = [mark(x) for x in chain]
        i = 0
        while i < len(chain):
            if ms[i] is None:
                i += 1
                continue
            j = i
            while j + 1 < len(chain) and ms[j + 1] is not None:
                j += 1
            sub, sm = chain[i:j + 1], ms[i:j + 1]
            i = j + 1
            known = [(k, _JAMO_SEQ.index(m.group(1)) + 1) for k, m in enumerate(sm) if m.group(1) in _JAMO_SEQ]
            if len(sub) < 2 or not known:
                continue
            base = _seq_base(known, len(sub), len(_JAMO_SEQ))
            if base is None:
                continue
            for k, (x, m) in enumerate(zip(sub, sm)):
                c = _JAMO_SEQ[base + k - 1]
                tail = m.group(2)
                if m.group(1) == c and not tail:
                    continue
                toks = x.text.split(" ")
                t2 = [c + "."] + ([tail] if tail else []) + toks[1:]
                r = getattr(x, "result", None)
                text0 = x.text
                x.set_words(t2)
                if refit:
                    rr = x.refit(r["face"], r["s"], r["d"])
                    if rr is None:
                        x.set_words(text0.split(" "))
                        continue
                    x.result = _keep_score(rr, r)
                if not hasattr(x, "ctx"):
                    x.ctx = []
                x.ctx.append((0, 2 + (1 if tail else 0), toks[0][:len(m.group(1)) + 1], c + "." + (" " if tail else ""), []))
                n += 1
    return n


def _lead_sim(a, b):
    """두 줄의 맨 앞 한 글자 칸(줄 높이만큼)의 잉크 모양이 얼마나 닮았나(-1..1). 좌우로 조금 밀어 가며 가장 잘 맞는 값."""
    def head(f):
        h = f.H
        w = min(f.W, int(round(1.4 * h)))
        z = f.soft[:, :w]
        cols = np.nonzero(z.sum(0) > 0.05 * h)[0]
        if not len(cols):
            return None
        x0 = int(cols[0])
        z = f.soft[:, x0:x0 + h]
        if z.shape[1] < h:
            z = np.pad(z, ((0, 0), (0, h - z.shape[1])))
        z = cv2.resize(z, (24, 24), interpolation=cv2.INTER_AREA)
        z = z - z.mean()
        n = float(np.sqrt((z * z).sum()))
        return z / n if n > 1e-6 else None
    p, q = head(a), head(b)
    if p is None or q is None:
        return -1.0
    best = -1.0
    for dx in (-2, -1, 0, 1, 2):
        for dy in (-1, 0, 1):
            best = max(best, float((np.roll(np.roll(p, dx, 1), dy, 0) * q).sum()))
    return best


def _lead_round(f):
    """줄 맨 앞 글자가 동그라미 숫자(①)처럼 생겼나: 거의 정사각형, 줄 높이에 가깝고, 원 안에 숫자 획이 조금 있다
    (숫자 0은 좁고 길다, 글머리 ○는 속이 비고 ●는 꽉 찼다). 가는 원은 조각나므로 덩어리가 아니라 '빈 세로줄'로 글자를 가른다."""
    h = f.H
    z = f.soft[:, :min(f.W, int(round(1.8 * h)))]
    m = float(z.max()) if z.size else 0.0
    if m <= 0:
        return False
    zb = z > 0.25 * m
    cols = zb.any(0)
    xs = np.nonzero(cols)[0]
    if not len(xs):
        return False
    x0 = x1 = int(xs[0])
    gap = max(2, int(round(0.08 * h)))
    while x1 + 1 < len(cols):
        if cols[x1 + 1]:
            x1 += 1
            continue
        k = x1 + 1
        while k < len(cols) and not cols[k]:
            k += 1
        if k - (x1 + 1) >= gap or k >= len(cols):
            break
        x1 = k
    g = zb[:, x0:x1 + 1]
    ys = np.nonzero(g.any(1))[0]
    bw, bh = x1 - x0 + 1, int(ys[-1] - ys[0] + 1)
    if not (bh >= 0.55 * h and 0.78 <= bw / bh <= 1.3):
        return False
    y0 = int(ys[0])
    core = g[y0 + bh // 4:y0 + bh - bh // 4, bw // 4:bw - bw // 4]
    fill = float(core.mean()) if core.size else 0.0
    # 테두리(원)가 있어야 한다: 덩어리 둘레 띠에 잉크가 고루
    ring = np.concatenate([g[y0:y0 + max(1, bh // 6)].any(0), g[y0 + bh - max(1, bh // 6):y0 + bh].any(0)])
    return 0.05 <= fill <= 0.6 and float(ring.mean()) >= 0.5


def _enclosed(ch):
    """동그라미·괄호 친 글자(①②, ㉠㉡, ⓐ, ⑴ 따위)."""
    o = ord(ch)
    return 0x2460 <= o <= 0x24FF or 0x3200 <= o <= 0x32FF or 0x2776 <= o <= 0x2793


_LEAD_SIM_MIN = 0.45   # 동그라미 숫자끼리 0.5~0.95, 한글 첫 글자끼리·동그라미와 한글은 0.35 아래(시험지·영어 예시)


RINGED = []        # 이 쪽에서 따로 읽은 색 번호 ①②③의 자리 (왼쪽, 위, 아래)


def _marker_run_fix(fits, refit=True):
    """선지처럼 같은 왼쪽 끝·같은 간격으로 줄지어 선 줄들의 맨 앞 동그라미 숫자를 차례로 맞춘다
    (① → 0·@·00-2초처럼 붙어 읽힘·아예 빠짐 → ①②③④⑤). 맨 앞이 동그라미 숫자 모양(_lead_round)이고 서로 닮은(_lead_sim) 줄이
    셋 이상 이어지거나, 둘이라도 OCR이 글머리로 읽은 것이 있을 때만. 제대로 읽힌 번호들이 첫 줄 번호를 정한다.
    글꼴에 ①이 없거나 모양이 달라 잉크 비교로는 번호를 못 고른다(③이 ⑩으로)."""
    live = [f for f in fits if (getattr(f, "result", None) is not None or not refit) and f.text.strip()]

    def mark(f):
        """(번호, 고쳐야 하나) 또는 None. 번호 0은 모름."""
        toks = f.text.split(" ")
        tok = toks[0]
        nxt = toks[1][:1] if len(toks) > 1 else ""
        body = bool(nxt) and (_is_hangul(nxt) or nxt.isdigit() or nxt in "(<[")
        if len(tok) == 1 and tok in _CIRC:
            return _CIRC.index(tok) + 1, False
        if len(tok) == 1 and tok in _CIRC_LIKE and body:
            return 0, True
        if len(tok) == 1 and tok in "123456789" and body and _is_hangul(nxt):
            return int(tok), True      # ② → 2
        if len(tok) > 1 and tok[0] in _CIRC_LIKE and (tok[1] in "(<[" or _is_hangul(tok[1]) or tok[1].isdigit()):
            return 0, True             # @(가) 보존형, 0엽록체에서, 00-2초: 동그라미가 뒤 글자에 붙어 읽힘
        if len(tok) > 1 and tok[0] in _CIRC and not tok[1].isspace():
            return _CIRC.index(tok[0]) + 1, True   # ①엽록체: 번호는 맞고 띄어쓰기만
        if tok and _enclosed(tok[0]) and tok[0] not in _CIRC and (len(tok) == 1 and body or len(tok) > 1 and _is_hangul(tok[1])):
            return 0, True             # ㉦ 춤의, ⓒ: 다른 동그라미 글자로 읽힘
        return None
    n = 0
    for chain in _line_chains(live):
        rd = [_lead_round(x) for x in chain]
        mk = [mark(x) for x in chain]
        # 동그라미 줄들이 이룬 구간(사이에 아닌 줄이 하나쯤 끼어도 — 줄 상자가 원을 잘라 먹은 줄) 하나씩
        rounds = [k for k, v in enumerate(rd) if v]
        regions, cur = [], []
        for k in rounds:
            if cur and k - cur[-1] > 2:
                regions.append(cur)
                cur = []
            cur.append(k)
        if cur:
            regions.append(cur)
        for reg in regions:
            lo, hi = reg[0], reg[-1]
            # 앞뒤로 OCR이 번호를 읽은 줄이 붙어 있으면 넓힌다(② → 2 로 읽혔는데 원이 잘린 줄)
            while lo > 0 and mk[lo - 1] is not None and mk[lo - 1][0]:
                lo -= 1
            while hi + 1 < len(chain) and mk[hi + 1] is not None and mk[hi + 1][0]:
                hi += 1
            sub, sk, sr = chain[lo:hi + 1], mk[lo:hi + 1], rd[lo:hi + 1]
            if sum(sr) < 2 or (len(sub) < 3 and all(m is None for m in sk)):
                continue
            rsub = [x for x, v in zip(sub, sr) if v]
            sims = [float(np.median([_lead_sim(x, y) for y in rsub if y is not x])) if v else 0.0 for x, v in zip(sub, sr)]
            if float(np.median([q for q, v in zip(sims, sr) if v])) < _LEAD_SIM_MIN:
                continue
            known = [(k, m[0]) for k, m in enumerate(sk) if m and m[0]]
            base = _seq_base(known, len(sub), len(_CIRC))
            if base is None:
                continue
            if any(0 < x.x0 - a < 3 * x.H and b0 < x.y0 + x.H / 2 < b1 for x in sub for a, b0, b1 in RINGED):
                continue                                   # 바로 왼쪽에 색 번호 ①②③이 이미 있다: 둘째 줄 '칸 수를 센다.'에 ②를 붙였다(1064)
            for k, (x, m, v) in enumerate(zip(sub, sk, sr)):
                c = _CIRC[base + k - 1]
                if m is None and not known:
                    continue                               # 번호로 읽힌 줄이 하나도 없는데 지어 붙이지 않는다
                if m is not None and not m[1] and m[0] == base + k:
                    continue
                if v:
                    if sims[k] < _LEAD_SIM_MIN:
                        continue
                elif not (m is not None and m[0] == base + k):
                    continue      # 동그라미 모양이 아닌 줄은 OCR이 읽은 번호가 차례와 맞을 때만(2 일벌은 → ② 일벌은)
                r = getattr(x, "result", None)
                toks = x.text.split(" ")
                if m is None:
                    t2 = [c] + toks
                elif len(toks[0]) > 1:
                    t2 = [c, toks[0][1:]] + toks[1:]
                else:
                    t2 = [c] + toks[1:]
                text0 = x.text
                x.set_words(t2)
                if refit:
                    rr = x.refit(r["face"], r["s"], r["d"])
                    if rr is None:
                        x.set_words(text0.split(" "))
                        continue
                    x.result = _keep_score(rr, r)
                if not hasattr(x, "ctx"):
                    x.ctx = []
                if m is None:   # 앞에 글머리를 붙였으니 앞서 고친 자리들은 그만큼 뒤로
                    d_ = len(c) + 1
                    x.ctx = [(e[0] + d_, e[1] + d_) + tuple(e[2:]) for e in x.ctx]
                    x.ctx.append((0, 0, "", c + " ", []))
                else:
                    x.ctx.append((0, 1, toks[0][0], c if len(toks[0]) == 1 else c + " ", []))
                n += 1
    return n


def _rival_fix(fits, L, tol, doc):
    """사전에 있는 낱말이라도 잘못 읽었을 수 있다(태양→대양, 안전→안선, 변화→면화, 지키고→지기고).
    자모 하나만 다른 '훨씬 흔한 낱말'이나 '문서의 다른 곳에 더 많이 나온 낱말'을 같은 글꼴로 그려 원본 잉크와 겹쳐 보고,
    잉크가 더 잘 맞으면(문서에 더 많이 나온 쪽이면 거의 같아도) 바꾼다. 바꾼 것은 f.ctx에 남아 앱에서 되돌릴 수 있다."""
    import korean_lm
    n = 0
    for f in fits:
        r = getattr(f, "result", None)
        if r is None or not any(_is_hangul(c) for c in f.text):
            continue
        for a, b, w in korean_lm.words_of(f.text):
            if len(w) < 2 or not L.known(w) or any(x[0] == a for x in f.ctx):
                continue
            dw = doc.get(w, 0)
            # 문장 끝(뒤에 . ! ?)의 '-다': 한나. → 한다. 처럼 마침표 앞 끝말은 '다'가 훨씬 흔하다
            end_ = f.text[b:b + 1] in (".", "!") and not w.endswith("다")
            cands = []
            for c, ratio in L.rivals(w):
                dc = doc.get(c, 0)
                sent = end_ and c.endswith("다")
                if ratio >= 2 or dc > dw or sent:
                    cands.append((1 if sent else 0, min(dc, 3), ratio, c))
            if not cands:
                continue
            cands.sort(reverse=True)
            cands = [(dc, (ratio if not s_ else max(ratio, 50.0)), c) for s_, dc, ratio, c in cands][:3]
            # 빈도표(말글 위주)에 꽤 나오는 낱말은 그 자체로 맞게 읽혔을 가능성이 크다(그림 ↔ 그럼, 처리 ↔ 저리, 이다 ↔ 이나):
            # 잉크가 뚜렷이 더 잘 맞을 때만 바꾼다
            attested = L.count(w) >= 20 or L.backed(w) and L.count(w) == 0   # 학교 용어(각도기 → 각도가 막기)
            text0, best, tried = f.text, None, []
            for dc, ratio, c in cands:
                t2 = text0[:a] + c + text0[b:]
                f.set_words(t2.split(" "))
                rr = f.refit(r["face"], r["s"], r["d"])
                if rr is None:
                    continue
                dv = rr["score"] - r["score"]
                tried.append((round(dv, 4), c))
                support = doc.get(c, 0) > dw
                if ratio >= 50 and end_ and c.endswith("다"):
                    ok = dv >= -0.001                   # 문장 끝 '-다'(한나. → 한다.)
                elif attested:
                    ok = dv > 0.006
                else:   # 잉크가 못 가르면(천체가 ↔ 전체가, 비커 ↔ 비켜) 빈도만으로는 바꾸지 않는다
                    ok = dv > 0.0015 or ((support or ratio >= 50) and dv >= 0)
                if ok and (best is None or dv > best[0]):
                    best = (dv, c, rr, t2)
            if best is not None:
                f.set_words(best[3].split(" "))
                f.result = r = best[2]
                f.ctx.append((a, b, w, best[1], [c for _, c in sorted(tried, reverse=True)[:3]] + [w]))
                doc[best[1]] += 1
                doc[w] -= 1
                n += 1
            else:
                f.set_words(text0.split(" "))
    return n


_AMBIG_CASE = set("COSUVWXZ")      # 대문자·소문자 모양이 같아 OCR이 자주 헷갈리는 글자
_SENT_END = (".", "!", "?", ":", ")")


def _latin_candidate(tok, at_start):
    """로마자·숫자가 섞인 낱말 하나를 모양이 닮은 글자 규칙으로 고친 후보(없으면 None).
    숫자가 더 많으면 숫자 쪽으로(O·o→0, l·I→1), 글자가 더 많으면 글자 쪽으로(0→o, 1·|→l, 5→s),
    소문자가 섞인 낱말 속의 I→l, 모양이 같은 대문자(C O S U V W X Z)→소문자, vv→w, 홀로 선 l·lt·ln→I·It·In."""
    m = re.match(r"^([^A-Za-z0-9|]*)(.*?)([^A-Za-z0-9|]*)$", tok)
    pre, w, post = m.group(1), m.group(2), m.group(3)
    if not w or any(_is_hangul(c) for c in w):
        return None
    letters = sum(c.isalpha() for c in w)
    digits = sum(c.isdigit() for c in w)
    if letters == 0:
        return None
    if digits > letters:
        nw = w.translate(str.maketrans({"O": "0", "o": "0", "l": "1", "I": "1", "|": "1"}))
    else:
        cs = list(w)
        for i, c in enumerate(cs):
            if c == "0":
                cs[i] = "o"
            elif c in "1|" and letters >= 2:
                cs[i] = "l"
            elif c == "5" and letters >= 2 and 0 < i < len(cs) - 1:
                cs[i] = "s"
        nw = "".join(cs).replace("vv", "w")
        if any(c.islower() for c in nw):
            cs = list(nw)
            for i in range(len(cs)):
                if i == 0 and at_start:
                    continue
                if cs[i] == "I" and i > 0:
                    cs[i] = "l"
                elif cs[i] in _AMBIG_CASE and (i > 0 or not at_start):
                    cs[i] = cs[i].lower()
            nw = "".join(cs)
        if nw in ("l", "lt", "ln", "ls", "lf"):
            nw = ("I" if at_start or nw == "l" else "i") + nw[1:]
    if nw == w:
        return None
    return pre + nw + post


def _latin_and_spacing_fix(fits, L, tol):
    """문맥 검사 둘째: (1) 로마자 낱말의 숫자·대소문자 헷갈림, (2) 한글 띄어쓰기(붙은 두 낱말 나누기·잘못 나뉜 낱말 붙이기).
    후보마다 같은 글꼴로 다시 그려 원본과 겹쳐 보고, 원래만큼(거의) 맞을 때만 바꾼다."""
    n_lat = n_sp = 0
    for f in fits:
        r = getattr(f, "result", None)
        if r is None or not f.text.strip():
            continue
        if not hasattr(f, "ctx"):
            f.ctx = []

        def try_text(t2, bonus=0.0):
            nonlocal r
            old = f.text
            f.set_words(t2.split(" "))
            rr = f.refit(r["face"], r["s"], r["d"])
            if rr is not None and rr["score"] - r["score"] >= -tol - bonus:
                f.result = r = rr
                return True
            f.set_words(old.split(" "))
            return False

        # (1) 로마자
        toks = f.text.split(" ")
        for i, tok in enumerate(toks):
            prev = toks[i - 1] if i > 0 else ""
            # 글머리((0  ①  1.  ㉧ 같은 짧은 머리) 바로 뒤도 문장의 시작으로 본다
            at_start = i == 0 or prev.endswith(_SENT_END) or (len(prev) <= 3 and not prev.isalpha())
            c = _latin_candidate(tok, at_start)
            if c is None:
                continue
            t2 = " ".join(toks[:i] + [c] + toks[i + 1:])
            a = len(" ".join(toks[:i])) + (1 if i else 0)
            if try_text(t2, 0.004):
                f.ctx.append((a, a + len(tok), tok, c, [c]))
                toks[i] = c
                f.text = t2
                n_lat += 1
        # (2) 한글 띄어쓰기
        if L is None or not any(_is_hangul(c) for c in f.text) or getattr(f, "sp_gap", False):   # 빈틈으로 정한 줄은 건드리지 않는다
            continue
        toks = f.text.split(" ")
        i = 0
        while i < len(toks):
            tok = toks[i]
            core = re.sub(r"[^가-힣]", "", tok)
            done = False
            # 붙은 낱말 나누기: 사전이 모르는 4글자 이상 한글 덩어리를, 둘 다 아는 낱말인 곳에서 나눠 본다(끝의 . , 는 떼고 본다)
            tail = tok[len(tok.rstrip(".,")):]
            body = tok[:len(tok) - len(tail)] if tail else tok
            if len(core) >= 4 and core == body and not L.known(body):
                cands = []
                for k in range(2, len(body) - 1):
                    l_, r_ = body[:k], body[k:]
                    if L.known(l_) and L.known(r_):
                        cands.append((L.score(l_) + L.score(r_), k))
                for _, k in sorted(cands, reverse=True)[:4]:
                    t2 = " ".join(toks[:i] + [tok[:k], tok[k:]] + toks[i + 1:])
                    # 원래 덩어리는 사전이 모르고 두 쪽은 다 아는 낱말 → 띄어쓰기가 촘촘한 원본이라 조금 덜 맞아도 받는다
                    if try_text(t2, 0.008):
                        a = len(" ".join(toks[:i])) + (1 if i else 0)
                        f.ctx.append((a, a + len(tok), tok, tok[:k] + " " + tok[k:], []))
                        toks[i:i + 1] = [tok[:k], tok[k:]]
                        f.text = t2
                        n_sp += 1
                        done = True
                        break
            # 띄어쓰기 자리가 한 글자 밀린 것(대양혹 점의 → 대양 혹점의, 흑점외면 화를 → 흑점외 면화를): 경계를 한 글자 옮기면
            # 모르는 낱말이 없어지고 두 쪽 다 아는 낱말일 때(뒤의 낱말 고치기가 이어서 태양·흑점의·변화를로 고친다)
            if not done and i + 1 < len(toks):
                nxt = toks[i + 1]
                ntail = nxt[len(nxt.rstrip(".,")):]
                nb = nxt[:len(nxt) - len(ntail)] if ntail else nxt
                if re.fullmatch(r"[가-힣]{2,}", tok) and re.fullmatch(r"[가-힣]{2,}", nb) and not (L.known(tok) and L.known(nb)):
                    for l_, r_ in ((tok[:-1], tok[-1] + nb), (tok + nb[0], nb[1:])):
                        if len(l_) >= 1 and len(r_) >= 2 and L.known(l_) and L.known(r_):
                            t2 = " ".join(toks[:i] + [l_, r_ + ntail] + toks[i + 2:])
                            if try_text(t2, 0.006):
                                a = len(" ".join(toks[:i])) + (1 if i else 0)
                                f.ctx.append((a, a + len(tok) + 1 + len(nxt), tok + " " + nxt, l_ + " " + r_ + ntail, []))
                                toks[i:i + 2] = [l_, r_ + ntail]
                                f.text = t2
                                n_sp += 1
                                done = True
                                break
            # 잘못 나뉜 낱말 붙이기: 이웃한 두 한글 덩어리 가운데 하나라도 모르는 낱말이고, 붙이면 아는 낱말일 때
            if not done and i + 1 < len(toks):
                nxt = toks[i + 1]
                a_ok = re.fullmatch(r"[가-힣]+", tok) and re.fullmatch(r"[가-힣]+[.,]?", nxt)
                both = L.known(tok) and L.known(nxt.rstrip(".,"))
                if a_ok and L.known((tok + nxt).rstrip(".,")) and (not both or len(tok) + len(nxt.rstrip(".,")) >= 4):
                    t2 = " ".join(toks[:i] + [tok + nxt] + toks[i + 2:])
                    # 둘 다 아는 낱말(유전 / 자가)이면 그림이 원래보다 나빠지지 않을 때만 붙인다
                    if try_text(t2, -tol if both else 0.0):
                        a = len(" ".join(toks[:i])) + (1 if i else 0)
                        f.ctx.append((a, a + len(tok) + 1 + len(nxt), tok + " " + nxt, tok + nxt, []))
                        toks[i:i + 2] = [tok + nxt]
                        f.text = t2
                        n_sp += 1
                        continue
            i += 1
    return n_lat, n_sp


def decide_locl(fits):
    """문서가 '한국어용 글리프 대체(locl·calt)'를 쓰는 방식으로 조판됐는지, 아닌지를 정한다.
    잘 맞은 한글 줄들을 두 방식으로 각각 그려 보고, 전체적으로 더 잘 겹치는 쪽을 문서 전체에 적용한다."""
    global KO_LOCL
    if not RAQM:  # 단순 조판에는 글리프 대체가 없다
        KO_LOCL = False
        return
    ko = [f for f in fits if f.lang == "ko" and getattr(f, "result", None) and f.result["score"] >= 0.85]
    if not ko:
        return
    alt = []
    KO_LOCL = False
    for f in ko:
        f._ref = {}
        alt.append(f.fine(f.result["face"]))
    gain = sum(len(f.text) * ((a["score"] if a else 0) - f.result["score"]) for f, a in zip(ko, alt)) / sum(len(f.text) for f in ko)
    if gain > 0.002:
        for f in fits:
            if f.lang == "ko":
                f._ref = {}
                if getattr(f, "result", None):
                    f.result = f.fine(f.result["face"]) or f.result
    else:
        KO_LOCL = True
        for f in ko:
            f._ref = {}
    return gain


LAYOUT_SNAP = True
SMALL_TEXT_PX = 26  # 이보다 낮은 줄은 OCR에 밝기 그림을 준다(색으로 뽑은 잉크는 작으면 뭉개진다)
BLOCK_UNIFY = True  # 한 글상자 안의 줄은 글꼴·크기·색을 맞춘다(분명히 다를 때만 따로)
HAND_SPLIT = True


def blank_fills(comps, cand, u, W, extra=(), cmap=None, gray=None):
    """빈칸 밑줄(가늘고 긴 가로 조각, 또는 옅은 선으로 먼저 뽑힌 가로선 extra=[(x0, x1, y)]) 바로 위,
    밑줄 폭 안에 들어앉은 조각들의 번호. comps 행: [번호, x, y, w, h, 넓이]"""
    hs = comps[cand, 4]
    if len(hs) < 10:
        return np.zeros(0, np.int64)
    big_h = hs[hs >= 4 * u]
    h0 = float(np.percentile(big_h, 80)) if len(big_h) >= 5 else float(np.median(hs))  # 글자 한 자 높이쯤
    x, y, w, h = comps[:, 1], comps[:, 2], comps[:, 3], comps[:, 4]
    thin = np.where((h <= max(4, 3 * u)) & (w >= 4 * h) & (w <= 0.35 * W))[0]
    thin = thin[thin != 0]
    # 끊긴 밑줄 조각을 잇는다(같은 높이, 틈이 좁으면)
    segs = sorted([[float(x[k]), float(x[k] + w[k]), float(y[k] + h[k] / 2)] for k in thin], key=lambda t: (round(t[2] / 3), t[0]))
    merged = []
    for sg in segs:
        if merged and abs(merged[-1][2] - sg[2]) <= 2 and sg[0] - merged[-1][1] <= 6 * u:
            merged[-1][1] = max(merged[-1][1], sg[1])
        else:
            merged.append(list(sg))
    lines = [tuple(m) for m in merged if m[1] - m[0] >= max(18 * u, 1.5 * h0)] + \
            [(a, b, yy) for a, b, yy in extra if b - a >= max(18 * u, 1.5 * h0)]
    out = set()
    flat_ = (h <= max(4, 3 * u)) & (w >= 4 * h)
    idx = np.where(cand & ~flat_)[0]
    cx = x[idx] + w[idx] / 2
    for lx0, lx1, uy in lines:
        ux0, ux1, ulen = lx0 - 0.4 * h0, lx1 + 0.4 * h0, lx1 - lx0
        inside = idx[(cx >= lx0) & (cx <= lx1) & (x[idx] >= ux0) & (x[idx] + w[idx] <= ux1) &
                     (y[idx] + h[idx] <= uy + 3 * u) & (y[idx] >= uy - 2.3 * h0) & (y[idx] + h[idx] >= uy - 1.8 * h0)]
        # 밑줄 폭에 견주어 너무 많이 차 있으면(밑줄 친 인쇄 글귀) 빼지 않는다 … 빈칸은 대개 듬성듬성 쓴다
        if len(inside) and (w[inside].sum() <= 0.95 * ulen):
            out.update(int(i) for i in inside)
    if out and cmap is not None and gray is not None:
        # 인쇄 글자(진함)는 남기고 연필처럼 옅은 것만: 조각마다 가장 진한 쪽(하위 20%) 밝기를 인쇄 글자들과 견준다
        def dark_of(i):
            _, x_, y_, w_, h_, _ = comps[i]
            px = gray[y_:y_ + h_, x_:x_ + w_][cmap[y_:y_ + h_, x_:x_ + w_] == i]
            return float(np.percentile(px, 20)) if len(px) else 255.0
        ref_ids = np.where(cand)[0]
        if len(ref_ids) > 400:
            ref_ids = ref_ids[np.linspace(0, len(ref_ids) - 1, 400).astype(int)]
        ref = float(np.median([dark_of(i) for i in ref_ids if i not in out] or [0.0]))
        paper = float(np.percentile(gray, 90))
        cut = ref + 0.3 * (paper - ref)
        out = {i for i in out if dark_of(i) > cut}
    return np.array(sorted(out), np.int64)


def regularize_layout(texts, u, stats, blocks=()):
    """워드 문서처럼: 줄마다 따로 놓인 글자 상자를 문서의 틀에 맞춘다.
    - 들여쓰기: 줄 시작 위치(펜 원점)를 모아 몇 단계로 묶고, 같은 단계의 줄은 같은 x에서 시작하게 한다
      ((1), ㄱ., 가., 1. 같은 머리가 같은 자리에 선다)
    - 크기: 크기가 6% 안에 모인 줄들은 한 크기로(글꼴이 달라도 — 기본 글꼴로 바꾼 줄 포함)
    - 줄 간격: 같은 단(가로 겹침)·같은 크기의 줄들이 거의 같은 간격으로 이어지면 그 간격에 딱 맞춘다
    움직임은 작을 때만(들여쓰기 0.45em, 줄 간격 0.2줄 안) 한다 — 원래 자리와 크게 다르면 그대로 둔다."""
    els = [e for e in texts if e.get("fit") is not None]
    if len(els) < 3:
        return
    sizes = np.float32([e["size"] for e in els])
    em = float(np.median(sizes))

    # 1) 크기: 6% 안의 무리
    order = np.argsort(sizes)
    groups, cur = [], [order[0]]
    for i in order[1:]:
        if sizes[i] <= 1.06 * sizes[cur[0]]:
            cur.append(i)
        else:
            groups.append(cur); cur = [i]
    groups.append(cur)
    n_size = 0
    for g in groups:
        if len(g) < 3:
            continue
        w = np.float32([len(els[i]["text"]) for i in g])
        o = np.argsort(sizes[g])
        c = np.cumsum(w[o])
        med = float(sizes[g][o][np.searchsorted(c, c[-1] / 2)])
        for i in g:
            e = els[i]
            if abs(e["size"] - med) <= 0.005 * med:
                continue
            # 크기만 바꾸면 줄 폭이 원본과 달라진다 → 띄어쓰기 폭(wsp)으로 원래 폭을 지킨다.
            # 띄어쓰기가 없는 줄은 폭이 2% 넘게 달라지면 크기를 그대로 둔다.
            nsp = e["text"].count(" ")
            k = med / e["size"]
            try:
                tw = t_len(e["face"].pil(e["size"]), e["text"].replace(" ", ""), e.get("lang"))
            except Exception:
                tw = None
            if nsp == 0:
                if abs(k - 1) > 0.02:
                    continue
            elif tw is not None:
                wsp = e.get("wsp", 0.0) + tw * (1 - k) / nsp
                if wsp < -0.12 * med:
                    continue
                e["wsp"] = wsp
            e["size"] = med
            n_size += 1

    # 2) 들여쓰기: 줄 시작 x를 묶는다
    xs = np.float32([e["x"] for e in els])
    tol = max(3.0 * u, 0.45 * em)

    def home(e):   # 표 칸의 글은 그 칸 안에서만 맞춘다(가운데 놓인 '표현'이 본문 들여쓰기로 끌려가 칸 왼쪽에 붙었다, 1053)
        b = e.get("blk")
        return b if b is not None and b < len(blocks) and blocks[b].get("cell") is not None else None
    homes = [home(e) for e in els]
    clusters = []
    for hm in sorted(set(homes), key=lambda v: -1 if v is None else v):
        o = [i for i in np.argsort(xs) if homes[i] == hm]
        near_ = tol * 0.6 if hm is None else 0.15 * em
        cur = [o[0]]
        for i in o[1:]:
            if xs[i] - xs[cur[-1]] <= near_:
                cur.append(i)
            else:
                clusters.append(cur); cur = [i]
        clusters.append(cur)
    # 위아래로 붙은 줄들이 저희끼리는 나란한데 무리의 자리와 뚜렷이 다르면 따로 선 단이다(1063): 시험지 왼쪽 위 칸의 세 줄이
    # 아래 본문의 들여쓰기로 끌려가 첫 글자가 삐져나왔고, 그것을 빠진 글자로 알고 또 넣어 '22차 지필평가'가 됐다
    own = []
    for c in clusters:
        cx, run = float(np.median(xs[c])), []
        for i in sorted(c, key=lambda i: els[i]["y"]) + [None]:
            if run and (i is None or els[i]["y"] - els[run[-1]]["y"] > 2.5 * em or abs(xs[i] - xs[run[-1]]) > 0.15 * em):
                if 2 <= len(run) < len(c) and abs(float(np.median(xs[run])) - cx) > 0.2 * em:
                    own.append(run)
                    c[:] = [j for j in c if j not in run]
                run = []
            run.append(i)
    clusters = [c for c in clusters if c] + own
    n_ind, levels = 0, 0
    for c in clusters:
        if len(c) < 2:
            continue
        levels += 1
        # 가장 흔한 자리(가중 중앙값)로
        cx = float(np.median(xs[c]))
        for i in c:
            if 0.3 < abs(els[i]["x"] - cx) <= tol:
                els[i]["x"] = cx
                n_ind += 1

    # 3) 줄 간격: 같은 단·같은 크기의 줄들을 위에서 아래로
    def span(e):
        f = e["fit"]
        return f.x0, f.x0 + f.W
    n_pitch = 0
    used = set()
    idx = sorted(range(len(els)), key=lambda i: els[i]["y"])
    for i in idx:
        if i in used:
            continue
        run = [i]
        a0, a1 = span(els[i])
        for j in idx:
            if j in used or j in run or els[j]["y"] <= els[run[-1]]["y"]:
                continue
            b0, b1 = span(els[j])
            same_col = min(a1, b1) - max(a0, b0) > 0.2 * min(a1 - a0, b1 - b0) or abs(els[j]["x"] - els[i]["x"]) < tol
            if not same_col or abs(els[j]["size"] - els[i]["size"]) > 0.06 * els[i]["size"]:
                continue
            gap = els[j]["y"] - els[run[-1]]["y"]
            if gap > 2.6 * els[i]["size"]:
                break
            if len(run) >= 2:
                p = els[run[-1]]["y"] - els[run[-2]]["y"]
                if abs(gap - p) > 0.18 * p:
                    break
            run.append(j)
        if len(run) < 3:
            continue
        ys = np.float64([els[k]["y"] for k in run])
        kk = np.arange(len(run), dtype=np.float64)
        pitch, y0 = np.polyfit(kk, ys, 1)
        fit = y0 + pitch * kk
        if np.abs(fit - ys).max() > 0.2 * pitch:
            continue
        for k, yy in zip(run, fit):
            if abs(els[k]["y"] - yy) > 0.3:
                els[k]["y"] = float(yy)
                n_pitch += 1
            used.add(k)
    stats.update(indent_levels=levels, indent_snapped=n_ind, pitch_snapped=n_pitch, size_snapped=n_size)


def line_weights(lines, rows, cols, img, u):
    """표에서 굵은 선과 가는 선을 가른다(사용자: "표 내에서 가끔 두꺼운 선들도 있는데", 1053).
    가는 선은 찍히며 번져 폭이 굵은 선과 같게 재지지만(둘 다 2.6px), 가로지르는 잉크 양은 뚜렷이 다르다(0.85 ↔ 2.6~3.2).
    선마다 잰 잉크 양이 두 무리로 떨어지면 무리마다 굵기를 정하고, 한 선 안에서도 칸마다 다르면 나눈다. 무리가 하나면 그대로."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    far, own = int(round(6 * u)) + 3, int(round(3.5 * u))

    def ink(hz, p, a, b):
        """선을 가로지르는 잉크 양(검정 1px = 1). 칸 끝(다른 선과 만나는 곳)은 뺀다."""
        G = g if hz else g.T
        a, b, q = int(a + 5 * u), int(b - 5 * u), max(0, int(p) - far)
        B = G[q:int(p) + far + 1, max(0, a):b]
        if b - a < 8 * u or B.shape[0] < 5 or B.shape[1] < 5:
            return None
        d = np.clip(np.percentile(B, 90, axis=0) - B - 12, 0, None)
        off = np.abs(np.arange(B.shape[0])[:, None] - d.argmax(0)[None])
        return float(np.median(np.where(off <= own, d, 0).sum(0))) / 255.0

    meas = []
    for s in lines:
        along = [v for v in (cols if s[0] else rows) if s[2] + 1 < v < s[3] - 1]
        cut = [s[2]] + along + [s[3]]
        part = [[a, b, ink(s[0], s[1], a, b)] for a, b in zip(cut, cut[1:])]
        v = [(p[2], p[1] - p[0]) for p in part if p[2]]
        if v:
            v.sort()
            c = np.cumsum([q[1] for q in v])
            meas.append((v[int(np.searchsorted(c, c[-1] / 2))][0], s, part))
    if len(meas) < 3:
        return lines
    w = sorted(m[0] for m in meas)
    r, k = max((w[i + 1] / max(w[i], 0.05), i) for i in range(len(w) - 1))
    if r < 1.45 or w[k + 1] < 1.5 * u:
        return lines
    cut_ = math.sqrt(w[k] * w[k + 1])
    out = [s for s in lines if not any(s is m[1] for m in meas)]
    hvy = [m for m in meas if m[0] > cut_]
    col = np.median([m[1][5] for m in hvy], axis=0)            # 굵은 선의 색 = 번지지 않은 제 잉크색
    full = max(60.0, 255.0 - float(col @ np.array([0.114, 0.587, 0.299])))
    size = [max(0.8 * u, float(np.median([m[0] for m in meas if (m[0] > cut_) == h])) * 255.0 / full) for h in (False, True)]
    for m, s, part in meas:
        base = m > cut_
        runs = []
        for a, b, v in part:
            h = base if v is None or b - a < 12 * u or not (v > 1.2 * cut_ or v < cut_ / 1.2) else v > cut_
            if runs and runs[-1][2] == h:
                runs[-1][1] = b
            else:
                runs.append([a, b, h])
        for a, b, h in runs:
            c = s[5]
            grey = float(c.max() - c.min()) < 24 and float(col.max() - col.min()) < 24
            out.append([s[0], s[1], a, b, size[h], col if h or grey else c])   # 가는 선의 회색은 번진 탓이라 같은 잉크색으로
    return out


def table_lines(items, rows, cols, u, img=None):
    """표의 선을 행·열 자리로 새로 만든다(사용자: "실제로 표를 만드는 것이라면 나올 수 없는 건데 왜 이러지?", 1053).
    예전엔 칸 상자와 선을 잰 그대로 겹쳐 그려, 옆 칸의 변끼리 1~3px 어긋나 굵어지고 끝이 가로줄 밖으로 튀어나왔다.
    같은 자리의 선은 하나로 합치고, 끝은 만나는 줄에서 끝내고, 굵기는 표 전체에서 하나로(뚜렷이 굵은 선만 따로) 맞춘다."""
    seg = []   # (가로인가, 자리, 시작, 끝, 굵기, 색)
    for e in items:
        sw, c = float(e.get("sw") or 1.0), np.asarray(e["bgr"], np.float32)
        if e["type"] == "line":
            x0, x1 = sorted((e["x1"], e["x2"]))
            y0, y1 = sorted((e["y1"], e["y2"]))
            seg.append((True, 0.5 * (y0 + y1), x0, x1, sw, c) if x1 - x0 >= y1 - y0 else (False, 0.5 * (x0 + x1), y0, y1, sw, c))
        else:
            x, y, w, h = e["x"], e["y"], e["w"], e["h"]
            if e.get("stroke") is None:   # 아주 얇은 '상자'는 선 하나
                seg.append((True, y + h / 2, x, x + w, h, c) if w >= h else (False, x + w / 2, y, y + h, w, c))
            else:
                seg += [(True, y, x, x + w, sw, c), (True, y + h, x, x + w, sw, c), (False, x, y, y + h, sw, c), (False, x + w, y, y + h, sw, c)]
    near = lambda v, arr: min(range(len(arr)), key=lambda k: abs(arr[k] - v))
    tol = max(4.0, 6.0 * u)
    L = np.array([s[3] - s[2] for s in seg])
    o = np.argsort([s[4] for s in seg])
    base = float(seg[o[int(np.searchsorted(np.cumsum(L[o]), 0.5 * L.sum()))]][4])   # 길이로 단 가운데 굵기
    out = []
    for hz, at, along in ((True, rows, cols), (False, cols, rows)):
        by = defaultdict(list)
        for s in seg:
            if s[0] == hz:
                a, b = (along[near(v, along)] if abs(along[near(v, along)] - v) <= tol else v for v in s[2:4])
                if b - a > 1:
                    by[near(s[1], at)].append((a, b, s[4], s[5]))
        for k, ss in by.items():
            ss.sort(key=lambda s: s[0])
            runs = []
            for s in ss:
                if runs and s[0] <= runs[-1][-1][1] + 0.5 or runs and s[0] <= max(q[1] for q in runs[-1]) + 0.5:
                    runs[-1].append(s)
                else:
                    runs.append([s])
            for r in runs:
                wt = [q[1] - q[0] for q in r]
                sw = float(np.average([q[2] for q in r], weights=wt))
                sw = base if 0.6 * base <= sw <= 1.6 * base else sw
                c = r[int(np.argmax(wt))][3]
                out.append([hz, at[k], min(q[0] for q in r), max(q[1] for q in r), sw, c])
    if img is not None:
        out = line_weights(out, rows, cols, img, u)
    vs = [s for s in out if not s[0]]
    out.sort(key=lambda s: -float(s[5].sum()))   # 옅은 선(모눈)을 먼저 그려 진한 선(축)을 끊지 않게
    els = []
    for hz, p, a, b, sw, c in out:
        if hz:   # 모서리에 빈틈이 없게 가로줄만 세로줄 굵기의 절반까지(세로줄은 가로줄 가운데에서 끝난다)
            for q in vs:
                if q[2] - 1 <= p <= q[3] + 1:
                    if abs(q[1] - a) < 0.5:
                        a = min(a, q[1] - q[4] / 2)
                    if abs(q[1] - b) < 0.5:
                        b = max(b, q[1] + q[4] / 2)
        x1, y1, x2, y2 = (a, p, b, p) if hz else (p, a, p, b)
        els.append(dict(type="line", x1=round(x1, 2), y1=round(y1, 2), x2=round(x2, 2), y2=round(y2, 2), sw=round(sw, 2),
                        bgr=np.clip(c, 0, 255).astype(np.uint8), stroke=1))
    return els


def strip_cells(flat, rules, work, u):
    """낮고 긴 상자(실험 날짜 | … | 모둠 | …)를 위아래로 가르는 짧은 세로선. 글자 높이만 해서 선 찾기의 길이 기준에 못 미쳐
    조각조각 그려졌다(1060). 상자 안을 빈틈없이 가로지르는 가는 선만 선으로 넣고 그림에서 지운다. 넣은 수를 돌려준다."""
    gray = cv2.cvtColor(flat, cv2.COLOR_BGR2GRAY).astype(np.float32)
    n = 0
    for e in [e for e in rules if e["type"] == "rect" and e.get("stroke") is not None and not e.get("rx")]:
        x, y, w, h, sw = e["x"], e["y"], e["w"], e["h"], float(e.get("sw", 2))
        if not (22 * u <= h <= 95 * u and w >= 5 * h):
            continue
        y0, y1, x0, x1 = int(y + sw + 2), int(y + h - sw - 1), int(x), int(x + w) + 1
        q = gray[y0:y1, x0:x1]
        if min(q.shape) < 8:
            continue
        paper = float(np.percentile(q, 85))
        side = paper - float(np.median(gray[int(y) - 1:int(y) + 3, x0:x1].min(0)))      # 테두리 선의 진하기
        t = paper - max(18.0, 0.4 * side)
        on = cv2.erode(q, np.ones((1, 3), np.uint8)) < t                       # 1픽셀쯤 기운 것은 봐준다
        full = on.mean(0) >= 0.96
        half = (q < t).mean(0)
        g = int(5 * u) + 2
        L, i = [], 0
        while i < len(full):
            if not full[i]:
                i += 1
                continue
            j = i
            while j + 1 < len(full) and full[j + 1]:
                j += 1
            c = 0.5 * (i + j)
            if j - i + 1 <= 6 * u + 3 and i > 10 * u and j < len(full) - 10 * u and half[max(0, i - g)] < 0.4 and half[min(len(full) - 1, j + g)] < 0.4:
                L.append(c + x0 + 0.5)
            i = j + 1
        if len(L) < 3:
            continue
        have = [k for k in rules if k["type"] == "line" and abs(k["x1"] - k["x2"]) < 1.5
                and min(max(k["y1"], k["y2"]), y + h) - max(min(k["y1"], k["y2"]), y) > 0.6 * h]
        L = [c for c in L if not any(abs(k["x1"] - c) < 5 * u + 2 for k in have)]      # 여러 줄 표의 세로선은 이미 있다
        for c in L:
            rules.append(dict({k: v for k, v in e.items() if k in ("bgr", "sw", "stroke", "rule", "shape")}, type="line",
                              x1=c, x2=c, y1=y, y2=y + h))
            work[int(y):int(y + h) + 1, max(0, int(c - 0.5 * sw - 2)):int(c + 0.5 * sw + 3)] = 255
            n += 1
        # 테두리 위에 한 번 더 그은 토막은 테두리다
        rules[:] = [k for k in rules if not (k["type"] == "line" and abs(k["y1"] - k["y2"]) < 1.5 and k["x1"] >= x - 3 and k["x2"] <= x + w + 3
                                             and min(abs(k["y1"] - y), abs(k["y1"] - y - h)) < 2.5 + sw)]
    return n


def keep_braces(flat, rules, work, u):
    """큰 중괄호의 곧은 허리를 표의 세로선으로 떼어 내, 수식을 읽을 때 중괄호가 사라져 있던 것(1061) → 선에서 빼고 그림에 되돌린다.
    가운데가 한쪽으로 뾰족하고 두 끝이 반대쪽으로 굽은 획이면 중괄호다. 되돌린 수"""
    g, n = cv2.cvtColor(flat, cv2.COLOR_BGR2GRAY), 0
    for e in list(rules):
        if e["type"] != "line" or abs(e["x1"] - e["x2"]) > 2 or not 28 * u < abs(e["y1"] - e["y2"]) < 330 * u:
            continue
        L, x, y0, y1 = abs(e["y1"] - e["y2"]), 0.5 * (e["x1"] + e["x2"]), min(e["y1"], e["y2"]), max(e["y1"], e["y2"])
        r, p = int(max(9 * u, 0.2 * L)), int(max(6 * u, 0.08 * L))
        a, b, c, d = int(x) - r, int(x) + r + 1, int(y0) - p, int(y1) + p
        if a < 0 or c < 0 or b > g.shape[1] or d > g.shape[0]:
            continue
        z = g[c:d, a:b]
        k, cc, st, _ = cv2.connectedComponentsWithStats((z < float(np.percentile(z, 90)) - 60).astype(np.uint8), connectivity=8)
        col = cc[int(0.3 * (d - c)), max(0, r - 2):r + 3]
        i = int(np.bincount(col).argmax()) if col.any() else 0
        i = i or int(max(col))
        if not i or st[i][3] >= d - c - 1 or st[i][2] > 0.3 * st[i][3] or st[i][2] < 4 * u or st[i][0] == 0 or st[i][0] + st[i][2] == b - a:
            continue
        m = cc[st[i][1]:st[i][1] + st[i][3], :] == i
        h = len(m)
        lo, hi = np.where(m.any(1), m.argmax(1), 0), np.where(m.any(1), m.shape[1] - 1 - m[:, ::-1].argmax(1), 0)
        q = lambda v, s, t: v[int(s * h):max(int(s * h) + 1, int(t * h))]
        stem = np.r_[q(lo, 0.2, 0.35), q(lo, 0.65, 0.8)], np.r_[q(hi, 0.2, 0.35), q(hi, 0.65, 0.8)]
        s0, s1 = float(np.median(stem[0])), float(np.median(stem[1]))
        left = s0 - q(lo, 0.42, 0.58).min() >= 2 and min(q(hi, 0, 0.08).max(), q(hi, 0.92, 1).max()) - s1 >= 2
        right = q(hi, 0.42, 0.58).max() - s1 >= 2 and s0 - max(q(lo, 0, 0.08).min(), q(lo, 0.92, 1).min()) >= 2
        if left == right:
            continue
        back = cv2.dilate((cc == i).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        work[c:d, a:b][back] = flat[c:d, a:b][back]
        rules[:] = [w for w in rules if w is not e]
        n += 1
    return n


def missing_grid(flat, rules, work, u):
    """그래프의 눈금선처럼 길이가 같고 간격이 일정한 선들 사이에 빠진 것(1060: 종이가 덜 펴져 3픽셀 기운 옅은 눈금선이 토막 났다).
    있어야 할 자리에 옅은 선이 실제로 보일 때만 넣고 그림에서 지운다. 넣은 수를 돌려준다."""
    G0 = cv2.cvtColor(flat, cv2.COLOR_BGR2GRAY).astype(np.float32)
    n = 0
    for hor in (True, False):
        g = G0 if hor else np.ascontiguousarray(G0.T)
        wk = work if hor else work.transpose(1, 0, 2)
        a_, b_, c_ = ("x1", "x2", "y1") if hor else ("y1", "y2", "x1")
        d_ = "y2" if hor else "x2"
        L = [(min(e[a_], e[b_]), max(e[a_], e[b_]), 0.5 * (e[c_] + e[d_]), e) for e in rules
             if e["type"] == "line" and abs(e[c_] - e[d_]) < 2.5 and abs(e[a_] - e[b_]) > 120 * u and not e.get("dash")]
        used = set()
        for i, (p0, p1, c0, e0) in enumerate(L):
            if i in used or _luma(e0["bgr"]) < 150:      # 옅은 눈금선에서 시작한다
                continue
            q = [j for j, (a, b, c, e) in enumerate(L) if min(b, p1) - max(a, p0) > 0.9 * max(b - a, p1 - p0)]
            used |= {j for j in q}
            cs = sorted(L[j][2] for j in q)
            if len(cs) < 3:
                continue
            gaps = np.diff(cs)
            d = float(gaps.min())
            if d < 25 * u:
                continue
            k = np.round(gaps / d)
            if k.max() > 4 or (np.abs(gaps / d - k) > 0.07 * k).any() or k.max() < 2:
                continue
            x0, x1 = int(p0), int(p1)
            tpl = min((L[j] for j in q if _luma(L[j][3]["bgr"]) >= 150), key=lambda t: _luma(t[3]["bgr"]))[3]
            for c, m in zip(cs, k):
                for z in range(1, int(m)):
                    y = c + z * (gaps[cs.index(c)] / m)
                    r_ = int(6 * u) + 2
                    y0 = int(y) - r_
                    if y0 < 4 or y0 + 2 * r_ + 1 >= g.shape[0] - 4:
                        continue
                    B = g[y0:y0 + 2 * r_ + 1, x0:x1]
                    st = max(12, int(16 * u))
                    at, see, tot = [], 0, 0
                    for s0 in range(0, B.shape[1] - st, st):
                        t = B[:, s0:s0 + st].mean(1)
                        bg = float(np.percentile(t, 80))
                        if bg < 225:                     # 막대가 덮은 자리
                            continue
                        tot += 1
                        w = int(t.argmin())
                        if bg - t[w] > 7 and np.median(np.abs(t - bg)) < 4:
                            see += 1
                            at.append((s0 + st / 2, w))
                    if tot < 6 or see < 0.7 * tot:
                        continue
                    A = np.array(at, np.float32)
                    f = np.polyfit(A[:, 0], A[:, 1], 1)
                    if np.median(np.abs(np.polyval(f, A[:, 0]) - A[:, 1])) > 1.3 or abs(f[0]) > 0.02:
                        continue
                    yy = y0 + float(np.median(A[:, 1])) + 0.5
                    e = dict(tpl)
                    e[a_], e[b_], e[c_], e[d_] = p0, p1, yy, yy
                    rules.append(e)
                    h = 0.5 * float(tpl.get("sw", 2)) + 2.5
                    for x in range(x0, x1):
                        t = y0 + float(np.polyval(f, x - x0)) + 0.5
                        col = slice(max(0, int(t - h)), int(t + h) + 1)
                        if g[col, x].min() > 175:        # 막대·글자가 지나는 곳은 그대로 둔다
                            wk[col, x] = 255
                    n += 1
    return n


def _luma(c):
    return 0.114 * float(c[0]) + 0.587 * float(c[1]) + 0.299 * float(c[2])


def find_tables(rules, u):
    """표 찾기(1035, 사용자: "표는 진짜 표로 인식해서 안에 글상자를"): 선 찾기에서 나온 곧은 가로·세로 선(테두리 상자의 네 변 포함)이
    서로 이어져 격자(가로 경계 3개 이상 × 세로 경계 3개 이상)를 이루는 곳.
    칸은 격자의 한 칸, 사이 선이 없는 이웃 칸은 합친다(가로·세로 병합). 돌려주는 값:
    [dict(bbox, rows=[y…], cols=[x…], cells=[[x0,y0,x1,y1]…], parts={rules 번호…})]"""
    tol = max(3.0, 4.0 * u)
    hs, vs = [], []   # 가로: (x0, x1, y, k) / 세로: (y0, y1, x, k)
    for k, e in enumerate(rules):   # 옅은 괘선(shape가 아닌 선)도 표의 선일 수 있다 — 모눈 종이는 아래에서 글자 든 칸 수로 거른다
        if e["type"] == "line":
            if abs(e["y1"] - e["y2"]) < 1.5:
                hs.append((min(e["x1"], e["x2"]), max(e["x1"], e["x2"]), 0.5 * (e["y1"] + e["y2"]), k))
            elif abs(e["x1"] - e["x2"]) < 1.5:
                vs.append((min(e["y1"], e["y2"]), max(e["y1"], e["y2"]), 0.5 * (e["x1"] + e["x2"]), k))
        elif e["type"] == "rect" and not e.get("rx") and (e.get("stroke") is not None or min(e["w"], e["h"]) < 2 * tol):
            x, y, w, h = e["x"], e["y"], e["w"], e["h"]
            if min(w, h) < 2 * tol:   # 아주 얇은 '상자'는 선 하나
                if w >= h:
                    hs.append((x, x + w, y + h / 2, k))
                else:
                    vs.append((y, y + h, x + w / 2, k))
            else:
                hs += [(x, x + w, y, k), (x, x + w, y + h, k)]
                vs += [(y, y + h, x, k), (y, y + h, x + w, k)]
    if len(hs) < 2 or len(vs) < 3:
        return []
    n = len(hs) + len(vs)
    par = list(range(n))

    def root(i):
        while par[i] != i:
            par[i] = par[par[i]]
            i = par[i]
        return i
    for i, (x0, x1, y, _) in enumerate(hs):
        for j, (y0, y1, x, _) in enumerate(vs):
            if x0 - tol <= x <= x1 + tol and y0 - tol <= y <= y1 + tol:
                par[root(i)] = root(len(hs) + j)
    comps = defaultdict(list)
    for i in range(n):
        comps[root(i)].append(i)

    def clus(vals):
        out = []
        for v in sorted(vals):
            if out and v - out[-1][-1] <= tol:
                out[-1].append(v)
            else:
                out.append([v])
        return [float(np.mean(c)) for c in out]
    tables = []
    for idx in comps.values():
        H_ = [hs[i] for i in idx if i < len(hs)]
        V_ = [vs[i - len(hs)] for i in idx if i >= len(hs)]
        ys, xs = clus([h[2] for h in H_]), clus([v[2] for v in V_])
        if len(ys) < 3 and not (len(ys) == 2 and 5 <= len(xs) <= 13) or len(xs) < 3:      # 한 줄짜리 표는 칸이 넷은 되어야 한다
            continue
        W_, Ht = xs[-1] - xs[0], ys[-1] - ys[0]
        if W_ < 20 * u or Ht < 10 * u:
            continue
        # 세로 경계 x를 (ya..yb) 가운데에서 덮는 세로선이 있나 / 가로 경계 y를 (xa..xb) 가운데에서 덮는 가로선이 있나
        def vsep(x, ya, yb):
            m = 0.5 * (ya + yb)
            return any(abs(v[2] - x) <= tol and v[0] - tol <= m <= v[1] + tol for v in V_)

        def hsep(y, xa, xb):
            m = 0.5 * (xa + xb)
            return any(abs(h[2] - y) <= tol and h[0] - tol <= m <= h[1] + tol for h in H_)
        R, C = len(ys) - 1, len(xs) - 1
        cp = list(range(R * C))

        def croot(i):
            while cp[i] != i:
                cp[i] = cp[cp[i]]
                i = cp[i]
            return i
        for r in range(R):
            for c in range(C):
                if c + 1 < C and not vsep(xs[c + 1], ys[r], ys[r + 1]):
                    cp[croot(r * C + c)] = croot(r * C + c + 1)
                if r + 1 < R and not hsep(ys[r + 1], xs[c], xs[c + 1]):
                    cp[croot(r * C + c)] = croot((r + 1) * C + c)
        cells = defaultdict(list)
        for i in range(R * C):
            cells[croot(i)].append(i)
        rects = []
        for g in cells.values():
            rr = [i // C for i in g]
            cc = [i % C for i in g]
            rects.append([xs[min(cc)], ys[min(rr)], xs[max(cc) + 1], ys[max(rr) + 1]])
        if len(rects) < 4 or len(rects) > 400:   # 칸이 셋 이하(테두리 상자 + 선 하나 등)나 너무 많으면(모눈) 표로 보지 않는다
            continue
        rects.sort(key=lambda b: (b[1], b[0]))
        parts = {h[3] for h in H_} | {v[3] for v in V_}
        tables.append(dict(bbox=[xs[0], ys[0], xs[-1], ys[-1]], rows=ys, cols=xs, cells=rects, parts=parts))
    return tables


def find_blocks(boxes, rects, hlines):
    """글자 줄들을 '글상자'로 묶는다(워드 문서의 문단·글상자처럼).
    boxes: 줄 상자 [(x0, y0, x1, y1)], rects: 테두리 상자 [(x0, y0, x1, y1)], hlines: 가로선 [(x0, y, x1)]
    - 줄마다 자기를 감싸는 가장 작은 테두리 상자(frame)를 찾는다. 다른 상자에 든 줄끼리는 묶지 않는다
    - 같은 높이에 나란한 줄(띄어 쓴 '점수  /5')과, 바로 아래 줄(줄 간격이 줄 높이 0.9배 안, 가로로 겹치거나 왼쪽이 맞음)을 묶는다
    - 크기가 크게 다른 줄(제목과 본문)이나 사이에 가로선이 있는 줄은 묶지 않는다
    돌려주는 값: [dict(lines=[줄 번호…], frame=상자 번호|None)]"""
    n = len(boxes)
    frame = [None] * n
    for i, b in enumerate(boxes):
        tol = 0.3 * (b[3] - b[1])
        best = None
        for k, r in enumerate(rects):
            if b[0] >= r[0] - tol and b[1] >= r[1] - tol and b[2] <= r[2] + tol and b[3] <= r[3] + tol:
                a = (r[2] - r[0]) * (r[3] - r[1])
                if best is None or a < best[0]:
                    best = (a, k)
        frame[i] = best[1] if best else None
    blocks = []
    for i in sorted(range(n), key=lambda i: (boxes[i][1], boxes[i][0])):
        b = boxes[i]
        h = b[3] - b[1]
        best = None
        for bi, B in enumerate(blocks):
            if B["frame"] != frame[i]:
                continue
            hl = float(np.median([boxes[j][3] - boxes[j][1] for j in B["lines"]]))
            if abs(h - hl) > 0.35 * max(h, hl):
                continue
            # (가) 같은 줄에 나란히
            for j in B["lines"]:
                c = boxes[j]
                if min(b[3], c[3]) - max(b[1], c[1]) > 0.5 * min(h, c[3] - c[1]):
                    gap = max(c[0] - b[2], b[0] - c[2])
                    if gap < 1.5 * max(h, hl) and (best is None or gap < best[0]):
                        best = (gap, bi)
            # (나) 바로 아래 줄
            above = [j for j in B["lines"] if boxes[j][3] <= b[1] + 0.35 * h]
            if not above:
                continue
            L = boxes[max(above, key=lambda j: boxes[j][3])]
            gap = b[1] - L[3]
            if gap > 0.9 * max(h, hl):
                continue
            x0 = min(boxes[j][0] for j in B["lines"])
            x1 = max(boxes[j][2] for j in B["lines"])
            ov = min(b[2], x1) - max(b[0], x0)
            if ov < 0.3 * min(b[2] - b[0], x1 - x0) and abs(b[0] - x0) > 2 * h:
                continue
            cut = any(L[3] - 2 <= y <= b[1] + 2 and min(xb, b[2]) - max(xa, b[0]) > 0.5 * (b[2] - b[0])
                      for xa, y, xb in hlines)
            if cut:
                continue
            if best is None or gap < best[0]:
                best = (gap, bi)
        if best is None:
            blocks.append(dict(lines=[i], frame=frame[i]))
        else:
            blocks[best[1]]["lines"].append(i)
    return blocks


# 널리 쓰는 글꼴에서 갈라져 나와 모양이 거의 같은 글꼴: 점수가 비기면 원래 글꼴로 본다(문서에는 그쪽이 훨씬 흔하다)
TWINS = ("NanumGothicCoding", "Nanum Gothic Coding", "WantedSans", "Wanted Sans", "SpoqaHanSansNeo", "Spoqa Han Sans Neo", "Gothic A1", "GothicA1")


def twin_off(fc):
    n = f"{fc.family} {fc.label}"
    return 0.012 if any(t in n for t in TWINS) else 0.0


def neighbor_fonts(texts, faces, stats, lam=0.5, tie=0.3):
    """위아래로 이웃한 줄은 글꼴이 같을 확률이 높다(사용자 제안, 1051). 줄마다 따로 고르면 맞는 글꼴이 없는 문서에서
    보통·굵게, 명조·고딕이 줄마다 뒤섞인다. 바로 윗줄(가로로 겹치고 가깝고 크기가 비슷한 줄)과 이어 나무로 만들고,
    '그 글꼴로 그렸을 때 손해' + '이웃과 글꼴이 달라지는 벌점'의 합이 가장 작은 배정을 나무 위의 동적 계획으로 찾는다.
    손해에는 잉크 양 차이(mass_off)가 들어가므로 정말 굵은 제목은 굵은 채로 남는다.
    이웃이 없는 줄(다른 단·다른 글상자의 첫 줄, 표의 칸)은 같은 유형(el["kin"]: 본문끼리, 같은 표의 칸끼리)의 앞 줄에 약하게(tie배) 잇는다(1053)."""
    els = sorted((el for el in texts if el.get("fit") is not None and el["fit"].result is not None
                  and not getattr(el["fit"], "lock_face", False)), key=lambda el: el["fit"].y0)
    n = len(els)
    if n < 2:
        return
    F = [el["fit"] for el in els]
    par, plam = [-1] * n, [0.0] * n
    for i in range(n):
        best = None
        for j in range(i):
            a, b_ = F[j], F[i]
            ka, kb = els[j].get("kin"), els[i].get("kin")
            if ka != kb and (isinstance(ka, tuple) or isinstance(kb, tuple)):   # 표의 머리줄과 본문 칸, 표와 표 밖
                continue
            ov = min(a.x0 + a.W, b_.x0 + b_.W) - max(a.x0, b_.x0)
            gap = b_.y0 - (a.y0 + a.H)
            hr = max(els[i]["size"], els[j]["size"]) / max(1e-3, min(els[i]["size"], els[j]["size"]))
            if min(a.y0 + a.H, b_.y0 + b_.H) - max(a.y0, b_.y0) > 0.6 * min(a.H, b_.H) and -ov < 3 * max(a.H, b_.H) and hr <= 1.3:
                best = (-1e6 - ov, j, 1.0)   # 넓은 틈으로 나뉜 같은 줄의 토막: 윗줄보다 먼저
                continue
            if ov < 0.5 * min(a.W, b_.W) or gap < -0.5 * a.H or gap > 2.5 * max(a.H, b_.H) or hr > 1.3:
                continue
            if best is None or best[0] > -1e5 and gap < best[0]:
                best = (gap, j, hr)
        if best is not None:
            par[i] = best[1]
            plam[i] = lam * (0.4 if best[2] > 1.12 else 1.0) * (0.6 if best[0] > 1.2 * F[i].H else 1.0)
    last = {}
    for i in range(n):
        k_ = els[i].get("kin")
        if k_ is None:
            continue
        if par[i] < 0:
            for j in reversed(last.get(k_, [])[-6:]):
                if max(els[i]["size"], els[j]["size"]) <= 1.12 * max(1e-3, min(els[i]["size"], els[j]["size"])):
                    par[i], plam[i] = j, tie * lam
                    break
        last.setdefault(k_, []).append(i)
    root = list(range(n))
    for i in range(n):
        if par[i] >= 0:
            root[i] = root[par[i]]
    comps = defaultdict(list)
    for i in range(n):
        comps[root[i]].append(i)
    n_new = 0
    for ids in comps.values():
        if len(ids) < 2 or len({id(els[i]["face"]) for i in ids}) < 2:
            continue
        w = defaultdict(float)
        for i in ids:
            w[els[i]["face"]] += len(els[i]["text"]) * max(0.1, els[i]["score"])
        cands = [fc for fc, _ in sorted(w.items(), key=lambda kv: -kv[1])[:5]]
        for fc in cands[:2]:   # 많이 쓰인 글꼴의 보통·굵게 짝
            for q in faces:
                if q.family == fc.family and q.italic == fc.italic and q.weight in (400, 500, 600, 700) and q not in cands and len(cands) < 9:
                    cands.append(q)
        U = {}
        for i in ids:
            f, el = F[i], els[i]
            need_ = set(scripts_of(el["text"]))
            def val(fc):   # 낱말 맞춤 점수 - 잉크 양 벌점
                w_ = f.wfine(fc)
                return None if w_ is None else w_[0] - f.mass_off(dict(face=fc, s=w_[1])) - twin_off(fc)
            mine = val(el["face"])
            if mine is None:
                mine = f.result["score"] - f.mass_off(f.result) - twin_off(el["face"])
            vals = {}
            for k, fc in enumerate(cands):
                v_ = mine if fc is el["face"] else (val(fc) if face_ok(fc, need_, el["text"]) else None)
                if v_ is None or v_ < mine - 0.3:
                    continue
                vals[k] = v_
            own_k = -1   # 제 글꼴이 후보에 없으면 그대로 두는 선택
            if el["face"] not in cands:
                vals[own_k] = mine
            top = max(vals.values()) if vals else 0.0
            sq = math.sqrt(min(40, max(1, len(el["text"].replace(" ", "")))))
            # 맞는 글꼴이 없어 모두 점수가 낮은 줄(.5~.7)에서 점수 차이는 거의 우연이다 → 그만큼 덜 믿고 이웃을 따른다
            sure = float(np.clip((top - 0.5) / 0.4, 0.2, 1.0))
            # 이웃을 따르는 것은 점수가 비길 때의 일이다. 제자리에서 잘 맞는 글꼴(.8 넘게)이 있는데 0.1 넘게 나빠지면 다른 글꼴로 인쇄한 줄이다
            # (1061: 원본과 맞대어 보니 본문 옆의 고딕 이름표·표가 .90 → .67이 되면서도 본문 명조로 바뀌었다)
            U[i] = {k: (top - v) * sq * sure + (12.0 * max(0.0, top - v - 0.1) if top > 0.8 else 0.0) for k, v in vals.items()}
        kids = defaultdict(list)
        for i in ids:
            if par[i] >= 0:
                kids[par[i]].append(i)
        cost, pickc = {}, {}
        def turn(a, b):   # 이웃과 글꼴이 달라지는 벌점의 배수. 같은 글꼴의 굵기만 다른 것(작은 제목과 본문)은 흔한 일이라 절반
            if a == b and a >= 0:
                return 0.0
            return 0.5 if a >= 0 and b >= 0 and cands[a].family == cands[b].family else 1.0
        for i in reversed(ids):   # 아래 줄부터(자식은 늘 뒤에 있다)
            cost[i] = {}
            for k, u_ in U[i].items():
                c = u_
                for ch in kids[i]:
                    kk = min(cost[ch], key=lambda q: cost[ch][q] + turn(q, k) * plam[ch])
                    pickc[ch, k] = kk
                    c += cost[ch][kk] + turn(kk, k) * plam[ch]
                cost[i][k] = c
        sel = {}
        for i in ids:
            sel[i] = min(cost[i], key=cost[i].get) if par[i] < 0 else pickc[i, sel[par[i]]]
            k = sel[i]
            if k < 0 or cands[k] is els[i]["face"]:
                continue
            rr = F[i].fine(cands[k])
            if rr is None:
                continue
            els[i].update(face=cands[k], size=rr["size"], x=rr["x"], y=rr["y"], wsp=rr["wsp"], score=rr["score"])
            F[i].result = rr
            n_new += 1
    stats["neighbor_fonts"] = n_new
    log(f"    이웃 줄과 글꼴 맞추기: {n_new}줄")


def unify_roles(texts, faces, stats):
    """쪽에서 같은 구실을 하는 줄끼리 글꼴·크기·밑줄 자리를 하나로(1055, 사용자: "봄 여름 가을 겨울 저런 것도 통일될 수 있도록").
    구실은 el["role"](layout.role). 짧은 글은 한 줄만 보면 증거가 약해 글꼴도 크기도 제각각이 되지만, 함께 보면 하나로 정해진다."""
    groups = defaultdict(list)
    for el in texts:
        if el.get("role") and el.get("fit") is not None and el["fit"].result is not None and not getattr(el["fit"], "lock_face", False):
            groups[el["role"]].append(el)
    n_face = n_size = n_line = 0
    page = defaultdict(float)
    for el in texts:
        page[el["face"]] += len(el["text"]) * max(0.1, el["score"])
    main_ = [fc for fc, _ in sorted(page.items(), key=lambda kv: -kv[1])[:3]]
    letters = lambda t: max(1, len(t.replace(" ", "")))

    def put(el, rr):
        el.update(face=rr["face"], size=rr["size"], x=rr["x"], y=rr["y"], wsp=rr["wsp"], score=rr["score"])
        el["fit"].result = rr
    for role_, all_ in sorted(groups.items(), key=lambda kv: str(kv[0])):
        # 크기가 비슷한 것끼리(같은 구실이라도 크기가 뚜렷이 다르면 다른 무리)
        all_.sort(key=lambda el: el["size"])
        parts, lim = [], 1.05 if role_[0] == "본문" else 1.12
        for el in all_:
            if parts and el["size"] <= lim * parts[-1][-1]["size"] and el["size"] <= 1.3 * parts[-1][0]["size"]:
                parts[-1].append(el)
            else:
                parts.append([el])
        for g in parts:
            if len(g) < 2:
                continue
            if role_[0] != "본문" and len({id(el["face"]) for el in g}) > 1:
                pool = list(dict.fromkeys([el["face"] for el in sorted(g, key=lambda e: -e["score"] * letters(e["text"]))]))[:6]
                pool += [fc for fc in main_ if fc not in pool]
                pool += [q for q in faces if q.family in {fc.family for fc in pool[:3]} and q.weight in (400, 700) and not q.italic and q not in pool]
                val = []
                for el in g:
                    need_, f, row = set(scripts_of(el["text"])), el["fit"], {}
                    for k, fc in enumerate(pool):
                        if fc is el["face"] or face_ok(fc, need_, el["text"]):
                            w_ = f.wfine(fc)
                            if w_ is not None:
                                row[k] = w_[0] - f.mass_off(dict(face=fc, s=w_[1])) - twin_off(fc) + (0.006 if fc in main_ else 0.0)
                    val.append(row)
                left = list(range(len(g)))
                for _ in range(3):   # 무리에서 가장 잘 맞는 글꼴을 정하고, 그 글꼴로는 안 되는 줄(정말 굵은 줄)만 남겨 되풀이
                    if len(left) < 2:
                        break
                    tot = {}
                    for k in range(len(pool)):
                        tot[k] = sum(math.sqrt(letters(g[i]["text"])) * (val[i].get(k, -0.3) - max(val[i].values(), default=0.0)) for i in left)
                    k = max(tot, key=tot.get)
                    rest = []
                    for i in left:
                        el, top = g[i], max(val[i].values(), default=0.0)
                        tol = min(0.09, 0.02 + 0.13 / math.sqrt(letters(el["text"]))) + (0.08 if top < 0.7 else 0.0)
                        if k not in val[i] or val[i][k] < top - tol:
                            rest.append(i)
                        elif pool[k] is not el["face"]:
                            rr = el["fit"].fine(pool[k])
                            if rr is not None:
                                put(el, rr)
                                n_face += 1
                    if len(rest) == len(left):
                        break
                    left = rest
            by = defaultdict(list)
            for el in g:
                by[id(el["face"])].append(el)
            for same in by.values():
                if len(same) < 2:
                    continue
                o = sorted(same, key=lambda e: e["size"])
                cw = np.cumsum([min(12, letters(e["text"])) for e in o])
                med = o[int(np.searchsorted(cw, cw[-1] / 2))]["size"]
                for el in same:
                    if 0.002 * med < abs(el["size"] - med) <= (0.05 if role_[0] == "본문" else 0.13) * med:
                        f, s = el["fit"], med / REF
                        rr = f.refit(el["face"], s, f.implied_delta(el["face"], s) if f.nsp else 0.0)
                        if rr is not None and rr["score"] >= el["score"] - (0.02 + 0.12 / math.sqrt(letters(el["text"]))):
                            put(el, rr)
                            n_size += 1
            if role_[0] != "본문":   # 한 줄에 나란히 놓인 것들은 밑줄 자리도 같게(축의 눈금, 표의 한 행)
                o = sorted(g, key=lambda e: e["y"])
                i = 0
                while i < len(o):
                    k = i
                    while k + 1 < len(o) and o[k + 1]["y"] - o[i]["y"] <= 0.14 * o[i]["size"]:
                        k += 1
                    if k > i:
                        y_ = float(np.median([e["y"] for e in o[i:k + 1]]))
                        for e in o[i:k + 1]:
                            if e["y"] != y_:
                                e["y"] = e["fit"].result["y"] = y_
                                n_line += 1
                    i = k + 1
    stats["roles"] = dict(face=n_face, size=n_size, line=n_line)
    log("    같은 구실끼리 맞춤: " + ", ".join(f"{'·'.join(str(q) for q in k[:1])} {len(v)}줄" for k, v in groups.items()) + f" → 글꼴 {n_face}줄, 크기 {n_size}줄, 자리 {n_line}줄")


def _page_faces(texts):
    page = defaultdict(float)
    for el in texts:
        page[el["face"]] += len(el["text"].replace(" ", "")) * max(0.1, el["score"])
    return [fc for fc, _ in sorted(page.items(), key=lambda kv: -kv[1])[:3]]


def _one_face(els, main_, wide=False):
    """한 문단(wide: 쪽 전체의 같은 크기 본문)의 글꼴을 통계로 하나 고른다(1060, 사용자: "같은 문단 안에 있으면 기본적으로 완전 다른 것
    아닌 이상 같은 글꼴로, 통계적으로 글꼴을 골라"). 줄마다 1등을 뽑지 않고 후보마다 여러 줄의 점수를 합쳐 고른 뒤, 그 글꼴이
    터무니없이 안 맞는 줄(굵은 강조, 기울임, 다른 문자)만 제 글꼴로 남긴다. 바꾼 줄의 수를 돌려준다"""
    els = [el for el in els if el.get("fit") is not None and el["fit"].result is not None and not getattr(el["fit"], "lock_face", False)]
    if len(els) < 2 or len({id(el["face"]) for el in els}) < 2:
        return 0
    n_ = lambda el: max(1, len(el["text"].replace(" ", "")))

    def val(el, fc):
        f = el["fit"]
        if fc is not el["face"] and not face_ok(fc, set(scripts_of(el["text"])), el["text"]):
            return None
        w_ = f.wfine(fc)
        return None if w_ is None else w_[0] - f.mass_off(dict(face=fc, s=w_[1])) - twin_off(fc)
    use = defaultdict(float)
    for el in els:
        use[el["face"]] += n_(el) * max(0.1, el["score"])
    pool = [fc for fc, _ in sorted(use.items(), key=lambda kv: -kv[1])[:4]]
    pool += [fc for fc in main_[:2] if fc not in pool]
    # 증거는 긴 줄에서(글자가 많을수록 확실하다). 쪽 전체로 볼 때는 여기저기서 고르게
    ev = sorted(els, key=lambda el: -n_(el))[:12 if wide else 7]
    tot, cnt = {}, {}
    rows = [{fc: val(el, fc) for fc in pool} for el in ev]
    for fc in pool:
        q = [(math.sqrt(n_(el)), r_[fc] - max(v for v in r_.values() if v is not None)) for el, r_ in zip(ev, rows) if r_[fc] is not None]
        cnt[fc] = sum(a for a, _ in q)
        # 한두 줄에서 크게 어긋난 것(강조한 줄)이 전체를 흔들지 않게 깎이는 정도를 묶는다
        tot[fc] = sum(a * max(-0.12, b) for a, b in q) / max(1e-6, cnt[fc]) - (0.0 if cnt[fc] >= 0.7 * sum(math.sqrt(n_(el)) for el in ev) else 1.0)
    said = "".join(el["text"] for el in els)      # 문단에 나온 기호(φ)가 없는 글꼴은 뒤로: 그 줄만 다른 글꼴이 되지 않게
    dom = max(pool, key=lambda fc: tot[fc] + (0.004 if fc in main_[:1] else 0.0) - (0.0 if has_signs(fc, said) else 0.05))
    n = 0
    for el in els:
        own = el["face"]
        if own is dom:
            continue
        a, b = val(el, dom), val(el, own)
        if a is None:
            continue
        tol = (0.045 if wide else 0.07) + 0.15 / math.sqrt(n_(el)) + (0.05 if el.get("fallback") else 0.0)
        if abs(own.weight - dom.weight) >= 200 or bool(own.italic) != bool(dom.italic):       # 굵게·기울여 강조한 것은 뚜렷할 때만 지킨다
            tol = 0.02 + 0.08 / math.sqrt(n_(el))
        if b is not None and a < b - tol:
            continue
        rr = el["fit"].fine(dom)
        if rr is not None:
            el.update(face=dom, size=rr["size"], x=rr["x"], y=rr["y"], wsp=rr["wsp"], score=rr["score"])
            el["fit"].result = rr
            n += 1
    return n


def _one_size(els):
    """한 문단에서 같은 글꼴이 된 줄들의 크기를 하나로(글자 수로 무게를 둔 가운데 값에서 9% 안). 맞춘 줄의 수"""
    by, n = defaultdict(list), 0
    for el in els:
        if el.get("fit") is not None and el["fit"].result is not None:
            by[id(el["face"])].append(el)
    for same in by.values():
        if len(same) < 2:
            continue
        o = sorted(same, key=lambda e: e["size"])
        cw = np.cumsum([max(1, len(e["text"])) for e in o])
        med = o[int(np.searchsorted(cw, cw[-1] / 2))]["size"]
        for el in same:
            q = abs(el["size"] / med - 1)
            if not 0.003 < q <= 0.09:
                continue
            f, s = el["fit"], med / REF
            rr = f.refit(el["face"], s, f.implied_delta(el["face"], s) if f.nsp else 0.0)
            nc = max(1, len(el["text"].replace(" ", "")))
            if rr is not None and rr["score"] >= el["score"] - (0.02 + 0.08 / math.sqrt(nc)):
                el.update(size=rr["size"], x=rr["x"], y=rr["y"], wsp=rr["wsp"], score=rr["score"])
                f.result = rr
                n += 1
    return n


def _gray_fit(el, gray):
    """스캔의 명암 그대로(흑백으로 가르기 전) 오린 줄. 굵기는 이것으로 재야 맞다: 흑백 획은 옅게 찍히면 야위고 겹치면 살찐다"""
    import ranked
    f = el["fit"]
    s, x0 = ranked.gray_line(gray, (f.x0, f.y0, f.x0 + f.W, f.y0 + f.H))
    if s is None or not (s > 0.4).any():
        return None
    ys, xs = np.nonzero(s > 0.4)
    keep, LineFit.inkmap = LineFit.inkmap, None      # 쪽의 검정에 맞춰 고친 그림(inkmap)이 아니라 찍힌 그대로로 잰다
    try:
        g = LineFit(el["text"], el["text"].split(" "), s[ys.min():ys.max() + 1, xs.min():xs.max() + 1], x0 + int(xs.min()), f.y0 + int(ys.min()))
    finally:
        LineFit.inkmap = keep
    g.sigma = 1.0
    return g


def true_weight(texts, faces, gray):
    """줄마다 스캔의 명암으로 굵기를 다시 본다(1061: 굵은 제목 'The Dance That Draws a Map'과 표의 머리 칸이 보통 굵기로 바뀌었다).
    작은 글자는 번져서 다 굵어 보이므로, 그 쪽에서 크기가 비슷한 줄들이 번진 만큼(가운데 값)을 빼고 견준다.
    스캔이 13% 넘게 짙은 줄만, 같은 글꼴의 더 굵은 것이 뚜렷이 더 맞을 때 바꾼다. 굵게 바꿀 줄들은 한 굵기로. 바꾼 줄의 수"""
    nc = lambda el: len(el["text"].replace(" ", ""))
    L = []
    for el in texts:
        if el.get("fit") is None or el["fit"].result is None or getattr(el["fit"], "lock_face", False) or nc(el) < 2 or re.fullmatch(r"\W*|\d{1,2}[.)]", el["text"].strip()):
            continue
        g = _gray_fit(el, gray)
        if g is None or float(g.mat.sum()) < 1:
            continue

        def ink(fc, size, g=g):
            r = g.ref(fc, cuts=False)
            return math.log(max(1e-3, float(r[0].sum()) * (size / REF) ** 2 / float(g.mat.sum()))) if r else None
        k = ink(el["face"], el["size"])
        if k is not None:
            L.append((el, g, ink, k))
    body = sum(nc(q[0]) * q[0]["size"] for q in L) / max(1, sum(nc(q[0]) for q in L))
    todo, vote = [], defaultdict(lambda: defaultdict(float))
    for el, g, ink, k in L:
        own = el["face"]
        peer = [q[3] for q in L if q[0] is not el and abs(q[0]["size"] / el["size"] - 1) < (0.13 if el["size"] >= body else 0.06) and 350 <= q[0]["face"].weight <= 450]
        if len(peer) < 4 and el["size"] < 0.95 * body:
            continue                              # 견줄 줄이 없는 작은 글자는 번진 것인지 굵은 것인지 알 수 없다
        base = float(np.clip(np.median(peer), -0.3, 0.1)) if len(peer) >= 4 else 0.0
        if not -0.7 < k - base < -0.13:           # 터무니없이 짙은 것은 글을 잘못 읽은 줄이다
            continue
        kin = own.family.replace(" CJK", "")      # 폰에 깔린 Noto Sans CJK KR과 넣어 둔 Noto Sans KR은 같은 글꼴
        val = {}
        for q in [own] + [q for q in faces if q is not own and q.family.replace(" CJK", "") == kin and bool(q.italic) == bool(own.italic) and q.weight in ((500, 600, 700) if own.weight >= 350 else (400,))
                          and q.weight > own.weight and face_ok(q, set(scripts_of(el["text"])), el["text"])]:
            w = g.fine(q)
            kq = None if w is None else ink(q, w["size"])
            if kq is not None:
                val[q] = w["score"] - 0.6 * min(0.4, max(0.0, abs(kq - base) - 0.05))
        need = 0.07 + 0.08 / math.sqrt(nc(el))
        if own not in val or max(val.values()) < val[own] + need:
            continue
        todo.append((el, val, need))
        for q, v in val.items():
            vote[kin][q.weight] += (v - val[own]) * math.sqrt(nc(el)) if q is not own else 0.0
    n = 0
    for el, val, need in todo:
        own = el["face"]
        v = vote[own.family.replace(" CJK", "")]
        one = [c for c in val if c.weight == max(v, key=v.get) and val[c] >= val[own] + 0.5 * need]
        q = one[0] if one else max(val, key=val.get)
        rr = el["fit"].fine(q)
        if rr is not None:
            el.update(face=q, size=rr["size"], x=rr["x"], y=rr["y"], wsp=rr["wsp"], score=rr["score"])
            el["fit"].result = rr
            n += 1
    return n


def not_light(texts, faces, gray):
    """옅게 찍힌 쪽은 색 면으로 가른 획이 가늘어져 본문이 통째로 '아주 가는' 굵기로 골라졌다(마루 부리 ExtraLight, 1061).
    스캔의 명암 그대로 본 획과 견줘 보통 굵기가 더 맞으면 그 글꼴의 줄을 모두 보통으로. 바꾼 줄의 수"""
    by, n = defaultdict(list), 0
    for el in texts:
        if el["face"].weight < 350 and el.get("fit") is not None and el["fit"].result is not None and not getattr(el["fit"], "lock_face", False):
            by[id(el["face"])].append(el)
    for els in by.values():
        own = els[0]["face"]
        reg = next((q for q in faces if q.family == own.family and q.weight == 400 and q.italic == own.italic), None)
        ev = sorted((e for e in els if len(e["text"].replace(" ", "")) >= 6), key=lambda e: -len(e["text"]))[:6]
        if reg is None or not ev:
            continue
        d = []
        for el in ev:
            g = _gray_fit(el, gray) if face_ok(reg, set(scripts_of(el["text"])), el["text"]) else None
            if g is None:
                continue
            v = [None if r is None else r["score"] - g.mass_off(r) for r in (g.fine(reg), g.fine(own))]
            if None not in v:
                d.append(v[0] - v[1])
        if not d or float(np.median(d)) <= 0.0:
            continue
        for el in els:
            rr = el["fit"].fine(reg) if face_ok(reg, set(scripts_of(el["text"])), el["text"]) else None
            if rr is not None:
                el.update(face=reg, size=rr["size"], x=rr["x"], y=rr["y"], wsp=rr["wsp"], score=rr["score"])
                el["fit"].result = rr
                n += 1
    return n


def unify_blocks(blocks, fits, texts, stats):
    """한 글상자 안의 글자 줄은 글꼴·크기·색이 분명히 다르지 않으면 하나로 맞춘다.
    - 글꼴: 글상자에서 가장 많이(글자 수×일치도) 쓰인 글꼴로 다른 줄도 그려 보고, 겹침이 거의 줄지 않으면(글자 수에 따른 여유 안) 바꾼다.
      제 글꼴이 그보다 뚜렷이 더 잘 맞는 줄(굵은 제목 등)은 그대로 둔다
    - 크기: 같은 글꼴이 된 줄들의 크기가 5% 안이면 가운데값으로(줄 폭이 맞게 띄어쓰기만 다시 맞춘다)
    - 색: 색 차이가 작으면(Lab 거리 20 안) 한 색으로"""
    by_fit = {id(el["fit"]): el for el in texts}
    n_font = n_size = n_col = 0
    main_ = _page_faces(texts)
    # 먼저 쪽 전체의 본문: 크기가 비슷한 본문 줄은 모두 한 글꼴로 본다(문단마다 따로 고르면 닮은 글꼴 둘이 문단마다 갈렸다)
    body = sorted([el for el in texts if el.get("fit") is not None and el["fit"].result is not None and
                   len(el["text"].replace(" ", "")) >= 8], key=lambda e: e["size"])
    part = []
    for el in body + [None]:
        if part and (el is None or el["size"] > 1.05 * part[-1]["size"] or el["size"] > 1.25 * part[0]["size"]):
            if len(part) >= 4:
                n_font += _one_face(part, main_, wide=True)
            part = []
        part.append(el)
    for B in blocks:
        els = [by_fit[id(fits[j])] for j in B["lines"] if id(fits[j]) in by_fit]
        if len(els) < 2:
            continue
        n_font += _one_face(els, main_)
        n_size += _one_size(els)
        cols = np.array([to_lab(np.asarray(el["bgr"], np.uint8)[None, None])[0, 0] for el in els], np.float32)
        wts = np.float32([len(el["text"]) for el in els])
        # 무채색 잉크끼리의 밝기 차이는 대부분 재는 오차다(획 굵기·흐림에 따라 같은 검정이 회색으로 재진다) → 밝기 차이는 반만 친다.
        # 글상자에서 글자 수로 가장 많이 쓰인 색을 고르고, 그 색과 가까운 줄은 모두 그 색으로(한 문단 안에서 회색·검정 줄이 섞이던 것)
        neu = np.hypot(cols[:, 1], cols[:, 2]) < np.where(cols[:, 0] < 50, 22, 14)

        def cdist(i, j):
            if neu[i] and neu[j]:
                return 0.5 * abs(float(cols[i, 0] - cols[j, 0]))
            return float(np.linalg.norm(cols[i] - cols[j]))
        n_ = len(els)
        sup = [sum(wts[j] for j in range(n_) if cdist(i, j) < 12) for i in range(n_)]
        k0 = int(np.argmax(sup))
        grp = [j for j in range(n_) if cdist(k0, j) < 12]
        c0 = (cols[grp] * wts[grp, None]).sum(0) / wts[grp].sum()
        c = snap_color(c0, True)
        if neu[k0] and not np.asarray(els[k0]["bgr"]).any():
            c = np.array([0, 0, 0], np.uint8)   # 본문이 이미 검정으로 맞춰졌다
        for j, el in enumerate(els):
            if cdist(k0, j) < 30 and not el.get("_own") and not np.array_equal(np.asarray(el["bgr"]), np.asarray(c)):
                el["bgr"] = c
                n_col += 1
    stats.update(blocks=len(blocks), block_font_unified=n_font, block_size_unified=n_size, block_color_unified=n_col)


def harmonize(fits):
    # 크기·띄어쓰기 합의: 같은 글꼴이고 크기가 4% 안에 모인 줄들은 한 문단의 줄들로 보고 값을 통일한다.
    # 줄 하나만으로는 '글자가 조금 작다'와 '띄어쓰기가 조금 좁다'를 가르기 어렵지만, 크기를 함께 정하고 나면
    # 줄 폭(가장 정확히 잴 수 있는 값)에서 띄어쓰기를 역산할 수 있다.
    def wmedian(v, w):
        o = np.argsort(v)
        c = np.cumsum(np.asarray(w, np.float64)[o])
        return float(np.asarray(v)[o][np.searchsorted(c, c[-1] / 2)])

    by_face = defaultdict(list)
    for i, f in enumerate(fits):
        if getattr(f, "result", None):
            by_face[f.result["face"]].append(i)
    for fc, ids in by_face.items():
        ids.sort(key=lambda i: fits[i].result["s"])
        groups = [[ids[0]]]
        for i in ids[1:]:
            if fits[i].result["s"] <= 1.04 * fits[groups[-1][0]].result["s"]:
                groups[-1].append(i)
            else:
                groups.append([i])
        for g in groups:
            if len(g) < 2:
                continue
            s_c = wmedian([fits[i].result["s"] for i in g], [len(fits[i].text) for i in g])
            d_own = {i: fits[i].implied_delta(fc, s_c) if fits[i].nsp else 0.0 for i in g}
            sp = [i for i in g if fits[i].nsp]
            d_c = wmedian([d_own[i] for i in sp], [fits[i].nsp for i in sp]) if sp else 0.0
            if abs(d_c) < 0.02 * REF:
                d_c = 0.0
            for i in g:
                d = d_own[i]
                if fits[i].nsp and abs(d - d_c) < 1.5 / (s_c * fits[i].nsp) + 0.01 * REF:
                    d = d_c  # 문단 공통값과 측정 오차 안에서 같다(양쪽 정렬처럼 줄마다 다른 경우는 제 값을 유지)
                elif abs(d) < 0.035 * REF:
                    d = 0.0
                new = fits[i].refit(fc, s_c, d)
                if new and new["score"] >= fits[i].result["score"] - (0.012 + 0.05 / math.sqrt(max(1, len(fits[i].text)))):
                    fits[i].result = new


# ─────────────────────────────────────────────────────────────────────────────
# 5. 도형: 가설을 그려 보고 맞으면 기본 도형으로
# ─────────────────────────────────────────────────────────────────────────────
SS = 4  # 도형 마스크 슈퍼샘플 배율


def _poly(big, pts, val=255):
    """연속 좌표의 다각형을 SS배 캔버스에 채운다(여러 개면 even-odd)."""
    polys = pts if isinstance(pts, list) else [pts]
    cv2.fillPoly(big, [np.round((np.asarray(q, np.float64) * SS - 0.5) * 8).astype(np.int32) for q in polys], val,
                 lineType=cv2.LINE_8, shift=3)


def rrect_pts(x, y, w, h, r):
    r = max(0.0, min(r, w / 2, h / 2))
    if r < 0.3:
        return np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], np.float64)
    out = []
    for cx, cy, a0 in ((x + w - r, y + r, -90), (x + w - r, y + h - r, 0), (x + r, y + h - r, 90), (x + r, y + r, 180)):
        a = np.radians(np.linspace(a0, a0 + 90, 10))
        out.append(np.stack([cx + r * np.cos(a), cy + r * np.sin(a)], 1))
    return np.vstack(out)


def ellipse_pts(cx, cy, rx, ry, ang=0.0, n=96):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    p = np.stack([rx * np.cos(a), ry * np.sin(a)], 1)
    t = math.radians(ang)
    R = np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]])
    return p @ R.T + [cx, cy]


def shape_mask(el, shape, ox=0.0, oy=0.0):
    """도형 하나를 0..255 알파 마스크로 그린다(검증·미리보기 공용)."""
    m = np.zeros((shape[0] * SS, shape[1] * SS), np.uint8)
    t, sw = el["type"], el.get("sw", 0.0)
    o = np.array([ox, oy])

    def filled_or_stroked(outer, inner):
        if el.get("stroke") is None:
            _poly(m, outer(0.0) - o)
        else:
            _poly(m, outer(sw / 2) - o)
            inn = inner(sw / 2)
            if inn is not None:
                _poly(m, inn - o, 0)
    if t == "rect":
        x, y, w, h, r = el["x"], el["y"], el["w"], el["h"], el.get("rx", 0.0)
        filled_or_stroked(lambda g: rrect_pts(x - g, y - g, w + 2 * g, h + 2 * g, r + g if r > 0.3 else 0),
                          lambda g: rrect_pts(x + g, y + g, w - 2 * g, h - 2 * g, max(0, r - g))
                          if w > 2 * g and h > 2 * g else None)
        if el.get("dash") and el.get("stroke") is not None:      # 점선 상자(1061): 토막 사이를 비운다
            (on, off), g = el["dash"], sw / 2 + 1
            for ax, n_ in ((0, w), (1, h)):
                for v in np.arange(on, n_ - sw, on + off):
                    for c in (y, y + h) if ax == 0 else (x, x + w):
                        p, q = (x + v, c) if ax == 0 else (c, y + v)
                        b = np.array([[p, q - g], [p + off, q - g], [p + off, q + g], [p, q + g]] if ax == 0 else [[p - g, q], [p + g, q], [p + g, q + off], [p - g, q + off]])
                        _poly(m, b - o, 0)
        if el.get("gap"):                        # 테두리 위에 앉은 이름(<보 기>) 자리는 비운다
            s_, a, b = el["gap"]
            yy, g = y if s_ == "t" else y + h, sw / 2 + 1
            _poly(m, np.array([[x + a, yy - g], [x + b, yy - g], [x + b, yy + g], [x + a, yy + g]]) - o, 0)
    elif t == "ellipse":
        cx, cy, rx, ry, a = el["cx"], el["cy"], el["rx"], el["ry"], el.get("angle", 0.0)
        filled_or_stroked(lambda g: ellipse_pts(cx, cy, rx + g, ry + g, a),
                          lambda g: ellipse_pts(cx, cy, rx - g, ry - g, a) if rx > g and ry > g else None)
    elif t == "line":
        p1, p2 = np.array([el["x1"], el["y1"]]), np.array([el["x2"], el["y2"]])
        d = p2 - p1
        L = np.linalg.norm(d) + 1e-9
        nrm = np.array([-d[1], d[0]]) / L * sw / 2
        if el.get("dash"):  # 점선: 토막마다 그린다
            on, off = el["dash"]
            a = 0.0
            while a < L:
                q1, q2 = p1 + d * (a / L), p1 + d * (min(L, a + on) / L)
                _poly(m, np.array([q1 + nrm, q2 + nrm, q2 - nrm, q1 - nrm]) - o)
                a += on + off
        else:
            _poly(m, np.array([p1 + nrm, p2 + nrm, p2 - nrm, p1 - nrm]) - o)
    elif t == "path":
        polys = [flatten_subpath(sp) - o for sp in el["subpaths"]]
        polys = [q for q in polys if len(q) >= 3]
        if polys:
            _poly(m, polys)
    return cv2.resize(m, (shape[1], shape[0]), interpolation=cv2.INTER_AREA)


def _agree(M, R):
    """1px 오차를 허용한 일치도(가는 선도 공정하게)와 IoU."""
    k = np.ones((3, 3), np.uint8)
    a = (M & cv2.dilate(R, k)).sum() / max(1, M.sum())
    b = (R & cv2.dilate(M, k)).sum() / max(1, R.sum())
    return min(a, b), (M & R).sum() / max(1, (M | R).sum())


def corner_radius(F, x, y, w, h, u):
    """속을 메운 네모 마스크 F의 모서리 반지름. 네 모서리마다 바로 옆의 변을 기준으로 대각선으로 비어 있는 길이와 빈 넓이를 재서,
    셋 이상이 비슷하게 둥글 때만 그 값을, 아니면 0(각진 네모). 전에는 네모 전체의 모자란 넓이로 어림해, 종이가 휘거나 테두리가
    거친 각진 상자가 거의 다 둥근 모서리가 됐다(1052, 사용자: "상자를 너무 대부분 둥근 모서리를 가지게")"""
    B = F[y:y + h, x:x + w] > 0
    m = min(w, h)
    if m < 12:
        return 0.0
    rs = []
    for G in (B, B[:, ::-1], B[::-1], B[::-1, ::-1]):
        r = 0.0
        for k in (0.12, 0.25, 0.45):   # 작은 반지름부터: 변을 재는 자리가 둥근 부분을 벗어날 때까지
            k = int(max(6, k * m))
            sp = max(4, k // 2)
            if k + sp > 0.5 * m + 4 and rs is not None and k > 0.3 * m:
                sp = max(3, int(0.5 * m) - k + 3)
            a, b = G[k:k + sp], G[:, k:k + sp]
            a, b = a[a.any(1)], b[:, b.any(0)]
            if not len(a) or not b.shape[1]:
                break
            lx, ty = float(np.median(a.argmax(1))), float(np.median(b.argmax(0)))
            C = G[int(ty):int(ty) + k, int(lx):int(lx) + k]
            t = []
            for d in (-2, -1, 0, 1, 2):
                q = np.diagonal(C, d)
                t.append(float(q.argmax()) + abs(d) / 2 if q.any() else float(len(q)))
            r = min(3.414 * float(np.mean(t)) - 3.414 * 0.6, math.sqrt(float((~C).sum()) / 0.2146))
            if r < 0.8 * k:
                break
        rs.append(max(0.0, r))
    md = float(np.median(rs))
    if md < max(5.0, 5 * u) or sum(v >= max(4.0, 0.5 * md) and v <= 1.8 * md for v in rs) < 3:
        return 0.0
    return min(md, w / 2, h / 2)


def fit_primitive(M, u):
    """이진 마스크 M(여백 포함)에 기본 도형을 맞춰 본다. 맞으면 요소 목록, 아니면 None."""
    cnts, _ = cv2.findContours(M, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return None
    cnt = max(cnts, key=len)
    x, y, bw, bh = cv2.boundingRect(cnt)
    A = int(M.sum())
    filled = np.zeros_like(M)
    cv2.drawContours(filled, [cnt], -1, 1, cv2.FILLED)
    Ao = int(filled.sum())
    hn, hcc, hst, _ = cv2.connectedComponentsWithStats(filled & (1 - M), 4)
    holes = [hst[i] for i in range(1, hn) if hst[i][4] >= max(6, 0.004 * Ao)]
    # 글자를 뺀 자국(색 칸 안의 글자 모양 구멍들): 작은 구멍 여럿은 메우고 맞춘다. 안 메우면 구멍 사이 띠를 '굵은 선'으로
    # 잘못 맞춰 둥근 모서리 칸이 각진 띠가 된다(diag10 노란 '문의' 칸)
    if holes and all(h_[4] < 0.03 * Ao for h_ in holes) and sum(h_[4] for h_ in holes) < 0.3 * Ao:
        M = filled.copy()
        A = Ao
        holes = []
    cands = []

    def r_of():
        r = math.sqrt(max(0.0, bw * bh - Ao) / (4 - math.pi))
        c = corner_radius(filled, x, y, bw, bh, u)
        if r > 0.42 * min(bw, bh) and (c > 0.3 * min(bw, bh) or min(bw, bh) < 12 or abs(bw - bh) < 0.1 * max(bw, bh)):
            return min(r, bw / 2, bh / 2)   # 원에 가깝거나 양 끝이 반원인 알약 모양
        return c

    if not holes:
        (cx, cy), (rw, rh), ang = cv2.minAreaRect(cnt)
        lng, sht = max(rw, rh) + 1, min(rw, rh) + 1
        # 아주 굵은 띠(두께가 글자 높이쯤 넘음)는 선이 아니라 칸이다 — 선 후보에서 뺀다(노란 '문의' 칸이 각진 띠가 됐다)
        if lng >= 5 * sht and lng >= 10 * u and A >= 0.75 * lng * sht and sht <= max(8.0, 20 * u):
            th = math.radians(ang if rw >= rh else ang + 90)
            dx, dy = math.cos(th) * lng / 2, math.sin(th) * lng / 2
            sw = A / lng
            if abs(dy) < max(0.6, 0.004 * lng):
                cands.append(dict(type="line", x1=x, y1=y + bh / 2, x2=x + bw, y2=y + bh / 2, sw=A / bw, stroke=1))
            elif abs(dx) < max(0.6, 0.004 * lng):
                cands.append(dict(type="line", x1=x + bw / 2, y1=y, x2=x + bw / 2, y2=y + bh, sw=A / bh, stroke=1))
            else:
                cands.append(dict(type="line", x1=cx + .5 - dx, y1=cy + .5 - dy, x2=cx + .5 + dx, y2=cy + .5 + dy,
                                  sw=sw, stroke=1))
        r = r_of()
        round_ = r > 0.42 * min(bw, bh) and abs(bw - bh) < 0.1 * max(bw, bh)  # 사실상 원 → 타원 후보에 맡긴다
        if not round_:
            cands.append(dict(type="rect", x=x, y=y, w=bw, h=bh, rx=r))
        cands.append(dict(type="ellipse", cx=x + bw / 2, cy=y + bh / 2, rx=bw / 2, ry=bh / 2))
        if len(cnt) >= 12 and min(bw, bh) >= 8:
            (ex, ey), (ea, eb), eang = cv2.fitEllipse(cnt)
            if abs((eang + 45) % 90 - 45) > 4 and max(ea, eb) < 2 * max(bw, bh):
                cands.append(dict(type="ellipse", cx=ex + .5, cy=ey + .5, rx=ea / 2 + .5, ry=eb / 2 + .5, angle=eang))
    elif len(holes) == 1 and holes[0][4] >= 0.25 * Ao:
        hx, hy, hw, hh, _ = holes[0]
        gaps = np.array([hx - x, hy - y, x + bw - hx - hw, y + bh - hy - hh], np.float64)
        t = float(np.median(gaps))
        r = r_of()
        not_round = not (r > 0.42 * min(bw, bh) and abs(bw - bh) < 0.1 * max(bw, bh))
        if t >= 1 and np.abs(gaps - t).max() <= max(1.5, 0.4 * t):
            if not_round:
                cands.append(dict(type="rect", x=x + t / 2, y=y + t / 2, w=bw - t, h=bh - t,
                                  rx=max(0.0, r - t / 2) if r else 0.0, sw=t, stroke=1))
            cands.append(dict(type="ellipse", cx=x + bw / 2, cy=y + bh / 2, rx=(bw - t) / 2, ry=(bh - t) / 2,
                              sw=t, stroke=1))
        elif t >= 1 and not_round and np.abs(gaps - t).max() <= max(2.5, 0.9 * t):
            # 손으로 그렸거나 번진 상자: 변마다 굵기가 조금씩 달라도 직사각형으로 본다(굵기는 가운데값)
            cands.append(dict(type="rect", x=x + t / 2, y=y + t / 2, w=bw - t, h=bh - t,
                              rx=max(0.0, r - t / 2) if r else 0.0, sw=t, stroke=1))
    best = None
    for el in cands:
        ag, iou = _agree(M, (shape_mask(el, M.shape) >= 128).astype(np.uint8))
        if el["type"] == "rect" and el.get("rx", 0) > 0 and not el.get("stroke"):
            # 둥근 모서리 반지름은 넓이로 어림하면 테두리가 거칠 때 크게 나온다 → 몇 가지를 그려 보고 가장 잘 맞는 것으로
            for fct in (0.3, 0.45, 0.6, 0.75, 0.9):
                e2 = dict(el, rx=el["rx"] * fct)
                a2, i2 = _agree(M, (shape_mask(e2, M.shape) >= 128).astype(np.uint8))
                if i2 > iou:
                    el, ag, iou = e2, a2, i2
        # 웬만한 도형은 직사각형으로: 직사각형은 조금 덜 맞아도 받고, 비슷하면 직사각형을 고른다
        # 모서리가 아주 둥근 '직사각형'(반지름이 짧은 변의 4분의 1 넘음)은 사실상 덩어리 — 덤도 없고 기준도 다른 도형과 같게
        # (행성의 반원 지붕이 둥근 네모로 맞춰져 모서리가 원 밖으로 삐져나왔다 — diag10)
        is_rect = el["type"] == "rect" and el.get("rx", 0) <= 0.25 * min(el["w"], el["h"])
        thr = (0.88 if is_rect else 0.93) if el.get("stroke") else (0.94 if is_rect else 0.965)
        key = iou + (0.015 if is_rect else 0.0)
        if ag >= thr and (best is None or key > best[0]):
            best = (key, el)
    if best:
        iou, el = best
        if el["type"] == "rect" and el.get("rx", 0) <= 0.25 * min(el["w"], el["h"]):
            iou -= 0.015   # 고를 때 준 덤은 빼고 모서리 반지름을 견준다
        if el["type"] == "ellipse" and abs(el["rx"] - el["ry"]) < 0.08 * max(el["rx"], el["ry"]):
            # 이심률이 낮은 타원은 거의 다 원이다(사진의 원근으로 조금 눌린 원): 원으로, 회전은 의미 없다
            r_ = (el["rx"] + el["ry"]) / 2
            el = {k_: v_ for k_, v_ in el.items() if k_ != "angle"}
            el["rx"] = el["ry"] = r_
            best = (iou, el)
        if el["type"] == "rect" and el.get("rx", 0) > 0:  # 모서리 반지름은 넓이로 어림한 값 주변을 그려 보고 고른다
            for f in (0.45, 0.55, 0.65, 0.75, 0.85, 0.93, 1.07, 1.15):
                e2 = dict(el, rx=el["rx"] * f)
                i2 = _agree(M, (shape_mask(e2, M.shape) >= 128).astype(np.uint8))[1]
                if i2 > iou:
                    iou, best = i2, (i2, e2)
        return [best[1]]
    # 가로·세로 직선 묶음(표, 칸막이가 있는 상자)
    Lmin = int(max(14 * u, 14))
    hor = cv2.morphologyEx(M, cv2.MORPH_OPEN, np.ones((1, Lmin), np.uint8))
    ver = cv2.morphologyEx(M, cv2.MORPH_OPEN, np.ones((Lmin, 1), np.uint8))
    els = []
    for img, horiz in ((hor, True), (ver, False)):
        n, cc, st, _ = cv2.connectedComponentsWithStats(img, 8)
        for i in range(1, n):
            lx, ly, lw, lh, la = st[i]
            if horiz and lh <= max(3, 0.25 * lw):
                els.append(dict(type="line", x1=lx, y1=ly + lh / 2, x2=lx + lw, y2=ly + lh / 2, sw=la / lw, stroke=1))
            elif not horiz and lw <= max(3, 0.25 * lh):
                els.append(dict(type="line", x1=lx + lw / 2, y1=ly, x2=lx + lw / 2, y2=ly + lh, sw=la / lh, stroke=1))
    if len(els) >= 2:
        R = np.zeros_like(M)
        for el in els:
            R |= (shape_mask(el, M.shape) >= 128).astype(np.uint8)
        if _agree(M, R)[0] >= 0.95:
            sws = np.array([e["sw"] for e in els])
            if sws.max() <= 1.6 * sws.min():  # 같은 굵기로 그린 선들로 보고 중앙값으로 통일
                for e in els:
                    e["sw"] = float(np.median(sws))
            return _lines_to_rect(els, x, y, bw, bh)
    return _circle_split(M, u)


def _circle_split(M, u):
    """한 덩어리 안에 원(테두리)과 다른 획이 붙어 있으면(고리 있는 행성: 원 + 고리) 원을 따로 떼어 낸다.
    돌려주는 값: [원, 나머지 조각들(기본 도형 또는 경로)…] 또는 None."""
    h, w = M.shape
    if min(h, w) < 20 or M.sum() < 60:
        return None
    dist = cv2.distanceTransform(M, cv2.DIST_L2, 3)
    t = float(2 * np.median(dist[dist > 0.5])) if (dist > 0.5).any() else 2.0
    g = cv2.GaussianBlur((M * 255).astype(np.uint8), (5, 5), 1.5)
    cs = cv2.HoughCircles(g, cv2.HOUGH_GRADIENT, dp=1.2, minDist=max(h, w) / 4.0, param1=120, param2=16,
                          minRadius=int(max(8, 5 * u)), maxRadius=int(max(h, w) / 2) + 2)
    if cs is None:
        return None
    Md = cv2.dilate(M, np.ones((3, 3), np.uint8))
    ang = np.linspace(0, 2 * np.pi, 144, endpoint=False)

    def cover(cx, cy, r):
        xs = np.round(cx + r * np.cos(ang)).astype(int)
        ys = np.round(cy + r * np.sin(ang)).astype(int)
        ok = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
        return float(Md[ys[ok], xs[ok]].sum()) / len(ang)

    best = None
    for cx, cy, r in cs[0][:6]:
        for dr in (-2, -1, 0, 1, 2):
            c = cover(cx, cy, r + dr)
            if best is None or c > best[0]:
                best = (c, float(cx), float(cy), float(r + dr))
    if best is None or best[0] < 0.8:
        return None
    _, cx, cy, r = best
    # 테두리의 굵기는 테두리에서 잰다: 반쪽을 칠한 달은 칠한 쪽이 '두께'에 섞여 굵은 고리가 됐다(1060)
    rs_ = np.arange(-0.6 * r, 6 * u + 3, 0.5)
    X_ = np.clip(np.round(cx + (r + rs_[:, None]) * np.cos(ang)).astype(int), 0, w - 1)
    Y_ = np.clip(np.round(cy + (r + rs_[:, None]) * np.sin(ang)).astype(int), 0, h - 1)
    on_ = M[Y_, X_] > 0
    z_ = int(np.argmin(np.abs(rs_)))
    run_ = []
    for k_ in range(on_.shape[1]):
        c_ = on_[:, k_]
        j_ = next((z_ + s_ * d_ for d_ in range(5) for s_ in (1, -1) if c_[z_ + s_ * d_]), None)
        if j_ is None:
            continue
        a_ = b_ = j_
        while a_ > 0 and c_[a_ - 1]:
            a_ -= 1
        while b_ + 1 < len(c_) and c_[b_ + 1]:
            b_ += 1
        run_.append(((b_ - a_ + 1) * 0.5, 0.5 * (rs_[a_] + rs_[b_])))
    if len(run_) > 40:
        run_ = np.array(run_)
        thin_ = run_[run_[:, 0] <= np.percentile(run_[:, 0], 40)]
        if float(np.median(thin_[:, 0])) < t:
            t = float(np.median(thin_[:, 0]))
            r += float(np.clip(np.median(thin_[:, 1]), -2, 2))
    # 속이 찬 덩어리(색칠한 지구 등)는 테두리 원이 아니다: 두께가 반지름에 가깝거나 안쪽이 대부분 칠해져 있으면
    # 굵은 고리로 맞추지 않는다(교과서 '여름' 지구가 가운데 흰 구멍 난 굵은 고리가 됐다)
    if t > 0.6 * r:
        return None
    ri = r - t / 2 - 1.5
    if ri > 2:
        yy, xx = np.ogrid[:h, :w]
        inside = (xx - cx) ** 2 + (yy - cy) ** 2 <= ri * ri
        if inside.sum() and float(M[inside].mean()) > 0.5:
            return None
    circ = dict(type="ellipse", cx=cx + 0.5, cy=cy + 0.5, rx=r, ry=r, sw=max(1.0, t), stroke=1)
    cm = (shape_mask(circ, M.shape) >= 128).astype(np.uint8)
    cm = cv2.dilate(cm, np.ones((5, 5), np.uint8))
    rest = M & (1 - cm)
    explained = int((M & cm).sum())
    if explained < 0.25 * M.sum() or rest.sum() < 0.05 * M.sum():
        return None   # 원뿐이거나(이미 위에서 맞췄어야 함) 원이 거의 없는 덩어리
    # 칠한 반쪽은 테두리에 닿아 있다: 떼어 내며 깎인 가장자리를 원 안에서 되돌린다(1060, 반달과 테두리 사이에 흰 틈)
    fat = cv2.dilate(cv2.erode(rest, np.ones((5, 5), np.uint8)), np.ones((5, 5), np.uint8)) & rest
    if fat.any():
        yy, xx = np.ogrid[:h, :w]
        rest |= cv2.dilate(fat, np.ones((9, 9), np.uint8)) & M & ((xx - cx) ** 2 + (yy - cy) ** 2 <= (r + 0.2 * t) ** 2).astype(np.uint8)
    out = [circ]
    n, lab, st, _ = cv2.connectedComponentsWithStats(rest, 8)
    for i in range(1, n):
        if st[i][4] < max(8, 2 * t * t):
            continue
        P = (lab == i).astype(np.uint8)
        sub = None
        if P.sum() < 0.9 * M.sum():
            sub = fit_primitive(P, u)
        if sub is None:
            subs = trace_mask(P)
            sub = [dict(type="path", subpaths=subs)] if subs else []
        out += sub
    return out


def _glyph_core(M, g):
    """읽지 못한 글자 조각의 마스크를 원래 획 굵기로 줄인다. 색 나누기 마스크는 번진 가장자리까지 잉크로 넣어
    그대로 따면 글자가 굵어지고 '을'·'를'의 속이 메워졌다(교과서 예시 탐구 칸). 바탕 밝기와 가장 진한 잉크의
    가운데를 경계로 다시 자른다. 너무 많이 줄면(옅은 색 글자 등) 그대로 둔다."""
    if g is None or g.shape != M.shape or not M.any():
        return M
    m = M > 0
    ring = cv2.dilate(M, np.ones((5, 5), np.uint8), iterations=2).astype(bool) & ~m
    if ring.sum() < 8:
        return M
    paper = float(np.median(g[ring]))
    core = float(np.percentile(g[m], 5))
    if paper - core < 40:
        return M
    M2 = (m & (g < (paper + core) / 2)).astype(np.uint8)
    return M2 if M2.sum() >= 0.3 * m.sum() else M


def trace_gray(M, g, up=4, tol=0.2, free=None):
    """가는 획(손글씨·못 읽은 글자)의 윤곽을 0/1 마스크가 아니라 원래 밝기에서 딴다: 바탕과 잉크의 가운데 밝기를 지나는 선.
    마스크를 다듬어 따면 2~3px 굵기의 획이 삐죽삐죽해지고 좁은 속이 메워졌다(1051). 옅은 획은 그 자리 진하기의 절반을 경계로
    삼아 가는 가로획이 끊기지 않는다. 바탕과 차이가 작으면 None(예전 방식으로)."""
    if g is None or g.shape != M.shape or not M.any():
        return None
    m = M > 0
    ring = cv2.dilate(M, np.ones((5, 5), np.uint8), iterations=2).astype(bool) & ~m
    if ring.sum() < 8:
        return None
    paper, ink = float(np.median(g[ring])), float(np.percentile(g[m], 5))
    if paper - ink < 40:
        return None
    t = np.clip((paper - g.astype(np.float32)) / (paper - ink), 0, 1.1)
    # free(아무 요소도 아니거나 같은 글자 줄인 자리)가 있으면 3px까지 번져 나가며 딴다: 색 나누기에서 떨어져 나간 옅은 획을 되찾는다
    t[(cv2.dilate(M, np.ones((3, 3), np.uint8)) == 0) if free is None else ~(m | free & (cv2.dilate(M, np.ones((9, 9), np.uint8)) > 0))] = 0
    thr = np.clip(0.58 * cv2.GaussianBlur(cv2.dilate(t, np.ones((5, 5), np.uint8)), (5, 5), 0), 0.25, 0.58)
    big = cv2.GaussianBlur(cv2.resize(t - thr, None, fx=up, fy=up, interpolation=cv2.INTER_CUBIC), (0, 0), up * 0.35)
    subs = []
    for c in cv2.findContours((big > 0).astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)[0]:
        if len(c) < 3 * up:
            continue
        sp = fit_closed((c.reshape(-1, 2).astype(np.float64) + 0.5) / up, tol, 2, int(round(1.4 * up)))
        if sp and len(sp) >= 3:
            subs.append(sp)
    return subs or None


def _lines_to_rect(els, x, y, bw, bh):
    """직선 묶음에서 바깥 테두리 4개를 찾으면 <rect> 하나로 합친다."""
    tol = lambda e: 2.0 + e["sw"]
    hs = [e for e in els if abs(e["y1"] - e["y2"]) < 1e-6 and abs(e["x1"] - x) < tol(e) and abs(e["x2"] - x - bw) < tol(e)]
    vs = [e for e in els if abs(e["x1"] - e["x2"]) < 1e-6 and abs(e["y1"] - y) < tol(e) and abs(e["y2"] - y - bh) < tol(e)]
    top = [e for e in hs if abs(e["y1"] - e["sw"] / 2 - y) < tol(e)]
    bot = [e for e in hs if abs(e["y1"] + e["sw"] / 2 - y - bh) < tol(e)]
    lef = [e for e in vs if abs(e["x1"] - e["sw"] / 2 - x) < tol(e)]
    rig = [e for e in vs if abs(e["x1"] + e["sw"] / 2 - x - bw) < tol(e)]
    if top and bot and lef and rig:
        four = [top[0], bot[0], lef[0], rig[0]]
        sw = float(np.mean([e["sw"] for e in four]))
        rest = [e for e in els if not any(e is f for f in four)]
        rect = dict(type="rect", x=lef[0]["x1"], y=top[0]["y1"], w=rig[0]["x1"] - lef[0]["x1"],
                    h=bot[0]["y1"] - top[0]["y1"], rx=0.0, sw=sw, stroke=1)
        return [rect] + rest
    return els


# ─────────────────────────────────────────────────────────────────────────────
# 6. 베지어 트레이싱 (Schneider의 곡선 적합)
# ─────────────────────────────────────────────────────────────────────────────
def _bez(c, t):
    t = t[:, None]
    mt = 1 - t
    return mt ** 3 * c[0] + 3 * mt ** 2 * t * c[1] + 3 * mt * t ** 2 * c[2] + t ** 3 * c[3]


def _unit(v):
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-9 else np.array([1.0, 0.0])


def _gen_bezier(pts, uu, t1, t2):
    p0, p3 = pts[0], pts[-1]
    b0, b1, b2, b3 = (1 - uu) ** 3, 3 * uu * (1 - uu) ** 2, 3 * uu ** 2 * (1 - uu), uu ** 3
    A1, A2 = t1[None] * b1[:, None], t2[None] * b2[:, None]
    c00, c01, c11 = (A1 * A1).sum(), (A1 * A2).sum(), (A2 * A2).sum()
    tmp = pts - (p0[None] * (b0 + b1)[:, None] + p3[None] * (b2 + b3)[:, None])
    x0, x1 = (A1 * tmp).sum(), (A2 * tmp).sum()
    det = c00 * c11 - c01 * c01
    seg = float(np.linalg.norm(p3 - p0))
    arc = float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())
    if abs(det) > 1e-9:
        al, ar = (x0 * c11 - x1 * c01) / det, (c00 * x1 - c01 * x0) / det
    else:
        al = ar = seg / 3
    if al < 1e-3 * seg or ar < 1e-3 * seg or al > arc or ar > arc:
        al = ar = seg / 3
    return np.array([p0, p0 + t1 * al, p3 + t2 * ar, p3])


def _reparam(c, pts, uu):
    d1 = 3 * (c[1:] - c[:-1])
    d2 = 2 * (d1[1:] - d1[:-1])
    t = uu[:, None]
    q = _bez(c, uu)
    q1 = (1 - t) ** 2 * d1[0] + 2 * (1 - t) * t * d1[1] + t ** 2 * d1[2]
    q2 = (1 - t) * d2[0] + t * d2[1]
    num = ((q - pts) * q1).sum(1)
    den = (q1 * q1).sum(1) + ((q - pts) * q2).sum(1)
    return np.clip(uu - np.where(np.abs(den) > 1e-12, num / np.where(den == 0, 1, den), 0), 0, 1)


def fit_curve(pts, t1, t2, tol, depth=0):
    """점열을 오차 tol 이내의 3차 베지어 조각들로."""
    n = len(pts)
    if n < 2:
        return []
    if n == 2:
        d = float(np.linalg.norm(pts[1] - pts[0])) / 3
        return [np.array([pts[0], pts[0] + t1 * d, pts[1] + t2 * d, pts[1]])]
    cl = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    if cl[-1] < 1e-6:
        return []
    uu = cl / cl[-1]
    c = _gen_bezier(pts, uu, t1, t2)
    for it in range(5):
        err = np.linalg.norm(_bez(c, uu) - pts, axis=1)
        i = int(err[1:-1].argmax()) + 1
        if err[i] <= tol:
            return [c]
        if err[i] > 4 * tol or it == 4:
            break
        uu = _reparam(c, pts, uu)
        c = _gen_bezier(pts, uu, t1, t2)
    if depth > 24:
        return [c]
    tc = _unit(pts[max(0, i - 3)] - pts[min(n - 1, i + 3)])  # 넓게 잡아야 접선이 덜 흔들린다
    return fit_curve(pts[:i + 1], t1, tc, tol, depth + 1) + fit_curve(pts[i:], -tc, t2, tol, depth + 1)


def _smooth(P, sigma, closed):
    """점열을 따라 가우시안 평활(닫힌 곡선은 이어 붙여서, 열린 조각은 양 끝을 고정)."""
    if sigma <= 0 or len(P) < 5:
        return P
    m = int(3 * sigma) + 1
    Q = np.concatenate([P[-m:], P, P[:m]]) if closed else np.concatenate([np.repeat(P[:1], m, 0), P, np.repeat(P[-1:], m, 0)])
    Q = cv2.GaussianBlur(Q.reshape(-1, 1, 2).astype(np.float64), (1, 0), sigmaX=1e-6, sigmaY=sigma,
                         borderType=cv2.BORDER_REPLICATE).reshape(-1, 2)[m:-m]
    if not closed:
        Q[0], Q[-1] = P[0], P[-1]
    return Q


def fit_closed(P, tol, step, k):
    """닫힌 윤곽 점열(조밀) → 부분경로: [시작점, ('L', p) | ('C', c1, c2, p), ...].
    모서리를 먼저 찾아 거기서 끊고, 모서리 사이 구간은 살짝 다듬은 뒤 베지어로 맞춘다(픽셀 계단이 곡선에 남지 않게)."""
    n = len(P)
    if n < 4 * k:
        ap = cv2.approxPolyDP(P.reshape(-1, 1, 2).astype(np.float32), tol, True).reshape(-1, 2)
        return [ap[0]] + [("L", p) for p in ap[1:]] if len(ap) >= 3 else None
    Ps = _smooth(P, k / 3.0, True)
    idx = np.arange(n)
    v1, v2 = Ps - Ps[(idx - k) % n], Ps[(idx + k) % n] - Ps
    cosang = (v1 * v2).sum(1) / (np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1) + 1e-9)
    ang = np.degrees(np.arccos(np.clip(cosang, -1, 1)))
    corners, taken = [], np.zeros(n, bool)
    for i in np.argsort(-ang):
        if ang[i] < 52:
            break
        if not taken[i]:
            corners.append(int(i))
            taken[(i + np.arange(-k, k + 1)) % n] = True
    is_corner = set(corners)
    breaks = sorted(corners)
    if len(breaks) == 0:
        breaks = [0, n // 2]
    elif len(breaks) == 1:
        breaks = sorted([breaks[0], (breaks[0] + n // 2) % n])
    Pc = _smooth(P, 0.9 * step, True)  # 매끈한 이음점에서 쓸 접선·위치
    sub = None
    for a, b in zip(breaks, breaks[1:] + [breaks[0] + n]):
        ids = np.arange(a, b + 1) % n
        seg = P[ids].astype(np.float64).copy()
        if a % n not in is_corner:
            seg[0] = Pc[a % n]
        if b % n not in is_corner:
            seg[-1] = Pc[b % n]
        seg = _smooth(seg, 1.2 * step, False)
        sel = np.unique(np.concatenate([np.arange(0, len(seg), step), [len(seg) - 1]]))
        pts = seg[sel]
        m = min(len(pts) - 1, 3)
        t1 = _unit(pts[m] - pts[0]) if a % n in is_corner else _unit(Pc[(a + k) % n] - Pc[(a - k) % n])
        t2 = _unit(pts[-1 - m] - pts[-1]) if b % n in is_corner else -_unit(Pc[(b + k) % n] - Pc[(b - k) % n])
        if sub is None:
            sub = [pts[0]]
        for c in fit_curve(pts, t1, t2, tol):
            chord = c[3] - c[0]
            L = float(np.linalg.norm(chord))
            dev = np.abs((c[1:3] - c[0]) @ np.array([-chord[1], chord[0]])) / (L + 1e-9)
            sub.append(("L", c[3]) if dev.max() < 0.35 else ("C", c[1], c[2], c[3]))
    return sub


def trace_mask(M, tol=0.5, up=3):
    """이진 마스크 → 베지어 부분경로 목록(구멍 포함, even-odd)."""
    big = cv2.resize(M.astype(np.float32), None, fx=up, fy=up, interpolation=cv2.INTER_LINEAR)
    big = cv2.GaussianBlur(big, (0, 0), up * 0.6)
    cnts, _ = cv2.findContours((big > 0.5).astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    subs = []
    for c in cnts:
        if len(c) < 3 * up:
            continue
        sp = fit_closed((c.reshape(-1, 2).astype(np.float64) + 0.5) / up, tol, up, int(round(3.5 * up)))
        if sp and len(sp) >= 3:
            subs.append(sp)
    return subs


def flatten_subpath(sp, n=10):
    pts, cur = [np.asarray(sp[0], np.float64)], np.asarray(sp[0], np.float64)
    t = np.linspace(0, 1, n + 1)[1:]
    for seg in sp[1:]:
        if seg[0] == "L":
            pts.append(np.asarray(seg[1], np.float64))
        else:
            pts.extend(_bez(np.array([cur, seg[1], seg[2], seg[3]], np.float64), t))
        cur = np.asarray(seg[-1], np.float64)
    return np.array(pts)


def single_groups(lists):
    """묶음 속의 묶음을 한 겹으로 푼다. 쓰는 쪽(write_svg·편집·문서 저장)은 한 겹만 안다: 두 겹이면 쪽 전체가 저장되지 않았다(1061)"""
    n = 0
    for z in lists:
        for e in z:
            if e.get("type") == "group" and any(q.get("type") == "group" for q in e["items"]):
                todo, out = list(e["items"]), []
                while todo:
                    q = todo.pop(0)
                    if q.get("type") == "group":
                        todo[:0] = q["items"]
                    else:
                        out.append(q)
                e["items"] = out
                n += 1
    return n


def shift_el(el, dx, dy):
    """ROI 기준 좌표의 요소를 페이지 좌표로."""
    e = dict(el)
    for kx, ky in (("x", "y"), ("cx", "cy"), ("x1", "y1"), ("x2", "y2")):
        if kx in e:
            e[kx], e[ky] = e[kx] + dx, e[ky] + dy
    if "subpaths" in e:
        o = np.array([dx, dy], np.float64)
        e["subpaths"] = [[np.asarray(sp[0]) + o] + [(s[0], *[np.asarray(p) + o for p in s[1:]]) for s in sp[1:]]
                         for sp in e["subpaths"]]
    return e


# ─────────────────────────────────────────────────────────────────────────────
# 7. 출력: 래스터 미리보기(검증용) + SVG
# ─────────────────────────────────────────────────────────────────────────────
def el_bbox(el, W, H, pad=3):
    t = el["type"]
    sw = el.get("sw", 0) if el.get("stroke") is not None else 0
    if t == "rect":
        b = (el["x"], el["y"], el["x"] + el["w"], el["y"] + el["h"])
    elif t == "ellipse":
        r = max(el["rx"], el["ry"]) if el.get("angle") else None
        b = (el["cx"] - (r or el["rx"]), el["cy"] - (r or el["ry"]), el["cx"] + (r or el["rx"]), el["cy"] + (r or el["ry"]))
    elif t == "line":
        b = (min(el["x1"], el["x2"]), min(el["y1"], el["y2"]), max(el["x1"], el["x2"]), max(el["y1"], el["y2"]))
    elif t == "path":
        P = np.vstack([flatten_subpath(sp, 4) for sp in el["subpaths"]])
        b = (*P.min(0), *P.max(0))
    else:
        return 0, 0, W, H
    g = sw / 2 + pad
    return (max(0, int(b[0] - g)), max(0, int(b[1] - g)), min(W, int(math.ceil(b[2] + g))), min(H, int(math.ceil(b[3] + g))))


def _math_shapes(inner):
    """ziamath가 만든 SVG 조각(M·L·Q·Z 경로와 사각형) → 채울 다각형 목록(그 좌표계)."""
    polys = []
    for d in re.findall(r'<path[^>]* d="([^"]+)"', inner):
        t = re.findall(r"[MLQZmlqz]|-?\d*\.?\d+(?:e-?\d+)?", d)
        i, cur, sub, cmd = 0, (0.0, 0.0), [], None
        while i < len(t):
            if t[i] in "MLQZmlqz":
                cmd = t[i].upper()
                i += 1
                if cmd == "Z":
                    if len(sub) > 2:
                        polys.append(np.array(sub, np.float32))
                    sub = []
                continue
            if cmd == "M":
                if len(sub) > 2:
                    polys.append(np.array(sub, np.float32))
                cur = (float(t[i]), float(t[i + 1]))
                sub = [cur]
                i += 2
                cmd = "L"
            elif cmd == "L":
                cur = (float(t[i]), float(t[i + 1]))
                sub.append(cur)
                i += 2
            elif cmd == "Q":
                c = (float(t[i]), float(t[i + 1]))
                e = (float(t[i + 2]), float(t[i + 3]))
                for k in range(1, 7):
                    a = k / 6
                    sub.append(((1 - a) ** 2 * cur[0] + 2 * (1 - a) * a * c[0] + a * a * e[0],
                                (1 - a) ** 2 * cur[1] + 2 * (1 - a) * a * c[1] + a * a * e[1]))
                cur = e
                i += 4
            else:
                i += 1
        if len(sub) > 2:
            polys.append(np.array(sub, np.float32))
    for x, y, w, h in re.findall(r'<rect x="([-\d.]+)" y="([-\d.]+)" width="([\d.]+)" height="([\d.]+)"', inner):
        x, y, w, h = float(x), float(y), float(w), float(h)
        polys.append(np.array([(x, y), (x + w, y), (x + w, y + h), (x, y + h)], np.float32))
    return polys


def _math_raster(polys, s, tx, ty, W, H):
    """수식 윤곽을 칠한 정도(0..1). 부드럽게 칠하기(LINE_AA)는 테두리를 한 겹 더 칠해 가는 획이 1.7~1.9배 굵어졌다(1053) → 여덟 배로 칠해 줄인다"""
    out = np.zeros((H, W), np.float32)
    if not polys:
        return out
    a = np.vstack(polys) * s + (tx, ty)
    x0, y0 = max(0, int(a[:, 0].min()) - 1), max(0, int(a[:, 1].min()) - 1)
    x1, y1 = min(W, int(a[:, 0].max()) + 2), min(H, int(a[:, 1].max()) + 2)
    if x1 <= x0 or y1 <= y0:
        return out
    k = 8 if (x1 - x0) * (y1 - y0) < 300000 else 4
    m = np.zeros(((y1 - y0) * k, (x1 - x0) * k), np.uint8)
    # 칠하기는 테두리 화소까지 넣으므로(양쪽 반 화소씩) 반 화소 당겨 자리를 맞춘다
    cv2.fillPoly(m, [np.round(((p * s + (tx - x0, ty - y0)) * k - 0.5) * 8).astype(np.int32) for p in polys], 255, shift=3)
    out[y0:y1, x0:x1] = cv2.resize(m, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    return out


UNWARP_RUNNER = None   # 구김 펴기 모델(unwarp.onnx)을 돌리는 것. 없으면 건너뛴다
HAND_RUNNER = None   # 손글씨 찾기 모델(hand.onnx)을 돌리는 것. 없으면 손글씨 확인을 건너뛴다
_HAND = [None, None]


def hand_share(flat, box, ink):
    """상자(x0, y0, x1, y1) 안 잉크 가운데 손글씨로 보이는 비율. 모델은 쪽마다 한 번만, 필요할 때 돌린다(2~4초). 모르면 0"""
    if HAND_RUNNER is None:
        return 0.0
    if _HAND[0] is not flat:
        t = time.time()
        try:
            import hand
            _HAND[1] = hand.find(HAND_RUNNER, flat)
            log(f"    손글씨 찾기 {time.time() - t:.1f}s")
        except Exception as e:
            log(f"    (손글씨 찾기 실패: {type(e).__name__}: {e})")
            _HAND[1] = None
        _HAND[0] = flat
    if _HAND[1] is None:
        return 0.0
    x0, y0, x1, y1 = box
    p = _HAND[1][y0:y1, x0:x1]
    k = ink[:p.shape[0], :p.shape[1]] > 0
    return float((p[k] > 0.5).mean()) if k.any() else 0.0


def script_words(ink, u, han=()):
    """작은 글자가 아래·위로 붙은 낱말(C₆H₅NH₃⁺, 10⁻¹⁴, H₂O)의 상자들. 수식 모델은 화학식을 잘 못 찾고 글자 읽기는 'C,H,NH;'로 읽는다(1053).
    모양만으로는 한글 받침·홀소리도 첨자처럼 보인다 → 글자 읽기가 한글이라고 한 자리(han: x0, x1, 가운데 y)는 빼고 본다"""
    H, W = ink.shape
    n, cc, st, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), 8)
    C = [tuple(int(v) for v in st[i][:4]) for i in range(1, n) if st[i][4] >= 6 * u * u and st[i][3] < 70 * u and st[i][2] < 160 * u]
    if len(han):
        G = np.float32(han)
        gx, gy, gw = (G[:, 0] + G[:, 1]) / 2, G[:, 2], np.maximum(G[:, 1] - G[:, 0], 8 * u)
        C = [c for c in C if not ((np.abs(c[0] + c[2] / 2 - gx) < 0.62 * gw) & (np.abs(c[1] + c[3] / 2 - gy) < 0.8 * gw)).any()]
    big = sorted((c for c in C if c[3] >= 11 * u), key=lambda c: c[0])
    used, out = set(), []
    for seed in big:
        if seed in used:
            continue
        h = seed[3]
        word, x1, grow = [seed], seed[0] + seed[2], True
        near = sorted((c for c in C if c[0] > seed[0] and c[0] < seed[0] + 14 * h and c[1] < seed[1] + 1.35 * h and c[1] + c[3] > seed[1] - 0.45 * h), key=lambda c: c[0])
        for c in near:                                    # 오른쪽으로 이어 붙인다: 낱말 안 틈은 글자 높이의 0.32배까지
            hh = max(w[3] for w in word)
            if c[0] - x1 > 0.32 * hh:
                break
            word.append(c)
            x1 = max(x1, c[0] + c[2])
        hh = max(w[3] for w in word)
        # 거의 큰 글자만 한 위첨자(대립유전자 Aʸ)는 줄의 높이를 재는 데서 뺀다
        tall = [c for c in word if c[3] >= 0.86 * hh and not (c[1] + c[3] < seed[1] + h - 0.35 * hh and c[1] < seed[1] - 0.25 * hh)] or [seed]
        used.update(word)
        if len(word) < 2 or len(word) > 40:
            continue
        if any(c[0] < seed[0] and 0 <= seed[0] - (c[0] + c[2]) < 0.25 * hh and c[1] < seed[1] + h and c[1] + c[3] > seed[1] and c[3] > 0.35 * hh for c in C):
            continue                                      # 낱말 중간에서 시작한 토막
        top, base = float(np.median([c[1] for c in tall])), float(np.median([c[1] + c[3] for c in tall]))
        cap = base - top
        if len(tall) >= 2 and max(abs(c[1] + c[3] - base) for c in tall) > 0.25 * cap:
            continue
        lap = 0
        for i, a in enumerate(word):                      # 위아래로 겹친 짝(한글 낱자). 가늘고 납작한 것(=, ⁻)과 첨자 위아래(₃⁺)는 봐준다
            for b in word[i + 1:]:
                if min(max(a[2], a[3]), max(b[2], b[3])) < 0.32 * cap:      # 옅은 인쇄에서 떨어져 나온 획 부스러기
                    continue
                o = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
                if o > 0.35 * min(a[2], b[2]) and max(a[3], b[3]) > 0.3 * cap and not (max(a[3], b[3]) < 0.78 * cap):
                    lap += 1
        scr = []
        for c in word:
            f, bot, mid = c[3] / cap, (c[1] + c[3] - base) / cap, (c[1] + c[3] / 2 - base) / cap
            if 0.4 <= f <= 0.8 and c[0] > word[0][0] and ((0.08 <= bot <= 0.5 and mid > -0.32) or (bot < -0.28 and mid < -0.55)):
                scr.append(c)
            elif 0.8 < f <= 0.95 and bot < -0.4 and mid < -0.85 and c[0] > word[0][0]:
                scr.append(c)
            elif f < 0.2 and c[2] > 0.22 * cap and -1.15 < mid < -0.58 and c[0] > word[0][0]:
                scr.append(c)                             # Cl⁻의 ⁻ (붙임표는 글자 가운데보다 아래에 있다)
        if not scr and len(word) == 2:                    # y₁, q₀: 앞 글자가 아래로 내려와 첨자와 바닥이 같다. 읽어 봐야 안다 → 맨 나중에
            a, b = word
            if 0.4 <= b[3] / a[3] <= 0.8 and b[1] - a[1] > 0.25 * a[3] and abs(b[1] + b[3] - a[1] - a[3]) < 0.12 * a[3]:
                scr, lap = [b], lap + 2
        if scr and lap <= (0 if not len(han) else 1) + 2 * (len(word) == 2):
            x0, y0 = min(c[0] for c in word), min(c[1] for c in word)
            out.append((lap, x0, y0, x1, max(c[1] + c[3] for c in word)))
    return out                                            # (첨자답지 않은 정도, x0, y0, x1, y1)


def script_tex(tex, n_sym):
    """첨자 낱말을 읽은 것이 그럴듯한가: 화학식·지수·첨자에 나오는 것만. 괄호 짝이 안 맞거나 낯선 기호가 섞이면 한글을 잘못 읽은 것"""
    cmd = set(re.findall(r"\\([a-zA-Z]+)", tex)) - {"mathrm", "mathit", "mathbf", "operatorname", "times", "cdot", "circ", "prime", "text", "rm", "it", "bf"}
    greek = {"alpha", "beta", "gamma", "delta", "epsilon", "theta", "lambda", "mu", "nu", "pi", "rho", "sigma", "tau", "phi", "varphi", "omega", "Delta", "Sigma", "Omega", "Phi", "psi", "eta", "varepsilon"}
    if re.fullmatch(r"[\s{}]*\\chi[\s{}]*\^[\s{}]*\d[\s{}]*", tex):     # χ² (카이제곱). 다른 데서 \chi는 한글 'ㅅ'을 잘못 읽은 것이다
        return True
    if cmd - greek or (cmd and n_sym > 3) or re.search(r"[_^]\s*\{?\s*[*|<>\[\]]", tex):
        return False
    return all(tex.count(a) == tex.count(b) for a, b in ("()", "[]"))


_GREEK = re.compile(r"\\(?:var)?(?:alpha|beta|gamma|delta|epsilon|zeta|eta|theta|iota|kappa|lambda|mu|nu|xi|pi|rho|sigma|tau|upsilon|phi|chi|psi|omega|"
                    r"Gamma|Delta|Theta|Lambda|Xi|Pi|Sigma|Phi|Psi|Omega)(?![a-zA-Z])")
_FUNCS = ("sin", "cos", "tan", "sec", "csc", "cot", "log", "ln", "lim", "max", "min", "exp")


def next_glyph(flat, box, u):
    """상자 오른쪽에 바로 이어지는 글자 하나의 오른쪽 끝. 너무 멀거나 넓으면(한글·긴 낱말) 0"""
    y1, y2, x2 = int(box[1]), int(math.ceil(box[3])), int(box[2])
    g = cv2.cvtColor(flat[max(0, y1):y2, x2:x2 + int(60 * u)], cv2.COLOR_BGR2GRAY)
    if min(g.shape) < 6:
        return 0
    runs = _runs((g < np.percentile(g, 90) - 50).sum(0) > 0, int(0.5 * u))
    runs = [r for r in runs if r[1] - r[0] > 3 * u]
    if not runs or runs[0][0] > 16 * u or runs[0][1] - runs[0][0] > 26 * u:
        return 0
    return x2 + runs[0][1] + 1.0


def leave_hangul(tex, ink, crop, u):
    """'(단, cos α = …)'의 '단'은 수식이 아니다: 식에서는 그 자리를 비우고 잉크를 남겨 글자로 읽게 한다(1064). (LaTeX, 잉크)"""
    m = re.match(r"(\s*(?:\\left\s*)?[(\[])((?:(?!\\(?:sin|cos|tan|log|frac|sqrt)(?![a-zA-Z]))[^,=<>+]){1,60}?)(,)", tex)
    if not m or not ink.any():
        return tex, ink
    ys, xs = np.nonzero(ink)
    x0, yc = int(xs.min()), (int(ys.min()) + int(ys.max())) / 2
    for h in (20, 24):                                    # 큰 괄호의 가운데만. 띠가 높으면 작게 줄어 '단'이 흐려진다
        t, b = max(0, int(yc - h * u)), int(yc + h * u)
        g = cv2.cvtColor(crop[t:b, x0:x0 + int(110 * u)], cv2.COLOR_BGR2GRAY)
        g = cv2.copyMakeBorder(g, 8, 8, 8, 8, cv2.BORDER_CONSTANT, value=int(np.percentile(g, 90))).astype(np.float32)
        hi = float(np.percentile(g, 90)) - 6
        v = LINE_READER.read(np.clip((hi - g) / max(20.0, hi - float(np.percentile(g, 1))), 0, 1))
        k = [i for i, c in enumerate(v["chars"][:3]) if _is_hangul(c[0]) and v["probs"][i] >= 0.6]
        if len(k) == 1:
            break
    else:
        return tex, ink
    xc = x0 + (v["chars"][k[0]][1] + v["chars"][k[0]][2]) / 2 - 8
    n, cc, st, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), 8)
    mid = st[:, 0] + st[:, 2] / 2
    out = [i for i in range(1, n) if abs(mid[i] - xc) < 20 * u and st[i, 3] < 46 * u and st[i, 0] > x0 + 2 * u
           and abs(st[i, 1] + st[i, 3] / 2 - yc) < 24 * u and not (st[i, 2] < 9 * u and st[i, 3] < 12 * u and st[i, 1] > yc)]      # 쉼표는 식에 남긴다
    if not out:
        return tex, ink
    return m[1] + " \\quad \\; " + tex[m.end(2):], ink & ~np.isin(cc, out)


def without_josa(flat, box, u):
    """수식 상자에서 바로 붙은 한글을 떼어 낸다: '…dx의', '…= 0은', '…+ b일 때', 'ㄱ. lim …'. 인쇄에서는 수식 뒤에 틈 없이 조사가 와서
    찾기 모델의 상자가 한글까지 물고, 읽기 모델은 '의'를 o|나 91로 지어내거나 수식이 통째로 버려졌다(수학 시험지 두 장에서 11개, 1060). (x1, y1, x2, y2)"""
    x1, y1, x2, y2 = box
    H, W = flat.shape[:2]

    def read(a, t, b, d):
        a, t, b, d = max(0, int(a)), max(0, int(t)), min(W, int(math.ceil(b))), min(H, int(math.ceil(d)))
        g = cv2.cvtColor(flat[t:d, a:b], cv2.COLOR_BGR2GRAY)
        g = cv2.copyMakeBorder(g, 8, 8, 8, 8, cv2.BORDER_CONSTANT, value=int(np.percentile(g, 90))).astype(np.float32)
        hi = float(np.percentile(g, 90)) - 6
        ink = np.clip((hi - g) / max(20.0, hi - float(np.percentile(g, 1))), 0, 1)
        v = LINE_READER.read(ink)
        return v["chars"], v["probs"], ink[8:-8].sum(0)[8:-8], a, ink[8:-8, 8:-8]

    def gap(col, a, b, want):
        """a~b 사이에서 가장 빈 칸(여럿이면 want에 가까운 것)"""
        a, b = max(0, int(a)), min(len(col) - 1, int(b))
        if b <= a:
            return want
        k = np.arange(a, b + 1)
        return int(k[np.argmin(np.round(np.maximum(col[k] - 0.3, 0), 1) * 100 + np.abs(k - want))])

    def tail(c, p, least):
        dot = int(len(c) > 1 and c[-1][0] in ".,?")         # '…이다.'
        n = dot
        while n < min(3 + dot, len(c)) and _is_hangul(c[-1 - n][0]):
            n += 1
        q = p[len(p) - n:len(p) - dot]
        return n if n > dot and n <= len(c) - 2 and max(q) >= least and np.mean(q) >= least - 0.15 else 0
    try:
        c, p, col, a, ink = read(x1 - 2, y1 - 2, x2 + 2, y2 + 2)
        n, x2_ = tail(c, p, 0.5), x2
        if not n:                                          # 적분·분수처럼 키 큰 수식: 오른쪽 끝만 다시
            w = min(x2 - x1, 110 * u)
            tight = ink[:, :np.nonzero(ink.sum(0) > 0.5)[0].max() + 1] if (ink.sum(0) > 0.5).any() else ink
            rows = np.nonzero(tight[:, -max(4, int(30 * u)):].sum(1) > 0.5)[0]
            if y2 - y1 > 50 * u and len(rows) > 6:
                t = max(0, int(y1) - 2)
                c, p, col, a, ink = read(x2 + 2 - w, t + rows[0] - 4 * u, x2 + 2, t + rows[-1] + 4 * u)
                n = tail(c, p, 0.8)
        if n:
            mid = lambda q: 0.5 * (q[1] + q[2]) - 8
            x2 = a + gap(col, mid(c[-n - 1]), mid(c[-n]), c[-n][1] - 8) + 0.5
        elif y2 - y1 <= 60 * u:                            # 상자가 '의'의 왼쪽 반만 물면 2의 → 29, 0이 → 0로 읽는다: 오른쪽으로 한 글자 더 보고 읽는다(1061)
            c, p, col, a, ink = read(x1 - 2, y1 - 2, x2 + 0.9 * min(y2 - y1, 45 * u), y2 + 2)
            k = next((i for i, q in enumerate(c) if _is_hangul(q[0])), 0)
            if k >= 3 and p[k] >= 0.5 and min(p[k - 1], p[k - 2]) >= 0.5:
                x2 = min(x2, a + gap(col, 0.5 * (c[k - 1][1] + c[k - 1][2]) - 8, 0.5 * (c[k][1] + c[k][2]) - 8, c[k][1] - 8) + 0.5)
        if not n and x2 == x2_ and y2 - y1 > 32 * u:       # 분수·적분 바로 뒤의 '의': ㅇ만 상자에 들어 x − 2 ∘가 됐다 → 가운데 높이의 오른쪽만 읽는다(1061)
            q_ = 0.5 * (y1 + y2)
            for back in (4, 16, 28):
                c, p, col, a, ink = read(x2 - back * u, q_ - 17 * u, x2 + 62 * u, q_ + 17 * u)
                k = next((i for i, q in enumerate(c) if _is_hangul(q[0])), None)
                if k is None or k > 2 or p[k] < 0.6 or len(c) < k + 2:
                    continue
                on = np.nonzero(col > 0.5)[0]
                st = [int(on[0])] + [int(j) for i, j in zip(on, on[1:]) if j - i > 1.5 * u] if len(on) else []
                st = [s for s in st if abs(s - (c[k][1] - 8)) < 9 * u and s > 1]      # 그 글자가 시작하는 빈틈
                if st:
                    s = min(st, key=lambda s: abs(s - (c[k][1] - 8)))
                    if a + s < x2 + 1:
                        x2 = a + s - 0.5
                    break
        c, p, col, a, ink = read(x1 - 2, y1 - 2, x2, y2 + 2)
        seen_ = len(c) > 4 and c[1][0] in ".,)·"
        if len(c) > 4 and c[0][0] in "ㄱㄴㄷㄹㅁ" and p[0] >= (0.25 if seen_ else 0.9):     # 보기 기호
            if not seen_:                                  # 상자에 걸친 윗줄·아랫줄의 끝은 빼고 본다
                rr = max(_runs((ink > 0.4).any(1), max(2, int(3 * u))), key=lambda q: q[1] - q[0], default=(0, len(ink)))
                ink = ink[rr[0]:rr[1]]
            on = np.nonzero(col > 0.5 if seen_ else (ink > 0.4).any(0))[0]      # 점 뒤의 첫 빈틈까지(lim을 건너뛰고 f부터 읽기도 해서 글자 자리는 못 믿는다)
            st = [int(on[0])] + [int(q) for i, q in zip(on, on[1:]) if q - i > 2 * u] if len(on) else []
            en = [int(i) for i, q in zip(on, on[1:]) if q - i > 2 * u] + [int(on[-1])] if len(on) else []
            tall = lambda i: (lambda q: (q[-1] - q[0] if len(q) else 99))(np.nonzero(ink[:, st[i]:en[i] + 1].max(1) > 0.5)[0])
            # 점이 읽히지 않았으면('ㄴ f(0)…', 그대로 두면 L · f(0)…이 된다) 둘째 잉크가 정말 작은 점인지 본다(1065)
            dot = next((i for i in range(1, min(4 if seen_ else 2, len(st) - 1)) if en[i] - st[i] < 8 * u and (seen_ or tall(i) < 8 * u)), None)
            if dot is not None:
                x1 = a + st[dot + 1] - 1.0
            if seen_ or dot is not None:
                c, p = c[1 + seen_:], p[1 + seen_:]
        k = next((i for i, (q, r) in enumerate(zip(c, p)) if _is_hangul(q[0]) and r >= 0.8), None)
        if k is not None and k >= 3:                       # 'f(x)는 x = 1': 한글 앞까지만 수식
            x2 = a + gap(col, 0.5 * (c[k - 1][1] + c[k - 1][2]) - 8, 0.5 * (c[k][1] + c[k][2]) - 8, c[k][1] - 8) + 0.5
    except Exception as e:
        log(f"    (수식 끝 한글 떼기 실패: {type(e).__name__}: {e})")
    return x1, y1, x2, y2


def _hangul_rows(flat, box, u):
    """상자 안을 가로 빈틈으로 나눈 줄마다 둘째 읽기로 읽어, 한글이 또렷한 줄이 있으면 True"""
    if LINE_READER is None:
        return True
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    g = cv2.cvtColor(flat[max(0, y1):y2, max(0, x1):x2], cv2.COLOR_BGR2GRAY).astype(np.float32)
    if min(g.shape) < 8:
        return True
    hi = float(np.percentile(g, 90)) - 6
    ink = np.clip((hi - g) / max(20.0, hi - float(np.percentile(g, 1))), 0, 1)
    for a, b in _runs((ink > 0.4).sum(1) > 0, int(3 * u)):
        if b - a < 14 * u:
            continue
        v = LINE_READER.read(np.pad(ink[a:b], 8))
        if sum(_is_hangul(c[0]) and p >= 0.8 for c, p in zip(v["chars"], v["probs"])) >= 2:
            return True
    return False


def place_formulas(flat, labels, u, stats, seen=None):
    """수식을 찾아 LaTeX로 읽고, 다시 그려 원본 잉크와 겹쳐 본 뒤 잘 맞는 것만 채택한다.
    채택한 수식의 잉크는 labels에서 지운다(글자 줄·도형으로 다시 다루지 않게). 돌려주는 값: 수식 요소 목록"""
    mb = MATH_BACKEND
    font = getattr(mb, "font", None)
    if mb is None or not font:
        return []
    import math_ocr
    import math_rows
    light, spots, alts = math_ocr.light_font(font), [], {}
    H, W = labels.shape
    t0 = time.time()
    try:
        boxes = [b for b in (mb.find(flat) if seen is None else seen) if b[4] >= 0.55]
    except Exception as e:
        log(f"    ! 수식 찾기 실패({type(e).__name__}: {e})")
        return []
    stats["math_found"] = len(boxes)
    boxes = sorted(boxes, key=lambda b: (b[1], b[0]))
    han, sym = [], []
    try:                                                   # 쪽 전체를 한 번 읽어 한글 자리를 안다
        g_ = cv2.cvtColor(flat, cv2.COLOR_BGR2GRAY)
        pg_ = [c_ for c_ in _ocr(g_, False, "kor+eng")[1] if len(c_) > 3]
        han = [(c_[1], c_[2], c_[3]) for c_ in pg_ if _is_hangul(c_[0])]
        sym = [((c_[1] + c_[2]) / 2, c_[3], c_[0]) for c_ in pg_ if not _is_hangul(c_[0])]
    except Exception as e:
        log(f"    (한글 자리 읽기 실패: {type(e).__name__})")
    on_, dk_ = labels > 0, None
    try:                                                   # 형광·색 바탕 위의 식: 바탕까지 한 덩이로 보지 않게 바탕보다 짙은 획만
        g4 = cv2.cvtColor(cv2.resize(flat, (max(8, W // 4), max(8, H // 4)), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        bg_ = cv2.resize(cv2.medianBlur(cv2.morphologyEx(g4, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8)), 9), (W, H), interpolation=cv2.INTER_LINEAR).astype(np.int16)
        lum_ = cv2.cvtColor(flat, cv2.COLOR_BGR2GRAY).astype(np.int16)
        on_ &= (bg_ >= 246) | (lum_ < bg_ - 40)
        dk_ = lum_ < bg_ - 45                              # 화살표가 글자에 붙지 않는 가는 잉크
    except Exception as e:
        log(f"    (식의 바탕 가르기 실패: {type(e).__name__})")
    if (boxes or sym) and han:
        try:
            import math_rows
            boxes, n_ = math_rows.fix(boxes, on_, han, sym, u)
            if n_:
                log(f"    수식 상자 {n_}개를 한 줄 전체로 고침")
        except Exception as e:
            log(f"    ! 수식 줄 맞추기 실패({type(e).__name__}: {str(e)[:80]})")
    try:                                                   # 벡터: 글자 위의 화살표를 씨앗으로 식을 직접 찾는다(1065)
        import vectors
        hs_ = cv2.connectedComponentsWithStats(on_.astype(np.uint8), 8)[2][1:, 3]
        hs_ = hs_[(hs_ > 12 * u) & (hs_ < 60 * u)]
        if len(hs_) >= 10:
            h_ = float(np.median(hs_))
            boxes, n_ = vectors.merge(vectors.find(on_ if dk_ is None else dk_, han, h_), boxes, h_)
            if n_:
                log(f"    벡터 식 {n_}개의 자리를 화살표로 찾음")
    except Exception as e:
        log(f"    ! 벡터 찾기 실패({type(e).__name__}: {str(e)[:80]})")
    add = []
    if han:
        # 획은 토막 나기도(가는 글자) 첨자와 붙기도(진한 글자) 한다 → 잉크를 세 가지로 보고 모두 모은다
        L_ = (labels > 0).astype(np.uint8)
        for v_ in (L_, cv2.morphologyEx(L_, cv2.MORPH_CLOSE, np.ones((max(3, int(3 * u) | 1), 3), np.uint8)),
                   L_ | (g_ < np.percentile(g_[::4, ::4], 80) - 40)):
            for b in script_words(v_, u, han):
                if not any(max(abs(p - q) for p, q in zip(b[1:], c[1:])) <= 4 * u for c in add):
                    add.append(b)

        def rank(b):
            """먼저 읽을 차례(시간 한도에 걸려도 앞의 것은 읽는다): 큰 로마자가 읽힌 자리(H₂O, F₁) → 모르는 것 → 숫자뿐인 것(312.75)"""
            s_ = "".join(q_[2] for q_ in sym if b[1] - 2 * u <= q_[0] <= b[3] + 2 * u and b[2] - 3 * u <= q_[1] <= b[4] + 3 * u)
            up = sum("A" <= c_ <= "Z" for c_ in s_)
            return 0 if up and up >= 0.34 * len(s_) else 2 if s_ and re.fullmatch(r"[\d.,:()\[\]%/]+", s_) else 1
        add = [b[1:] for b in sorted(add, key=lambda b: (rank(b), b[0], b[1] - b[3]))]    # 다음은 첨자다운 것부터, 넓은 것부터(채택되면 그 안의 토막은 잉크가 없어 건너뛴다)
    stats["script_words"] = len(add)
    boxes += [(*b, 0.0, "script") for b in add[:60]]
    out, tried, t1, n_scr, got_scr = [], 0, None, 0, 0
    again_ = set()                                         # 조사와 함께 θ까지 떼였던 것: 자리를 고쳐 한 번 더 읽는다
    for k_, (x1, y1, x2, y2, sc, kind) in enumerate(boxes):
        progress(0.14 + 0.16 * k_ / max(1, len(boxes)), "수식")
        if kind == "script":
            t1 = t1 or _spent()
            if _spent() - t1 > SCRIPT_BUDGET or (n_scr >= 12 and got_scr == 0):    # 시간의 한도. 열두 개를 읽어 하나도 못 건지면 첨자가 없는 쪽이다
                break
        cut_ = (0.0, float(W))
        if kind != "script" and LINE_READER is not None and (x1, y1) not in again_:
            b_ = without_josa(flat, (x1, y1, x2, y2), u)
            if b_[0] > x1 + 1 or b_[2] < x2 - 1:
                stats["josa_cut"] = stats.get("josa_cut", 0) + 1
                cut_ = (b_[0] if b_[0] > x1 + 1 else 0.0, b_[2] if b_[2] < x2 - 1 else float(W))
                x1, x2 = b_[0], b_[2]
        # 상자 둘레를 넉넉히 잡고, 상자 안에 주로 들어 있는 잉크 덩어리만 수식으로 본다
        # (상자에 걸친 모눈 조각·옆 글자를 넣으면 크기 맞춤이 틀어지고, 지울 때 남의 것까지 지운다)
        m_ = int(12 * u)
        X0, Y0 = max(0, int(x1) - m_), max(0, int(y1) - m_)
        X1, Y1 = min(W, int(math.ceil(x2)) + m_), min(H, int(math.ceil(y2)) + m_)
        raw = ((labels[Y0:Y1, X0:X1] > 0) & on_[Y0:Y1, X0:X1]).astype(np.uint8)
        n_, cc_, st_, _ = cv2.connectedComponentsWithStats(raw, 8)
        inner_ = np.zeros_like(raw)
        bx0, by0, bx1, by1 = int(x1) - X0 - 2, int(y1) - Y0 - 2, int(math.ceil(x2)) - X0 + 2, int(math.ceil(y2)) - Y0 + 2
        inner_[max(0, by0):by1, max(0, bx0):bx1] = 1
        keep_ = np.zeros(n_, bool)
        for c_ in range(1, n_):
            area_ = st_[c_, 4]
            inside_ = int(((cc_ == c_) & (inner_ > 0)).sum())
            keep_[c_] = inside_ >= 0.7 * area_ and cut_[0] <= X0 + st_[c_, 0] + 0.5 * st_[c_, 2] <= cut_[1]
        ink = keep_[cc_]
        if ink.sum() < 15 * u * u:
            continue
        ys, xs = np.nonzero(ink)
        ix0, ix1, iy0, iy1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
        tried += 1
        # 한글이 읽히는 상자는 수식이 아니다(표 안의 '화요일' 같은 짧은 낱말을 수식으로 잘못 찾는 일이 있다)
        # 1035: 넉넉히 잡은 둘레(X0..X1)가 아니라 찾은 상자 자체만 읽어 본다 — 한글 문장 속 수식(… 일 때 f(x) = x² …)은
        # 둘레에 옆 한글이 들어와 늘 '한글'로 버려졌다
        # 1052: 다만 기기 OCR은 진짜 수식(Fₓ = −qEₓ)에서도 한글을 지어내곤 한다 → 한글이 한두 자면 버리지 않고 훨씬 깐깐하게 견준다
        han = 0
        try:
            tb0, tb1 = max(0, int(x1) - 2), min(W, int(math.ceil(x2)) + 2)
            g_ = cv2.cvtColor(flat[max(0, int(y1) - 2):min(H, int(math.ceil(y2)) + 2), tb0:tb1], cv2.COLOR_BGR2GRAY)
            g_ = cv2.copyMakeBorder(g_, 8, 8, 8, 8, cv2.BORDER_CONSTANT, value=int(np.percentile(g_, 90)))
            ws_, _ = _ocr(g_, True, "kor+eng")
            han = sum(_is_hangul(ch) for w_ in ws_ for ch in w_["text"])
            if han > 2 and not (sc >= 0.85 and kind != "script" and not _hangul_rows(flat, (x1, y1, x2, y2), u)):      # 여러 줄 식에서는 글자 읽기가 한글을 지어낸다(1064)
                stats.setdefault("math", []).append(dict(latex="(한글)", det=round(sc, 3), box=[X0, Y0, X1, Y1], accepted=False))
                continue
        except Exception:
            pass
        if kind != "script" and LINE_READER is not None:       # '시간(s)'를 수식 λ|ZI(s)로 읽던 것(1060)
            try:
                v_ = LINE_READER.read(np.clip((np.percentile(g_, 90) - 6 - g_.astype(np.float32)) / max(20.0, float(np.percentile(g_, 90) - 6 - np.percentile(g_, 1))), 0, 1))
                if sum(_is_hangul(c_[0]) and p_ >= 0.9 for c_, p_ in zip(v_["chars"], v_["probs"])) >= 2:
                    stats.setdefault("math", []).append(dict(latex="(한글2)", det=round(sc, 3), box=[X0, Y0, X1, Y1], accepted=False))
                    continue
            except Exception:
                pass
        try:
            mb.box = (x1, y1, x2, y2)  # (검사용 엔진이 어느 상자인지 알 수 있게)
            crop = flat[Y0:Y1, X0:X1].copy()               # 옆 글자가 같이 들어가면 엉뚱하게 읽는다(K_a → ∂/∂θ K_a, 1053) → 이 수식 것만 남긴다
            other = cv2.dilate(((raw > 0) & ~ink).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            other &= cv2.dilate(ink.astype(np.uint8), np.ones((3, 3), np.uint8)) == 0
            paper_ = np.percentile(crop.reshape(-1, 3), 85, axis=0)
            crop[other] = paper_
            if cut_[1] < W:                                # 떼어 낸 '의'의 ㅡ 끝이 남아 'dx −'로 읽혔다(1061)
                crop[:, max(0, int(math.ceil(cut_[1])) - X0):] = paper_
            if cut_[0] > 0:
                crop[:, :max(0, int(cut_[0]) - X0)] = paper_
            tex = mb.read(crop).strip()
            if kind == "script":                           # 굵은 큰 글자를 칠판 글씨(ℂ)로, 아래첨자 1을 엘로 읽곤 한다
                tex = re.sub(r"\\math(bb|bf|cal|sf)\b", r"\\mathrm", tex)
                tex = re.sub(r"([A-Z][\s}]*_\s*\{?\s*(?:\\mathrm\s*\{\s*)?)l(?=[\s}]*(?:$|[^a-z\s}]))", r"\g<1>1", tex)
        except Exception as e:
            log(f"    ! 수식 읽기 실패({type(e).__name__})")
            continue
        if not tex:
            continue
        vec_ = False
        if "arrow" in tex or "\\vec" in tex:               # 벡터: 잉크에 화살표가 그만큼 있으면 바르게 읽은 것이다(1065)
            import vectors
            x_ = vectors.badge(tex, crop) if (x1, y1) not in again_ else 0
            if x_ and X0 + x_ + 2 < x2 - 2 * u:
                again_.add((X0 + x_ + 2, y1))
                boxes.insert(k_ + 1, (X0 + x_ + 2, y1, x2, y2, sc, kind))
                continue
            tex = vectors.plain(vectors.tidy(tex))
            vec_ = vectors.sure(tex, ink, crop.min(2)) or dk_ is not None and vectors.sure(tex, dk_[Y0:Y1, X0:X1] & (cv2.dilate(ink.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0))
        if r"\beta" in tex:
            import formula
            tex = formula.greek(tex)
        tex = re.sub(r"\\not\s*(?:\\[!,:;]\s*)*(?:=|\{\s*=\s*\})", r"\\neq ", tex)      # ≠가 '/='로 따로 그려졌다(1064)
        tex = re.sub(r"\\operatorname\*?\s*\{((?:\s*[a-z])+)\s*\}", lambda q_: "\\" + re.sub(r"\s", "", q_[1]) + " " if re.sub(r"\s", "", q_[1]) in _FUNCS else q_[0], tex)      # 's i n'은 sin: 함수 이름이라야 앞뒤가 벌어진다(1064)
        if kind != "script" and cut_[1] < W and (x1, y1) not in again_ and re.search(r"\\(?:%s)[\s}]*$" % "|".join(_FUNCS), tex):
            x_ = next_glyph(flat, (x1, y1, x2, y2), u)     # 'b cos θ를'의 θ가 한글로 읽혀 '를'과 함께 떨어졌다 → 그 글자까지 넣어 다시
            if x_:
                again_.add((x1, y1))
                boxes.insert(k_ + 1, (x1, y1, x_, y2, sc, kind))
                continue
        if kind != "script" and LINE_READER is not None and "\\begin" not in tex:
            tex, ink = leave_hangul(tex, ink, flat[Y0:Y1, X0:X1], u)
        tex, ink = math_rows.trim(tex, ink, u)
        ys, xs = np.nonzero(ink)
        ix0, ix1, iy0, iy1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
        brace = lost_brace(re.sub(r"(\s*(\\[,;:!]|[,.;]|\\quad|\\qquad))+\s*$", "", tex), cv2.cvtColor(flat[Y0:Y1, X0:X1], cv2.COLOR_BGR2GRAY), ink)
        if brace:
            tex, ink = brace[0], ink | brace[1]
            ys, xs = np.nonzero(ink)
            ix0, ix1, iy0, iy1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
        # 모델이 끝에 쉼표·마침표·간격 기호를 덧붙이곤 한다 → 떼어 낸 판도 그려 보고 더 잘 맞는 쪽을 쓴다
        cands = [tex]
        t2 = re.sub(r"(\s*(\\[,;:!]|[,.;]|\\quad|\\qquad))+\s*$", "", tex).strip()
        if t2 and t2 != tex:
            cands.append(t2)
        cands = [re.sub(r"((?:^|[=<>,;(\[]|\\(?:leq?|geq?|to|neq?)\b)(?:\s|\\,|~)*)-\s*(?=[\w\\{(])", r"\1{-}", c_) for c_ in cands]      # 등호 뒤의 음수 부호는 뺄셈이 아니다('= − x²' → '= −x²')
        t2 = cands[-1]
        if tex.count("\\,") > 1:                          # 등호 둘레마다 \\,를 넣어 'y  =  x²'으로 벌어지던 것(1061)
            cands.append(re.sub(r"\s*\\,\s*", " ", t2 or tex).strip())

        if "\\!" in tex:                                    # 기호마다 좁히기를 붙여 'p⃗ = a⃗ + …'가 실제보다 짧게 그려졌다(1065)
            cands.append(re.sub(r"\s*\\!\s*", " ", t2 or tex).strip())
        if "\\scriptstyle" in tex and "\\begin" not in tex:   # 제 크기인 것을 작은 글씨로 읽곤 한다((r > 0, …), 1064)
            cands.append(re.sub(r"\\script(?:script)?style\s*", "", t2 or tex))

        def drawn(tx_, fo):
            """수식을 그 글꼴로 그려 잉크 자리에 맞춘 것: (겹침, LaTeX, 조각, 윤곽, 배율, x, y) 또는 None"""
            r = math_ocr.latex_svg(tx_, 100, fo)
            if not r:
                return None
            inner = re.sub(r"^.*?<svg[^>]*>|</svg>\s*$", "", r[0], flags=re.S).replace(' fill="black"', "")
            polys = _math_shapes(inner)
            if not polys:
                return None
            allp = np.vstack(polys)
            gx0, gy0 = allp.min(0)
            gx1, gy1 = allp.max(0)
            sw_, sh_ = (ix1 - ix0) / max(gx1 - gx0, 1e-3), (iy1 - iy0) / max(gy1 - gy0, 1e-3)
            s_ = sw_ if abs(math.log(max(sw_, 1e-3) / max(sh_, 1e-3))) < 0.4 else math.sqrt(sw_ * sh_)
            tx = X0 + (ix0 + ix1) / 2 - (gx0 + gx1) / 2 * s_
            ty = Y0 + (iy0 + iy1) / 2 - (gy0 + gy1) / 2 * s_
            rm = _math_raster(polys, s_, tx - X0, ty - Y0, X1 - X0, Y1 - Y0)
            # 수식 글꼴·간격은 원본과 조금씩 다르다: 글자 높이에 비례해 넉넉히 흐려 견준다(엉뚱하게 읽은 것만 걸러 내려는 것)
            sig = max(1.5 * u, 0.12 * (iy1 - iy0))
            a = cv2.GaussianBlur(rm, (0, 0), sig)
            b = cv2.GaussianBlur(ink.astype(np.float32), (0, 0), sig)
            sc_ = float((a * b).sum() / (math.sqrt((a * a).sum() * (b * b).sum()) + 1e-6))
            return sc_, tx_, inner, polys, s_, tx, ty

        def looks(d_, sf):
            """덜 흐려서 본 겹침"""
            a_ = cv2.GaussianBlur(_math_raster(d_[3], d_[4], d_[5] - X0, d_[6] - Y0, X1 - X0, Y1 - Y0), (0, 0), sf)
            b_ = cv2.GaussianBlur(ink.astype(np.float32), (0, 0), sf)
            return float((a_ * b_).sum() / (math.sqrt((a_ * a_).sum() * (b_ * b_).sum()) + 1e-6))
        best = None
        for tx_ in cands:
            d_ = drawn(tx_, font)
            if d_ and (best is None or d_[0] + (0.03 if tx_ != cands[0] else 0) > best[0] + (0.03 if best[1] != cands[0] else 0)):
                best = d_
        if best is not None and re.search(r"\\(?:bf|mathbf|boldsymbol)\b", best[1]):
            # 곧게 선 글자(h)를 굵은 글자로 읽곤 한다: 곧은 것·기운 것으로도 그려, 굵은 쪽이 뚜렷이 낫지 않으면 보통 굵기로(1064)
            rest = [drawn(re.sub(r"\\(?:mathbf|boldsymbol)\b", lambda m_: to_ or "{}", re.sub(r"\{\s*\\bf\s+([^{}]*)\}|\\bf\b", lambda m_: (to_ or "") + "{" + (m_.group(1) or "") + "}", best[1])), font) for to_ in ("\\mathrm", "")]
            sb_ = max(1.2 * u, 0.035 * (iy1 - iy0))
            rest = [(looks(d_, sb_) + (0.03 if i_ == 0 else 0), i_, d_) for i_, d_ in enumerate(rest) if d_]      # 곧은 쪽이 먼저
            if rest and max(rest)[0] > looks(best, sb_) - 0.05:
                best = max(rest)[2]
        if best is None:
            continue
        score, tex, inner, polys, s_, tx, ty = best
        # 넉넉히 흐려 견준 점수만으로는 틀리게 읽은 손글씨 수식도 통과한다(1052) → 덜 흐려서 한 번 더: 인쇄 수식 .63~.77, 손글씨 .38~.62
        sf_ = max(1.2 * u, 0.035 * (iy1 - iy0))
        fine = looks(best, sf_)
        n_sym = len(re.sub(r"\\[a-zA-Z]+|\\[,;:! ]|[\s{}]", "", _GREEK.sub("g", tex)))  # 기호 수(명령어·괄호·띄어쓰기 빼고, 그리스 글자는 센다)
        ok = (score >= 0.8 or (score >= 0.74 and n_sym >= 8))
        fn_ = bool(re.match(r"[\s{]*\\(?:sin|cos|tan|log|lim|ln)(?![a-zA-Z])|[\s{]*\\operatorname\s*\{\s*(?:s\s*i\s*n|c\s*o\s*s|t\s*a\s*n|l\s*o\s*g)", tex))      # 함수 이름으로 시작하면 틀림없이 식이다
        if fn_ and han <= 1:                               # 'cos 5/4 π'의 분수가 한글 '우'로 읽혀 떨어졌다(1063)
            han = 0
        if 0 < han <= 2 and score >= 0.88 and re.search(r"\\(?:sin|cos|tan|log|lim|ln)(?![a-zA-Z])", tex):      # θ는 '이·일'로 곧잘 읽힌다(1064)
            han = 0
        if vec_:                                           # 한글은 화살표 붙은 글자를 잘못 읽은 것이고, 겹침은 화살표의 길이·높이 탓에 낮다
            han = 0
        if n_sym <= 3 and not fn_ and not vec_:  # 짧은 것(축 이름 x, 낱글자)은 그림 겹침만으로 가리기 어렵다: 찾기 점수도 높아야
            ok = ok and score >= 0.93 and sc >= 0.7
        if "\\begin" in tex:   # 여러 줄짜리: 손글씨 몇 줄을 한 덩이 수식으로 잘못 찾는 일이 많다(1051: 답안 위에 '3k = 21 …'이 겹쳤다)
            ok = ok and sc >= 0.7 and score >= 0.85
        if han:
            ok = ok and score >= 0.88 and fine >= 0.6 and n_sym >= 4 and sc >= 0.7
        hw = 0.0
        if ok and fine < 0.78:                             # 획을 제 굵기로 그리면서(1053) 점수가 조금 올라 .7 → .78
            hw = hand_share(flat, (X0, Y0, X1, Y1), ink)
            long_ = n_sym >= 12 and ix1 - ix0 > 8 * (iy1 - iy0) and score >= 0.87 and "=" in tex        # 긴 한 줄은 간격이 조금씩 쌓여 어긋난다(1063)
            ok = fine >= (0.42 if long_ else 0.5) and hw < 0.4 and (sc >= 0.6 or score >= 0.9)
        if vec_ and not ok and "\\begin" not in tex and score >= (0.85 if n_sym <= 3 else 0.7) and fine >= (0.5 if n_sym <= 3 else 0.32) and (kind == "script" or sc >= 0.55):
            hw = hand_share(flat, (X0, Y0, X1, Y1), ink)
            ok = hw < 0.4
        prose_ = math_rows.prose(tex)                      # 영어 낱말뿐이면 글이다
        prose_ = prose_ or vec_ and "\\fbox" in tex        # 배지를 떼어 내지 못했다
        ok, vec_ = ok and not prose_, vec_ and ok and not prose_
        loose = None
        if not ok and not prose_ and kind != "script" and n_sym >= 7 and score >= 0.7 and sc >= 0.6 and "\\begin" not in tex and han <= 2:      # 간격이 쌓여 어긋난 긴 식(1064)
            try:
                import mathfit
                loose = mathfit.elastic(polys, s_, tx - X0, ty - Y0, ink, u)
                if loose[0] >= 0.86 and loose[1] >= 0.42:
                    hw = hand_share(flat, (X0, Y0, X1, Y1), ink)
                    ok = hw < 0.4
            except Exception as e:
                log(f"    (수식 덩이 맞추기 실패: {type(e).__name__}: {str(e)[:60]})")
        if kind == "script":
            n_scr += 1
            # 정말 첨자로 읽혔고 겹쳐 보아 잘 맞을 때만
            ok = bool(re.search(r"[_^]", tex)) and not re.match(r"[\s{}]*[_^]", tex) and "\\begin" not in tex and "\\frac" not in tex and score >= 0.85 and fine >= 0.6 and not han
            ok = ok and script_tex(tex, n_sym) or vec_
            hw = hand_share(flat, (X0, Y0, X1, Y1), ink) if ok else 0.0
            ok = ok and hw < 0.5
        stats.setdefault("math", []).append(dict(latex=tex, score=round(score, 3), fine=round(fine, 3), hand=round(hw, 2), det=round(sc, 3),
                                                 box=[X0, Y0, X1, Y1], accepted=ok, **(dict(loose=[round(v, 3) for v in loose]) if loose else {})))
        if ok:                                             # 23.5°처럼 숫자와 °뿐이면 글자로 둔다(표 칸에 수식과 글자가 겹쳐 굵어 보였다, 1060)
            deg = re.fullmatch(r"([+\-]?)(\d+(?:\.\d+)?)\^\\circ", re.sub(r"\\math\w+|[{}\s]", "", tex))
            if deg:
                stats.setdefault("degrees", []).append([int(X0 + ix0), int(Y0 + iy0), int(X0 + ix1), int(Y0 + iy1), deg[1] + deg[2] + "°"])
                ok = stats["math"][-1]["accepted"] = False
        if not ok:
            continue
        got_scr += kind == "script"
        px = flat[Y0:Y1, X0:X1][ink]
        col = px[np.argsort(px.astype(np.int32).sum(1))[: max(1, len(px) // 4)]].mean(0).astype(np.uint8)  # 번진 가장자리 말고 획 속 색
        out.append(dict(type="math", latex=tex, inner=inner, polys=polys, s=s_, tx=tx, ty=ty, bgr=col, score=score, font=font))
        if brace:                                          # 선으로 따로 남은 중괄호를 나중에 지울 자리
            q_ = cv2.boundingRect(brace[1].astype(np.uint8))
            out[-1]["_brace"] = (X0 + q_[0], Y0 + q_[1], X0 + q_[0] + q_[2], Y0 + q_[1] + q_[3])
        if light:
            alts[len(out) - 1] = drawn(tex, light)
            spots.append((X0 + ix0, Y0 + iy0, X0 + ix1, Y0 + iy1))
        labels[Y0:Y1, X0:X1][ink] = 0
    vote = (0.0, 0)
    if light and out:
        try:                                               # 수식 글꼴은 한 쪽에 하나다: 낱글자의 모양으로 고른다. 교과서·시험지의 x, y는 대개 둥근 꼴이라 곧은 꼴(STIX)은 뚜렷할 때만(1063)
            import math_rows
            vote = math_rows.roundness(cv2.cvtColor(flat, cv2.COLOR_BGR2GRAY), sorted(spots, key=lambda b: b[0] - b[2])[:12], font, light)
        except Exception as e:
            log(f"    ! 수식 글꼴 고르기 실패({type(e).__name__}: {str(e)[:80]})")
    if light and out and vote[0] > -0.1:
        n_ = 0
        for i_, d_ in alts.items():
            if d_ is not None:
                out[i_].update(inner=d_[2], polys=d_[3], s=d_[4], tx=d_[5], ty=d_[6], font=light)
                n_ += 1
        log(f"    수식 글꼴: 둥근 것(Latin Modern)으로 {n_}개(글자 {vote[1]}개의 차이 {vote[0]:+.3f})")
    stats["math_font_vote"] = [round(float(vote[0]), 3), vote[1]]
    stats["math_sec"] = round(time.time() - t0, 2)
    if boxes:
        log(f"    수식: 찾은 {len(boxes)}개 중 {len(out)}개를 수식으로 다시 그림 ({stats['math_sec']}s)")
    return out


def lost_brace(tex, gray, ink):
    """여러 줄 식 앞의 큰 중괄호를 읽지 못하고 줄만 읽은 수식(f(x) = 두 줄, 1061). 중괄호는 곧은 세로선으로 보여 표의 선으로 빠지기도 한다.
    그 자리에 정말 길고 가는 획이 있으면 → (중괄호를 넣은 식, 획의 가면). 두 줄 사이에 긴 가로획이 있으면 분수다 → (분수로 바꾼 식, 획의 가면). 아니면 None"""
    m = re.search(r"\\begin\s*\{\s*(array|matrix|aligned)\s*\}", tex)
    if not m or re.search(r"\\left|\\\{|\\lbrace|\\cases", tex[:m.start()]) or not re.search(r"\\end\s*\{\s*%s\s*\}\s*$" % m[1], tex):
        return None
    ys, xs = np.nonzero(ink)
    h, w = ys.max() + 1 - ys.min(), xs.max() + 1 - xs.min()
    dark = (gray < np.percentile(gray, 85) - 45).astype(np.uint8)
    n, cc, st, _ = cv2.connectedComponentsWithStats(dark, connectivity=8)
    body = re.sub(r"\\end\s*\{\s*%s\s*\}\s*$" % m[1], "", re.sub(r"^\\begin\s*\{\s*\w+\s*\}(\s*\{[\slcr|]*\})?", "", tex[m.start():]))
    rows = re.split(r"\\\\", body)
    eq = re.search(r"[=:]\s*$", tex[:m.start()])
    for i in range(1, n):
        x, y, a, b, _ = st[i]
        c = cc == i
        if eq and b >= 0.7 * h and a <= 0.25 * b and xs.min() + 0.05 * w < x + a / 2 < xs.min() + 0.7 * w \
                and not (ink & ~c)[y:y + b, max(0, x - 1):x + a + 1].any(1).mean() > 0.3:
            return tex[:m.start()] + r"\left\{ \begin{array}{l" + "l" * max(r.count("&") for r in rows) + "}" + body + r"\end{array} \right.", c
        if len(rows) == 2 and "&" not in body and b <= 0.12 * a and a >= 0.2 * w and y > ys.min() + 0.25 * h and y + b < ys.max() - 0.25 * h:
            up, dn = dark[ys.min():y - 1, x:x + a], dark[y + b + 1:ys.max() + 1, x:x + a]      # 획의 위와 아래에 모두 글자가 있다
            if up.any(0).mean() > 0.25 and dn.any(0).mean() > 0.25:
                return tex[:m.start()] + r"\frac{" + rows[0].strip() + "}{" + rows[1].strip() + "}", c
    return None


def true_ink(els, flat, u, black):
    """색 칸(팔레트)이 몇 개 없어, 옅게 찍힌 검은 동그라미·괄호·획 조각이 빨강 칸에 들어 분홍색이 되던 것(사용자, 1053) →
    작은 도형의 진한 곳 색을 재 보아 색 기운이 없으면(진짜 색 글씨는 18을 넘고 검은 것은 5 아래다) 검정·회색으로 되돌린다. 바꾼 개수"""
    H, W = flat.shape[:2]
    n = 0
    for el in els:
        if el["type"] == "group":
            n += true_ink(el["items"], flat, u, black)
            continue
        if el.get("bgr") is None or el["type"] in ("image", "text", "math"):
            continue
        c = to_lab(np.asarray(el["bgr"], np.uint8)[None, None])[0, 0]
        if math.hypot(c[1], c[2]) < 7:
            continue
        x0, y0, x1, y1 = [int(v) for v in el_bbox(el, W, H)]
        if x1 - x0 < 1 or y1 - y0 < 1 or max(x1 - x0, y1 - y0) > 90 * u:
            continue
        # 도형이 실제로 덮은 자리만 잰다: 네모 전체로 재면 옆의 검은 테두리가 잡혀 연노란 달의 밝은 면이 검게 칠해졌다(1060)
        m = (shape_mask(el, (y1 - y0, x1 - x0), x0, y0) > 128).astype(np.uint8)
        core_ = cv2.erode(m, np.ones((3, 3), np.uint8))
        core_ = cv2.erode(core_, np.ones((3, 3), np.uint8)) if core_.sum() > 60 else core_
        p = flat[y0:y1, x0:x1][(core_ if core_.sum() >= 8 else m) > 0]
        if len(p) < 3:
            continue
        g = p.astype(np.int32).sum(1)
        core = np.median(p[g <= np.percentile(g, 10)], axis=0).astype(np.uint8)
        k = to_lab(core[None, None])[0, 0]
        if c[0] > 75 and k[0] < c[0] - 30 and abs(float(to_lab(np.median(p, 0).astype(np.uint8)[None, None])[0, 0][0]) - c[0]) < 14:
            continue                                       # 옅은 칠 위에 검은 글자가 얹힌 자리: 표 머리의 '위'에 검은 동그라미가 생겼다(1064)
        if math.hypot(k[1], k[2]) < 5:
            el["bgr"] = np.array([0, 0, 0], np.uint8) if black and k[0] < 72 else core
            n += 1
    return n


def svg_math(el, k):
    return (f'<g id="{el.get("id") or f"math-{k}"}" data-latex={quoteattr(el["latex"])} fill="{to_hex(el["bgr"])}" '
            f'transform="translate({_n(el["tx"])} {_n(el["ty"])}) scale({el["s"]:.5f})">'
            f'<title>{escape(el["latex"])}</title>{el["inner"]}</g>')


def render(elements, W, H):
    """요소 목록을 그려 본다(BGR). SVG 렌더러 없이도 결과를 검증·미리보기할 수 있게."""
    canvas = np.full((H, W, 3), 255, np.float32)
    texts = []

    def draw(items):
        for el in items:
            t = el["type"]
            if t == "text":
                texts.append(el)
            elif t == "group" and el.get("turned"):
                import wordfile
                draw(wordfile._placed(el))
            elif t == "group":
                draw(el["items"])
            elif t == "math":
                al = _math_raster(el["polys"], el["s"], el["tx"], el["ty"], W, H)[..., None]
                canvas[:] = canvas * (1 - al) + np.asarray(el["bgr"], np.float32) * al
            elif t == "image":
                x, y = int(el["x"]), int(el["y"])
                im, al = el["bgr"].astype(np.float32), (el["alpha"].astype(np.float32) / 255)[..., None]
                h, w = im.shape[:2]
                canvas[y:y + h, x:x + w] = canvas[y:y + h, x:x + w] * (1 - al) + im * al
            else:
                _draw_shape(canvas, el, W, H)
    try:
        draw(elements)
    finally:
        draw = None                                        # 자기를 부르는 함수는 고리가 되어 쪽 전체 그림(58MB)이 바로 안 풀린다: 그릴 때마다 쌓여 일꾼이 꺼졌다(1064)
    out = np.clip(canvas, 0, 255).astype(np.uint8)
    if texts:
        im = Image.fromarray(out[:, :, ::-1].copy())
        d = ImageDraw.Draw(im)
        for el in texts:
            if not el.get("sk"):
                draw_text(d, el, fill=(int(el["bgr"][2]), int(el["bgr"][1]), int(el["bgr"][0])))
        out = np.array(im)[:, :, ::-1].copy()
        for el in texts:
            if el.get("sk"):                               # 비스듬히: 줄 둘레만 따로 그려 기준선을 축으로 민다
                y0, y1 = max(0, int(el["y"] - 1.2 * el["size"])), min(H, int(el["y"] + 0.5 * el["size"]))
                if y1 - y0 > 2:
                    a = text_alpha(el, 0, y0, W, y1)
                    a = cv2.warpAffine(a, np.float32([[1, -0.21, 0.21 * (el["y"] - y0)], [0, 1, 0]]), (W, y1 - y0), flags=cv2.INTER_LINEAR)[..., None]
                    out[y0:y1] = np.clip(out[y0:y1] * (1 - a) + np.asarray(el["bgr"], np.float32) * a, 0, 255).astype(np.uint8)
    return out


def draw_text(d, el, ox=0.0, oy=0.0, fill=255):
    """글자 요소 하나를 SVG 렌더러와 같은 규칙(언어별 조판 + word-spacing)으로 그린다."""
    f = el["face"].pil(el["size"])
    lang, words = el.get("lang"), el["text"].split(" ")
    for i, (w, x) in enumerate(zip(words, word_starts(f, words, lang))):
        t_draw(d, (el["x"] - ox + x + i * el.get("wsp", 0.0), el["y"] - oy), w, f, fill, lang)


def text_alpha(el, x0, y0, x1, y1):
    """글자 요소가 덮는 정도(0..1)를 페이지의 한 구역 [y0:y1, x0:x1]에 그린 것."""
    im = Image.new("L", (x1 - x0, y1 - y0), 0)
    draw_text(ImageDraw.Draw(im), el, x0, y0)
    return np.asarray(im, np.float32) / 255.0


def _draw_shape(canvas, el, W, H):
    x0, y0, x1, y1 = el_bbox(el, W, H)
    if x1 <= x0 or y1 <= y0:
        return
    a = (shape_mask(el, (y1 - y0, x1 - x0), x0, y0).astype(np.float32) / 255)[..., None]
    canvas[y0:y1, x0:x1] = canvas[y0:y1, x0:x1] * (1 - a) + np.float32(el["bgr"]) * a


def _n(v):
    s = f"{v:.2f}".rstrip("0").rstrip(".")
    return s if s not in ("-0", "") else "0"


def _path_d(subpaths):
    out = []
    for sp in subpaths:
        out.append(f"M{_n(sp[0][0])} {_n(sp[0][1])}")
        for s in sp[1:]:
            out.append(s[0] + " ".join(f"{_n(p[0])} {_n(p[1])}" for p in s[1:]))
        out.append("Z")
    return "".join(out)


def _png_b64(bgr, alpha=None):
    img = bgr if alpha is None else np.dstack([bgr, alpha])
    return base64.b64encode(cv2.imencode(".png", img)[1].tobytes()).decode()


def svg_shape(el, extra=""):
    t = el["type"]
    if t == "image":
        h, w = el["bgr"].shape[:2]
        return (f'<image x="{_n(el["x"])}" y="{_n(el["y"])}" width="{w}" height="{h}" '
                f'href="data:image/png;base64,{_png_b64(el["bgr"], el["alpha"])}"{extra}/>')
    col = to_hex(el["bgr"])
    paint = (f'fill="none" stroke="{col}" stroke-width="{_n(el["sw"])}"' if el.get("stroke") is not None
             else f'fill="{col}"')
    if t == "rect" and el.get("gap") and el.get("stroke") is not None:
        s_, a, b = el["gap"]
        x0, y0, x1, y1 = el["x"], el["y"], el["x"] + el["w"], el["y"] + el["h"]
        if s_ != "t":
            y0, y1 = y1, y0
        P = [(x0 + b, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0), (x0 + a, y0)]
        return f'<polyline points="{" ".join(f"{_n(p)},{_n(q)}" for p, q in P)}" {paint}{extra}/>'
    if t == "rect":
        r = f' rx="{_n(el["rx"])}"' if el.get("rx", 0) > 0.3 else ""
        if el.get("dash") and el.get("stroke") is not None:
            r += f' stroke-dasharray="{_n(el["dash"][0])} {_n(el["dash"][1])}"'
        return f'<rect x="{_n(el["x"])}" y="{_n(el["y"])}" width="{_n(el["w"])}" height="{_n(el["h"])}"{r} {paint}{extra}/>'
    if t == "ellipse":
        rot = f' transform="rotate({_n(el["angle"])} {_n(el["cx"])} {_n(el["cy"])})"' if el.get("angle") else ""
        if abs(el["rx"] - el["ry"]) < 0.02 * max(el["rx"], el["ry"]) + 0.5 and not rot:
            return f'<circle cx="{_n(el["cx"])}" cy="{_n(el["cy"])}" r="{_n((el["rx"] + el["ry"]) / 2)}" {paint}{extra}/>'
        return f'<ellipse cx="{_n(el["cx"])}" cy="{_n(el["cy"])}" rx="{_n(el["rx"])}" ry="{_n(el["ry"])}"{rot} {paint}{extra}/>'
    if t == "line":
        dash = f' stroke-dasharray="{_n(el["dash"][0])} {_n(el["dash"][1])}"' if el.get("dash") else ""
        dx, dy = abs(el["x2"] - el["x1"]), abs(el["y2"] - el["y1"])
        if max(dx, dy) >= 40 and 0 < min(dx, dy) < 0.028 * max(dx, dy):      # 1.6도 안쪽으로 기운 긴 선은 곧은 선이다(사용자: "완벽한 직선")
            el = dict(el)
            for p_, q_ in ((("y1", "y2"),) if dx > dy else (("x1", "x2"),)):
                el[p_] = el[q_] = 0.5 * (el[p_] + el[q_])
        return (f'<line x1="{_n(el["x1"])}" y1="{_n(el["y1"])}" x2="{_n(el["x2"])}" y2="{_n(el["y2"])}" '
                f'stroke="{col}" stroke-width="{_n(el["sw"])}"{dash}{extra}/>')
    if t == "path":
        return f'<path d="{_path_d(el["subpaths"])}" fill="{col}" fill-rule="evenodd"{extra}/>'
    raise ValueError(t)


def svg_text(el):
    fc = el["face"]
    a = [f'x="{_n(el["x"])}"', f'y="{_n(el["y"])}"', f"font-family={quoteattr(fc.family)}",
         f'font-size="{_n(el["size"])}"', f'font-weight="{fc.weight}"']
    if fc.italic:
        a.append('font-style="italic"')
    if abs(el.get("wsp", 0)) > 0.05:
        a.append(f'word-spacing="{_n(el["wsp"])}"')
    style = []
    if el.get("lang"):
        a.append(f'xml:lang="{el["lang"]}" lang="{el["lang"]}"')
        if el["lang"] == "ko" and not el.get("locl", True):
            style.append("font-feature-settings:'locl' 0, 'calt' 0")
    if not RAQM:
        style.append("font-kerning:none;font-variant-ligatures:none")
    if style:
        a.append('style="' + ";".join(style) + '"')
    a += [f'fill="{to_hex(el["bgr"])}"', 'xml:space="preserve"', f'data-match="{el["score"]:.2f}"']
    if el.get("id"):
        a.insert(0, f'id="{el["id"]}"')
    y = el["y"] - (el.get("rise") or 0.0)
    if el.get("rise"):
        a = [f'y="{_n(y)}"' if q.startswith('y="') else q for q in a]
    if el.get("fb"):                 # 굵은 글꼴이 없어 테두리를 덧그려 굵게
        a.append(f'stroke="{to_hex(el["bgr"])}" stroke-width="{_n(0.035 * el["size"])}" stroke-linejoin="round"')
    if el.get("sk"):                 # 기울인 글꼴이 없어 비스듬히
        a.append(f'transform="matrix(1 0 -0.21 1 {_n(0.21 * y)} 0)"')
    t = f"<text {' '.join(a)}>{escape(el['text'])}</text>"
    if el.get("ul") or el.get("st") or el.get("hl"):
        w = t_len(fc.pil(el["size"]), el["text"], el.get("lang")) + el["text"].count(" ") * el.get("wsp", 0.0)
        s, c = el["size"], to_hex(el["bgr"])
        if el.get("hl"):
            t = f'<rect x="{_n(el["x"] - 0.04 * s)}" y="{_n(y - 0.88 * s)}" width="{_n(w + 0.08 * s)}" height="{_n(1.14 * s)}" fill="{el["hl"]}"/>' + t
        for on, dy in ((el.get("ul"), 0.13), (el.get("st"), -0.33)):
            if on:
                t += f'<line x1="{_n(el["x"])}" y1="{_n(y + dy * s)}" x2="{_n(el["x"] + w)}" y2="{_n(y + dy * s)}" stroke="{c}" stroke-width="{_n(max(0.8, 0.055 * s))}"/>'
    return t


def write_svg(path, W, H, page_mm, layers, reference=None, review=None):
    size = (f'width="{page_mm[0]:g}mm" height="{page_mm[1]:g}mm"' if page_mm else f'width="{W}" height="{H}"')
    o = ['<?xml version="1.0" encoding="UTF-8"?>',
         f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
         f'xmlns:inkscape="http://www.inkscape.org/namespaces/inkscape" {size} viewBox="0 0 {W} {H}">']

    def layer(id_, label, body, hidden=False):
        o.append(f'<g id="{id_}" inkscape:groupmode="layer" inkscape:label={quoteattr(label)}'
                 + (' style="display:none"' if hidden else "") + ">")
        o.extend(body)
        o.append("</g>")

    layer("paper", "종이(배경)", [f'<rect x="0" y="0" width="{W}" height="{H}" fill="#ffffff"/>'])
    if reference is not None:
        b64 = base64.b64encode(cv2.imencode(".jpg", reference, [cv2.IMWRITE_JPEG_QUALITY, 72])[1].tobytes()).decode()
        layer("reference", "원본 스캔(참고용)", [f'<image x="0" y="0" width="{W}" height="{H}" '
                                           f'preserveAspectRatio="none" href="data:image/jpeg;base64,{b64}"/>'], True)
    def xf(el, svg_):
        m = el.get("xf")
        if not m:
            return svg_
        return f'<g transform="matrix({" ".join(_n(v) for v in m)})">{svg_}</g>'

    for id_, label, els in layers:
        body = []
        for el in els:
            if el["type"] == "group":
                m = el.get("xf")
                body.append(f'<g id="{el["id"]}"' + (f' transform="matrix({" ".join(_n(v) for v in m)})"' if m else "") + ">")
                body += ["  " + xf(e, svg_text(e) if e["type"] == "text" else svg_math(e, f"{len(body)}-{k}") if e["type"] == "math" else svg_shape(e))
                         for k, e in enumerate(el["items"]) if not e.get("deleted")]
                body.append("</g>")
            elif el["type"] == "text":
                body.append(svg_text(el))
            elif el["type"] == "math":
                body.append(svg_math(el, len(body) + 1))
            else:
                body.append(xf(el, svg_shape(el)))
        layer(id_, label, body)
    if review:
        layer("review", "검토 필요(낮은 일치도)", review, True)
    o.append("</svg>")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(o))


# ─────────────────────────────────────────────────────────────────────────────
# 8. 전체 흐름
# ─────────────────────────────────────────────────────────────────────────────
_MODEL_AT = None   # 이번 사진에서 펴기 모델이 찾은 종이(locate.find)


def _by_model(img, max_side, quad=None, edges=None, was=None, src=None, ci=None):
    """펴기 모델로 종이를 찾아 편다(locate.py). 지금까지 찾은 테두리(quad, edges)가 종이를 잘랐거나 옆쪽·바닥을 넣었을 때,
    또는 was(그것으로 편 쪽의 글줄 휨 %)보다 뚜렷이 더 곧을 때만 (쪽, 크기 mm, True). 아니면 None"""
    global _LAST_3D, _LAST_HOW, _MODEL_AT, FOCAL_HINT, PRINCIPAL, FULL_MAX
    if UNWARP_RUNNER is None:
        return None
    try:
        import crumple
        import locate
        t = time.time()
        if was is None:
            _MODEL_AT = None
            seg = lambda im_: _ink_segments(im_, side=1400)[0]
            r = locate.find(UNWARP_RUNNER, img, quad, true_aspect, FOCAL_HINT, seg)
            if ci is not None and src is not None:      # 잘라 둔 원본: 종이가 잘린 자리에 닿으면 찍은 사진 전체에서
                d, h, w = os.path.dirname(os.path.abspath(src)), *img.shape[:2]
                (x0, y0), (x1, y1) = r["grid"].reshape(-1, 2).min(0), r["grid"].reshape(-1, 2).max(0)
                ink, full = os.path.join(d, "ink.json"), os.path.join(d, "src_full.jpg")
                if (r["score"] < 0.9 or min(x0 / w, y0 / h, 1 - x1 / w, 1 - y1 / h) < 0.004) and os.path.isfile(full)                         and not (os.path.isfile(ink) and os.path.getsize(ink) > 40):
                    im = cv2.imread(full)
                    r2 = locate.find(UNWARP_RUNNER, im, None, true_aspect, FOCAL_HINT, seg) if im is not None else None
                    if r2 is not None and r2["score"] >= max(0.8 if r2.get("ratio") else 0.85, r["score"]):
                        img, r, PRINCIPAL, FULL_MAX = im, r2, None, None
                        off = np.array(ci[:2], np.float64)
                        quad = None if quad is None else np.asarray(quad, np.float64) + off
                        edges = None if edges is None else [np.asarray(e, np.float64) + off for e in edges]
            ok, why = locate.better(img, r, quad, edges)
            f = locate.flat_quad(img, r["grid"]) if r["score"] >= locate.GOOD else None
            if not ok and f is not None and f[1] and r["score"] >= 0.9:
                ok, why = True, why + ", 가려진 귀퉁이"
            _MODEL_AT = r if r["score"] >= locate.GOOD else None
            if not ok:
                log(f"    펴기 모델: {why}{', ' + r['why'] if r.get('why') and not r.get('ratio') else ''} → 쓰지 않음 ({time.time() - t:.1f}s)")
                return None
            page, straight, holes = locate.page_of(img, r, FOCAL_HINT, true_aspect, max_side, f=f)
        else:
            r = _MODEL_AT
            page, straight, holes = locate.page_of(img, r, FOCAL_HINT, true_aspect, max_side)
            now = crumple.waviness(page, _ink_segments, flatten_illumination)
            why = f"글줄 휨 {was:.2f}→{'?' if now is None else f'{now:.2f}'}%"
            if now is None or now > 0.8 * was:
                log(f"    펴기 모델: {why} → 쓰지 않음 ({time.time() - t:.1f}s)")
                return None
        H, W = page.shape[:2]
        log(f"    펴기 모델: {why} → {'곧은 네모로' if straight else '휜 모양대로'} 폄 {W}x{H}{', 가려진 귀퉁이를 비움' if holes else ''} ({time.time() - t:.1f}s)")
        _LAST_HOW, _LAST_3D = "펴기 모델", False
        return page, (210.0, round(210.0 * H / W, 1)), True
    except Exception as e:
        log(f"    (펴기 모델 실패: {type(e).__name__}: {e})")
        return None


TEXT_PX = 22.0         # 글자 높이를 이만큼으로 맞춘다
DENSE_SIDE = 3100      # 글자가 빽빽한 쪽은 여기까지 덜 줄인다


def to_density(page, max_side, target=TEXT_PX):
    """글자 밀도에 맞춘 쪽의 크기(1061, 사용자: "글자 밀도라는 개념을 구상해서, 그거에 따라 글자 크기를 달리 하는 구조를 만들자").
    밀도 = 쪽의 긴 변에 글자가 몇 개 높이로 들어가나. 보통 쪽(100 안팎)은 2400px이면 넉넉하지만 신문(140)은 글자가 17px밖에 안 된다.
    찍은 화소가 남아 있으면 버리지 않고, 글자 높이가 어느 쪽에서나 비슷하도록 빽빽할수록 덜 줄인다"""
    L = max(page.shape[:2])
    if L <= max_side:
        return page
    c = text_char_px(page)
    side = max_side if not c else min(L, max(max_side, L * target / c))
    if c:
        log(f"    글자 밀도 {L / c:.0f}: 글자 높이 {c * side / L:.0f}px가 되게 긴 변을 {side:.0f}px로")
    if side > 0.98 * L:
        return page
    k = side / L
    return cv2.resize(page, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)


def prepare(src, max_side=2400, do_rectify=True):
    """1단계(빠름): 용지를 찾아 펴고 조명을 고른 사진. 돌려주는 값: (flat, page_mm, 용지를 찾았나).
    앱은 이것을 먼저 '스캔'으로 보여 주고(필기 가능), 재구성은 뒤에서 이어 한다. 좌표는 재구성과 같다."""
    img = cv2.imread(src)
    if img is None:
        raise SystemExit(f"사진을 열 수 없어요: {src}")
    img = merge_burst(img, src)
    global FOCAL_HINT, QUAD_HINT, PRINCIPAL, FULL_MAX
    PRINCIPAL = FULL_MAX = None
    ci = _load_crop(src)
    if ci is not None:   # 이미 종이 둘레만 잘라 둔 원본: 초점거리·광축(렌즈 가운데)은 잘라 내기 전 사진 기준으로
        X0, Y0, W0, H0, f0 = ci
        FOCAL_HINT = f0 if f0 > 0 else None
        PRINCIPAL, FULL_MAX = (W0 / 2.0 - X0, H0 / 2.0 - Y0), float(max(W0, H0))
    else:
        FOCAL_HINT = _focal_px(src, img.shape)
    QUAD_HINT = _load_quad_hint(src, img.shape) if do_rectify else None
    global PAPER_FOUND
    PAPER_FOUND = False
    if do_rectify:
        img, ci = _paper_first(src, img, ci)
    model = None      # 펴기 모델로 찾아 편 쪽
    if do_rectify:
        model = _by_model(img, DENSE_SIDE, QUAD_HINT, EDGE_HINT, src=src, ci=ci)
    if model is None and do_rectify and CROP_ORIGINAL and ci is None and QUAD_HINT is not None:
        try:
            img, QUAD_HINT = _crop_to_hint(src, img, QUAD_HINT)
        except Exception as e:
            log(f"    (원본 잘라 두기 실패: {e})")
    try:
        if model is not None:
            page, page_mm, found = model
        else:
            page, page_mm, found = rectify_auto(img, DENSE_SIDE) if do_rectify else (None, None, False)
    finally:
        PRINCIPAL = FULL_MAX = None   # 카메라 화면의 종이 찾기(같은 파이썬)에 남지 않게
    if page is None:
        k = min(1.0, DENSE_SIDE / max(img.shape[:2]))
        page, page_mm = (cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else img), None
    if found and _LAST_HOW.startswith("글자"):  # 내용으로 편 쪽에는 종이 밖(책상)이 남을 수 있다 → 종이까지만
        page = trim_to_paper(page)
    if found and do_rectify and COVER_STAPLES and not _LAST_HOW.startswith("글자"):   # 내용으로 편 쪽은 가장자리가 종이 끝이 아니다
        try:
            import paper
            page, n_ = paper.drop_under(page)
            if n_:
                log(f"    쪽 밑에 드러난 다른 종이·책상 띠를 덮음({n_}변)")
        except Exception as e:
            log(f"    (쪽 가장자리 정리 실패: {e})")
    if found and do_rectify and model is None and _MODEL_AT is not None:
        try:
            import crumple
            was = crumple.waviness(page, _ink_segments, flatten_illumination)
            if was is not None and was >= 0.9:     # 글줄이 아직 휘었다 → 모델로 편 것이 뚜렷이 더 곧으면 그것으로
                m_ = _by_model(img, DENSE_SIDE, was=was)
                if m_ is not None:
                    page, page_mm, found = model = m_
        except Exception as e:
            log(f"    (휨 재기 실패: {type(e).__name__}: {e})")
    page = to_density(page, max_side)
    flat = flatten_illumination(page) if do_rectify else light_flat(page)
    if model is not None:
        try:
            import crumple
            import relief
            flat, mv = relief.flatten(flat, lambda p: _ink_segments(p, side=1400, tracks=True), passes=3)
            if mv:
                log(f"    글줄·표 선으로 아는 곳의 기울기로 폄(최대 {mv:.0f}px)")
            v_, c_ = crumple.score(flat), crumple.creases(flat)
            if v_ > 0.03 and c_ > 0.12:
                t_ = time.time()
                flat = crumple.relight(flat)
                log(f"    구김 그늘 지움(쪽의 {v_:.0%}, 빗금 {c_:.0%}, {time.time() - t_:.1f}s)")
        except Exception as e:
            log(f"    (구김 펴기 실패: {type(e).__name__}: {e})")
    if found:
        flat = refine_geometry(flat)
        if PAPER_A4:
            flat, page_mm = snap_a4(flat, page_mm, max(max_side, max(flat.shape[:2])))
    if COVER_STAPLES and do_rectify:  # 찍은 종이에만(불러온 PDF에는 스테이플러가 없다)
        try:
            import paper
            flat, n_ = paper.drop_rings(flat)
            if n_:
                log(f"    스프링 고리·구멍 {n_}개를 종이 색으로 덮음")
            flat, n_ = paper.drop_outside(flat)
            if n_:
                log(f"    종이 밖 어두운 바닥 {n_}곳을 종이 색으로 덮음")
            for _ in range(3):   # 고리의 왼쪽 반과 오른쪽 반이 떨어져 보이면 한 번에 다 못 지운다
                flat, n_ = paper.drop_spiral(flat)
                if not n_:
                    break
                log(f"    스프링 줄 {n_}개를 종이 색으로 덮음")
        except Exception as e:
            log(f"    (스프링 지우기 실패: {e})")
        flat = _flatten_last(flat, src)
        flat = cover_staples_holes(flat)
        try:
            import paper
            flat, n_ = paper.drop_streaks(flat)
            if n_:
                log(f"    변에 늘어난 줄무늬와 책상 띠를 종이 색으로 덮음({n_}변)")
        except Exception as e:
            log(f"    (줄무늬 지우기 실패: {e})")
    if UPSCALE_SMALL and (found or not do_rectify or _paper_fills_image(img)):   # 종이를 못 찾아 바닥까지 든 사진을 키우면 나뭇결을 읽느라 끝이 안 난다(1056)
        flat = upscale_small_text(flat)
    return flat, page_mm, found


def _flatten_last(flat, src):
    """뒷면 비침을 지우고(through.py), 남은 휨을 끝까지 편다(unbend.py). 필기한 쪽을 다시 변환할 때는 필기 자리가 어긋나지 않게
    처음 변환 때 편 쪽(unbend.txt가 있는 쪽)만 편다"""
    try:
        import through
        t = time.time()
        flat, n_ = through.drop(flat)
        if n_:
            log(f"    뒷면 비침 {n_}곳을 지움 ({time.time() - t:.1f}s)")
    except Exception as e:
        log(f"    (뒷면 비침 지우기 실패: {type(e).__name__}: {e})")
    try:
        import unbend
        t = time.time()
        d = os.path.dirname(os.path.abspath(src))
        ink, mark = os.path.join(d, "ink.json"), os.path.join(d, "unbend.txt")
        if os.path.isfile(ink) and os.path.getsize(ink) > 40 and not os.path.isfile(mark):
            return flat
        big = PAPER_FOUND == "펼친 공책"

        def tracks(im):
            r = _ink_segments(im, side=2000, tracks=True)
            if big:                                       # 글이 적은 쪽이면 짧은 줄까지. 종이 가장자리에 남은 바깥 그늘은 세로선이 아니다
                if len(r[0]) < 20:
                    r = _ink_segments(im, side=2000, tracks=True, short=True)
                W_ = im.shape[1]
                r = r[0], [t for t in r[1] if 0.012 * W_ < np.mean(t[:, 0]) < 0.988 * W_]
            return r
        flat, mv = unbend.unbend(flat, tracks, 0.08 if big else 0.05, log=log, few=big)
        log(f"    완전히 펴기: 가장 크게 {mv:.0f}px 옮김 ({time.time() - t:.1f}s)")
        with open(mark, "w") as f:
            f.write(f"{mv:.1f}")
        if big:
            import paper
            flat, n_ = paper.drop_corners(flat)
            if n_:
                log(f"    귀퉁이에 남은 책상·그늘 {n_}곳을 종이 색으로 덮음")
    except Exception as e:
        log(f"    (완전히 펴기 실패: {type(e).__name__}: {e})")
    return flat


UPSCALE_SMALL = True  # 글자가 작게 찍힌 사진은 키워서 처리한다(메신저로 받아 줄어든 사진, 멀리서 찍은 두 쪽 등)


def _read_frame(p):
    """여러 장 찍기의 한 장: burst_K.yuv(앱이 손실 없이 쓴 NV21, 머리 16바이트) 또는 예전 burst_K.jpg. 못 읽으면 None."""
    if p is None:
        return None
    if p.endswith(".yuv"):
        raw = np.fromfile(p, np.uint8)
        if len(raw) < 16 or raw[:4].tobytes() != b"NV21":
            return None
        w, h, rot = (int(v) for v in np.frombuffer(raw[4:16].tobytes(), "<i4"))
        n = w * h * 3 // 2
        if w <= 0 or h <= 0 or len(raw) < 16 + n:
            return None
        bgr = cv2.cvtColor(raw[16:16 + n].reshape(h * 3 // 2, w), cv2.COLOR_YUV2BGR_NV21)
        r = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}.get(rot % 360)
        return cv2.rotate(bgr, r) if r is not None else bgr
    return cv2.imread(p)


MERGE_CLEANUP = True  # 합친 뒤 큰 원본 장들(.yuv, 장당 18MB)을 지우고 merged.jpg 하나만 남긴다


def _hp(g):
    """위상 상관용: 낮은 주파수(조명·그늘)를 빼서 무늬만 남긴다(밋밋한 곳이 이동 0으로 끌어당기지 않게)."""
    return g - cv2.GaussianBlur(g, (0, 0), 3)


def _tile_shifts(R, G, tile, xs, ys, win, min_std=0.15, min_resp=0.3):
    """칸마다 G가 R에 비해 얼마나 밀렸나(위상 상관, 부화소). 무늬가 없거나 믿기 어려운 칸은 nan."""
    out = np.full((len(ys), len(xs), 2), np.nan, np.float32)
    lim = tile / 4
    for j, y in enumerate(ys):
        for i, x in enumerate(xs):
            A = R[y:y + tile, x:x + tile]
            if A.std() < min_std:
                continue
            (sx, sy), rr = cv2.phaseCorrelate(A, G[y:y + tile, x:x + tile], win)
            if rr >= min_resp and abs(sx) < lim and abs(sy) < lim:
                out[j, i] = (sx, sy)
    return out


def _fill_field(f):
    """빈 칸(nan)은 이웃의 가중 평균으로 메우고, 있는 칸도 이웃과 반씩 섞어 매끈하게."""
    m = ~np.isnan(f[..., 0].copy())
    den = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 1.5)
    out = np.zeros_like(f)
    for c in range(2):
        v = np.where(m, f[..., c], 0).astype(np.float32)
        sm = np.where(den > 0.05, cv2.GaussianBlur(v, (0, 0), 1.5) / np.maximum(den, 1e-6), 0)
        out[..., c] = np.where(m, 0.5 * v + 0.5 * sm, sm)
    return out


FIELD_STEP = 64          # 남은 이동 마당의 칸 크기(반 크기 그림에서, 원본 128px)
FIELD_T = FIELD_STEP     # 칸 가운데 = FIELD_T/2 + i·FIELD_STEP


def _field_maps(H, fld, w, h, scale=1.0):
    """기준 좌표 (x,y) → (+이동 마당) → H → 이 장의 좌표를 2채널 지도(cv2.remap(src, 지도, None)용)로.
    H는 이 크기의 좌표, 마당은 반 크기에서 구한 것이면 scale=2. (모두 OpenCV 안에서 — numpy로 하면 몇 배 느리다)"""
    # 마당(칸 가운데 = FIELD_T/2 + i·FIELD_STEP)을 이 크기로 늘림: 칸 격자 → 픽셀 좌표의 아핀 변환
    st = FIELD_STEP * scale
    A = np.float32([[st, 0, (FIELD_T / 2) * scale], [0, st, (FIELD_T / 2) * scale]])
    fl = cv2.warpAffine(np.ascontiguousarray(fld, dtype=np.float32), A, (w, h), flags=cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_REPLICATE)
    if scale != 1.0:
        fl *= scale
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    fl[..., 0] += gx
    fl[..., 1] += gy
    del gx, gy
    return cv2.perspectiveTransform(fl, np.asarray(H, np.float64))


def _align_frame(Rh, Gh):
    """반 크기·고주파 그림 Rh(기준), Gh(맞출 장) → (H, 이동 마당) — 반 크기 좌표. 못 맞추면 None.
    폰 카메라의 여러 장 합성처럼: 전체 이동 → 칸별 이동으로 호모그래피(종이 평면·손떨림 회전·원근) →
    촘촘한 칸별 남은 이동(렌즈 왜곡·롤링 셔터·살짝 휜 종이)을 매끈한 마당으로. OpenCV 위상 상관은 부화소 이동을
    조금 덜 재므로(약 85%) 맞춘 뒤 다시 재기를 되풀이한다."""
    h, w = Rh.shape
    k = 1000.0 / max(h, w)
    a = cv2.resize(Rh, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    b = cv2.resize(Gh, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    (dx, dy), _ = cv2.phaseCorrelate(a, b, cv2.createHanningWindow(a.shape[::-1], cv2.CV_32F))
    H = np.array([[1, 0, dx / k], [0, 1, dy / k], [0, 0, 1]], np.float64)
    T = 192
    win = cv2.createHanningWindow((T, T), cv2.CV_32F)
    xs = np.linspace(0, w - T, 7).astype(int)
    ys = np.linspace(0, h - T, 9).astype(int)
    cx, cy = np.meshgrid(xs + T / 2, ys + T / 2)
    n_in = 0
    for it in range(2):
        gw = cv2.warpPerspective(Gh, H, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REFLECT)
        sh = _tile_shifts(Rh, gw, T, xs, ys, win)
        ok = ~np.isnan(sh[..., 0].copy())
        if ok.sum() < 10:
            return None
        src = np.c_[cx[ok], cy[ok]]
        dst = cv2.perspectiveTransform((src + sh[ok]).reshape(-1, 1, 2).astype(np.float64), H).reshape(-1, 2)
        Hn, inl = cv2.findHomography(src, dst, cv2.RANSAC, 1.5)
        if Hn is None:
            return None
        H, n_in = Hn, int(inl.sum())
    if n_in < 8:
        return None
    # 남은 이동: 칸(FIELD_STEP)마다 루카스-카나데 최소제곱(기울기로 직접 푼다 — 위상 상관의 부화소 치우침이 없다)
    S_ = FIELD_STEP
    nbx, nby = w // S_, h // S_
    fld = np.zeros((nby, nbx, 2), np.float32)
    Rs = cv2.GaussianBlur(Rh, (0, 0), 1.0)
    crop = (slice(0, nby * S_), slice(0, nbx * S_))

    def bsum(a):  # 칸마다 평균
        return cv2.resize(np.ascontiguousarray(a[crop]), (nbx, nby), interpolation=cv2.INTER_AREA)
    for it in range(3):
        mp = _field_maps(H, fld, w, h)
        gw = cv2.GaussianBlur(cv2.remap(Gh, mp, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT), (0, 0), 1.0)
        avg = 0.5 * (Rs + gw)
        gx = cv2.Sobel(avg, cv2.CV_32F, 1, 0, ksize=3) / 8.0
        gy = cv2.Sobel(avg, cv2.CV_32F, 0, 1, ksize=3) / 8.0
        e = Rs - gw
        a11, a12, a22 = bsum(gx * gx), bsum(gx * gy), bsum(gy * gy)
        b1, b2 = bsum(gx * e), bsum(gy * e)
        det = a11 * a22 - a12 * a12
        tr = a11 + a22
        lam_min = 0.5 * (tr - np.sqrt(np.maximum(tr * tr - 4 * det, 0)))
        ok = lam_min > 0.02 * float(np.median(tr)) + 1e-6  # 무늬가 한 방향뿐이거나 없는 칸은 빼고 이웃으로 메운다
        dx = np.where(ok, (a22 * b1 - a12 * b2) / np.where(ok, det, 1), np.nan)
        dy = np.where(ok, (a11 * b2 - a12 * b1) / np.where(ok, det, 1), np.nan)
        f = np.stack([dx, dy], -1).astype(np.float32)
        f[np.hypot(f[..., 0], f[..., 1]) > 2] = np.nan  # 한 번에 크게 움직이라는 칸은 믿지 않는다(움직인 물건·반사)
        fld = fld + _fill_field(f)
    return H, fld


def crisp(img, n):
    """여러 장을 겹친 그림의 획을 또렷하게: 겹치면 잡음은 줄지만 장마다 화소를 옮겨 놓느라 획 가장자리가 무뎌진다(1052, 사용자:
    "조용히 찍기가 흐린 것 같아"). 잡음이 준 만큼(장수 n)만 세우고, 둘레의 가장 밝고 어두운 값을 넘지 않게 해 흰 테가 안 생긴다"""
    a = 1.3 if n >= 8 else 1.0 if n >= 4 else 0.6
    f = img.astype(np.float32)
    f += a * (f - cv2.GaussianBlur(f, (0, 0), 1.5))
    k = np.ones((5, 5), np.uint8)
    return np.clip(f, cv2.erode(img, k).astype(np.float32) - 3, cv2.dilate(img, k).astype(np.float32) + 3).clip(0, 255).astype(np.uint8)


def _focus_split(d, cand):
    """둘째 초점으로 찍기 시작한 장의 자리(cand 안의 번호). 초점을 한 번만 맞췄으면 장 수 그대로"""
    try:
        with open(os.path.join(d, "focus.txt"), encoding="utf-8") as f:
            k = int(f.read().split()[0])
        n = sum(1 for p in cand if int(os.path.basename(p).split("_")[1].split(".")[0]) < k)
        return n if 0 < n < len(cand) else len(cand)
    except Exception:
        return len(cand)


def _focus_blend(a, b, half_hp, D, kh):
    """초점이 다른 두 그림(같은 크기): b를 a에 맞춘 뒤 글자가 더 또렷한 쪽을 자리마다 쓴다. → (그림, b를 쓴 비율) 또는 None(b가 나은 곳이 없다)
    같은 글이므로 고주파 세기를 바로 견줄 수 있다. 초점을 옮기면 배율이 1~2% 달라지는 것도 _align_frame이 맞춘다"""
    h, w = a.shape[:2]
    r = _align_frame(half_hp(a), half_hp(b))
    if r is None:
        return None
    mp = _field_maps(D @ r[0] @ np.linalg.inv(D), r[1], w, h, scale=1 / kh)
    b = cv2.remap(b, mp, None, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    ok = cv2.inRange(mp, (0.0, 0.0), (w - 1.0, h - 1.0))
    del mp
    q = 4                                                     # 세기는 4px마다만 본다

    def power(im):
        e = _hp(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32)) ** 2
        return cv2.GaussianBlur(cv2.resize(e, (w // q, h // q), interpolation=cv2.INTER_AREA), (0, 0), 48 / q)
    ea, eb = power(a), power(b)
    m = np.clip(((eb + 4) / (ea + 4) - 1.12) / 0.4, 0, 1)     # 4: 빈 종이의 잡음
    m[cv2.erode(cv2.resize(ok, (w // q, h // q), interpolation=cv2.INTER_NEAREST), np.ones((9, 9), np.uint8), borderValue=0) == 0] = 0
    m = cv2.GaussianBlur(m, (0, 0), 24 / q)
    used = float((m > 0.5).mean())
    if used < 0.002:
        return None
    lo = lambda im: cv2.GaussianBlur(cv2.resize(im, (w // 16, h // 16), interpolation=cv2.INTER_AREA).astype(np.float32), (0, 0), 6)
    g = cv2.resize(np.clip((lo(a) + 8) / (lo(b) + 8), 0.8, 1.25), (w, h), interpolation=cv2.INTER_LINEAR)      # 밝기는 첫 초점에 맞춘다
    m = cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)[..., None]
    af = a.astype(np.float32)
    return np.clip(af + m * (b.astype(np.float32) * g - af) + 0.5, 0, 255).astype(np.uint8), used


def merge_burst(img, src):
    """앱의 무음 찍기는 카메라 영상에서 여러 장(burst_0.yuv …, 예전 판은 src.jpg + burst_1.jpg …)을 이어서 떼어 낸다.
    폰 카메라가 사진을 찍을 때 하는 여러 장 합성과 같은 일을 한다:
      1) 가장 선명한 장을 기준으로 고르고, 흔들려 흐린 장(선명도 기준의 60% 미만)은 뺀다
      2) 나머지를 기준에 맞춘다 — 칸별 위상 상관으로 호모그래피(종이 평면·원근), 그 위에 칸별 남은 이동(_align_frame)
      3) 픽셀마다 기준과 얼마나 다른지로 무게를 줘 합친다(움직인 것·덜 맞은 곳이 겹쳐 보이는 '고스트'를 막는다)
    잡음은 대략 √(장수)배 준다. 합친 그림은 merged.jpg로 남겨 다시 처리할 때 그대로 쓴다."""
    import glob
    d = os.path.dirname(os.path.abspath(src))
    merged_p = os.path.join(d, "merged.jpg")
    if os.path.isfile(merged_p):
        m = cv2.imread(merged_p)
        if m is not None:
            log("    여러 장 합친 그림(merged.jpg)을 씀")
            return m

    def idx(p):
        try:
            return int(os.path.basename(p).split("_")[1].split(".")[0])
        except Exception:
            return 0
    yuv = sorted(glob.glob(os.path.join(d, "burst_*.yuv")), key=idx)
    if yuv:
        cand = yuv
    else:
        jp = sorted(glob.glob(os.path.join(d, "burst_*.jpg")), key=idx)
        if not jp:
            return img
        cand = [None] + jp  # None = img(src.jpg)
    try:
        t0 = time.time()
        h, w = img.shape[:2]
        kh = 0.5 if max(h, w) > 2400 else 1.0  # 맞추기는 반 크기에서(빠르다; 0.05px 정밀도 → 원본 0.1px)

        def load(p):
            f = img if p is None else _read_frame(p)
            return f if f is not None and f.shape == img.shape else None

        def half_hp(f):
            g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
            if kh < 1:
                g = cv2.resize(g, None, fx=kh, fy=kh, interpolation=cv2.INTER_AREA)
            return _hp(g.astype(np.float32))

        scores = []  # 선명도: 4분의 1 크기 그림의 고주파 세기
        for p in cand:
            f = load(p)
            if f is None:
                scores.append(-1.0)
                continue
            g = cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
            scores.append(float(_hp(g.astype(np.float32)).var()))
        # 초점을 두 군데 맞춰 찍었으면(1061, focus.txt = 둘째 초점의 첫 장 번호) 묶음마다 따로 합친 뒤 자리마다 또렷한 쪽을 쓴다
        cut = _focus_split(d, cand) if yuv else len(cand)
        best = int(np.argmax(scores[:cut]))
        if scores[best] <= 0:
            return img
        # 카메라가 보여 준 사각형(quad.txt)은 첫 장 기준이다 → 첫 장이 많이 흐리지 않으면 첫 장을 기준으로(좌표가 그대로 맞게)
        if yuv and os.path.isfile(os.path.join(d, "quad.txt")) and scores[0] >= 0.7 * scores[best]:
            best = 0
        ref = load(cand[best])
        # 종이 둘레만 합친다(사진의 3분의 1쯤 — 빠르고 메모리도 적게). 못 찾으면 전체
        x0, y0, x1, y1 = 0, 0, w, h
        q = _load_quad_hint(src, img.shape) if best == 0 else None  # 카메라가 보여 준 사각형이 있으면 그것으로
        if q is None:
            try:
                q = find_page_quad(ref, refine=False)
            except Exception:
                q = None
        if q is not None:
            mg = 0.04 * max(h, w)
            x0, y0 = max(0, int(q[:, 0].min() - mg)), max(0, int(q[:, 1].min() - mg))
            x1, y1 = min(w, int(q[:, 0].max() + mg)), min(h, int(q[:, 1].max() + mg))
            if (x1 - x0) * (y1 - y0) < 0.05 * w * h:
                x0, y0, x1, y1 = 0, 0, w, h
        cw, ch = x1 - x0, y1 - y0
        kh = 0.5 if max(cw, ch) > 1600 else 1.0
        refc = ref[y0:y1, x0:x1]
        Rh = half_hp(refc)
        ref_full = cv2.GaussianBlur(cv2.cvtColor(refc, cv2.COLOR_BGR2GRAY), (0, 0), 1.2).astype(np.float32)
        acc = refc.astype(np.float32)
        wsum = np.ones((ch, cw), np.float32)
        D = np.diag([1 / kh, 1 / kh, 1.0])
        n = 1
        TAU = 12.0
        main = None                                  # 첫 초점으로 합친 것(둘째 묶음을 합치는 동안 들고 있는다)
        far = int(np.argmax(scores[cut:])) + cut if cut < len(cand) and max(scores[cut:]) > 0 else -1
        for i, p in enumerate(cand):
            if i == cut and far >= 0:
                main = crisp(np.clip(acc / wsum[..., None] + 0.5, 0, 255).astype(np.uint8), n) if n > 1 else refc.copy()
                n1, w1 = n, float(wsum.mean())
                f = load(cand[far])
                fc = np.ascontiguousarray(f[y0:y1, x0:x1])
                Rh = half_hp(fc)
                ref_full = cv2.GaussianBlur(cv2.cvtColor(fc, cv2.COLOR_BGR2GRAY), (0, 0), 1.2).astype(np.float32)
                acc, n = fc.astype(np.float32), 1
                wsum[:] = 1
                del f, fc
            if i in (best, far) or scores[i] < 0.6 * scores[best if i < cut else far]:
                continue
            f = load(p)
            if f is None:
                continue
            fc = np.ascontiguousarray(f[y0:y1, x0:x1])
            del f
            r = _align_frame(Rh, half_hp(fc))
            if r is None:
                continue
            Hh, fld = r
            Hf = D @ Hh @ np.linalg.inv(D)
            mp = _field_maps(Hf, fld, cw, ch, scale=1 / kh)
            wf = cv2.remap(fc, mp, None, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
            valid = cv2.inRange(mp, (0.0, 0.0), (cw - 1.0, ch - 1.0))
            del mp
            dg = cv2.GaussianBlur(cv2.cvtColor(wf, cv2.COLOR_BGR2GRAY), (0, 0), 1.2).astype(np.float32)
            cv2.subtract(dg, ref_full, dst=dg)
            cv2.multiply(dg, dg, dst=dg, scale=1.0 / (TAU * TAU))
            wt = cv2.divide(1.0, dg + 1.0)               # 기준과 다를수록 무게가 작다(고스트 막기)
            wt[valid == 0] = 0
            cv2.accumulateProduct(wf.astype(np.float32), cv2.merge([wt, wt, wt]), acc)
            wsum += wt
            n += 1
            del wf, valid, dg, wt, fc
        if main is not None:
            two = crisp(np.clip(acc / wsum[..., None] + 0.5, 0, 255).astype(np.uint8), n) if n > 1 else acc.astype(np.uint8)
            got = _focus_blend(main, two, half_hp, D, kh)
            log(f"    초점 두 군데 합침: {n1}장 + {n}장, " + ("둘째 초점은 쓰지 않음" if got is None else f"쪽의 {got[1]:.0%}를 둘째 초점에서"))
            acc, n = (main if got is None else got[0]), n1 + n
            wsum[:] = w1
        elif n > 1:
            acc = crisp(np.clip(acc / wsum[..., None] + 0.5, 0, 255).astype(np.uint8), n)
        if n < 2:
            return ref
        out = ref.copy()
        out[y0:y1, x0:x1] = acc
        log(f"    여러 장 합성: {len(cand)}장 중 {n}장을 맞춰 합침(잡음 약 {math.sqrt(float(wsum.mean())):.1f}분의 1, {time.time() - t0:.1f}초)")
        if yuv:
            try:
                cv2.imwrite(merged_p, out, [cv2.IMWRITE_JPEG_QUALITY, 95])
                if MERGE_CLEANUP:
                    for p in yuv:
                        os.remove(p)
            except Exception as e:
                log(f"    (합친 그림 저장 실패: {e})")
        return out
    except Exception as e:
        log(f"    (여러 장 겹치기 실패: {e})")
        return img


def text_char_px(flat):
    """글자 높이(px) 어림: 밝기 문턱으로 잉크 조각을 나눠, 글자 크기 조각들의 높이(상위 사분위). 근거가 부족하면 None.
    한글은 한 글자가 여러 조각(ㅎ·ㅏ·ㄴ)으로 나뉘므로 가운데값 대신 75% 값을 쓴다."""
    g = cv2.cvtColor(flat, cv2.COLOR_BGR2GRAY)
    th = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 25, 15)
    n, cc, st, _ = cv2.connectedComponentsWithStats(th, 8)
    h, w, a = st[1:, 3], st[1:, 2], st[1:, 4]
    sel = (h >= 4) & (h <= 200) & (w >= 2) & (w <= 3 * h) & (a >= 6)
    if sel.sum() < 60:
        return None
    # 종이 결·그늘 무늬는 글자보다 훨씬 옅다 → 글자(넓이로 본 가운데 진하기)의 절반이 안 되는 조각은 뺀다.
    # (1052: 가까이 찍은 카드의 종이 결 수백 개를 8px짜리 글자로 보고 1.8배나 키워, 느리고 선마다 결이 묻어났다)
    dark = (255.0 - np.bincount(cc.ravel(), weights=g.ravel(), minlength=n)[1:] / np.maximum(1, a))
    o = np.argsort(dark[sel])
    ca = np.cumsum(a[sel][o])
    mid = float(dark[sel][o][np.searchsorted(ca, ca[-1] / 2)])
    strong = sel & (dark >= 0.5 * mid)
    if strong.sum() >= 25:
        sel = strong
    return float(np.percentile(h[sel], 75))


def upscale_small_text(flat, target=TEXT_PX, max_scale=3.0, max_side=4200):
    """글자 높이가 target보다 작으면(1.12배 넘게) 사진을 키운다: 고차 보간(바이큐빅) + 약한 선명화.
    정보가 늘지는 않지만, OCR과 글꼴 대조·윤곽 따기가 픽셀이 너무 적어 뭉개지는 것을 막는다."""
    try:
        cpx = text_char_px(flat)
        if cpx and target / cpx >= 1.12:
            try:                                           # 꾸민 쪽: 사진의 무늬를 작은 글자로 재서 1.75배로 키웠다(느리고 메모리 1.8GB, 1063)
                import backdrop
                b_ = backdrop.find(flat, flat.shape[1] / 1654.0)
                if b_ is not None:
                    cpx = text_char_px(b_.paper(flat))
            except Exception as e:
                log(f"    (꾸민 바탕 미리 보기 실패: {type(e).__name__})")
        if cpx is None or cpx <= 0:
            return flat
        k = min(max_scale, target / cpx, max_side / max(flat.shape[:2]))
        if k < 1.12:
            return flat
        up = cv2.resize(flat, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
        blur = cv2.GaussianBlur(up, (0, 0), 0.8 * k)
        a = 0.5 if k >= 1.3 else 0.25
        up = cv2.addWeighted(up, 1 + a, blur, -a, 0)  # 키우며 무뎌진 획 가장자리를 조금 세운다
        log(f"    작은 글자(약 {cpx:.0f}px) → 사진을 {k:.1f}배 키워 처리 {flat.shape[1]}x{flat.shape[0]} → {up.shape[1]}x{up.shape[0]}")
        return up
    except Exception as e:
        log(f"    (작은 사진 키우기 실패: {e})")
        return flat


_LAST_HOW = ""
COVER_STAPLES = True  # 스테이플러 심·펀치 구멍을 종이 색으로 덮는다(대부분 글자를 가리지 않는 자리에 있다)


def cover_staples_holes(flat):
    """종이 가장자리의 스테이플러 심과 펀치 구멍을 찾아 종이 색으로 덮는다.
    - 펀치 구멍: 가장자리 12% 안, 지름이 쪽 폭의 1.5~5%인 둥근 얼룩(원에 가까움 0.7 이상, 속이 꽉 참)
    - 스테이플러 심: 네 귀퉁이 18% 안, 길이가 쪽 폭의 2~9%이고 가늘고 긴(길이/두께 4 이상) 막대, 검정보다 옅은 쇠붙이 회색
      (글자 'l'·'1'은 짧고, 밑줄·괘선은 길어서 걸리지 않는다). 주변에 다른 잉크가 붙어 있으면(글자 위) 덮지 않는다"""
    try:
        H, W = flat.shape[:2]
        lab = cv2.cvtColor(flat, cv2.COLOR_BGR2LAB).astype(np.float32)
        Lc = lab[..., 0]
        bright = lab[Lc >= np.percentile(Lc, 70)]
        paper = np.median(bright, axis=0)
        ink = (np.linalg.norm(lab - paper, axis=2) > 28).astype(np.uint8)
        ink = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        n, cc, st, cen = cv2.connectedComponentsWithStats(ink, 8)
        cover = np.zeros((H, W), np.uint8)
        found = {"구멍": 0, "심": 0}
        S_ = min(H, W)
        for i in range(1, n):
            x, y, w, h, a = st[i]
            cx, cy = cen[i]
            near = min(cx, cy, W - cx, H - cy)
            m = (cc[y:y + h, x:x + w] == i).astype(np.uint8)
            kind = None
            d = max(w, h)
            # 구멍 지름은 5.5~6.5mm(A4 짧은 변의 2.6~3.1%). 동그라미 숫자(①②, 1.2~1.8%)는 작고 속이 비어 걸리지 않게
            if near < 0.12 * S_ and 0.022 * S_ <= d <= 0.05 * S_ and 0.75 <= w / max(1, h) <= 1.33:
                cn, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                per = sum(cv2.arcLength(c, True) for c in cn)
                circ = 4 * math.pi * a / max(1.0, per * per)
                big_ = max(cn, key=cv2.contourArea)
                full_, box_ = cv2.contourArea(big_), cv2.minAreaRect(big_)[1]
                # 네모(문제 번호 상자)나 속에 흰 글자가 있는 것은 구멍이 아니다(1052까지 '69' 상자가 지워졌다)
                boxy = full_ > 0.88 * max(1.0, box_[0] * box_[1]) or a < 0.93 * full_
                if circ >= 0.7 and a >= 0.8 * math.pi * (d / 2) ** 2 and not boxy:
                    kind = "구멍"
            if kind is None and min(cx, W - cx) < 0.18 * W and min(cy, H - cy) < 0.18 * H and 0.02 * S_ <= d <= 0.09 * S_:
                cn, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                (_, _), (rw, rh), ang_ = cv2.minAreaRect(max(cn, key=cv2.contourArea))
                L_, T_ = max(rw, rh), max(1.0, min(rw, rh))
                meanL = float(Lc[y:y + h, x:x + w][m > 0].mean())
                if L_ / T_ >= 4 and T_ <= 0.012 * S_ and meanL > 70 and a >= 0.5 * L_ * T_:
                    # 심은 속이 찬 막대다. 흐려서 글자끼리 붙은 짧은 낱말('never', 'sense')도 길쭉하지만 획은 낱말 높이보다 훨씬 가늘다
                    # (1050까지 이런 낱말이 통째로 지워졌다)
                    core = 2 * float(cv2.distanceTransform(cv2.copyMakeBorder(m, 1, 1, 1, 1, cv2.BORDER_CONSTANT), cv2.DIST_L2, 5).max())
                    # 같은 줄로 이어지는 잉크(앞뒤 낱말)가 있어도 글이다
                    th = math.radians(ang_ if rw >= rh else ang_ + 90)
                    t_ = L_ / 2 + np.arange(3, max(3.0 * T_, 0.025 * S_))
                    side = 0
                    for sg in (-1, 1):
                        px = np.clip(np.round(cx + sg * t_ * math.cos(th)).astype(int), 0, W - 1)
                        py = np.clip(np.round(cy + sg * t_ * math.sin(th)).astype(int), 0, H - 1)
                        side += int(any((ink[np.clip(py + o_, 0, H - 1), px] > 0).sum() >= 2 for o_ in (-int(0.3 * T_), 0, int(0.3 * T_))))
                    edge = x <= 3 or y <= 3 or x + w >= W - 3 or y + h >= H - 3   # 종이 가에 남은 책상 조각(글은 가에 닿지 않는다)
                    if edge or core >= 0.7 * T_ and a >= 0.7 * L_ * T_ and side == 0:
                        kind = "심"
            if kind is None:
                continue
            # 둘레에 다른 잉크(글자)가 붙어 있으면 덮지 않는다
            g = int(0.01 * S_) + 2
            X0, Y0, X1, Y1 = max(0, x - g), max(0, y - g), min(W, x + w + g), min(H, y + h + g)
            ring = (cc[Y0:Y1, X0:X1] != i) & (ink[Y0:Y1, X0:X1] > 0)
            if ring.sum() > 0.15 * a:
                continue
            found[kind] += 1
            cover[y:y + h, x:x + w] |= m
        if not cover.any():
            return flat
        cover = cv2.dilate(cover, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
        out = flat.copy()
        out[cover > 0] = cv2.cvtColor(np.uint8([[paper]]), cv2.COLOR_LAB2BGR)[0, 0]
        log(f"    스테이플러 심 {found['심']}개·펀치 구멍 {found['구멍']}개를 종이 색으로 덮음")
        return out
    except Exception as e:
        log(f"    (스테이플러·구멍 덮기 실패: {e})")
        return flat


def trim_to_paper(page):
    """편 쪽(조명 보정 전)에서 종이 밖(책상·바닥)을 잘라낸다. 이미 반듯하게 편 뒤라 종이 가장자리는 가로·세로 직선이다.
    네 변마다 가장자리 18% 안에서, 거의 모든 줄에 걸쳐 같은 방향으로 밝기가 바뀌는 세로(가로) 경계를 찾고
    (글자는 드문드문이라 가운데값에 안 잡힌다), 경계 밖이 종이와 색이 다르면 거기서 자른다."""
    try:
        H, W = page.shape[:2]
        k = 800.0 / max(H, W)
        sm = cv2.resize(page, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        lab = cv2.cvtColor(sm, cv2.COLOR_BGR2LAB).astype(np.float32)
        L = cv2.GaussianBlur(lab[..., 0], (0, 0), 1.5)
        h, w = L.shape
        gx = cv2.Sobel(L, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(L, cv2.CV_32F, 0, 1, ksize=3)
        c = lab[int(h * 0.3):int(h * 0.7), int(w * 0.3):int(w * 0.7)].reshape(-1, 3)
        paper = np.median(c[c[:, 0] >= np.percentile(c[:, 0], 50)], axis=0)
        mx, my = int(0.18 * w), int(0.18 * h)
        # 열(행)마다 세로(가로) 경계의 세기: 거의 온 길이에 걸친 경계만 남도록 가운데값(상자 선은 쪽의 일부에만 걸쳐 빠진다)
        colx = np.abs(np.median(gx[int(h * 0.03):int(h * 0.97)], axis=0))
        rowy = np.abs(np.median(gy[:, int(w * 0.03):int(w * 0.97)], axis=1))

        def peaks(prof, lo, hi, outer_first_from_low):
            """경계 후보(세기 6 이상인 봉우리)를 바깥쪽부터"""
            ps = [j for j in range(max(1, lo), min(len(prof) - 1, hi))
                  if prof[j] >= 6.0 and prof[j] >= prof[j - 1] and prof[j] >= prof[j + 1]]
            return ps if outer_first_from_low else ps[::-1]

        # 글자 같은 가는 어두운 획(블랙햇): 잘라낼 쪽에 이것이 있으면 종이 내용이 걸친 것이므로 자르지 않는다
        k9 = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
        clo = cv2.morphologyEx(L, cv2.MORPH_CLOSE, k9)
        chroma_ok = np.linalg.norm(cv2.GaussianBlur(lab[..., 1:], (0, 0), 3) - paper[1:], axis=2) < 8
        # 종이 색 바탕 위의 획만 센다(책상 무늬·바닥의 반사는 바탕이 종이 색이 아니다)
        bh = ((clo - L) > 35) & (clo > 0.75 * paper[0]) & chroma_ok
        bh[:4, :] = bh[-4:, :] = bh[:, :4] = bh[:, -4:] = False  # 그림 끝의 닫기 연산 찌꺼기

        def differs(region, strokes):
            if region.size == 0 or strokes.size == 0:
                return False
            if int(strokes.sum()) > 25:  # 쪽 번호 한 글자라도 걸치면 자르지 않는다
                return False
            med = np.median(region.reshape(-1, 3), axis=0)
            # 그늘진 종이는 어두워져도 색(a·b)은 그대로다 → 색이 다르거나(책상), 아주 어두울 때(검은 바닥)만 종이 밖으로 본다
            return float(np.linalg.norm(med[1:] - paper[1:])) > 6.0 or med[0] < 0.45 * paper[0]

        # 바깥에서 안쪽으로 보며, 경계 밖이 종이와 다른(책상) 첫 경계에서 자른다. 상자 선은 밖도 종이라 걸리지 않는다
        x0, x1, y0, y1 = 0, w, 0, h
        cy0, cy1, cx0, cx1 = int(h * 0.3), int(h * 0.7), int(w * 0.3), int(w * 0.7)
        for e in peaks(colx, 2, mx, True):
            if differs(lab[cy0:cy1, :max(1, e - 2)], bh[:, :max(1, e - 2)]):
                x0 = e + 2
                break
        for e in peaks(colx, w - mx, w - 2, False):
            if differs(lab[cy0:cy1, min(w - 1, e + 3):], bh[:, min(w - 1, e + 3):]):
                x1 = e - 1
                break
        for e in peaks(rowy, 2, my, True):
            if differs(lab[:max(1, e - 2), cx0:cx1], bh[:max(1, e - 2), :]):
                y0 = e + 2
                break
        for e in peaks(rowy, h - my, h - 2, False):
            if differs(lab[min(h - 1, e + 3):, cx0:cx1], bh[min(h - 1, e + 3):, :]):
                y1 = e - 1
                break
        if (x0, y0, x1, y1) == (0, 0, w, h) or (x1 - x0) * (y1 - y0) < 0.5 * w * h:
            return page
        X0, Y0, X1, Y1 = int(x0 / k), int(y0 / k), int(min(W, x1 / k)), int(min(H, y1 / k))
        log(f"    종이 밖 잘라내기: {W}x{H} → {X1 - X0}x{Y1 - Y0}")
        out = page[Y0:Y1, X0:X1].copy()
        # 종이 가장자리가 살짝 비뚤어 남은 바닥(아주 어두운 조각, 가장자리에 붙고 띠 4% 안)은 종이 색으로 메운다
        o_lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
        dark = (o_lab[..., 0].astype(np.float32) < 0.45 * paper[0]).astype(np.uint8)
        n_, cc_, st_, _ = cv2.connectedComponentsWithStats(dark, 8)
        oh, ow = out.shape[:2]
        band = 0.04 * min(oh, ow)
        fillm = np.zeros((oh, ow), bool)
        for i in range(1, n_):
            x, y, bw, bh2, a = st_[i]
            touch = x == 0 or y == 0 or x + bw >= ow or y + bh2 >= oh
            thin = min(y + bh2, oh - y) <= band or min(x + bw, ow - x) <= band
            if touch and thin and (bh2 <= band or bw <= band):
                fillm |= cc_ == i
        if fillm.any():
            pc = np.median(out[o_lab[..., 0] >= np.percentile(o_lab[..., 0], 70)].reshape(-1, 3), axis=0).astype(np.uint8)
            out[cv2.dilate(fillm.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0] = pc
        return out
    except Exception as e:
        log(f"    (종이 밖 잘라내기 실패: {e})")
        return page


QUAD_HINT = None  # 카메라 화면에 보였던 종이 사각형(이 그림의 px, TL·TR·BR·BL). prepare가 quad.txt에서 읽는다


CROP_ORIGINAL = True  # 카메라로 찍은 쪽: 화면에 보였던 종이 사각형 둘레만 잘라 원본(src.jpg)으로 삼는다(전체는 src_full.jpg)
PRINCIPAL = None      # 잘라 낸 원본에서 광축(렌즈 가운데)의 위치(px). None이면 그림 가운데
FULL_MAX = None       # 잘라 내기 전 사진의 긴 변(px). 초점거리를 모를 때 어림에 쓴다


def _load_crop(src):
    """crop.txt("x0 y0 원래폭 원래높이 초점거리px") → 값 다섯 개, 없으면 None."""
    p = os.path.join(os.path.dirname(os.path.abspath(src)), "crop.txt")
    try:
        v = [float(t) for t in open(p, encoding="utf-8").read().split()]
        return tuple(v) if len(v) == 5 else None
    except Exception:
        return None


def _crop_to_hint(src, img, quad):
    """종이 사각형 둘레(5% 여유)만 잘라 src.jpg로 쓴다. 사진 전체는 src_full.jpg로 남기고, 잘라 낸 자리·초점거리는
    crop.txt에, 사각형은 잘라 낸 그림 기준의 quad.txt(회전 0)로 다시 쓴다. 돌려주는 값: (잘라 낸 그림, 그 안의 사각형)."""
    h, w = img.shape[:2]
    q = np.asarray(quad, np.float64)
    (x0, y0), (x1, y1) = q.min(0), q.max(0)
    m = 0.05 * max(x1 - x0, y1 - y0)
    X0, Y0 = max(0, int(x0 - m)), max(0, int(y0 - m))
    X1, Y1 = min(w, int(math.ceil(x1 + m))), min(h, int(math.ceil(y1 + m)))
    if (X1 - X0) * (Y1 - Y0) > 0.75 * w * h:   # 종이가 사진을 거의 채움 → 자를 것이 없다
        return img, quad
    global PRINCIPAL
    crop = np.ascontiguousarray(img[Y0:Y1, X0:X1])
    d = os.path.dirname(os.path.abspath(src))
    full = os.path.join(d, "src_full.jpg")
    if not os.path.exists(full):
        os.replace(src, full)                  # 처음 찍은 사진 전체는 지우지 않고 따로 둔다
    tmp = os.path.join(d, ".src_crop.jpg")
    cv2.imwrite(tmp, crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
    os.replace(tmp, src)
    mp = os.path.join(d, "merged.jpg")
    if os.path.isfile(mp):                     # 다시 변환할 때 merge_burst가 쓰는 합친 그림도 같은 자리로
        cv2.imwrite(tmp, crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
        os.replace(tmp, mp)
    with open(os.path.join(d, "crop.txt"), "w", encoding="utf-8") as fh:
        fh.write(f"{X0} {Y0} {w} {h} {FOCAL_HINT or 0:.2f}")
    q2 = q - np.array([X0, Y0], np.float64)
    cw, ch = X1 - X0, Y1 - Y0
    global EDGE_HINT
    pts = list(q2)
    if EDGE_HINT is not None:
        EDGE_HINT = [np.asarray(e, np.float64) - np.array([X0, Y0], np.float64) for e in EDGE_HINT]
        pts += [p for e in EDGE_HINT for p in e]
    with open(os.path.join(d, "quad.txt"), "w", encoding="utf-8") as fh:
        fh.write("0 " + " ".join(f"{x / cw:.6f} {y / ch:.6f}" for x, y in pts))
    global FULL_MAX
    PRINCIPAL, FULL_MAX = (w / 2.0 - X0, h / 2.0 - Y0), float(max(w, h))
    log(f"    원본을 종이 둘레로 잘라 둠: {w}x{h} → {cw}x{ch} (사진 전체는 src_full.jpg)")
    return crop, q2.astype(np.float32)


PAPER_FOUND = False  # 지금 쪽의 사각형·휜 테두리를 종이 색으로 찾은 것인가(paper.py)


def _paper_first(src, img, ci):
    """종이 색으로 찾은 종이(paper.py)가 또렷한데 카메라가 준 사각형과 다르면 그것으로 바꾼다.
    이미 잘라 둔 원본이면(다시 변환) 자르기 전 사진(src_full.jpg)에서 찾아, 잘려 나간 곳이 있으면 처음부터 다시 자른다.
    돌려주는 값: (쓸 그림, 자르기 정보 또는 None). QUAD_HINT·EDGE_HINT·FOCAL_HINT를 고친다."""
    global QUAD_HINT, EDGE_HINT, PAPER_FOUND, FOCAL_HINT, PRINCIPAL, FULL_MAX
    try:
        import paper
        d = os.path.dirname(os.path.abspath(src))
        full = os.path.join(d, "src_full.jpg")

        def sides(q, e):
            return e if e is not None else [np.linspace(q[i], q[(i + 1) % 4], 17) for i in range(4)]
        if ci is not None and os.path.isfile(full) and QUAD_HINT is not None:
            # 필기한 쪽은 건드리지 않는다(쪽 모양이 바뀌면 필기 자리가 어긋난다)
            ink = os.path.join(d, "ink.json")
            fi = cv2.imread(full) if not (os.path.isfile(ink) and os.path.getsize(ink) > 40) else None
            r = paper.find(fi) if fi is not None else None
            if r is not None:
                off = np.array(ci[:2], np.float64)
                old = [np.asarray(e, np.float64) + off for e in sides(QUAD_HINT, EDGE_HINT)]
                v = paper.fit_of(r["poly"], old, fi.shape)
                if v < 0.95 and (r.get("cut") or not paper.outside_uniform(fi, r["poly"], old)):
                    log(f"    잘라 둔 원본이 종이와 다름(겹침 {v:.0%}) → 찍은 사진 전체에서 다시 자름")
                    for n_ in ("crop.txt", "merged.jpg"):   # merged.jpg는 잘린 자리의 그림이라 못 쓴다
                        try:
                            os.remove(os.path.join(d, n_))
                        except OSError:
                            pass
                    QUAD_HINT, EDGE_HINT, PAPER_FOUND = r["quad"].astype(np.float32), r["edges"], ("펼친 공책" if r.get("cut") else True)
                    FOCAL_HINT, PRINCIPAL, FULL_MAX = (ci[4] if ci[4] > 0 else None), None, None
                    return fi, None
        r = paper.find(img)
        if r is None:
            if QUAD_HINT is not None and _quad_inside_paper(img, QUAD_HINT):
                log("    종이 테두리: 카메라 화면의 사각형은 종이 안의 토막 → 쓰지 않음")
                QUAD_HINT = EDGE_HINT = None
            return img, ci
        if QUAD_HINT is not None:
            old = sides(QUAD_HINT, EDGE_HINT)
            v = paper.fit_of(r["poly"], old, img.shape)
            if v >= 0.985 or v < 0.95 and not r.get("cut") and paper.outside_uniform(img, r["poly"], old):
                return img, ci
            log(f"    종이 테두리: 카메라 화면의 사각형이 종이와 다름(겹침 {v:.1%}) → 종이 색으로 찾은 것")
        else:
            fills = _paper_fills_image(img)
            q = None if fills else find_page_quad(img)
            if q is None and (r.get("cut") or not fills):
                # 앨범에서 고른 사진: 옛 찾기가 못 찾았다고 새로 찾은 종이까지 버리면 책상째 변환된다(1053) → 사진 전체와 견준다
                h_, w_ = img.shape[:2]
                q = np.float32([[0, 0], [w_ - 1, 0], [w_ - 1, h_ - 1], [0, h_ - 1]])
            v = 1.0 if q is None else paper.fit_of(r["poly"], sides(q, None), img.shape)
            # 거의 같아도 종이가 눈에 띄게 더 넓으면(제목 띠 위 여백이 잘린 것) 종이 색으로 찾은 것을 쓴다
            if v >= 0.985 or v >= 0.95 and cv2.contourArea(r["poly"].astype(np.float32)) < 1.02 * cv2.contourArea(np.float32(q)) \
                    or not r.get("cut") and paper.outside_uniform(img, r["poly"], sides(q, None)):
                return img, ci
            log("    종이 테두리: 종이 색으로 찾은 것")
        QUAD_HINT, EDGE_HINT, PAPER_FOUND = r["quad"].astype(np.float32), r["edges"], ("펼친 공책" if r.get("cut") else True)
    except Exception as e:
        log(f"    (종이 색으로 찾기 실패: {type(e).__name__}: {e})")
    return img, ci


def _load_quad_hint(src, shape):
    """quad.txt("회전 x0 y0 … x3 y3", 센서 방향 0..1) → 이 그림(회전 적용된) 좌표의 사각형. 없거나 이상하면 None."""
    global EDGE_HINT
    EDGE_HINT = None
    p = os.path.join(os.path.dirname(os.path.abspath(src)), "quad.txt")
    if not os.path.isfile(p):
        return None
    try:
        v = [float(t) for t in open(p, encoding="utf-8").read().split()]
        # 9개: 꼭짓점만. 그 뒤에 변 네 개(변마다 n+1점, 꼭짓점 i → i+1)가 더 붙어 있으면 휜 테두리
        ne = len(v) - 9
        if len(v) < 9 or not (ne == 0 or (ne % 8 == 0 and ne // 8 >= 3)):
            return None
        rot = int(round(v[0])) % 360
        h, w = shape[:2]
        sw_, sh_ = (w, h) if rot in (0, 180) else (h, w)  # 센서 방향 그림의 크기

        def tr(x, y):
            x, y = x * sw_, y * sh_
            return {90: (sh_ - y, x), 180: (sw_ - x, sh_ - y), 270: (y, sw_ - x)}.get(rot, (x, y))
        q = np.array([tr(v[1 + 2 * i], v[2 + 2 * i]) for i in range(4)], np.float64)
        # 순서: 가운데 둘레 각도로 돌린 뒤 x+y가 가장 작은 점(왼쪽 위)부터 시계 방향
        c = q.mean(0)
        order = np.argsort(np.arctan2(q[:, 1] - c[1], q[:, 0] - c[0]))
        order = np.roll(order, -int(np.argmin(q[order].sum(1))))
        q = q[order]
        if cv2.contourArea(q.astype(np.float32)) < 0.03 * w * h:
            return None
        if ne:
            m = ne // 8
            ev = np.array(v[9:], np.float64).reshape(4, m, 2)
            ed = [np.array([tr(x, y) for x, y in e]) for e in ev]
            out = []
            for k in range(4):     # 꼭짓점 순서를 바꾼 대로 변도(돌면서 방향이 뒤집혔으면 거꾸로)
                a, b = int(order[k]), int(order[(k + 1) % 4])
                if (a + 1) % 4 == b:
                    out.append(ed[a])
                elif (b + 1) % 4 == a:
                    out.append(ed[b][::-1])
                else:
                    out = None
                    break
            EDGE_HINT = out
        return q.astype(np.float32)
    except Exception:
        EDGE_HINT = None
        return None


def _quad_from_hint(img, hint):
    """카메라가 보여 준 사각형을 바탕으로: 엔진이 찾은 사각형이 거의 같으면(모서리 4% 안) 그것, 아니면 각 변을 바로 옆
    (1.2% 안)의 종이 경계에 맞춘 것(2% 넘게 움직이면 안 믿음), 그것도 아니면 보여 준 그대로."""
    h, w = img.shape[:2]
    diag = math.hypot(h, w)
    q0 = np.asarray(hint, np.float32)
    global EDGE_HINT
    if PAPER_FOUND and EDGE_HINT is not None:
        return q0   # 종이 윤곽을 큰 그림에서 따라간 것이라 더 다듬지 않는다(아래 깔린 종이 끝에 다시 끌려가지 않게)
    if EDGE_HINT is not None:
        # 휜 테두리까지 받았으면: 그 곡선 둘레(긴 변의 1.5%)에서 큰 사진으로 다시 찾아 다듬는다(꼭짓점도 곡선끼리 만나는 곳)
        try:
            import page3d
            gray = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (0, 0), 1.5).astype(np.float32)
            R = max(40, int(0.015 * max(h, w)))
            c, e, f = page3d.outline(gray, q0, edges=EDGE_HINT, n=16, R=3 * R, passes=1)
            if sum(f) >= 2 and np.max(np.linalg.norm(c - q0, axis=1)) < 0.02 * diag:
                log(f"    종이 테두리: 카메라 화면의 휜 테두리(경계에 맞춰 다듬음, 변 {sum(f)}개)")
                EDGE_HINT = [ee if ff else _fit_ends(eh, c[i], c[(i + 1) % 4]) for i, (ee, ff, eh) in enumerate(zip(e, f, EDGE_HINT))]
                return c.astype(np.float32)
        except Exception as ex:
            log(f"    (휜 테두리 다듬기 실패: {ex})")
        log("    종이 테두리: 카메라 화면의 휜 테두리 그대로")
        return q0

    def dist(a, b):
        return float(np.max(np.linalg.norm(np.asarray(a, np.float64) - np.asarray(b, np.float64), axis=1)))
    try:
        qe = find_page_quad(img)
    except Exception:
        qe = None
    if qe is not None and dist(qe, q0) < 0.04 * diag:
        log("    종이 사각형: 카메라 화면의 사각형(엔진이 다시 찾은 것과 같음)")
        return qe
    try:
        qr = _refine_quad(img, q0)
        if np.all(np.isfinite(qr)) and dist(qr, q0) < 0.02 * diag:
            log("    종이 사각형: 카메라 화면의 사각형(경계에 맞춰 다듬음)")
            return qr
    except Exception:
        pass
    log("    종이 사각형: 카메라 화면의 사각형 그대로")
    return q0


def _fit_ends(poly, a, b):
    """꺾은선의 양 끝이 a, b가 되게 고르게 옮긴다."""
    p = np.asarray(poly, np.float64)
    t = np.linspace(0, 1, len(p))[:, None]
    return p + (1 - t) * (np.asarray(a, np.float64) - p[0]) + t * (np.asarray(b, np.float64) - p[-1])


EDGE_HINT = None  # 카메라 화면의 휜 테두리(변 네 개의 꺾은선, 꼭짓점 i → i+1, 이 그림 좌표). quad.txt에서 읽는다


def _paper_fills_image(img):
    """사진 가장자리(네 변의 얇은 띠) 가운데 셋 이상이 종이색(가운데 종이만큼 밝고 색이 거의 없음)이면 True:
    종이가 사진을 꽉 채웠거나, 이미 잘라 낸 스캔·화면 캡처, 흰 바탕 위 종이."""
    h, w = img.shape[:2]
    k = min(1.0, 400.0 / max(h, w))
    sm = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else img
    g = cv2.cvtColor(sm, cv2.COLOR_BGR2GRAY).astype(np.float32)
    sat = cv2.cvtColor(sm, cv2.COLOR_BGR2HSV)[..., 1].astype(np.float32)
    hh, ww = g.shape
    core = g[hh // 4: 3 * hh // 4, ww // 4: 3 * ww // 4]
    paper = float(np.percentile(core, 90))
    if paper < 120:
        return False
    is_paper = (g > 0.8 * paper) & (sat < 55)
    bw, bh = max(2, int(0.03 * ww)), max(2, int(0.03 * hh))
    sides = [is_paper[:bh, :], is_paper[-bh:, :], is_paper[:, :bw], is_paper[:, -bw:]]
    return sum(float(s.mean()) >= 0.8 for s in sides) >= 3


def _ink_outside(img, quad):
    """사진의 진한 잉크 가운데 사각형 밖에 있는 몫(0~1). 사진 가장자리 2%는 뺀다(그림자·스프링 구멍)."""
    k = min(1.0, 1200.0 / max(img.shape[:2]))
    sm = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else img
    g = cv2.cvtColor(sm, cv2.COLOR_BGR2GRAY).astype(np.float32)
    bg = cv2.GaussianBlur(cv2.dilate(g, np.ones((25, 25))), (0, 0), 12)
    ink = g < 0.72 * bg
    e = int(0.02 * max(g.shape))
    ink[:e] = ink[-e:] = False
    ink[:, :e] = ink[:, -e:] = False
    M = np.zeros(g.shape, np.uint8)
    cv2.fillConvexPoly(M, np.int32(np.asarray(quad, np.float64) * k), 1)
    M = cv2.dilate(M, np.ones((9, 9)))
    return float((ink & (M == 0)).sum()) / max(1, int(ink.sum()))


def _quad_inside_paper(img, quad):
    """사각형이 종이 테두리가 아니라 종이 안의 토막(문단·표·상자)인가: 변의 바로 안과 밖이 같은 종이 색인 변이 둘 이상이고,
    밖에도 글자가 꽤 있다(잉크의 6% 넘게). 이런 사각형대로 자르면 위아래 글이 사라진다(1052: 받은 스캔 84장 중 11장)"""
    k = min(1.0, 700.0 / max(img.shape[:2]))
    sm = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else img
    lab = cv2.cvtColor(sm.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)
    h, w = lab.shape[:2]
    q = np.asarray(quad, np.float64) * k
    c, off, same = q.mean(0), 0.02 * math.hypot(h, w), 0
    # 종이 밝기: 글자를 피해 밝은 쪽을 본다
    lab = np.dstack([cv2.dilate(lab[..., 0], np.ones((7, 7))), cv2.medianBlur(lab[..., 1], 5), cv2.medianBlur(lab[..., 2], 5)])
    for i in range(4):
        a, b = q[i], q[(i + 1) % 4]
        n = np.array([-(b - a)[1], (b - a)[0]]) / max(1e-6, np.linalg.norm(b - a))
        if (c - a) @ n < 0:
            n = -n
        P = a + np.linspace(0.08, 0.92, 40)[:, None] * (b - a)
        I, O = np.round(P + off * n).astype(int), np.round(P - off * n).astype(int)
        ok = (O[:, 0] >= 0) & (O[:, 1] >= 0) & (O[:, 0] < w) & (O[:, 1] < h) & (I.min(1) >= 0) & (I[:, 0] < w) & (I[:, 1] < h)
        if ok.sum() < 25:
            continue
        d = lab[I[ok, 1], I[ok, 0]] - lab[O[ok, 1], O[ok, 0]]
        same += int(np.mean((np.abs(d[:, 0].copy()) < 6) & (np.hypot(d[:, 1], d[:, 2]) < 5)) > 0.7)
    return same >= 2 and _ink_outside(img, quad) > 0.06


def rectify_auto(img, max_side=2400):
    """용지 테두리로 펴되, 테두리가 사진 가장자리에 걸렸거나 글자·선의 방향과 어긋나면 내용(소실점)으로 편다.
    편 뒤 남은 작은 기울기는 straighten으로 마저 없앤다. 돌려주는 값: (그림 또는 None, page_mm, 폈나)."""
    # 바탕은 '찾은 사각형대로 자르기'다:
    #  - 앱 카메라로 찍었으면 화면에 보여 준 사각형(quad.txt)을 그대로 쓴다(엔진이 찾은 것이 거의 같거나, 바로 옆에
    #    또렷한 종이 경계가 있을 때만 그쪽으로 조금 옮긴다)
    #  - 아니면 엔진이 찾은 사각형. 네 변이 사진 안에 있으면 무조건 그것으로 자른다
    #  글자 방향으로 펴기는 사각형이 없거나 종이가 사진 밖으로 넘칠 때만 쓴다
    #  (예전엔 찾은 사각형을 글자 방향과 견줘 버리곤 해서, 옆 종이에 끌려 책상째 펴는 일이 있었다)
    global _LAST_HOW, _LAST_3D, _LAST_QUAD
    quad, hinted = None, False
    if QUAD_HINT is not None:
        quad, hinted = _quad_from_hint(img, QUAD_HINT), True
    if quad is None:
        quad = find_page_quad(img)
        if quad is not None and _quad_inside_paper(img, quad):
            log("    용지 펴기: 찾은 사각형은 종이 안의 토막(밖에도 같은 종이·글자가 있음) → 쓰지 않음")
            quad = None
    # 종이가 사진을 꽉 채웠거나(이미 잘라 낸 스캔·화면 캡처·흰 바탕) 가장자리가 모두 종이색이면, 찾은 사각형이 작을 때
    # 그것은 종이 테두리가 아니라 종이 안의 상자·표다 → 사진 전체를 쪽으로 보고 글자·선 방향으로 기울기만 편다
    if _paper_fills_image(img):
        a_img = float(img.shape[0] * img.shape[1])
        a_q = float(cv2.contourArea(np.float32(quad))) if quad is not None else 0.0
        # 1051: 사각형이 커도(60%) 변이 사진 가장자리에 걸렸고 글자가 그 밖에 많이 남으면 종이 안의 한 토막이다
        # (받은 영어 학습지: 가운데 문단만 잘려 제목과 아래 문단이 사라졌다. 밖의 잉크 40%, 바르게 자른 사진은 3% 아래)
        part = quad is not None and not hinted and a_q < 0.85 * a_img and quad_on_border(quad, img.shape) \
            and _ink_outside(img, quad) > 0.15
        if a_q < 0.55 * a_img or part:
            log(f"    용지 펴기: 종이가 사진을 채움(찾은 사각형 {a_q / a_img:.0%}는 종이 안의 상자로 봄) → 사진 전체")
            _LAST_3D = False
            page = None
            try:
                vp = content_vps(img)
                if vp is not None:
                    page = rectify_by_content(img, vp, max_side)
            except Exception as e:
                log(f"    (내용으로 펴기 실패: {e})")
            if page is None:
                k = min(1.0, max_side / max(img.shape[:2]))
                page = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else img.copy()
                _LAST_HOW = "사진 전체"
            else:
                _LAST_HOW = "사진 전체+글자·선 방향"
            return page, None, True
    vp = None
    inside_ok = quad is not None and (hinted or not quad_on_border(quad, img.shape))
    if not inside_ok:
        try:
            vp = content_vps(img, region=quad if quad is not None else None)
            if vp is None and quad is not None:
                vp = content_vps(img)
        except Exception as e:  # 내용으로 펴기는 덤 — 실패해도 예전처럼
            log(f"    (내용으로 펴기 실패: {e})")
            vp = None
    page, page_mm, how = None, None, ""
    _LAST_3D = False
    _LAST_QUAD = quad
    if quad is not None and (inside_ok or vp is None or quad_agrees(quad, vp, img.shape)):
        page, page_mm = rectify(img, quad, max_side)
        how = "테두리"
        bent = None
        if PAPER_FOUND and EDGE_HINT is not None:
            # 종이 윤곽을 그대로 따라간 네 변이 있으면 그 변들을 쪽의 네 변으로 편다(들린 모서리·물결까지 반듯해진다).
            # 원통으로 휜 종이만 아는 입체 모델은 그런 것을 못 편다. 크게 휜 것(8% 넘게)만 입체 모델에 맡긴다
            try:
                import page3d
                bent = page3d.curve_bend(quad, EDGE_HINT)
                if bent <= (0.22 if PAPER_FOUND == "펼친 공책" else 0.08):   # 스프링에서 자른 펼친 공책은 정말로 크게 휜다
                    page = page3d.coons_unwarp(img, quad, EDGE_HINT, (page.shape[1], page.shape[0]))
                    how = "종이 윤곽대로"
                    log(f"    종이 윤곽대로 폄(변이 곧은 선에서 {100 * bent:.1f}% 벗어남)")
                else:
                    bent = None
            except Exception as e:
                bent = None
                log(f"    (윤곽대로 펴기 실패: {e})")
        if PAGE_3D and bent is None:
            try:
                r3 = rectify_3d(img, quad, page, max_side)
            except Exception as e:
                log(f"    (입체 모델 실패: {e})")
                r3 = None
            if r3 is not None:
                page, page_mm = r3
                how = "테두리+입체 모델"
                _LAST_3D = True
            elif EDGE_HINT is not None:
                # 입체 모델이 안 맞았어도 카메라가 휜 테두리를 줬으면, 그 네 변을 쪽의 네 변으로 편다(쿤스 면)
                try:
                    import page3d
                    bend = page3d.curve_bend(quad, EDGE_HINT)
                    if 0.008 < bend <= 0.08:   # 8% 넘게 휜 테두리는 테두리를 잘못 잡은 것일 때가 많다
                        page = page3d.coons_unwarp(img, quad, EDGE_HINT, (page.shape[1], page.shape[0]))
                        how = "테두리+휜 테두리 펴기"
                        log(f"    휜 테두리대로 폄(변이 곧은 선에서 {100 * bend:.1f}% 벗어남)")
                except Exception as e:
                    log(f"    (휜 테두리 펴기 실패: {e})")
    elif vp is not None:
        page = rectify_by_content(img, vp, max_side)
        how = "글자·선 방향"
    if page is None and quad is not None:
        page, page_mm = rectify(img, quad, max_side)
        how = "테두리(내용 펴기 실패)"
    _LAST_HOW = how
    if page is None:
        return None, None, False
    log(f"    용지 펴기: {how}")
    return page, page_mm, True


def detect_spread(flat):
    """펼친 책처럼 한 사진에 두 쪽이 나란히 있으면 나눌 자리(가로 비율 0..1), 아니면 None. 판단은 사용자에게 묻는 데만 쓴다.
    가로로 긴 쪽이고, 가운데(40~60%)에 접힌 골이 맨 위부터 맨 아래까지 이어지며(표·그림 테두리는 여백에서 끝난다), 골 둘레에는
    글자가 없고, 왼쪽·오른쪽 모두에 글이 있다. 골이 안 보여도 가운데가 위에서 아래까지 완전히 비어 있으면 묻는다."""
    h, w = flat.shape[:2]
    if not (1.15 <= w / h <= 2.1):
        return None
    g = cv2.cvtColor(cv2.resize(flat, (800, max(50, int(h * 800 / w))), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32)
    H = g.shape[0]
    y0, y1, e = int(0.03 * H), int(0.97 * H), int(0.05 * H)
    ink = (g < cv2.GaussianBlur(g, (0, 0), 9) - 18).astype(np.float32)[y0:y1]

    def near(x):          # 골 바로 양옆에 글자가 있는 높이의 몫
        st = np.hstack([ink[:, x - 24:x - 9], ink[:, x + 10:x + 25]]).max(axis=1)
        return float((cv2.blur(st[:, None], (1, 3)) > 0.3).mean())

    m, d = cv2.GaussianBlur(g, (0, 0), 1.5), 7
    A, B, M = m[:, :-2 * d], m[:, 2 * d:], m[:, d:-d]
    c = np.zeros_like(g)
    c[:, d:-d] = (2 * np.maximum(0, np.minimum(A, B) - M) + np.abs(A - B)) / np.maximum(40, np.maximum(A, B))
    f = lambda a, b: cv2.dilate(np.median(c[a:b], axis=0)[None], np.ones((1, 9), np.uint8))[0]
    v = np.percentile(np.stack([f(y0 + i * (y1 - y0) // 16, y0 + (i + 1) * (y1 - y0) // 16) for i in range(16)]), 30, axis=0)
    v = cv2.GaussianBlur(v[None], (0, 0), 2)[0]
    x = 320 + int(np.argmax(v[320:480]))
    ends = min(f(y0, y0 + e)[x - 6:x + 7].max(), f(y1 - e, y1)[x - 6:x + 7].max())
    text = min(ink[:, 60:x - 30].mean(), ink[:, x + 30:740].mean())
    if text >= 0.006 and v[x] >= 0.025 and v[x] >= 4 * max(0.003, float(np.median(v[80:720]))) and ends >= 0.04 and near(x) < 0.4:
        return float(x / 800)
    p = cv2.GaussianBlur(ink.mean(axis=0)[None], (0, 0), 6)[0]
    x = 320 + int(np.argmin(p[320:480]))
    if near(x) < 0.01 and ink[:, x - 9:x + 10].max(axis=1).mean() < 0.01 and min(ink[:, 60:x - 30].mean(), ink[:, x + 30:740].mean()) >= 0.02:
        return float(x / 800)
    return None


PAPER_A4 = True  # 앱 설정 "종이를 A4 비율로 펴기": 잰 비율이 A4에 가까우면 A4(1:√2)로 맞춘다
A4_RANGE = (1.18, 1.68)        # 종이 테두리로 편 쪽: 이 안이면 A4로 본다(사진으로 잰 비율은 ±10%쯤 틀리곤 한다)
A4_RANGE_WHOLE = (1.33, 1.50)  # 사진 전체를 쪽으로 쓴 경우(잘라 낸 스캔·화면 캡처): 화면 비율(16:10=1.6)은 건드리지 않게 좁게


def clean_rim(flat, depth=0.012):
    """쪽 네 변의 맨 끝(1.2%)에만 얇게 걸린 것(밑에 깔린 종이의 글자 끝, 종이 끝의 그늘)을 흰 종이로 지운다. 그 자리에서.
    안쪽까지 이어지는 것(쪽 끝까지 찬 사진·색 면·선)은 그대로 둔다. 돌려주는 값: 지운 변의 수"""
    H, W = flat.shape[:2]
    done = 0
    for side in range(4):
        v = np.rot90(flat, side)          # 늘 위쪽 변으로 돌려 본다(같은 자리를 가리키는 그림)
        h, w = v.shape[:2]
        d = max(4, int(round(depth * h)))
        z = v[:3 * d].astype(np.int16)
        m = ((z.min(2) < 236) | (np.ptp(z, axis=2) > 14)).astype(np.uint8)
        if not m[:2].any():
            continue
        n, cc, st, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 9), np.uint8)), 8)
        top = np.unique(cc[:2])
        # 바로 안쪽에 이어지는 것이 있으면(쪽 끝에 잘린 글자의 윗부분) 이 종이의 내용이다
        clear = lambda s_: m[s_[1] + s_[3] + 1:s_[1] + s_[3] + 1 + d, max(0, s_[0] - d):s_[0] + s_[2] + d].mean() < 0.01
        bad = [i for i in top if i and st[i, 1] + st[i, 3] <= d and clear(st[i])]
        if not bad:
            continue
        lo = max(int(st[i, 1] + st[i, 3]) for i in bad)
        near = [i for i in range(1, n) if i not in bad and st[i, 1] + st[i, 3] <= lo + 2 and st[i, 4] < 0.02 * w * d]   # 그 띠 안의 부스러기
        v[:3 * d][cv2.dilate(np.isin(cc, bad + near).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0] = 255
        done += 1
    # 종이 귀퉁이가 말리거나 사진 밖이라 비스듬한 세모로 남은 바닥(신문 오른쪽 위, 1061). 꾸민 귀퉁이(네모·색 있는 것)는 그대로 둔다
    for side in range(4):
        v = np.rot90(flat, side)          # 오른쪽 위 귀퉁이로 돌려 본다
        h, w = v.shape[:2]
        a, b = int(0.16 * h), int(0.16 * w)
        z = v[:a, w - b:].astype(np.int16)
        m = cv2.morphologyEx(((z.min(2) < 225)).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        n, cc, st, _ = cv2.connectedComponentsWithStats(m, 8)
        i = int(cc[0, b - 1]) or int(np.bincount(cc[:4, -4:].ravel()).argmax())
        if not i:
            continue
        x, y, cw, ch, ar = st[i]
        if y > 3 or x + cw < b - 3 or min(cw, ch) < 6 or max(cw, ch) >= min(a, b) and (cw >= b or ch >= a) or not 0.03 < min(cw / ch, ch / cw):
            continue
        on = cc == i
        if min(cw / w, ch / h) > 0.06 or np.median(np.ptp(z, axis=2)[on]) > 28 or np.median(z.min(2)[on]) > 205:
            continue
        # 세모: 안쪽으로 갈수록 고르게 좁아진다
        run = on[y:y + ch].sum(1).astype(np.float32)
        t = np.arange(ch, dtype=np.float32)
        k = np.polyfit(t, run, 1)
        if k[0] >= -0.25 * cw / ch or np.abs(np.polyval(k, t) - run).mean() > 0.16 * cw:
            continue
        v[:a, w - b:][cv2.dilate(on.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0] = 255
        done += 1
    return done


def snap_a4(flat, page_mm, max_side=2400):
    """편 쪽의 비율이 A4에 가까우면 A4 비율(세로 297:가로 210)로 늘이거나 줄인다. 짧은 변은 그대로 두고 긴 변을 맞춘다
    (해상도를 잃지 않게). 영수증·카드·정사각 메모지처럼 A4와 먼 종이는 잰 비율 그대로 둔다."""
    h, w = flat.shape[:2]
    r = max(h, w) / max(1, min(h, w))
    lo, hi = A4_RANGE_WHOLE if _LAST_HOW.startswith("사진 전체") else A4_RANGE
    if not (lo <= r <= hi):
        log(f"    A4 맞추기 안 함: 비율 {r:.3f}는 A4({math.sqrt(2):.3f})와 멀어 실제 비율로 둠")
        return flat, page_mm
    mm = (210.0, 297.0) if h >= w else (297.0, 210.0)
    short = min(h, w)
    long_ = int(round(short * math.sqrt(2)))
    if long_ > max_side:
        long_, short = max_side, int(round(max_side / math.sqrt(2)))
    nw, nh = (short, long_) if h >= w else (long_, short)
    if (nw, nh) == (w, h):
        return flat, mm
    out = cv2.resize(flat, (nw, nh), interpolation=cv2.INTER_CUBIC if nw * nh > w * h else cv2.INTER_AREA)
    log(f"    A4 비율로 맞춤: {w}x{h} (비율 {r:.3f}) → {nw}x{nh}")
    return out, mm


PAGE_3D = True   # 종이를 3차원(한 방향으로 휜 판)으로 맞춰 펴기
# 크게 휜 종이(활꼴 8%↑, 펼친 책 쪽)를 믿는 조건: 네 변이 모두 또렷하고 글자 줄이 30개↑이며 휜 모델 오차가 이만큼 작을 때
STRONG_COST, STRONG_RATIO = 4.0, 0.8
_LAST_3D = False
_LAST_QUAD = None   # 이번 쪽을 편 네 꼭짓점(사진 좌표)
FOCAL_HINT = None  # 사진의 초점거리(px, 긴 변 기준 비율이 아닌 실제 px). prepare가 EXIF에서 읽어 넣는다


def _focal_px(src, shape):
    """사진 EXIF의 35mm 환산 초점거리 → 이 그림의 px 초점거리(대각선 기준). 없으면 None."""
    try:
        from PIL import Image
        ex = Image.open(src).getexif()
        f35 = ex.get_ifd(0x8769).get(41989) or ex.get(41989)
        if f35 and 10 <= float(f35) <= 300:
            return float(f35) / 43.27 * math.hypot(shape[0], shape[1])
    except Exception:
        pass
    return None


def rectify_3d(img, quad, page0, max_side=2400):
    """종이 테두리(휜 대로)와 글자 줄로 3차원 모델을 맞춰 편다. 휘지 않았거나 근거가 약하면 None(평면 펴기를 그대로 쓴다).
    돌려주는 값: (편 그림, page_mm)."""
    import page3d
    gray = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (0, 0), 1.5).astype(np.float32)
    edges = page3d.edge_points(gray, np.asarray(quad, np.float32))
    # 많이 휜 변은 곧은 선 둘레(긴 변의 3.5%)에서 벗어난다 → 휜 테두리 곡선(카메라가 준 것, 없으면 여기서 찾은 것) 둘레에서도 찾아
    # 변마다 더 많이 찾은 쪽
    Hh_, Ww_ = gray.shape[:2]
    try:
        curves = EDGE_HINT
        if curves is None:
            _, curves, cf = page3d.outline(gray, np.asarray(quad, np.float64), n=16)
            curves = [c if f else np.linspace(quad[i], quad[(i + 1) % 4], 17) for i, (c, f) in enumerate(zip(curves, cf))]
        ea = page3d.edge_points_along(gray, curves, R=max(48, int(0.015 * max(Hh_, Ww_))))
        edges = [b if len(b) > len(a) else a for a, b in zip(edges, ea)]
    except Exception as ex:
        log(f"    (휜 테두리로 변 찾기 실패: {ex})")
    # 변을 밝기로 못 찾은 곳(연한 색 책상)은 '종이다움'으로
    if sum(len(e) for e in edges) < 200:
        P = cv2.GaussianBlur(_paperness(cv2.cvtColor(img, cv2.COLOR_BGR2LAB)).astype(np.float32), (0, 0), 1.5)
        e2 = page3d.edge_points(P, np.asarray(quad, np.float32))
        if EDGE_HINT is not None:
            e3 = page3d.edge_points_along(P, EDGE_HINT, R=max(48, int(0.015 * max(Hh_, Ww_))))
            e2 = [b if len(b) > len(a) else a for a, b in zip(e2, e3)]
        edges = [b if len(b) > len(a) else a for a, b in zip(edges, e2)]
    # 그래도 못 찾은 변은 카메라가 준 곡선 그대로(미리보기에서 찾은 것이라 조금 덜 정확하지만 휜 모양은 맞다)
    if EDGE_HINT is not None:
        edges = [e if len(e) >= 12 else page3d._resample(h_, 40)[2:-2].astype(np.float32) for e, h_ in zip(edges, EDGE_HINT)]
    # 글자 줄: 평면으로 편 쪽에서 찾아 사진 좌표로 되돌린다
    tl, tr, br, bl = quad
    Hh, Ww = page0.shape[:2]
    M = cv2.getPerspectiveTransform(np.float32([tl, tr, br, bl]), np.float32([[0, 0], [Ww, 0], [Ww, Hh], [0, Hh]]))
    Mi = np.linalg.inv(M)
    htr, vtr = _ink_segments(page0, tracks=True)

    def back(t):
        p = np.c_[np.asarray(t, np.float64), np.ones(len(t))] @ Mi.T
        return p[:, :2] / p[:, 2:3]
    htr = [back(t) for t in htr]
    vtr = [back(t) for t in vtr]
    res = page3d.fit(img.shape, quad, edges, htr, vtr, f0=FOCAL_HINT, log=log, c0=PRINCIPAL, full_max=FULL_MAX)
    if res is None:
        return None
    # 쓰는 때: (가) 눈에 띄게 휘었고(활꼴 높이 0.4% 넘음) 휜 모델이 근거를 평면보다 잘 설명할 때,
    #          (나) 휘지 않았어도 네 변이 모두 또렷하고 잘 맞을 때(변을 따라 정확히 자르므로 꼭짓점 네 개로 펴기보다 정확)
    curved_ok = res["curved"] >= 0.004 and res["cost"] <= 0.9 * res["cost_plane"] and res["cost"] <= 6.0
    edges_ok = res["n_edge"] == 4 and res["cost"] <= 2.5
    if not (curved_ok or edges_ok):
        return None
    # 말이 안 되는 휨은 버린다: 책상 위 낱장이 활꼴 높이 8%(A4에서 2.4cm)를 넘게 휘는 일은 드물고,
    # 근거(글자 줄)가 적을 때 모델이 엉뚱하게 크게 휘는 쪽으로 빠지곤 했다(쪽이 23% 휜 것으로 보고 길게 늘림)
    # 다만 네 변이 모두 또렷하고 휜 모델이 평면보다 훨씬 잘 맞으면(책을 펼쳐 찍은 쪽처럼 정말 크게 휜 것) 25%까지 믿는다
    strong = res["n_edge"] == 4 and res["cost"] <= STRONG_COST and res["cost"] <= STRONG_RATIO * res["cost_plane"] and len(htr) + len(vtr) >= 30
    lim = 0.25 if strong else 0.08
    if res["curved"] > lim or (res["curved"] > 0.03 and len(htr) + len(vtr) < 30):
        log(f"    (입체 모델 버림: 휜 정도 {100 * res['curved']:.1f}%는 믿기 어려움)")
        return None
    out, (Wu, Hu) = page3d.unwarp(img, res, max_side)
    ratio, page_mm = Hu / Wu, None
    # 펴진 비율이 네 꼭짓점으로 잰 비율과 크게 다르면(휨으로 늘어나는 길이는 몇 %도 안 된다) 모델이 틀린 것
    r_plane = true_aspect(quad, img.shape, FOCAL_HINT)
    tol = 0.07
    if r_plane is None:
        tl_, tr_, br_, bl_ = [np.asarray(p, np.float64) for p in quad]
        r_plane = (np.linalg.norm(bl_ - tl_) + np.linalg.norm(br_ - tr_)) / (np.linalg.norm(tr_ - tl_) + np.linalg.norm(br_ - bl_))
        tol = 0.15
    if strong and res["curved"] > 0.04:
        tol = max(tol, 0.15)   # 크게 휜 종이는 꼭짓점 네 개로 잰 비율부터 틀린다
    if abs(ratio / r_plane - 1) > tol:
        log(f"    (입체 모델 버림: 펴진 비율 {ratio:.3f}가 꼭짓점으로 잰 비율 {r_plane:.3f}와 너무 다름)")
        return None
    if abs(ratio / math.sqrt(2) - 1) < 0.03:
        page_mm = (210.0, 297.0)
    elif abs(ratio * math.sqrt(2) - 1) < 0.03:
        page_mm = (297.0, 210.0)
    log(f"    입체 모델로 폄: {out.shape[1]}x{out.shape[0]} (휜 정도 {100 * res['curved']:.1f}%)")
    return out, page_mm


def refine_geometry(flat):
    """편 쪽(조명을 고른 뒤)에 남은 기울기·휨을 마저 바로잡는다. 긴 직선이 실제로 더 곧아질 때만 받아들인다
    — 이미 잘 편 쪽을 흔들지 않게. 조명을 고르기 전에 재면 그늘 경계가 선으로 잡혀 틀린다."""
    try:
        dev = axis_dev(flat)
        for name, fn in (("기울기", straighten), ("휜 곳", dewarp)):
            if dev is None or dev < 0.12:
                break
            p2, amt = fn(flat)
            if not amt or p2 is flat:
                continue
            d2 = axis_dev(p2)
            if d2 is not None and d2 < dev - max(0.05, 0.25 * dev):
                log(f"    {name} 보정: 긴 직선의 기울기 {dev:.2f}→{d2:.2f}도")
                flat, dev = p2, d2
    except Exception as e:
        log(f"    (기울기·휨 보정 실패: {e})")
    if CURL_FLATTEN and not _LAST_3D and PAPER_FOUND != "펼친 공책":  # 입체 모델이나 휜 윤곽대로 이미 폈으면 한 번 더 펴지 않는다
        try:
            flat, _ = curl_flatten(flat)  # 휜 종이(원통형 면) 펴기 — 줄이 실제로 곧아질 때만
        except Exception as e:
            log(f"    (입체 펴기 실패: {e})")
    return flat


CURL_FLATTEN = True
WORDY_MIN = 0.7   # 낱말마다 맞춘 점수가 이만하면 맞는 글로 본다


def end_marks(fits, gray, cmap, stats):
    """OCR이 빠뜨린 마침표·쉼표를 잉크로 채운다(1056: 흐린 쪽에서 '들어가셨다'처럼 문장 끝 점이 스무 곳 넘게 사라졌다).
    줄 바닥에 홀로 놓인 작은 점이 한글 낱말 끝 자리에 있고, 넣고 다시 그려도 겹침이 나빠지지 않을 때만."""
    n_ = 0
    for f in fits:
        r = f.result
        if r is None or f.conf < 45 or len(f.text.replace(" ", "")) < 3 or f.H < 12 or getattr(f, "run_bgr", None) is not None:
            continue
        H = f.H
        x0, y0 = int(f.x0), int(f.y0)
        x1 = min(gray.shape[1], int(x0 + f.W + 0.6 * H))   # 끝의 점은 줄 상자 밖에 떨어져 있기도 하다
        g = gray[y0:y0 + int(H * 1.1), x0:x1].astype(np.float32)
        if g.size == 0:
            continue
        lo, hi = np.percentile(g, 3), np.percentile(g, 90)
        if hi - lo < 50:
            continue
        ink = g < hi - 0.4 * (hi - lo)
        col = np.concatenate([[False], ink.any(axis=0), [False]])
        ed = np.flatnonzero(col[1:] != col[:-1]).reshape(-1, 2)
        dots = []
        for k, (a, b) in enumerate(ed):
            w = b - a
            if k == 0 or not 0.05 * H <= w <= 0.24 * H:
                continue
            rows = np.flatnonzero(ink[:, a:b].any(axis=1))
            rows = max(np.split(rows, np.flatnonzero(np.diff(rows) > 1) + 1), key=len)   # 아랫줄 꼭대기의 부스러기는 뺀다
            t_, b_ = rows[0], rows[-1] + 1
            right = ed[k + 1][0] - b if k + 1 < len(ed) else H
            if t_ < 0.62 * H or b_ - t_ > 0.34 * H or b_ - t_ < 0.05 * H or a - ed[k - 1][1] > 0.45 * H or right < 0.2 * H:
                continue
            if g[t_:b_, a:b].min() > hi - 0.6 * (hi - lo):
                continue
            dots.append(((a + b) / 2, (b_ - t_) / w, b, np.s_[y0 + t_:y0 + b_, x0 + a:x0 + b]))
        if not dots:
            continue
        toks = f.text.split(" ")
        wd = [sum(1.0 if _is_hangul(c) else 0.55 for c in t) for t in toks]
        tot = sum(wd) + 0.45 * (len(toks) - 1)
        ends, p = [], 0.0
        for w in wd:
            p += w
            ends.append(p / tot * f.W)
            p += 0.45
        for x, tall, xr, at in dots:
            i = min(range(len(toks)), key=lambda j: abs(ends[j] - x))
            tk = toks[i]
            if abs(ends[i] - x) > 0.9 * H or len(tk) < 2 or not _is_hangul(tk[-1]):
                continue
            mark = "." if tk[-1] in "다요까죠자오라" else "," if tall >= 1.3 and tk[-1] in "고데며면서만로에은는" else None
            if mark is None:
                continue
            old = f.text
            f.set_words(toks[:i] + [tk + mark] + toks[i + 1:])
            wordy = f.wordy
            if i == len(toks) - 1 and x > f.W - 0.1 * H:
                rr = dict(r)   # 줄 상자 밖의 끝 점: 앞의 글은 그 자리 그대로이고 점만 붙는다(다시 맞추면 폭이 상자를 넘어 엉뚱해진다)
            else:
                rr = f.refit(r["face"], r["s"], r["d"] - (0.28 * REF / f.nsp if f.nsp else 0.0))
                w_ = f.by_words(r["face"], r["s"]) if f.nsp else None
                if w_ is not None and (rr is None or w_["score"] > rr["score"] + 0.02):
                    rr, wordy = w_, w_["score"] >= WORDY_MIN
            if rr is not None and rr["score"] >= r["score"] - 0.02:
                if wordy and not f.wordy:
                    f._whole, f.wordy = rr, True
                f.result = r = _keep_score(rr, r)
                more = np.setdiff1d(np.unique(cmap[at]), np.append(f.ids, 0))
                if len(more):   # 점의 잉크도 이 줄의 것(따로 그려져 겹치지 않게)
                    f.ids = np.append(f.ids, more)
                a_ = len(" ".join(toks[:i])) + (1 if i else 0)
                f.ctx = list(getattr(f, "ctx", [])) + [(a_, a_ + len(tk), tk, tk + mark, [])]
                toks[i] = tk + mark
                n_ += 1
            else:
                f.set_words(old.split(" "))
    if n_:
        stats["end_marks"] = n_
        log(f"    잉크에 있는데 빠진 마침표·쉼표 {n_}개를 채움")


def word_place(fits, doc_faces, stats):
    """통째로는 잘 안 맞지만 낱말마다 맞추면 뚜렷이 잘 맞는 줄을 낱말 자리로 놓는다(1056).
    찍은 종이라 낱말이 몇 px씩 밀렸을 뿐 글도 글꼴도 맞는 줄이, 활자가 되지 못하고 윤곽으로 남아 마침표를 잃곤 했다."""
    for f in fits:
        r = f.result
        if r is None or f.wordy or f.nsp < 1 or r["score"] >= 0.8 or f.conf < 45 or getattr(f, "cell_box", None) \
                or len(f.text.replace(" ", "")) < 6 or not readable(f.text):
            continue
        best, val = None, -1.0
        for fc in [r["face"]] + [fc for fc in doc_faces if fc is not r["face"]][:2]:
            if all(fc.supports(ch) for ch in f.text if not ch.isspace()):
                w = f.by_words(fc)
                v = w["score"] - f.mass_off(w) if w is not None else -1.0
                if v > val + (0.02 if best is not None else 0.0):
                    best, val = w, v
        if best is not None and val >= max(WORDY_MIN, r["score"] + 0.05):
            f._whole, f.result, f.wordy = r, best, True
            stats["wordy"] = stats.get("wordy", 0) + 1


def process(src, out_svg, lang="kor+eng", font_dirs=None, max_side=2400, do_rectify=True,
            embed_reference=True, debug_dir=None, min_text_score=0.78, prepared=None):
    import edit
    T = {}
    t0, cpu0 = time.time(), time.process_time()
    if prepared is None:
        img = cv2.imread(src)
        if img is None:
            raise SystemExit(f"사진을 열 수 없어요: {src}")
    stats = dict(source=os.path.basename(src))

    # 1) 펴기 + 평탄화 (앱은 미리 해 둔 것을 넘긴다)
    if prepared is None:
        prepared = prepare(src, max_side, do_rectify)
    flat, page_mm, found = prepared
    quad = True if found else None
    H, W = flat.shape[:2]
    u = W / 1654.0  # 길이 임계값의 기준 단위(A4 200dpi에서 1)
    if not found:   # 이미 편 그림(불러온 PDF의 스캔본): 종이를 찾는 단계를 건너뛰어, 같이 나온 옆 페이지가 남아 있다(1063)
        try:
            import sideleaf
            flat, n_ = sideleaf.clean(flat)
            if n_:
                log(f"    같이 나온 옆 페이지를 지움(너비의 {n_:.1%})")
        except Exception as e:
            log(f"    ! 옆 페이지 찾기 실패({type(e).__name__}: {str(e)[:80]})")
    raw = flat      # 또렷하게 고치기 전: 얼마나 흐린지는 이것으로 잰다
    try:   # 초점이 흐린 줄은 다른 줄만큼 또렷하게(저장하는 스캔도 이 그림)
        import focus
        flat, n_ = focus.sharpen(flat, u) if do_rectify or found else (flat, 0)      # PDF 쪽은 이미 스캔을 마친 그림이다(1064)
        if n_:
            stats["refocus"] = n_
            log(f"    초점이 흐린 글자를 또렷하게(쪽의 {n_ * (28 * u) ** 2 / (W * H):.0%})")
    except Exception as e:
        log(f"    ! 흐린 글자 고치기 실패({type(e).__name__}: {str(e)[:80]})")
    try:
        n_ = clean_rim(flat)
        if n_:
            log(f"    쪽 끝에 걸린 다른 종이·그늘 {n_}곳을 지움")
    except Exception as e:
        log(f"    ! 쪽 끝 정리 실패({type(e).__name__}: {str(e)[:80]})")
    back = None      # 꾸민 쪽(색·사진을 깔고 그 위에 글): 바탕은 그림 한 장으로 떼고 글만 흰 종이에서 읽는다(1063)
    try:
        import backdrop
        back = backdrop.find(flat, u)
        if back:
            flat, raw = back.paper(flat), back.paper(raw)
            log(f"    꾸민 바탕을 그림으로 떼어 둠(쪽의 {back.at.mean():.0%}), 그 위의 글줄 {len(back.lines)}개는 따로 읽음")
    except Exception as e:
        log(f"    ! 꾸민 바탕 떼기 실패({type(e).__name__}: {str(e)[:80]})")
        back = None
    # 네모나 둥근 사진은 통째로 한 장이다: 자리를 비워 아무 단계도 그 안을 보지 못하게 하고, 저장할 때 원래 스캔을 되돌린다(1061)
    pics, pic_src, pic_at = [], flat, None
    try:
        import pictures
        pics = pictures.find(flat, u)
        marks_ = [q_ for q_ in pictures.marks(flat, u) if not any(p_[0] - 2 <= q_[0] and p_[1] - 2 <= q_[1] and q_[0] + q_[2] <= p_[0] + p_[2] + 2 and q_[1] + q_[3] <= p_[1] + p_[3] + 2 for p_ in pics)]
        if marks_:
            log(f"    글 앞의 작은 네모 표시 {len(marks_)}개를 그림으로 떼어 둠")
            pics = pics + marks_
        import badge
        odd_ = [q_ for q_ in badge.odd(flat, u) if not any(q_[0] < p_[0] + p_[2] and p_[0] < q_[0] + q_[2] and q_[1] < p_[1] + p_[3] and p_[1] < q_[1] + q_[3] for p_ in pics)]
        if odd_:
            log(f"    별난 모양의 색 딱지 {len(odd_)}개를 그림으로 떼어 둠")
            pics = pics + odd_
        if pics:
            pic_at = pictures.mask(flat.shape, pics, int(math.ceil(3 * u)))
            flat = flat.copy()
            flat[pic_at] = 255
            log(f"    사진 {len(pics)}장을 통째로 떼어 둠(둥근 것 {sum(p[4] for p in pics)}장)")
    except Exception as e:
        log(f"    ! 사진 찾기 실패({type(e).__name__}: {str(e)[:80]})")
        pics, flat, pic_at = [], pic_src, None
    # 둥근 이름표(알약)는 먼저 떼어 내 글만 남긴다. 저장할 때 한 벌로 똑같이 그린다(1061)
    pills, pill_src, pill_at = [], flat, None
    try:
        import badge
        blank = lambda im: im if pic_at is None else np.where(pic_at[..., None], np.uint8(255), im)
        pills, flat, pill_at = badge.find(flat, u, blank(raw))
        if pills:
            raw = badge.clear(raw, pills, u)
            log(f"    둥근 이름표 {len(pills)}개를 {len({b['group'] for b in pills})}벌로")
    except Exception as e:
        log(f"    ! 이름표 찾기 실패({type(e).__name__}: {str(e)[:80]})")
        pills, flat, pill_at = [], pill_src, None
    # 겹친 도형(고리 있는 행성, 축이 지나는 지구, 맞닿은 공)은 층으로 읽어 통째로 떼어 둔다. 아래 단계는 비운 그림을 보고, 저장할 때 원래 스캔을 되돌린다
    figs, fig_src, fig_at = [], flat, None
    try:
        import figures
        figs, flat, fig_at = figures.find(flat, u, sys.modules[__name__])
        if figs:
            log(f"    겹친 도형 {len(figs)}개를 층으로 읽음(위에 얹은 획 {sum(len(g['items']) - 2 for g in figs)}개)")
    except Exception as e:
        log(f"    ! 겹친 도형 읽기 실패({type(e).__name__}: {str(e)[:80]})")
        figs, flat, fig_at = [], fig_src, None
    rounds = []
    try:   # 그래프·꺾은선·포물선 같은 이어진 선 그림: 뼈대로 읽어 끊김 없는 선으로
        import drawing
        orb, flat, at_ = drawing.dashed_ellipse(flat, u)
        if orb:
            log(f"    점선 타원 {len(orb)}개(토막 {sum(len(g['items']) for g in orb)}개)")
            figs = figs + orb
            fig_at = at_ if fig_at is None else fig_at | at_
        dr_, flat, at_ = drawing.graphs(flat, u, sys.modules[__name__], log, rounds)
        if dr_:
            log(f"    이어진 선 그림 {len(dr_)}개를 새로 그림(선 {sum(len(g['items']) for g in dr_)}개)")
            figs = figs + dr_
            fig_at = at_ if fig_at is None else fig_at | at_
    except Exception as e:
        log(f"    ! 선 그림 읽기 실패({type(e).__name__}: {str(e)[:80]})")
    stats["figures"] = len(figs)
    nums, faces = [], None
    RINGED.clear()
    try:   # 색으로 찍힌 ①②③: 옅은 고리가 사라지기 전에 숫자와 함께 읽는다
        import rings
        def faces_():
            nonlocal faces
            faces = load_fonts((font_dirs or []) + default_font_dirs())
            return faces
        nums, flat, at_ = rings.find(flat, u, faces_, sys.modules[__name__])
        if nums:
            log(f"    색 동그라미 번호 {len(nums)}개: {''.join(n_['text'] for n_ in nums)}")
            RINGED.extend((n_["x"], n_["y"] - 0.9 * n_["size"], n_["y"] + 0.2 * n_["size"]) for n_ in nums)
            fig_at = at_ if fig_at is None else fig_at | at_
        dk_, dn_, flat, at_ = rings.disks(flat, u, lambda: faces or faces_(), sys.modules[__name__])
        if dk_:                                            # 제목 앞의 ❷
            log(f"    속을 칠한 동그라미 번호 {len(dk_)}개: {' '.join(n_['text'] for n_ in dn_)}")
            figs, nums = figs + [dict(type="group", id=e_["id"], items=[e_]) for e_ in dk_], nums + dn_
            fig_at = at_ if fig_at is None else fig_at | at_
    except Exception as e:
        log(f"    ! 동그라미 번호 읽기 실패({type(e).__name__}: {str(e)[:80]})")
    before = flat
    flat, _ = straighten_lines(flat, u)
    if flat is not before:   # 옮긴 선이 없으면 한 번 더 볼 것도 없다
        flat, _ = straighten_lines(flat, u)
    scanned = lambda im, x, y, a=before, b=flat: as_scanned(im, x, y, a, b)
    # QR 코드는 칸을 읽어 새로 그린다. 다른 단계가 글자·도형으로 다시 보지 않게 자리를 비워 두고, 저장할 때는 원래 스캔을 쓴다
    flat_qr, qrs = None, []
    try:
        import qr as _qr
        qrs = _qr.find(flat)
        if qrs:
            flat_qr, flat = flat, flat.copy()
            for q_ in qrs:
                _qr.blank(flat, q_)
            log(f"    QR 코드 {len(qrs)}개: {', '.join(str(len(q_['grid'])) + '칸' for q_ in qrs)} → 칸대로 다시 그림(같은 내용으로 읽힘)")
    except Exception as e:
        log(f"    (QR 찾기 실패: {type(e).__name__}: {e})")
    stats["qr"] = len(qrs)
    rules, work = extract_rules(flat, u)
    try:
        n_ = keep_braces(flat, rules, work, u)
        if n_:
            log(f"    큰 중괄호 {n_}개는 선이 아니라 글로")
        n_ = strip_cells(flat, rules, work, u)
        if n_:
            log(f"    한 줄 표의 짧은 세로선 {n_}개")
        n_ = missing_grid(flat, rules, work, u)
        if n_:
            log(f"    간격이 일정한 눈금선 사이에서 빠진 선 {n_}개를 채움")
        import ruling
        n_ = ruling.tidy(rules, flat, u)
        if any(n_):
            log(f"    표의 선: 번진 색 {n_[0]}개를 바로잡고, 가짜 선 {n_[1]}개를 빼고, 흐린 바깥선 {n_[2]}개를 넣음")
    except Exception as e:
        log(f"    ! 한 줄 표 찾기 실패({type(e).__name__}: {str(e)[:80]})")
    for e_, q_, x_, y_ in rounds:   # 모서리가 둥근 상자
        r_ = next((r for r in rules if r["type"] == "rect" and r.get("stroke") is not None and max(abs(r["x"] - e_["x"]), abs(r["y"] - e_["y"]),
                  abs(r["w"] - e_["w"]), abs(r["h"] - e_["h"])) < 8 * u + 3), None)
        if r_ is not None:
            r_["rx"] = round(e_["rx"], 1)
            z_ = cv2.dilate(q_.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
            work[y_:y_ + z_.shape[0], x_:x_ + z_.shape[1]][z_] = 255
    try:
        heads = figures.arrows(flat, work, rules, u)
        if heads:
            log(f"    화살촉 {len(heads)}개를 세모로 그림")
    except Exception as e:
        log(f"    ! 화살촉 찾기 실패({type(e).__name__}: {str(e)[:80]})")
        heads = []
    stats.update(page_found=quad is not None, size=[W, H], page_mm=page_mm)
    try:
        sp = detect_spread(flat)
        if sp:
            stats["spread"] = round(sp, 4)
            log(f"    펼친 책 두 쪽으로 보임(나눌 자리: 가로 {sp:.0%}) — 앱이 나눌지 묻는다")
    except Exception as e:
        log(f"    (두 쪽 찾기 실패: {e})")
    T["rectify"] = time.time() - t0
    STAGES.clear()
    _stage[:] = ["준비", t0]
    progress(0.08, "용지 펴기")
    log(f"[1] 용지 {'검출' if quad is not None else '미검출(전체 사용)'} → {W}x{H}px")
    if not RAQM:
        log("    (Pillow에 Raqm 조판 기능이 없어 단순 조판으로 진행: 커닝·합자 없이 글자를 놓음)")
    stats["raqm"] = bool(RAQM)

    # 2) 색 면 분할
    t = time.time()
    held, seen_ = [], None
    if MATH_BACKEND is not None:
        try:                                               # 루트의 지붕·긴 분수선은 표의 선이 아니다(1064)
            import mathbars
            if mathbars.suspects(rules, flat, W, u):
                seen_ = MATH_BACKEND.find(flat)
                held = mathbars.hold(rules, flat, work, seen_, u)
                if held:
                    log(f"    수식 속의 가로줄 {len(held)}개(루트·분수)를 수식에 되돌림")
        except Exception as e:
            log(f"    ! 수식 속의 줄 찾기 실패({type(e).__name__}: {str(e)[:80]})")
    try:                                                   # 프린터의 망점·얼룩은 칠을 고르게 한 뒤 나눈다(1060)
        import descreen
        work, n_ = descreen.flat(work, u)
        stats["descreen"] = n_
        if n_:
            log(f"    인쇄 얼룩을 고르게 한 칠 {n_}곳")
    except Exception as e:
        log(f"    ! 칠 고르기 실패({type(e).__name__}: {str(e)[:80]})")
    labels, palette, pal_bgr, pal_thick, photos, photo_mask, lab = segment(work, u)
    paper_ink = 0
    stats["reclaimed"] = reclaim_faint(labels, palette, work)
    if mark_reversed(labels, len(palette), u):  # 어두운 바탕 위의 흰 글자·무늬
        palette = np.vstack([palette, WHITE[None]])
        pal_bgr, pal_thick = pal_bgr + [np.array([255, 255, 255], np.uint8)], np.append(pal_thick, True)
        paper_ink = len(palette)
    maths = place_formulas(work, labels, u, stats, seen_ if held else None) if MATH_BACKEND is not None else []
    if held:
        n_ = mathbars.settle(held, maths, rules, labels, lambda m: el_bbox(m, W, H))
        if n_:
            log(f"    그 가운데 {n_}개는 수식이 아니어서 다시 선으로")
    cmap, comps = label_components(labels, len(palette), max(4, int(6 * u * u)))
    T["segment"] = time.time() - t
    progress(0.32, "색 나누기")
    log(f"[2] 팔레트 {len(palette)}색: {' '.join(to_hex(c) for c in pal_bgr)} / 사진 영역 {len(photos)}곳")

    # 3) 글자 줄 찾기 → 줄별 잉크 그림 → OCR
    t = time.time()
    big = (comps[:, 4] > 0.09 * H) | (comps[:, 3] > 0.30 * W) | (comps[:, 5] > (0.08 * W) ** 2)
    cand = ~big & (comps[:, 5] >= 6 * u * u)
    cand[0] = False
    if paper_ink:   # 흰 글자를 담은 꽉 찬 상자(문제 번호 갈색 네모)는 글자가 아니라 바탕이다 — 상자째 '70'으로 읽혀 바탕이 사라졌다(1053)
        for i in plates(comps, cmap, paper_ink, u):
            cand[i] = False
            # 상자 속의 바탕색 섬(흰 'ㅇ'·'4'의 속)도 바탕이다: 옆의 검은 제목 줄에 섞여 들어가 제목도 흰 글자도 못 읽게 했다(1056, '양식3')
            _, x_, y_, w_, h_, _ = comps[i]
            cand[(comps[:, 0] != paper_ink) & (comps[:, 1] > x_) & (comps[:, 2] > y_) & (comps[:, 1] + comps[:, 3] < x_ + w_)
                 & (comps[:, 2] + comps[:, 4] < y_ + h_)] = False
    # 빈칸 밑줄 위에 써 넣은 것(대개 손글씨)은 인쇄 글자 줄에 섞이면 OCR을 흐린다 → 글자 줄 찾기에서 빼고 '손글씨' 층으로
    ul = [(min(r["x1"], r["x2"]), max(r["x1"], r["x2"]), r["y1"]) for r in rules
          if r.get("type") == "line" and abs(r["y1"] - r["y2"]) < 1.5 and abs(r["x2"] - r["x1"]) <= 0.35 * W]
    hand_ids = blank_fills(comps, cand, u, W, ul, cmap, cv2.cvtColor(flat, cv2.COLOR_BGR2GRAY)) if HAND_SPLIT \
        else np.zeros(0, np.int64)
    hand_map = np.zeros((H, W), bool)
    if len(hand_ids):
        cand[hand_ids] = False
        for i in hand_ids:
            _, x_, y_, w_, h_, _ = comps[i]
            hand_map[y_:y_ + h_, x_:x_ + w_] |= cmap[y_:y_ + h_, x_:x_ + w_] == i
        log(f"    빈칸 손글씨: 밑줄 위 조각 {len(hand_ids)}개를 글자 줄에서 뺌")
    stats["blank_fill_parts"] = int(len(hand_ids))
    pre = []
    gray_full = cv2.cvtColor(flat, cv2.COLOR_BGR2GRAY)  # 작은 글자 줄의 OCR용
    slants = {}

    def slant(i_):
        """비스듬한 짧은 막대(점선 토막)면 (가운데 x, y, 길이, 각도), 아니면 None"""
        if i_ not in slants:
            _, x_, y_, w_, h_, a_ = comps[i_]
            slants[i_] = None
            if 8 * u <= max(w_, h_) <= 45 * u and min(w_, h_) >= 4 * u and a_ <= 0.6 * w_ * h_:
                q_ = np.argwhere(cmap[y_:y_ + h_, x_:x_ + w_] == i_)
                (_, _), (p_, r_), _ = cv2.minAreaRect(q_[:, ::-1].astype(np.float32))
                if max(p_, r_) + 1 >= 3 * (min(p_, r_) + 1):
                    d_ = q_ - q_.mean(0)
                    t2_ = math.atan2(2 * float((d_[:, 0] * d_[:, 1]).sum()), float((d_[:, 1].copy() ** 2).sum() - (d_[:, 0].copy() ** 2).sum()))
                    if abs(math.sin(t2_)) > 0.45:   # 곧추선 것은 괄호·'1'이다('토의 등)')
                        slants[i_] = (x_ + w_ / 2, y_ + h_ / 2, math.hypot(w_, h_), 0.5 * t2_)
        return slants[i_]

    def dash_run(i_, ids_):
        """i_가 줄 밖으로 이어지는 점선의 한 토막인가: 같은 기울기·길이의 토막이 제 방향으로 둘 넘게 이어진다"""
        s_ = slant(i_)
        if s_ is None:
            return False
        n_, mine = 0, set(int(v_) for v_ in ids_)
        near_ = np.flatnonzero((np.abs(comps[:, 1] + comps[:, 3] / 2 - s_[0]) < 4.5 * s_[2]) & (np.abs(comps[:, 2] + comps[:, 4] / 2 - s_[1]) < 4.5 * s_[2])
                               & (np.maximum(comps[:, 3], comps[:, 4]) < 1.6 * s_[2]))
        for j_ in near_:
            t_ = slant(int(j_)) if int(j_) not in mine else None
            if t_ is None or not 0.6 < t_[2] / s_[2] < 1.7:
                continue
            da_ = abs((t_[3] - s_[3] + math.pi / 2) % math.pi - math.pi / 2)
            dir_ = math.atan2(t_[1] - s_[1], t_[0] - s_[0])
            if da_ < 0.35 and abs((dir_ - s_[3] + math.pi / 2) % math.pi - math.pi / 2) < 0.35:
                n_ += 1
        return n_ >= 2

    def solid_blob(i_, lh_):
        """속이 꽉 찬 볼록한 덩어리(원·막대·원뿔)인가: 글자 획은 줄 높이에 비해 가늘다"""
        _, x_, y_, w_, h_, a_ = comps[i_]
        if min(w_, h_) < 0.45 * lh_ or a_ < 0.6 * w_ * h_:
            return False
        q_ = cv2.copyMakeBorder((cmap[y_:y_ + h_, x_:x_ + w_] == i_).astype(np.uint8), 2, 2, 2, 2, cv2.BORDER_CONSTANT)
        if float(cv2.distanceTransform(q_, cv2.DIST_L2, 3).max()) < 0.21 * lh_:
            return False
        c_ = max(cv2.findContours(q_, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea)
        return cv2.contourArea(c_) > 0.92 * cv2.contourArea(cv2.convexHull(c_))

    found_, heads_ = find_text_lines(cmap, comps, cand, H, W, u, paper_ink or 0), []
    if LINE_READER is not None:
        try:
            import headline
            found_, n_ = headline.unpole(found_, comps, u)
            if n_:
                log(f"    옆의 세로줄에 묶인 덩어리 {n_}개를 줄마다 나눔")
            old_ = {id(l) for l in found_}
            found_, said_ = headline.rows(found_, comps, cand, gray_full, u, LINE_READER, paper_ink or 0)
            heads_ = [l["box"] for l in found_ if id(l) not in old_]
            for t_ in said_:
                log(f"    토막 난 제목을 한 줄로: {t_}")
        except Exception as e:
            log(f"    ! 제목 모으기 실패({type(e).__name__}: {str(e)[:80]})")
    for ln in found_:
        x0, y0, x1, y1 = ln["box"]
        ids = ln["ids"]
        if len(ids) <= 12 and y1 - y0 >= 14 * u:   # 달·그림자처럼 속이 꽉 찬 볼록한 덩어리는 글자가 아니다('cYalowb'로 읽혔다, 1057)
            keep = np.array([not solid_blob(int(i_), y1 - y0) for i_ in ids])
            if not keep.all():
                for i_ in ids[~keep]:   # 그 덩어리의 테두리·속(고리와 원)도 도형이다
                    b_ = comps[i_]
                    keep &= ~((comps[ids, 1] >= b_[1] - 6 * u) & (comps[ids, 2] >= b_[2] - 6 * u) & (comps[ids, 1] + comps[ids, 3] <= b_[1] + b_[3] + 6 * u)
                              & (comps[ids, 2] + comps[ids, 4] <= b_[2] + b_[4] + 6 * u))
                ids = ids[keep]
                if len(ids) == 0:
                    continue
                x0, y0 = int(comps[ids, 1].min()), int(comps[ids, 2].min())
                x1, y1 = int((comps[ids, 1] + comps[ids, 3]).max()), int((comps[ids, 2] + comps[ids, 4]).max())
                ln["box"] = (x0, y0, x1, y1)
        if len(ids) <= 2:  # 요소 한두 개가 전부 원·사각형이면 글자("O", "ㅁ")보다 도형일 가능성이 높다
            prim = []
            for i in ids:
                _, cx_, cy_, cw_, ch_, _ = comps[i]
                Mi = cv2.copyMakeBorder((cmap[cy_:cy_ + ch_, cx_:cx_ + cw_] == i).astype(np.uint8), 4, 4, 4, 4, cv2.BORDER_CONSTANT)
                e = fit_primitive(Mi, u)
                prim.append(bool(e) and len(e) == 1 and e[0]["type"] != "line")
            if all(prim):
                continue
        if len(ids) >= 3:  # 글자 높이에 비해 아주 길고 납작한 요소(밑줄·괘선)는 글자가 아니다
            hs = np.percentile(comps[ids, 4], 75)
            keep = ~((comps[ids, 3] > 2.2 * hs) & (comps[ids, 4] < 0.25 * hs))
            if keep.sum() >= 2 and not keep.all():
                ids = ids[keep]
                x0, y0 = int(comps[ids, 1].min()), int(comps[ids, 2].min())
                x1, y1 = int((comps[ids, 1] + comps[ids, 3]).max()), int((comps[ids, 2] + comps[ids, 4]).max())
                ln["box"] = (x0, y0, x1, y1)
        lh = y1 - y0
        while 3 <= len(ids) <= 24 and sum(slant(int(i_)) is None and min(comps[i_, 3], comps[i_, 4]) >= 0.4 * max(comps[i_, 3], comps[i_, 4]) for i_ in ids) >= 2:   # 줄 끝에 딸려 온 점선 토막은 글자가 아니다('겨울' 옆의 공전 궤도 → '겨울>', 1056)
            e_ = max(ids, key=lambda i_: comps[i_, 1] + comps[i_, 3])
            if not dash_run(e_, ids):
                e_ = min(ids, key=lambda i_: comps[i_, 1])
                if not dash_run(e_, ids):
                    break
            ids = ids[ids != e_]
            x0, y0 = int(comps[ids, 1].min()), int(comps[ids, 2].min())
            x1, y1 = int((comps[ids, 1] + comps[ids, 3]).max()), int((comps[ids, 2] + comps[ids, 4]).max())
            ln["box"], lh = (x0, y0, x1, y1), y1 - y0
        hash_lead = False
        if len(ids) >= 3:  # 줄 맨 앞에 뚝 떨어져 있는 원·사각형은 글머리표/체크박스로 보고 글자에서 뺀다
            order = ids[np.argsort(comps[ids, 1])]
            f0 = order[0]
            _, fx, fy, fw, fh, _ = comps[f0]
            if comps[order[1:], 1].min() - (fx + fw) >= 0.35 * lh and fh >= 0.25 * lh:
                Mi = cv2.copyMakeBorder((cmap[fy:fy + fh, fx:fx + fw] == f0).astype(np.uint8), 4, 4, 4, 4, cv2.BORDER_CONSTANT)
                # 코드 주석의 '#'(흐리면 네모 덩어리처럼 보인다)은 글머리표가 아니다: 상자의 절반~3/4만 차 있고, 획 끝이 삐죽 나와
                # 볼록 껍질을 덜 채운다(볼록한 정도 0.78~0.83; 속이 찬 ●■는 0.95 넘음), 구멍은 없거나 작다(○□ 체크박스는 크다).
                # 사용자: "정보 bfs 코드에서 #을 인식을 잘 못하네"
                fill_ = float(Mi.sum()) / max(1, fw * fh)
                ff_ = Mi.copy()
                cv2.floodFill(ff_, None, (0, 0), 1)
                hole_ = float((ff_ == 0).sum()) / max(1, fw * fh)
                cs_, _ = cv2.findContours(Mi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                sol_ = 1.0
                if cs_:
                    c_ = max(cs_, key=cv2.contourArea)
                    sol_ = cv2.contourArea(c_) / max(1.0, cv2.contourArea(cv2.convexHull(c_)))
                hash_lead = 0.45 < fill_ < 0.8 and hole_ < 0.2 and sol_ < 0.88 and 0.5 <= fw / max(1, fh) <= 1.3 \
                    and fh >= 0.45 * lh
                hash_lead = int(fw) if hash_lead else False
                e = None if hash_lead else fit_primitive(Mi, u)
                if e and len(e) == 1 and e[0]["type"] != "line":
                    ids = order[1:]
                    x0, y0 = int(comps[ids, 1].min()), int(comps[ids, 2].min())
                    x1, y1 = int((comps[ids, 1] + comps[ids, 3]).max()), int((comps[ids, 2] + comps[ids, 4]).max())
                    ln["box"], lh = (x0, y0, x1, y1), y1 - y0
        pad = int(0.3 * lh)
        cnt = np.bincount(labels[max(0, y0 - pad):y1 + pad, max(0, x0 - pad):x1 + pad].ravel(), minlength=len(palette) + 1)
        bg = int(cnt.argmax())  # 줄 둘레에서 가장 흔한 라벨 = 바탕(종이 또는 색 면). 글자는 소수다
        ids = ids[comps[ids, 0] != bg]  # 'ㅇ' 안쪽처럼 글자에 갇힌 바탕 조각은 글자가 아니다
        if len(ids) == 0:
            continue
        ink_ids = ids
        if bg == 0:   # 획 사이의 옅은 회색 번짐은 잉크색 후보가 아니다(그 색으로 뽑히면 줄의 멀쩡한 글자까지 얼룩으로 여겨 지웠다)
            solid_ = ids[[not is_ghost_color(palette[k_ - 1]) for k_ in comps[ids, 0]]]
            ink_ids = solid_ if len(solid_) else ids
        ink_label = int(np.bincount(comps[ink_ids, 0], weights=comps[ink_ids, 5]).argmax())
        if bg == 0:
            # 가는 글씨는 획이 번져 옅은 회색 칸이 더 넓게 잡히기도 한다. 그 회색을 100%로 보고 재면 잉크가 뚱뚱해져 그 줄만 아주 굵은
            # 글꼴이 뽑혔다(시험지의 ③번 보기만 굵게, 1053) → 줄의 진한 곳이 그 회색보다 뚜렷이 진하면 더 진한 무채색 칸을 제 색으로
            lum_ = np.array([0.114 * c_[0] + 0.587 * c_[1] + 0.299 * c_[2] for c_ in np.asarray(pal_bgr, np.float32)])
            neu_ = [int(np.max(c_)) - int(np.min(c_)) < 24 for c_ in pal_bgr]
            dark_ = [k_ for k_ in range(len(pal_bgr)) if neu_[k_] and lum_[k_] < lum_[ink_label - 1] - 40]
            if neu_[ink_label - 1] and dark_:
                sel_ = np.isin(cmap[y0:y1, x0:x1], ink_ids)
                if sel_.any() and float(np.percentile(gray_full[y0:y1, x0:x1][sel_], 5)) < lum_[ink_label - 1] - 20:
                    ink_label = 1 + max(dark_, key=lambda k_: float((labels == k_ + 1).sum()))
        bgc = WHITE if bg == 0 else palette[bg - 1]
        inkc = to_lab(pal_bgr[ink_label - 1][None, None])[0, 0]
        v = inkc - bgc
        # 줄의 잉크와 다른 색 조각(압축 잡음, 옆의 장식)은 뺀다. 같은 잉크가 흐려져 바탕 쪽으로 옅어진 색은 남긴다
        pc = np.vstack([WHITE[None], palette])[comps[ids, 0]] - bgc
        tt = (pc @ v) / max(float(v @ v), 1e-6)
        same = (np.linalg.norm(pc - tt[:, None] * v[None], axis=1) < 30) & (tt > 0.25)
        same |= comps[ids, 0] == ink_label
        if not same.any():      # 번진 얼룩뿐인 줄(1057: 여기서 변환 전체가 멈췄다)
            continue
        if same.any() and not same.all():
            ids = ids[same]
            x0, y0 = int(comps[ids, 1].min()), int(comps[ids, 2].min())
            x1, y1 = int((comps[ids, 1] + comps[ids, 3]).max()), int((comps[ids, 2] + comps[ids, 4]).max())
            ln["box"] = (x0, y0, x1, y1)
        m = np.isin(cmap[y0:y1, x0:x1], ids)
        # 잉크가 덮은 정도 = (픽셀색 - 바탕색)을 '바탕→잉크' 방향에 투영한 값. 밝기 차이가 충분하면 색상 성분은 덜 믿는다
        # (JPEG와 카메라는 색상 정보를 밝기보다 뭉개서 저장하므로, 색 바탕 위의 색 글자가 실제보다 굵어 보인다)
        wv = v * np.float32([1.0, 0.3, 0.3] if abs(v[0]) > 30 else [1.0, 1.0, 1.0])
        proj = ((lab[y0:y1, x0:x1] - bgc) * wv).sum(2) / max(float(v @ wv), 1e-6)
        # 두꺼운 면에서 얻은 색(또는 검정)이면 그 색이 100%. 가는 획에서 추정한 색이면 관측된 최댓값을 100%로 본다
        full = 1.0
        if not pal_thick[ink_label - 1] and pal_bgr[ink_label - 1].any():
            full = max(1.0, float(np.percentile(proj[m], 97)))
        soft = np.clip(proj / full, 0, 1) * cv2.dilate(m.astype(np.uint8), np.ones((5, 5), np.uint8))
        ocr_img = soft
        # 회색 글자를 검정 잉크 쪽으로 투영하면 진하기가 절반쯤에 머물러, 가는 가로획(ㅈ·ㄷ·ㅌ의 윗획)이 OCR 눈에 사라진다
        # ('지'→'시', '다'→'나', '태'→'내'). OCR에 줄 그림은 획 한가운데가 거의 100%가 되게 늘려서 준다
        if m.any():
            pk = float(np.percentile(soft[m], 95))
            if 0.15 < pk < 0.85:
                ocr_img = np.clip(soft / pk, 0, 1)
        if bg == 0 and m.any():
            # 흰 종이 위 줄: 가는 획은 색이 옅어 잉크 조각(m)에서 빠지기 쉽다. 잉크 조각 바로 옆(4px)은 밝기 그림으로 채운다
            gcrop = gray_full[y0:y1, x0:x1].astype(np.float32)
            hi = float(np.percentile(gcrop, 90))
            lo = float(np.percentile(gcrop[m], 10))
            if hi - lo > 40:
                gi = np.clip((hi - 8 - gcrop) / (hi - 8 - lo), 0, 1)
                near = cv2.dilate(m.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 0
                # 글자 잉크와 다른 색(글자를 지나는 색 테두리선 등)은 채우지 않는다
                pc_ = lab[y0:y1, x0:x1] - bgc
                tt_ = (pc_ @ v) / max(float(v @ v), 1e-6)
                near &= np.linalg.norm(pc_ - tt_[..., None] * v, axis=2) < 25
                ocr_img = np.maximum(ocr_img, gi * near)
        if bg == 0 and (y1 - y0) < SMALL_TEXT_PX:
            # 작게 찍힌 줄(줄 높이 26px 미만): 색으로 뽑은 잉크 그림은 JPEG 색 번짐 때문에 획이 뭉개져 OCR이 못 읽는다
            # → OCR에는 밝기만으로 만든 그림(대비만 늘림)을 준다. 글꼴 맞추기에는 그대로 soft를 쓴다
            gcrop = gray_full[y0:y1, x0:x1].astype(np.float32)
            lo, hi = float(np.percentile(gcrop, 2)), float(np.percentile(gcrop, 98))
            if hi - lo > 30:
                ocr_img = np.clip((hi - gcrop) / (hi - lo), 0, 1)
        pre.append(dict(ids=ids, box=ln["box"], bg=bg, ink_label=ink_label, soft=soft.astype(np.float32), mask=m,
                        ocr_img=ocr_img.astype(np.float32), hash_lead=hash_lead))
    try:
        words, ocr_sheet = ocr_rows([p_["ocr_img"] for p_ in pre], lang) if pre else ([], None)
    except Exception as e:  # Tesseract가 없거나 언어 데이터가 없을 때: 글자도 도형(경로)으로 남긴다
        log(f"    ! OCR 실패({type(e).__name__}: {str(e)[:80]}) → 글자는 경로로 처리")
        words, ocr_sheet = [[] for _ in pre], None
    if debug_dir:  # 줄 후보 상자와 그 줄에 붙은 OCR 단어(시험용)
        os.makedirs(debug_dir, exist_ok=True)
        with open(os.path.join(debug_dir, "3_ocr_rows.json"), "w", encoding="utf-8") as fp:
            json.dump([dict(box=[int(v) for v in p_["box"]], words=ws) for p_, ws in zip(pre, words)], fp,
                      ensure_ascii=False, default=float)
    T["ocr"] = time.time() - t

    # 3-1) 한글 줄은 PP-OCR을 으뜸으로(1060 — ranked.py)
    if LINE_READER is not None:
        try:
            import korean_lm
            import ranked
            t1, c1_, L_, n_ch, n_rk = time.time(), _spent(), korean_lm.lexicon(), 0, 0
            order_ = sorted(range(len(pre)), key=lambda i: -(pre[i]["box"][2] - pre[i]["box"][0]))
            hs_ = sorted(p_["box"][3] - p_["box"][1] for p_, ws in zip(pre, words) if ws)
            for i in order_:
                beat()
                p_, ws = pre[i], words[i]
                h_, w_ = p_["box"][3] - p_["box"][1], p_["box"][2] - p_["box"][0]
                if _spent() - c1_ > budget(SECOND_BUDGET, len(pre)) or h_ < 9 or w_ < 8 or not ws and (len(p_["ids"]) < 2 or hs_ and h_ > (6 if len(p_["ids"]) <= 40 else 2.5) * hs_[len(hs_) // 2]):
                    continue
                g_, X0 = ranked.gray_line(gray_full, p_["box"]) if p_["bg"] == 0 else ranked.shaded_line(gray_full, p_["box"])
                v = LINE_READER.read(p_["ocr_img"] if g_ is None else g_)
                if v["conf"] < 80 or len("".join(v["words"])) < 2:      # 별자리 선이 딸려 온 이름표: 글자만 한 조각만 남겨 다시
                    best_ = None
                    for z_ in ranked.trims(p_, comps, cmap, u)[:4]:
                        v2 = LINE_READER.read(z_["ocr_img"])
                        t2 = "".join(v2["words"])
                        if v2["conf"] >= 90 and len(t2) >= 2 and all(c_.isalnum() or c_ in "().-°" for c_ in t2) and (best_ is None or v2["conf"] > best_[1]["conf"]):
                            best_ = (z_, v2)
                    if best_:
                        log("    선을 떼고 읽음: " + "".join(best_[1]["words"]))
                        p_ = pre[i] = best_[0]
                        v, ws, g_ = best_[1], [], None
                        words[i] = ws
                off_ = 0.0 if g_ is None else float(p_["box"][0] - X0)
                v["chars"] = [(c, a - off_, b - off_) for c, a, b in v["chars"]]
                dev = "".join(w["text"] for w in ws)
                p_["agree"] = bool(dev) and v["conf"] >= 80 and dev.replace(" ", "") == "".join(v["words"])
                ranked.jamo_marks(v)
                for a, b in ranked.by_rank(v, L_):
                    n_rk += 1
                    log(f"    순위로 고침: {a} → {b}")
                p_["second"] = v
                if not ws and (v["conf"] < 75 or not any(c.isalnum() for c in "".join(v["words"]))):
                    continue
                bx_ = p_["box"]
                hint_ = [(h_[0] - bx_[0], h_[2] - bx_[0], h_[4]) for h_ in stats.get("degrees", ()) if bx_[0] - 3 < (h_[0] + h_[2]) / 2 < bx_[2] + 3 and bx_[1] < (h_[1] + h_[3]) / 2 < bx_[3]]
                new_, p_["cand"] = ranked.join(ws, v, p_["soft"], hint_)
                if "".join(w["text"] for w in new_) != dev:
                    n_ch += 1
                    log(f"    읽기 바꿈({v['conf']:.0f}): " + " ".join(w["text"] for w in ws) + " → " + " ".join(w["text"] for w in new_))
                words[i] = new_
            stats["reader_changed"], stats["rank_fixed"], stats["reader_sec"] = n_ch, n_rk, round(time.time() - t1, 2)
            log(f"    으뜸 읽기: {n_ch}줄 바뀜, 순위로 고친 낱말 {n_rk}개 ({time.time() - t1:.1f}s)")
        except Exception as e:
            log(f"    ! 으뜸 읽기 실패({type(e).__name__}: {str(e)[:80]})")

    # 4) 줄 단위 글꼴 매칭
    t = time.time()
    faces = faces or load_fonts((font_dirs or []) + default_font_dirs())
    T["fonts_index"] = time.time() - t
    t = time.time()
    LineFit.inkmap = InkMap(flat, [p_["box"] for p_ in pre]) if pre else None
    fits_all = []
    try:
        dark_ = [s_ for s_ in rings.spots(flat, u, True) if not rings.light(s_)]
        ring_t = rings._digits(faces, sys.modules[__name__]) if dark_ else None
    except Exception as e:
        log(f"    ! 동그라미 번호 찾기 실패({type(e).__name__}: {str(e)[:80]})")
        dark_ = []
    for p_, ws in zip(pre, words):
        if dark_ and ws:
            ws2 = rings.in_line(ws, p_["box"], dark_, ring_t)
            if ws2 is not ws:
                log("    동그라미 번호: " + " ".join(w["text"] for w in ws) + " → " + " ".join(w["text"] for w in ws2))
                ws = ws2
        # 숫자 뒤의 'C는 도(°C)다(막대그래프 아래의 40'C, 1055)
        ws = [dict(w, text=re.sub(r"(?<=\d)['’`]C(?![a-zA-Z])", "°C", w["text"])) for w in ws]
        if len(ws) == 1 and re.fullmatch(r"\d{1,4}°[CF]", ws[0]["text"]):
            # '20 °C'의 빈칸: 숫자와 ° 사이 틈이 다른 글자 사이보다 뚜렷이 넓으면 띄어 쓴 것이다(붙여 그리면 맞는 글꼴이 없어 엉뚱한 글꼴이 됐다)
            on_ = np.r_[1, (p_["soft"].max(0) > 0.25).astype(np.int8), 1]
            st_, en_ = np.nonzero(np.diff(on_) == -1)[0], np.nonzero(np.diff(on_) == 1)[0]
            gp_, nd_ = en_ - st_, len(ws[0]["text"]) - 2
            if len(gp_) == nd_ + 1 and gp_[nd_ - 1] > max(1.7 * max(np.delete(gp_, nd_ - 1)), 0.14 * p_["soft"].shape[0]):
                w_, x_ = ws[0], float(st_[nd_ - 1])
                ws = [dict(w_, text=w_["text"][:-2], x=0.0, w=x_), dict(w_, text=w_["text"][-2:], x=float(en_[nd_ - 1]), w=float(p_["soft"].shape[1] - en_[nd_ - 1]))]
        text = " ".join(w["text"] for w in ws)
        conf = float(np.mean([w["conf"] for w in ws])) if ws else 0.0
        if conf < 35 or not any(ch.isalnum() for ch in text):
            ws, conf = [], 0.0  # 첫 OCR이 못 읽은 줄: 아래 '다시 읽기'에서 한 번 더 기회를 준다
        hw_ = p_.get("hash_lead")
        if hw_ and ws:
            # 맨 앞 조각이 '#' 꼴인데 OCR이 그 자리를 건너뛰었거나(방문한 정점) 닮은 글자로 읽었으면(H·丰·卄) '#'으로
            x_ = float(ws[0].get("x", 0.0))
            if ws[0]["text"] in ("H", "丰", "卄", "ㅐ", "＃", "井") and x_ < 0.7 * hw_:
                ws = [dict(ws[0], text="#")] + ws[1:]
            elif not ws[0]["text"].startswith("#") and x_ >= 0.7 * hw_:
                ws = [dict(ws[0], text="#", x=0.0, w=float(hw_))] + ws
        if ws:
            ws2 = lost_brackets(ws, p_["soft"])
            if ws2 is not ws:
                log("    빠진 괄호 넣음: " + " ".join(w["text"] for w in ws2))
                ws = ws2
                stats["brackets"] = stats.get("brackets", 0) + 1
        f = LineFit(" ".join(w["text"] for w in ws), [w["text"] for w in ws], p_["soft"], p_["box"][0], p_["box"][1])
        # OCR이 읽은 낱말의 가로 자리(줄 그림 좌표): 글꼴이 달라 자리가 밀린 줄에서 '이미 읽은 잉크'를 가려낸다
        f.spans = [(float(w["x"]), float(w["x"]) + float(w["w"])) for w in ws if "x" in w and "w" in w]
        f.ws0 = [(w["text"], float(w["x"]), float(w["x"]) + float(w["w"])) for w in ws if "x" in w and "w" in w]
        f.ids, f.bg, f.ink_label, f.conf, f.mask, f.result = p_["ids"], p_["bg"], p_["ink_label"], conf, p_["mask"], None
        f.gray_img = ranked.gray_line(gray_full, p_["box"])[0] if FONT_NET is not None and p_["bg"] == 0 else None
        f.ocr_img, f.read1, f.agree, f.cand = p_["ocr_img"], p_.get("second"), p_.get("agree", False), p_.get("cand")
        f.amp_free = bool(not pal_thick[f.ink_label - 1] and pal_bgr[f.ink_label - 1].any())
        fits_all.append(f)
    fits = [f for f in fits_all if f.text]
    # 선지 번호(① → 0·@·빠짐)는 글꼴·띄어쓰기를 맞추기 전에: 맨 앞 '00-2초'를 그대로 두면 글자 자리가 밀려
    # 띄어쓰기 판정이 줄 전체를 망치고(00-2초동안속 력이일 정하다.) 점수가 떨어져 줄이 글자로 확정되지 못했다
    if CONTEXT_CHECK:
        for f in fits:
            f.ctx = []
        n_mk = _jamo_run_fix(fits, refit=False) + _marker_run_fix(fits, refit=False)
        for f in fits:
            f.pre_ctx = f.ctx
        if n_mk:
            log(f"    글머리(선지 번호·보기) {n_mk}곳 고침")
    progress(0.42, "글자 읽기")
    log(f"[3] 글자 줄 후보 {len(pre)}개 → 첫 OCR로 읽힌 줄 {len(fits)}개")
    global KO_LOCL
    KO_LOCL = True
    pre_read = _PreRead(fits_all) if LINE_READER is not None else None
    try:
        blur_ = estimate_blur(lab, labels, palette)
        lab = None                                         # 쪽 크기 실수 배열(56MB): 여기가 마지막으로 쓰는 곳
        if blur_ is not None:   # 두꺼운 색 면이 없는 쪽(글만 있는 책 쪽)은 잴 곳이 없어 None이 정상이다(1060은 여기서 멈췄다)
            stats["blur"] = round(float(blur_), 2)
        match_fonts(fits, faces, stats, blur_)
    except BaseException:
        if pre_read is not None:
            pre_read.close()
        raise
    decide_locl(fits)
    stats["ko_locl"] = KO_LOCL
    T["font_match"] = time.time() - t
    n_pairs = len(fits) * len(faces)
    progress(0.55, "글꼴 맞추기")
    log(f"[4] 글꼴 대입: 줄 {len(fits)}개 × 후보 글꼴 {len(faces)}개 = {n_pairs}쌍 중, 작게 그려 훑기 {stats['coarse_evals']}회"
        f"(전체 글꼴과 견준 줄은 {stats['full_scans']}개) + 제 크기 정밀 비교 {stats['fine_evals']}쌍 ({T['font_match']:.1f}s)")
    t = time.time()
    try:
        second_read(fits_all, stats, pre_read)
    finally:
        if pre_read is not None:
            pre_read.close()
    rescue(fits_all, faces, lang, stats)
    fits = [f for f in fits_all if f.text and f.result]
    harmonize(fits)
    progress(0.82, "문맥 검사")
    hs_ = sorted(f.H for f in fits)
    context_fix(fits, stats, bool(hs_ and hs_[len(hs_) // 2] < 28))
    if LINE_READER is not None:
        try:
            import ranked
            a_, b_ = ranked.hold(fits, None), ranked.symbols(fits) + ranked.romans(fits) + ranked.numerals(fits) + ranked.cases(fits) + ranked.latin(fits) + ranked.circled(fits) + ranked.heads(fits, nums) + ranked.sequence(fits) + ranked.bogi(fits) + ranked.gaps(fits) + ranked.exam(fits) + ranked.choices(fits)
            if a_ or b_:
                log(f"    또렷이 읽은 글자 {a_}개 되돌림, 기호 {b_}개를 그려 보고 바꿈")
        except Exception as e:
            log(f"    ! 되돌리기 실패({type(e).__name__}: {str(e)[:80]})")
    T["reread"] = time.time() - t
    if stats.get("reread_lines"):
        log(f"    다시 읽기: 미심쩍은 {stats['reread_lines']}줄을 다른 설정으로 재인식 → {stats['reread_changed']}줄 교체 ({T['reread']:.1f}s)")

    try:
        stats["_bold"] = [fc for fc in {f.result["face"] for f in fits if f.result["score"] >= 0.85} if fc.weight >= 600]
        stats["_bold"] += [fc for fc in faces if fc.family in ("NanumGothic", "Noto Sans KR") and fc.weight == 700 and fc not in stats["_bold"]]
        fits_all[:] = split_gaps(fits_all, comps, stats)
        fits_all[:] = split_emphasis(fits_all, comps, faces, flat, stats)
        fits = [f for f in fits_all if f.text and f.result]
    except Exception as e:
        log(f"    ! 넓은 틈 나누기 실패({type(e).__name__}: {str(e)[:80]})")
    stats.pop("_bold", None)

    # 문서에서 이미 자리 잡은 글꼴(글자 수 기준 상위): 맞는 글꼴이 없는 줄도 먼저 이 글꼴들로 그려 본다(문서 한 벌의 글꼴처럼)
    doc_faces = defaultdict(float)
    for f in fits:
        r = f.result
        if r is not None and r["score"] >= min_text_score and len(f.text) >= 4:
            doc_faces[r["face"]] += len(f.text)
    doc_faces = [fc for fc, _ in sorted(doc_faces.items(), key=lambda kv: -kv[1])[:3]]
    texts, review, text_report = [], [], []
    # 표의 칸(아래 글상자 묶기에서도 쓴다): 칸 안의 짧은 글(A, 17, 원소)은 우연히 맞을 걱정이 적다 → 글자로 바꾸는 기준을 낮춘다
    tables_pre = find_tables(rules, u)
    cells_pre = [c_ for T_ in tables_pre for c_ in T_["cells"]]

    try:
        n_ = column_words(tables_pre, fits_all, stats)
        if n_:
            log(f"    같은 단의 칸과 꼴을 맞춘 글자 {n_}개")
        new_, drop_, n_ = read_cells(tables_pre, fits_all, gray_full, labels, rules, pal_bgr, pal_thick, faces, doc_faces, u, stats)
        if n_:
            fits_all[:] = [f for f in fits_all if id(f) not in drop_] + new_
            fits = [f for f in fits if id(f) not in drop_] + new_
            log(f"    표의 칸 {n_}개를 칸 안쪽만 다시 읽어 넣음")
    except Exception as e:
        log(f"    ! 칸 다시 읽기 실패({type(e).__name__}: {str(e)[:80]})")

    def in_cell(f):
        cx_, cy_ = f.x0 + f.W / 2, f.y0 + f.H / 2
        return any(c_[0] <= cx_ <= c_[2] and c_[1] <= cy_ <= c_[3] and f.W <= c_[2] - c_[0] + 4 for c_ in cells_pre)

    def among_unread(f):
        """둘레(위아래 줄 높이 3.5배 안)의 줄이 거의 못 읽은 줄인가: 손으로 쓴 필기 가운데 한 줄만 억지로 읽힌 것이다
        (1052: 필기 다섯 줄 중 한 줄만 '짝상 -직영기 : 작기어진 산과 여기'라는 굵은 활자로 바뀌었다)"""
        cy_, near_ = f.y0 + f.H / 2, []
        for g_ in fits_all:
            if g_ is not f and abs(g_.y0 + g_.H / 2 - cy_) < 3.5 * f.H and g_.x0 < f.x0 + f.W and g_.x0 + g_.W > f.x0 and len(g_.ids) >= 3:
                near_.append(g_.result is None or g_.result["score"] < 0.62)
        return sum(near_) >= 2 and sum(near_) >= 0.6 * len(near_)
    word_place(fits, doc_faces, stats)

    def agreed(f):
        """두 읽기 엔진이 처음부터 똑같이 읽은 줄(1060). 짧은 글·사전에 없는 말도 이러면 믿는다"""
        v = getattr(f, "read1", None)
        t = f.text.replace(" ", "")
        if getattr(f, "agree", False) and v and t == "".join(v["words"]).replace(" ", ""):
            return True
        # 읽기 모델이 글자마다 또렷이 읽은 줄(원본과 맞대 보니 확신 .9 위의 글자는 100자에 하나도 안 틀렸다)
        c = getattr(f, "cand", None)
        return bool(c and t == "".join(z[0] for z in c) and min(z[1] for z in c) >= 0.9 and (len(t) >= 4 or np.mean([z[1] for z in c]) >= 0.97))

    def enough(f):
        """글꼴을 그려 본 겹침이 활자로 바꿔도 될 만큼인가"""
        r = f.result
        if r is None:
            return False
        n_ch = len(f.text.replace(" ", ""))
        cell = bool(cells_pre) and in_cell(f)
        # 글자 수가 적을수록 우연히 맞기 쉽다(주황 삼각형이 굵은 'A'와 꽤 닮았다) → 기준을 높인다
        if r["score"] >= (min_text_score if n_ch >= 4 or cell else 0.88 if n_ch == 3 else 0.93) or f.wordy:
            return True
        # 보기 고르기 선지(① ㄱ, ③ ㄱ, ㄴ): 짧고 ① 모양이 글꼴마다 달라 겹침이 낮지만, 같은 꼴의 줄이 셋 이상 모인 것이라 믿는다
        if getattr(f, "option_line", False) and r["score"] >= 0.62 or getattr(f, "salvaged", False):
            return True
        if agreed(f) and r["score"] >= (0.62 if n_ch >= 4 else 0.74 if n_ch >= 2 else 0.84):
            return True
        # 긴 줄을 글자마다 또렷이 읽었으면, 획이 가늘고 끊겨 겹침이 낮아도 읽기를 믿는다(1060: 책의 옅은 그림 설명이 끊어진 윤곽으로 남았다)
        c = getattr(f, "cand", None)
        if not c or n_ch < 10 or r["score"] < 0.4 or f.text.replace(" ", "") != "".join(z[0] for z in c):
            return False
        p_ = np.array([z[1] for z in c])
        return bool(p_.mean() >= 0.96 and (p_ >= 0.8).mean() >= 0.93
                    and hand_share(flat, (f.x0, f.y0, f.x0 + f.W, f.y0 + f.H), f.mask) < 0.3)
    try:
        import salvage
        fits_all[:] = salvage.lines(fits_all, comps, doc_faces, enough,
                                    lambda f: hand_share(flat, (f.x0, f.y0, f.x0 + f.W, f.y0 + f.H), f.mask), stats)
        fits = [f for f in fits_all if f.text and f.result]
    except Exception as e:
        log(f"    ! 낱말 살리기 실패({type(e).__name__}: {str(e)[:80]})")
    for f in [f for f in fits if f.wordy and f.result["score"] < 0.76 and among_unread(f)]:
        f.result, f.wordy = f._whole, False
    try:
        end_marks(fits, gray_full, cmap, stats)
    except Exception as e:
        log(f"    ! 마침표 채우기 실패({type(e).__name__}: {str(e)[:80]})")
    if stats.get("wordy"):
        log(f"    낱말마다 자리를 맞춘 줄 {sum(f.wordy for f in fits)}개(통째로는 맞지 않던 줄)")
    # 글을 고치면서 글꼴에 없는 글자가 들어온 줄(④가 빈 네모로 찍혔다, 1060): 그 글자가 있는 글꼴 가운데 가장 잘 맞는 것으로
    n_ = 0
    for f in fits:
        need = [ch for ch in f.text if not ch.isspace()]
        if f.result is None or all(f.result["face"].supports(ch) for ch in need):
            continue
        was = f.result["face"]
        alt = doc_faces + [default_face(faces, was, weight=w) for w in (400, 500, 700)] + [default_face(faces, None, weight=400)]
        alt = [fc for i_, fc in enumerate(alt) if fc is not None and fc not in alt[:i_] and all(fc.supports(ch) for ch in need)]
        got = [rr for rr in (f.fine(fc) for fc in alt) if rr is not None]
        if got:
            f.result = max(got, key=lambda rr: rr["score"] - 0.0001 * abs(rr["face"].weight - was.weight))
            n_ += 1
    if n_:
        log(f"    글꼴에 없는 글자가 든 줄 {n_}개의 글꼴을 바꿈")
    for f in fits:
        r = f.result
        n_ch = len(f.text.replace(" ", ""))
        cell = bool(cells_pre) and in_cell(f)
        ok = enough(f) and r["size"] >= 4                  # 4px보다 작은 글은 잘못 맞춘 것이다
        fallback = False
        # 1035(사용자: "글을 인식했는데도 변환 안 한다, 바로 변환해"): OCR 확신 60 → 45, 아래 겹침 기준 0.55 → 0.5로 낮춰
        # 읽은 줄은 되도록 글자로 바꾼다(문맥 검사가 더 많은 오독을 잡게 됐다). 표 칸 안은 한 글자도
        if not ok and FALLBACK_FONT and (n_ch >= 2 or cell and n_ch >= 1 and f.text.strip().isalnum()) \
                and f.conf >= (30 if cell else 45) and (readable(f.text) or cell and len(f.text.strip()) <= 6):
            # 맞는 글꼴이 없을 때: 원래 모양 대신 기본 글꼴로 글자를 만든다(위치·크기는 원본에 맞춘다).
            # 굵기는 보통·굵게 둘 다 그려 보고 잉크와 더 잘 맞는 쪽(엉뚱한 줄에 아주 굵은 글꼴이 붙지 않게)
            best = None
            tries = [default_face(faces, r["face"] if r else None, weight=w) for w in (400, 500, 700)]
            ascii_line = sum(ch.isascii() for ch in f.text) >= 0.9 * max(1, len(f.text))
            if ascii_line:   # 로마자·코드 줄: 고정폭(타자기꼴)도 그려 본다(python scan2svg.py … 같은 줄)
                tries += [default_face(faces, None, weight=w, kind="mono") for w in (400, 700)]
            tries += [fc for fc in doc_faces if fc not in tries and f.text.strip() and all(fc.supports(ch) for ch in f.text if not ch.isspace())]
            tries = [fc for i_, fc in enumerate(tries) if fc is not None and fc not in tries[:i_]]
            w_doc = doc_faces[0].weight if doc_faces else 400
            def adj(rr):  # 본문 굵기에서 멀어질수록 조금 깎는다(흐린 사진에서는 굵은 글꼴이 잉크를 더 덮어 점수가 오르기 쉽다)
                return rr["score"] - 0.0001 * abs(rr["face"].weight - w_doc) - f.mass_off(rr)
            # 로마자 줄은 OCR이 넣은 엉뚱한 띄어쓰기(photo. j pg)도 빼 본다: 짧은 조각(2글자 이하) 옆의 띄어쓰기를 하나씩·모두
            variants = [f.text]
            if ascii_line:
                tk = f.text.split(" ")
                idx = [j for j in range(len(tk) - 1) if (len(tk[j]) <= 3 or len(tk[j + 1]) <= 3
                                                         or tk[j + 1].startswith(".") or tk[j].endswith("."))
                       and not tk[j + 1].startswith("-") and not tk[j].startswith("-")]   # -o 같은 옵션은 그대로
                for j in idx[:4]:
                    variants.append(" ".join(tk[:j] + [tk[j] + tk[j + 1]] + tk[j + 2:]))
                if len(idx) > 1:
                    merged, j = [], 0
                    while j < len(tk):
                        cur = tk[j]
                        while j + 1 < len(tk) and j in idx:
                            j += 1
                            cur += tk[j]
                        merged.append(cur)
                        j += 1
                    variants.append(" ".join(merged))
            text0, best_text = f.text, f.text
            for vt in dict.fromkeys(variants):
                f.set_words(vt.split(" "))
                for df in tries:
                    rr = f.fine(df)
                    if rr is not None and (best is None or adj(rr) > adj(best)):
                        best, best_text = rr, vt
            f.set_words((best_text if best is not None else text0).split(" "))
            if best is not None and best["score"] >= 0.5 and best["size"] >= 4 and not (
                    best["score"] < 0.62 and among_unread(f)) and not (best["score"] < 0.7 and hand_share(flat, (f.x0, f.y0, f.x0 + f.W, f.y0 + f.H), f.mask) >= 0.6):
                r, f.result, ok, fallback = best, best, True, True
        f._rep = len(text_report)
        text_report.append(dict(text=f.text, ocr_conf=round(f.conf), accepted=bool(ok),
                                font=r["face"].label if r else None, score=round(r["score"], 3) if r else None,
                                size_px=round(r["size"], 1) if r else None,
                                word_spacing_px=round(r["wsp"], 2) if r else None,
                                alternatives=[[round(s, 3), n] for s, n in getattr(f, "runner_up", [])]))
        if not ok:  # 글자로 확신 못 하면 지우지 않는다 → 아래에서 도형(경로)으로 남는다. OCR 추정값은 검토 레이어에 적어 둔다
            review.append(f'<rect x="{f.x0 - 3}" y="{f.y0 - 3}" width="{f.W + 6}" height="{f.H + 6}" fill="none" stroke="#1971c2" '
                          f'stroke-width="2" stroke-dasharray="6 4"><title>글자로 바꾸지 않음(경로로 유지). OCR 추정: {escape(f.text)}</title></rect>')
            continue
        el = dict(type="text", text=f.text, face=r["face"], size=r["size"], x=r["x"], y=r["y"],
                  wsp=r["wsp"], bgr=pal_bgr[f.ink_label - 1], score=r["score"],
                  lang=f.lang, locl=KO_LOCL, fit=f, fallback=fallback, ctx=getattr(f, "ctx", []),
                  alts=[n for _, n in getattr(f, "runner_up", [])][:6])
        if fallback:  # 글꼴이 다르면 '덮인 정도'로 색을 되짚을 수 없다 → 잉크의 진한 쪽 색을 그대로 쓴다
            el["bgr"] = line_ink_color(flat, f)
        elif not pal_thick[f.ink_label - 1] and pal_bgr[f.ink_label - 1].any():
            # 가는 획만 있는 색(회색 본문 등)은 흐려져서 실제보다 옅게 관측된다. 이제 글꼴을 알았으니, 맞춘 글자를 같은 흐림으로
            # 그렸을 때 잉크가 가장 많이 덮이는 자리(a%)의 관측색에서 '100% 덮였다면'의 색을 되짚는다
            al = _blur(text_alpha(el, f.x0, f.y0, f.x0 + f.W, f.y0 + f.H), LineFit.sigma)
            top = al >= max(0.5, 0.92 * float(al.max()))
            if top.sum() >= 12:
                bgc_ = np.float32([255, 255, 255]) if f.bg == 0 else pal_bgr[f.bg - 1].astype(np.float32)
                obs = flat[f.y0:f.y0 + f.H, f.x0:f.x0 + f.W][top].astype(np.float32).mean(0)
                ink_ = np.clip(bgc_ + (obs - bgc_) / float(al[top].mean()), 0, 255)
                el["bgr"] = snap_color(to_lab(ink_.astype(np.uint8)[None, None])[0, 0], True)
        if getattr(f, "run_bgr", None) is not None:
            el["bgr"], el["_own"] = f.run_bgr, True
        elif paper_ink and f.ink_label == paper_ink:   # 색 상자 속의 흰 글자는 흰색 그대로(가는 획은 바탕이 번져 회색으로 재진다)
            el["bgr"], el["_own"], el["_rev"] = np.array([255, 255, 255], np.uint8), True, True
            g_ = gray_full[f.y0:f.y0 + f.H, f.x0:f.x0 + f.W]
            al = text_alpha(el, f.x0, f.y0, f.x0 + f.W, f.y0 + f.H)[:g_.shape[0], :g_.shape[1]]
            in_, out_ = al > 0.8, al < 0.02
            if in_.sum() >= 5 and out_.sum() >= 20 and float(np.median(g_[in_])) < float(np.median(g_[out_])) - 25:
                el["bgr"], el["_own"], el["_rev"] = np.array([0, 0, 0], np.uint8), False, False   # 색칸 속 밝은 얼룩에 놓인 검은 글자('목', 1057)
        # 색 바탕의 흰 글자가 옆의 검은 제목과 한 줄로 읽혔다 나뉜 것('탐구' 딱지)은 검정을 물려받는다 → 글자 자리와 둘레의 실제 밝기로 가린다
        g_ = gray_full[f.y0:f.y0 + f.H, f.x0:f.x0 + f.W]
        if g_.size and float(np.median(g_)) < 190:
            al = text_alpha(el, f.x0, f.y0, f.x0 + f.W, f.y0 + f.H)[:g_.shape[0], :g_.shape[1]]
            in_, out_ = al > 0.85, al < 0.02
            if in_.sum() >= 20 and out_.sum() >= 20 and float(np.median(g_[in_])) > float(np.median(g_[out_])) + 45:
                el["_rev"] = True   # 아래의 '본문은 검정'이 바탕의 어두움을 글자의 어두움으로 보고 흰 글자를 검게 칠했다
                px = np.median(flat[f.y0:f.y0 + f.H, f.x0:f.x0 + f.W][in_ & (g_ >= np.percentile(g_[in_], 60))], 0)
                if float(np.asarray(el["bgr"], np.float32).max()) < 120:
                    el["bgr"], el["_own"] = np.array([255, 255, 255], np.uint8) if px.min() > 200 else px.astype(np.uint8), True
        texts.append(el)
        weak = f.weak_cells(r)
        if r["score"] < 0.9 or f.conf < 60:
            review.append(f'<rect x="{f.x0 - 3}" y="{f.y0 - 3}" width="{f.W + 6}" height="{f.H + 6}" fill="none" '
                          f'stroke="#e8590c" stroke-width="2"><title>{escape(f.text)} (일치 {r["score"]:.2f}, OCR {f.conf:.0f})</title></rect>')
        for j, a, b, sc_ in weak:  # 줄은 맞아도 이 글자는 의심스럽다
            review.append(f'<rect x="{f.x0 + a:.1f}" y="{f.y0 - 2}" width="{max(4.0, b - a):.1f}" height="{f.H + 4}" '
                          f'fill="#e03131" fill-opacity="0.25"><title>글자 \'{escape(f.text[j])}\' 일치 {sc_:.2f}</title></rect>')
        text_report[-1]["weak_chars"] = [[f.text[j], round(sc_, 2)] for j, a, b, sc_ in weak]
        def small_(cov):
            q = cv2.connectedComponentsWithStats(cov.astype(np.uint8), connectivity=8)
            return [(q[3][k][0], q[3][k][1], q[2][k][2] - 4, q[2][k][3] - 4) for k in range(1, q[0])]

        # 글자가 있던 자리는 바탕(종이/색 면)으로 메운다. 단, 새로 그린 글자가 덮지 못하는 잉크 조각(OCR이 빠뜨린 ①·② 같은 기호)은
        # 지우지 않는다 → 아래 5)에서 원래 모양(윤곽)으로 남는다
        sub = cmap[f.y0:f.y0 + f.H, f.x0:f.x0 + f.W]
        cov = cv2.dilate((text_alpha(el, f.x0, f.y0, f.x0 + f.W, f.y0 + f.H) > 0.2).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        cov = cov[:sub.shape[0], :sub.shape[1]]
        ids_c = []
        for i_ in f.ids:
            pm = sub == i_
            a_ = int(pm.sum())
            if not a_:
                continue
            if int((pm & cov).sum()) >= 0.5 * a_:
                ids_c.append(i_)
            else:
                # 점수가 좋은 줄도 띄어쓰기 하나를 놓치면 그 뒤 글자가 옆으로 밀려 원래 획(ㅣ, 1)이 새 글자에 겹쳐 남았다(1058, "글자 위에
                # 다른 요소랑 겹쳐보이지 않는다는 것을 고려해야 함"). 글에 없는 작은 점과 고리 번호는 남긴다
                if r["score"] >= 0.86 and not f.wordy:
                    _, _, _, w_, h_, _ = comps[i_]
                    if max(w_, h_) < 0.3 * f.H:
                        py_, px_ = np.nonzero(pm)
                        if not any(max(cw_, ch_) < 0.34 * f.H and abs(cx_ - px_.mean()) + abs(cy_ - py_.mean()) < 0.6 * f.H
                                   for cx_, cy_, cw_, ch_ in small_(cov)):
                            continue
                    elif min(w_, h_) > 0.7 * f.H and abs(w_ - h_) < 0.15 * max(w_, h_) and not set(f.text) & set("OQ0oD") and (~pm).any():
                        continue
                # 맞는 글꼴이 없어 글자 자리가 조금씩 밀린 줄: 덮였는지로는 가릴 수 없다. OCR이 읽은 낱말 안의 잉크면
                # 이미 글자로 옮긴 것이다(1051: 영어 학습지에서 '/'와 l·t의 원래 획이 새 글자 옆에 겹쳐 남았다)
                xs_ = np.nonzero(pm.any(0))[0]
                cx_, tol_ = 0.5 * (xs_[0] + xs_[-1]), 0.12 * f.H
                if any(p0 - tol_ <= cx_ <= p1 + tol_ for p0, p1 in getattr(f, "spans", None) or [(0, f.W)]):   # 두 번째 읽기로 바뀐 줄은 낱말 자리가 없다
                    ids_c.append(i_)
        sel = np.isin(sub, ids_c)
        labels[f.y0:f.y0 + f.H, f.x0:f.x0 + f.W][sel] = f.bg
        cb_ = getattr(f, "cell_box", None)
        if cb_:   # 칸을 통째로 다시 읽은 줄: 그 칸 안의 옛 조각(막대로 남은 1, 얼룩)은 모두 이 글자로 바뀐 것이다
            labels[cb_[1]:cb_[3], cb_[0]:cb_[2]] = f.bg
            for e_ in rules:   # 표가 선을 번호로 가리키므로 여기서는 표시만 하고 아래에서 뺀다
                b_ = el_bbox(e_, W, H, pad=0)
                if b_[0] >= cb_[0] - 1 and b_[1] >= cb_[1] - 1 and b_[2] <= cb_[2] + 1 and b_[3] <= cb_[3] + 1:
                    e_["_in_cell"] = True
    # 글자가 너무 작게 찍혔으면 닮은 글자(활/할, 천/전)를 겹쳐 보기로 가려낼 수 없다. 점수는 높게 나오므로 따로 알린다
    hs = sorted(el["fit"].H for el in texts) or sorted(f.H for f in fits_all)  # 글자로 바꾼 줄이 없으면 모든 줄로
    stats["median_text_px"] = int(hs[len(hs) // 2]) if hs else None
    stats["low_resolution"] = bool(hs and hs[len(hs) // 2] < 28)
    if stats["low_resolution"]:
        log(f"    ! 글자가 작게 찍힘(줄 높이 중앙값 {hs[len(hs) // 2]}px). 닮은 글자의 오인식을 걸러내기 어려우니 "
            "더 가까이서, 또는 더 높은 해상도로 찍어 주세요")
    # 같은 잉크로 보이는 줄들은 글자색을 하나로 통일한다(줄마다 따로 되짚은 색은 조금씩 다르다)
    by_ink = defaultdict(list)
    for el in texts:
        if not el.get("_own"):
            by_ink[el["fit"].ink_label].append(el)
    for els in by_ink.values():
        cols = np.array([to_lab(np.asarray(e["bgr"], np.uint8)[None, None])[0, 0] for e in els])
        wts = np.array([len(e["text"]) for e in els], np.float32)
        med = cols[np.argsort(cols[:, 0])[np.searchsorted(np.cumsum(wts[np.argsort(cols[:, 0])]), wts.sum() / 2)]]
        near = np.linalg.norm(cols - med, axis=1) < 10
        if near.sum() >= 2:
            c = snap_color((cols[near] * wts[near, None]).sum(0) / wts[near].sum(), True)
            for e, n_ in zip(els, near):
                if n_:
                    e["bgr"] = c
    # 색 칸(팔레트)이 몇 개 없어 회색으로 흐린 검은 글씨가 갈색 칸에 들기도 한다(1053: 표의 '암모니아'만 갈색) → 획 속의 색을 재 보아
    # 정말 색이 없으면 잰 색으로
    for e in texts:
        f_ = e.get("fit")
        c_ = to_lab(np.asarray(e["bgr"], np.uint8)[None, None])[0, 0]
        if f_ is None or math.hypot(c_[1], c_[2]) < 18:
            continue
        p_ = flat[max(0, int(f_.y0)):int(f_.y0 + f_.H) + 1, max(0, int(f_.x0)):int(f_.x0 + f_.W) + 1].reshape(-1, 3)
        if len(p_) < 50:
            continue
        g_ = p_.astype(np.int32).sum(1)
        core_ = np.median(p_[g_ <= np.percentile(g_, 6)], axis=0).astype(np.uint8)
        k_ = to_lab(core_[None, None])[0, 0]
        if math.hypot(k_[1], k_[2]) < 10 and k_[0] < 62:
            e["bgr"] = core_
    # 본문 검정: 사진으로 찍은 검은 인쇄 글씨는 획이 가늘수록 바탕이 섞여 회색(Lab 밝기 30~55)으로 재진다 — 굵은 글씨만 검정으로
    # 남고 본문은 회색이 되던 문제(사용자). 문서에서 글자 수가 가장 많은 무채색 색이 웬만큼 어두우면 그것은 검정 잉크로 보고,
    # 그 색보다 조금 밝은 것까지의 무채색 글자를 모두 순수 검정으로 맞춘다(일부러 옅게 쓴 회색 글씨는 그보다 훨씬 밝다).
    if texts:
        labs = [to_lab(np.asarray(e["bgr"], np.uint8)[None, None])[0, 0].astype(np.float32) for e in texts]
        # 무채색: 어두운 색은 조명(누런 책상 등)이 섞여 색 기운이 조금 있어도(채도 22 미만) 무채색으로 본다 — 진짜 색 글씨는 30을 넘는다
        isn = lambda c_: math.hypot(c_[1], c_[2]) < (22 if c_[0] < 50 else 14)
        neutral = [(float(c_[0]), len(e["text"])) for e, c_ in zip(texts, labs) if isn(c_)]
        if neutral:
            neutral.sort()
            tot = sum(w_ for _, w_ in neutral)
            acc, body_L = 0, neutral[-1][0]
            for L_, w_ in neutral:
                acc += w_
                if acc >= tot / 2:
                    body_L = L_
                    break
            clear = [L_ for L_, _ in neutral if L_ < 55]
            if body_L >= 62 and len(clear) >= 3:
                # 휜 책의 끝처럼 몇 줄만 크게 흐린 쪽: 흐린 줄이 글자 수로 더 많아도 또렷한 줄들의 잉크가 본문색이다(1053: 한 쪽에 회색·검정이 섞였다)
                body_L = float(np.median(clear))
            if body_L < 62:
                # 줄 색은 그 줄 잉크가 팔레트의 어느 칸에 많이 들었는지로 정해져서, 같은 잉크인데 한 줄·한 문단만 연회색
                # (#5c5e5c, #b1b1b1)이 되곤 했다(사용자 진단). 줄에서 가장 진한 곳(획 한가운데)의 밝기는 흐림·굵기에 덜 흔들리므로,
                # 그것이 본문 줄들만큼 진하면 같은 잉크로 본다. 일부러 옅게 쓴 회색 글씨는 획 한가운데도 옅다
                def core(e):
                    f_ = e.get("fit")
                    if f_ is None or e.get("_rev"):
                        return 255.0
                    x0_, y0_ = max(0, int(f_.x0)), max(0, int(f_.y0))
                    g_ = gray_full[y0_:y0_ + int(f_.H) + 1, x0_:x0_ + int(f_.W) + 1]
                    return float(np.percentile(g_, 2)) if g_.size else 255.0
                cores = [core(e) if isn(c_) else 255.0 for e, c_ in zip(texts, labs)]
                body_core = [cr for (e, c_), cr in zip(zip(texts, labs), cores) if isn(c_) and c_[0] <= body_L + 10]
                body_core = float(np.median(body_core)) if body_core else -1.0
                # 제목 몇 줄만 새까맣게 잡히고 본문은 가늘어 옅게 재진 쪽: 글자 수로 단 가운데 줄도 웬만큼 진하면 그것까지 같은 잉크다
                # (실험 보고서의 줄마다 검정·회색이 섞였다, 1053)
                cw_ = sorted((cr, len(e["text"])) for (e, c_), cr in zip(zip(texts, labs), cores) if isn(c_) and cr < 255)
                if cw_:
                    at_ = np.searchsorted(np.cumsum([w_ for _, w_ in cw_]), 0.5 * sum(w_ for _, w_ in cw_))
                    if cw_[int(at_)][0] <= 140:
                        body_core = max(body_core, cw_[int(at_)][0])
                n_black = 0
                for e, c_, cr in zip(texts, labs, cores):
                    # 멀리서 찍어 흐린 쪽은 같은 검정도 획 속 밝기가 더 들쭉날쭉하다 → 본문이 흐린 만큼 넉넉히
                    same_ink = c_[0] <= body_L + 10 or (body_core >= 0 and cr <= body_core + max(15, 0.3 * body_core))
                    if isn(c_) and same_ink and np.asarray(e["bgr"]).any():
                        e["bgr"] = np.array([0, 0, 0], np.uint8)
                        n_black += 1
                # 한 줄을 토막 낸 것(넓은 틈·강조) 가운데 한 토막만 회색: 초점이 흐려 옅게 재진 것이다(1054 사진). 정말 옅게 쓴 낱말은 획 한가운데가 훨씬 옅다
                blk = [e for e, c_ in zip(texts, labs) if isn(c_) and not np.asarray(e["bgr"]).any() and e.get("fit") is not None]
                for e, c_, cr in zip(texts, labs, cores):
                    f_ = e.get("fit")
                    # 색 바탕 위의 흰 글자('탐구' 딱지)는 옅은 검정이 아니다
                    if f_ is None or f_.bg != 0 or c_[0] > 92 or not isn(c_) or not np.asarray(e["bgr"]).any() or cr > max(body_core, 30.0) + 95:
                        continue
                    for o_ in blk:
                        g_ = o_["fit"]
                        gap_ = max(g_.x0 - (f_.x0 + f_.W), f_.x0 - (g_.x0 + g_.W))
                        if abs((g_.y0 + g_.H / 2) - (f_.y0 + f_.H / 2)) < 0.3 * min(g_.H, f_.H) and gap_ < 2.5 * f_.H and abs(o_["size"] - e["size"]) < 0.12 * e["size"]:
                            e["bgr"] = np.array([0, 0, 0], np.uint8)
                            n_black += 1
                            break
                # 위아래의 검은 줄과 획 한가운데가 똑같이 진한데 줄 색만 옅게 재진 것: 같은 잉크다(1056, 흐린 쪽의 세 줄이 연회색이 됐다)
                blk = [(e, cr) for e, cr in zip(texts, cores) if cr < 255 and not np.asarray(e["bgr"]).any() and e.get("fit") is not None]
                for e, c_, cr in zip(texts, labs, cores):
                    f_ = e.get("fit")
                    if f_ is None or f_.bg != 0 or not isn(c_) or e.get("_rev") or not np.asarray(e["bgr"]).any() or cr >= 160 or len(e["text"]) < 6:
                        continue
                    near_ = [q for o_, q in blk if abs((o_["fit"].y0 + o_["fit"].H / 2) - (f_.y0 + f_.H / 2)) < 3.5 * f_.H
                             and o_["fit"].x0 < f_.x0 + f_.W and o_["fit"].x0 + o_["fit"].W > f_.x0 and abs(o_["size"] - e["size"]) < 0.12 * e["size"]]
                    if near_ and cr <= float(np.median(near_)) + 15:
                        e["bgr"] = np.array([0, 0, 0], np.uint8)
                        n_black += 1
                for m_ in maths:   # 본문이 검정이면 그 속의 수식도 검정이다(1052까지 수식만 회색으로 남았다)
                    c_ = to_lab(np.asarray(m_["bgr"], np.uint8)[None, None])[0, 0]
                    if isn(c_) and c_[0] < 62:
                        m_["bgr"] = np.array([0, 0, 0], np.uint8)
                stats["text_black_snapped"] = n_black
                log(f"    본문 글자색: 무채색 본문(밝기 {body_L:.0f}) → 검정으로 맞춤 {n_black}줄")
    try:
        import objects as _objects
        n_ = _objects.solder(rules, u, {k_ for T_ in tables_pre for k_ in T_["parts"]})
        if n_:
            log(f"    선 몇 개로 끊긴 테두리 {n_}개를 네모 하나로 이음")
    except Exception as e:
        log(f"    ! 테두리 잇기 실패({type(e).__name__}: {str(e)[:80]})")
    # 글상자 묶기: 줄 → 글상자 → (감싸는) 테두리 상자. 앱에서 한 요소로 고르고, 글상자 안은 글꼴·크기·색을 맞춘다
    frames = [r for r in rules if r.get("shape") and r["type"] == "rect"]
    for k_, r_ in enumerate(frames):
        r_["_fk"] = k_
    hls = [(min(r_["x1"], r_["x2"]), r_["y1"], max(r_["x1"], r_["x2"])) for r_ in rules
           if r_["type"] == "line" and abs(r_["y1"] - r_["y2"]) < 1]
    # 표: 격자를 이루는 선들 → 표 하나(선들은 한 묶음), 칸마다 글상자(칸 안의 줄끼리만 묶인다)
    line_boxes = [(f.x0, f.y0, f.x0 + f.W, f.y0 + f.H) for f in fits_all]
    tables = []
    for T_ in tables_pre:
        n_in = 0
        for c_ in T_["cells"]:
            if any(c_[0] - 2 <= 0.5 * (b[0] + b[2]) <= c_[2] + 2 and c_[1] - 2 <= 0.5 * (b[1] + b[3]) <= c_[3] + 2 for b in line_boxes):
                n_in += 1
        if n_in >= 2:   # 글자가 든 칸이 둘 이상(빈 모눈·장식 격자는 표가 아니다)
            tables.append(T_)
    cell_frames = [(ti, c_) for ti, T_ in enumerate(tables) for c_ in T_["cells"]]
    stats["tables"] = len(tables)
    if tables:
        log(f"    표 {len(tables)}개(칸 {len(cell_frames)}개)")
    blocks = find_blocks(line_boxes,
                         [(r_["x"], r_["y"], r_["x"] + r_["w"], r_["y"] + r_["h"]) for r_ in frames]
                         + [tuple(c_) for _, c_ in cell_frames], hls)
    for B in blocks:   # 테두리 위에 앉은 이름(<보 기>)도 그 상자의 것: 상자를 옮기면 함께 다닌다
        for k_, r_ in enumerate(frames if B["frame"] is None else ()):
            if r_.get("gap"):
                s_, a_, b_ = r_["gap"]
                y_ = r_["y"] + (r_["h"] if s_ == "b" else 0)
                if all(line_boxes[i][1] < y_ < line_boxes[i][3] and r_["x"] + a_ - 6 * u <= line_boxes[i][0] and line_boxes[i][2] <= r_["x"] + b_ + 6 * u for i in B["lines"]):
                    B["frame"] = k_
                    break
    for B in blocks:   # 칸에 든 글상자: 테두리 = 그 표(앱에서 표를 고르면 칸의 글까지 함께), 칸 자리도 적어 둔다(고칠 때 줄 너비)
        if B["frame"] is not None and B["frame"] >= len(frames):
            ti, c_ = cell_frames[B["frame"] - len(frames)]
            B["frame"], B["table"], B["cell"] = None, ti, [float(v) for v in c_]
    for bi, B in enumerate(blocks):
        for j in B["lines"]:
            fits_all[j].blk = bi
    tie_ = 0.3
    try:
        import layout
        said = {id(el["fit"]): el["text"] for el in texts if el.get("fit") is not None}
        said = [said.get(id(f), "") for f in fits_all]
        ruled_ = [q_ for q_ in layout.ruled_tables(hls, W, H) if not any(q_[1] < T_["bbox"][3] and q_[3] > T_["bbox"][1] and q_[0] < T_["bbox"][2]
                                                                        and q_[2] > T_["bbox"][0] for T_ in tables)]
        for B in blocks:
            if B.get("table") is None:
                b_ = [line_boxes[j] for j in B["lines"]]
                cx_, cy_ = np.mean([0.5 * (q_[0] + q_[2]) for q_ in b_]), np.mean([0.5 * (q_[1] + q_[3]) for q_ in b_])
                B["ruled"] = next((k_ for k_, q_ in enumerate(ruled_) if q_[0] <= cx_ <= q_[2] and q_[1] <= cy_ <= q_[3]), None)
        kinds_ = layout.box_kinds(blocks, line_boxes, said, W, H)
        pk_, why_ = layout.page_kind([b for b, t_ in zip(line_boxes, said) if t_], [t_ for t_ in said if t_], [T_["bbox"] for T_ in tables] + ruled_, W, H)
        kin_ = {}
        for B, k_ in zip(blocks, kinds_):
            B["kind"] = k_
            for j in B["lines"]:
                # 표의 머리줄은 굵거나 색칠한 칸이라 글꼴이 다르다: 아래 칸들과 한 유형으로 묶으면 그 단만 굵어졌다(1055)
                head_ = B.get("cell") is not None and B.get("table") is not None and B["cell"][1] < tables[B["table"]]["bbox"][1] + 4
                kin_[id(fits_all[j])] = ("표", B.get("table"), B.get("ruled"), head_) if k_ == "표 칸" else "본문" if k_ in layout.BODY else None
        kind_of = {id(fits_all[j]): B["kind"] for B in blocks for j in B["lines"]}
        for el in texts:
            el["kin"] = kin_.get(id(el.get("fit")))
            q_ = el["kin"]
            el["role"] = layout.role(kind_of.get(id(el.get("fit"))), el["text"], q_[1:] if isinstance(q_, tuple) else None)
        tie_ = 0.3 if pk_ == "그 밖" else 0.6   # 시험지·표·줄글은 한 쪽의 본문 글꼴이 거의 하나다
        stats["page_kind"], stats["page_kind_why"] = pk_, why_
        stats["box_kinds"] = {k_: kinds_.count(k_) for k_ in sorted(set(kinds_))}
        log(f"    쪽 종류: {pk_} · 글상자 " + ", ".join(f"{k_} {v_}" for k_, v_ in sorted(stats["box_kinds"].items(), key=lambda q: -q[1])))
    except Exception as e:
        log(f"    (쪽 종류 나누기 실패: {type(e).__name__}: {e})")
    for el in texts:                                       # 통일하기 전에 줄마다 고른 글꼴: 마지막 판정(facefix)의 후보
        el["first"] = el["face"].family
    if BLOCK_UNIFY and texts:
        neighbor_fonts(texts, faces, stats, tie=tie_)
        unify_blocks(blocks, fits_all, texts, stats)
        try:
            unify_roles(texts, faces, stats)
        except Exception as e:
            log(f"    ! 구실 맞추기 실패({type(e).__name__}: {str(e)[:80]})")
        try:
            n_ = not_light(texts, faces, cv2.cvtColor(flat, cv2.COLOR_BGR2GRAY))
            if n_:
                log(f"    옅게 찍혀 가는 글꼴로 본 {n_}줄을 보통 굵기로")
            n_ = true_weight(texts, faces, cv2.cvtColor(flat, cv2.COLOR_BGR2GRAY))
            if n_:
                log(f"    스캔의 명암으로 굵기를 다시 정한 줄 {n_}개")
        except Exception as e:
            log(f"    ! 굵기 다시 보기 실패({type(e).__name__}: {str(e)[:80]})")
        # 글꼴이 다 정해진 뒤 번호와 짧은 보기를 다시 한 벌로: 앞에서 맞춘 것이 글꼴을 통일하며 다시 흩어졌다(1060)
        if LINE_READER is not None:
            try:
                import ranked
                by_f = {id(el["fit"]): el for el in texts if el.get("fit") is not None and el["fit"].result is not None}
                fs_ = [el["fit"] for el in by_f.values()]
                k_ = ranked.choices(fs_) + ranked.exam(fs_)
                for f in fs_:
                    el, rr = by_f[id(f)], f.result
                    if el["text"] != f.text or el["face"] is not rr["face"] or el["size"] != rr["size"] or el["y"] != rr["y"] or el["x"] != rr["x"]:
                        el.update(text=f.text, face=rr["face"], size=rr["size"], x=rr["x"], y=rr["y"], wsp=rr["wsp"], score=rr["score"])
                if k_:
                    log(f"    번호·보기 {k_}개를 다시 한 벌로 맞춤")
            except Exception as e:
                log(f"    ! 번호 다시 맞추기 실패({type(e).__name__}: {str(e)[:80]})")
        for el in texts:
            rp = text_report[el["fit"]._rep]
            rp.update(font=el["face"].label, score=round(el["score"], 3), size_px=round(el["size"], 1))
        log(f"    글상자 {len(blocks)}개: 글꼴 맞춘 줄 {stats.get('block_font_unified', 0)}, 크기 {stats.get('block_size_unified', 0)}, "
            f"색 {stats.get('block_color_unified', 0)}")
    for el in texts:
        el["blk"] = getattr(el["fit"], "blk", None)
    # 글자로 확정한 줄에 붙어 있던 부스러기(줄에 끼지 못한 i의 점·쉼표, 획 가장자리의 번짐 조각)는
    # 새로 그린 글자가 이미 설명한다 → 따로 도형으로 남기지 않고 지운다
    if texts:
        cm2, cp2 = label_components(labels, len(palette), 1)
        for el in texts:
            f = el["fit"]
            g = int(0.4 * f.H) + 3
            X0, Y0, X1, Y1 = max(0, f.x0 - g), max(0, f.y0 - g), min(W, f.x0 + f.W + g), min(H, f.y0 + f.H + g)
            cover = cv2.dilate((text_alpha(el, X0, Y0, X1, Y1) > 0.25).astype(np.uint8), np.ones((5, 5), np.uint8))
            roi = cm2[Y0:Y1, X0:X1]
            ids, cnt = np.unique(roi[cover > 0], return_counts=True)
            for i, c in zip(ids, cnt):
                if i == 0 or cp2[i][0] == f.bg:
                    continue
                _, cx, cy, cw, ch, area = cp2[i]
                if c >= 0.6 * area and max(cw, ch) <= 0.8 * f.H and cx >= X0 and cy >= Y0 and cx + cw <= X1 and cy + ch <= Y1:
                    labels[Y0:Y1, X0:X1][roi == i] = f.bg
    log(f"    글자로 확정 {len(texts)}/{len(pre)}줄" + (f", 낱글자 대입으로 고친 글자 {stats['chars_fixed']}개" if stats.get("chars_fixed") else ""))

    if LAYOUT_SNAP and texts:
        t = time.time()
        regularize_layout(texts, u, stats, blocks)
        log(f"    문서 틀 맞추기: 들여쓰기 {stats.get('indent_levels', 0)}단계로 {stats.get('indent_snapped', 0)}줄, "
            f"줄 간격 {stats.get('pitch_snapped', 0)}줄, 크기 {stats.get('size_snapped', 0)}줄 ({time.time() - t:.2f}s)")

    # 글자로 바꾸지 못한 줄의 잉크 자리: 아래 5)에서 이 자리의 조각은 사각형·타원으로 어림하지 않고
    # 원래 윤곽을 매끈한 곡선으로 따서, 줄마다 한 묶음('읽지 못한 글자')으로 둔다
    accepted = {id(el["fit"]) for el in texts}
    rej = [f for f in fits_all if id(f) not in accepted]
    rej_map = np.zeros((H, W), np.int32)
    for j, f in enumerate(rej, 1):
        mh, mw = f.mask.shape
        sl = rej_map[f.y0:f.y0 + mh, f.x0:f.x0 + mw]
        sl[f.mask[:sl.shape[0], :sl.shape[1]] & (sl == 0)] = j
        # 못 읽은 줄도 한 잉크로: 흐려진 획이 비슷한 다른 색(책상 색 등)으로 갈려 글자마다 색이 달라졌다
        lb_ = labels[f.y0:f.y0 + mh, f.x0:f.x0 + mw]
        lb_[f.mask[:lb_.shape[0], :lb_.shape[1]] & (lb_ > 0) & (lb_ != f.bg)] = f.ink_label

    # 못 읽은 글자의 색: 팔레트의 흐린 색이 아니라 그 줄의 진한 잉크색. 무채색 줄은 쪽 전체가 한 색(읽은 글자의 색)이 되게
    rej_bgr = [line_ink_color(flat, f).astype(np.float32) for f in rej]
    gray_ = lambda c: float(np.max(c) - np.min(c)) < 26
    ref_ = [np.float32(el["bgr"]) for el in texts if gray_(np.float32(el["bgr"])) and float(np.mean(el["bgr"])) < 130]
    ref_ = ref_ or [c for c in rej_bgr if gray_(c) and float(np.mean(c)) < 130]
    if ref_:
        main_ = np.median(np.stack(ref_), axis=0)
        rej_bgr = [main_ if gray_(c) and float(np.mean(c)) < 150 else c for c in rej_bgr]
    rej_bgr = [np.clip(c, 0, 255).astype(np.uint8) for c in rej_bgr]

    # 5) 남은 요소 → 도형 / 경로
    t = time.time()
    n_ = keep_dots(labels, cv2.cvtColor(flat, cv2.COLOR_BGR2GRAY), rej, max(4, int(8 * u * u)))
    if n_:
        log(f"    못 읽은 줄의 작은 점 {n_}개를 살림")
    cmap, comps = label_components(labels, len(palette), max(4, int(8 * u * u)))
    Lp = palette[:, 0].copy() if len(palette) else np.zeros(0)
    if paper_ink:
        Lp[paper_ink - 1] = -1.0  # 흰 잉크는 항상 맨 위에 그린다
    n_cl, cl_map = cv2.connectedComponents((cmap > 0).astype(np.uint8), 8)
    k3 = np.ones((3, 3), np.uint8)
    # 무엇이 무엇 위에 놓였나: 넓고 꽉 찬 색 면(남색 띠)에 둘러싸인 요소(그 위의 노란 글자)는 그 면 '위'에 그려야 한다.
    # 반대로 가는 외곽선에 둘러싸인 면(검은 테두리 안의 노란 채움)은 종전대로 외곽선 '밑'에 깐다.
    nC, solid = len(comps), {}

    def solidity(j):
        if j not in solid:
            _, jx, jy, jw, jh, ja = comps[j]
            Mj = (cmap[jy:jy + jh, jx:jx + jw] == j).astype(np.uint8)
            cn, _ = cv2.findContours(Mj, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            fl = np.zeros_like(Mj)
            cv2.drawContours(fl, cn, -1, 1, cv2.FILLED)
            solid[j] = ja / max(1, int(fl.sum()))
        return solid[j]

    parent = np.zeros(nC, np.int32)
    for i in range(1, nC):
        _, x, y, w, h, area = comps[i]
        X0, Y0, X1, Y1 = max(0, x - 1), max(0, y - 1), min(W, x + w + 1), min(H, y + h + 1)
        Mi = (cmap[Y0:Y1, X0:X1] == i).astype(np.uint8)
        ring = cmap[Y0:Y1, X0:X1][cv2.dilate(Mi, k3) > Mi]
        if len(ring):
            ids, cnt = np.unique(ring, return_counts=True)
            j = int(ids[cnt.argmax()])
            if j and cnt.max() >= 0.7 * len(ring) and comps[j][5] > 3 * area and solidity(j) >= 0.5:
                parent[i] = j
    level = np.zeros(nC, np.int32)
    for i in range(1, nC):
        j, d = parent[i], 0
        while j and d < 8:
            j, d = parent[j], d + 1
        level[i] = d
    items = []  # (cluster, lightness, area, [elements], is_primitive, level)
    glyphs = defaultdict(list)  # 읽지 못한 글자 줄 번호 → 조각들
    flat_gray = cv2.cvtColor(flat, cv2.COLOR_BGR2GRAY)
    # 옅은 회색(종이의 그늘·뒷면 비침·지운 글자 자국)의 작은 조각은 그리지 않는다: 글자 뒤에 겹쳐 남아 얼룩처럼 보였다(1051)
    pal_lab_ = to_lab(np.uint8(pal_bgr).reshape(-1, 1, 3)).reshape(-1, 3) if len(pal_bgr) else np.zeros((0, 3))
    ghost_ = [is_ghost_color(c) for c in pal_lab_]
    hand_items = []  # 빈칸 손글씨 조각들

    def line_dot(i, M, X0, Y0, X1, Y1):
        """옅은 회색 조각이지만 윤곽으로 남기는 줄(연필 필기 등)의 점·짧은 획인가(':'·'.'·'ㅣ'): 다른 잉크에 붙지 않고 홀로 있고,
        그 줄의 잉크 절반 넘게 진하다. 줄 번호를 돌려준다(1052: 연필로 쓴 '산 :'의 쌍점이 그늘로 여겨져 사라졌다)"""
        _, x, y, w, h, area = comps[i]
        if not rej:
            return 0
        near = cv2.dilate(M, np.ones((5, 5), np.uint8)) > 0
        if (cmap[Y0:Y1, X0:X1][near & (M == 0)] > 0).any():
            return 0
        d = 255.0 - float(np.percentile(flat_gray[Y0:Y1, X0:X1][M > 0], 15))
        for j, f in enumerate(rej, 1):
            if f.x0 - 0.3 * f.H <= x and x + w <= f.x0 + f.W + 0.3 * f.H and f.y0 - 0.1 * f.H <= y and y + h <= f.y0 + 1.1 * f.H \
                    and len(f.ids) >= 4 and h <= 0.9 * f.H:
                full = 255.0 - float(np.mean(line_ink_color(flat, f)))
                if d >= 0.5 * full and d >= 45:
                    return j
        return 0
    for i in range(1, len(comps)):
        beat()
        k, x, y, w, h, area = comps[i]
        p = 6
        X0, Y0, X1, Y1 = max(0, x - p), max(0, y - p), min(W, x + w + p), min(H, y + h + p)
        M = (cmap[Y0:Y1, X0:X1] == i).astype(np.uint8)
        if ghost_[k - 1] and k != paper_ink and area < (60 * u) ** 2 and (
                area < (12 * u) ** 2 or area < 0.6 * w * h):  # 네모난 옅은 칸(색칠한 칸)은 남긴다
            lone_ = line_dot(i, M, X0, Y0, X1, Y1)
            if not lone_:
                continue
        else:   # 번진 점은 옅은 색 면(베이지 등)의 색으로 묶이기도 한다 → 점은 그 줄의 잉크색으로
            lone_ = line_dot(i, M, X0, Y0, X1, Y1) if k != paper_ink and Lp[k - 1] > 55 and area < (12 * u) ** 2 else 0
        lr = labels[Y0:Y1, X0:X1]
        # 이 요소 밑으로 면이 이어진다고 볼 것들: (a) 더 진한 이웃(외곽선 등)  (b) 이 면 위에 놓인 것(level이 더 높은 요소)
        over = (lr > 0) & (np.concatenate([[1e9], Lp])[lr] < Lp[k - 1] - 8) & (lr != paper_ink) if level[i] == 0 else np.zeros_like(M, bool)
        over |= level[cmap[Y0:Y1, X0:X1]] > level[i]
        if k != paper_ink and over.any():  # 구멍을 메우고 1px 겹친다
            cn, _ = cv2.findContours(M, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            filled = np.zeros_like(M)
            cv2.drawContours(filled, cn, -1, 1, cv2.FILLED)
            hn, hcc, hst, _ = cv2.connectedComponentsWithStats(filled & (1 - M), 4)
            for j in range(1, hn):
                hm = hcc == j
                if over[hm].mean() > 0.85:
                    M[hm] = 1
            M |= cv2.dilate(M, np.ones((5, 5), np.uint8)) & over.astype(np.uint8)
        gl = 0
        if hand_map[Y0:Y1, X0:X1][M > 0].mean() >= 0.6 if area else False:
            gl = -1
        elif lone_:
            gl = lone_
        elif rej:
            rv = rej_map[Y0:Y1, X0:X1][M > 0]
            rv = rv[rv > 0]
            if len(rv) >= 0.6 * area:
                gl = int(np.bincount(rv).argmax())
                # 줄 높이보다 훨씬 큰 조각은 글자가 아니다(교과서 예시: '겨울' 줄 후보가 옆 지구의 파란 칠을 품어
                # 읽지 못한 글자 층(맨 위)에 그려져 지구의 검은 테두리·축을 덮었다)
                # 또 글자 획은 가늘다: 조각 안에 들어가는 가장 큰 원의 반지름이 줄 높이의 20%를 넘으면 칠한 면이다
                # (굵은 제목 글자도 10% 남짓)
                # (지구 자체가 글자 줄 후보로 잡힌 경우 — 줄 높이가 지구 크기라 위 조건으로는 못 거른다)
                #  두께는 번진 가장자리를 걷어 낸 마스크로 잰다(작은 글자 '물'·'를'이 번져 뭉친 채로 재면 면으로 잘못 봤다)
                Hl = rej[gl - 1].H
                if max(w, h) > 1.8 * Hl and min(w, h) > 1.3 * Hl:
                    gl = 0
                elif min(w, h) > 6 * u:
                    Mc = _glyph_core(M, flat_gray[Y0:Y1, X0:X1])
                    if float(cv2.distanceTransform(Mc, cv2.DIST_L2, 3).max()) > max(3 * u, 0.2 * Hl):
                        gl = 0
            if not gl and stats.get("refocus") and pal_lab_[k - 1][0] < 70 and math.hypot(*pal_lab_[k - 1][1:]) < 14:
                # 초점이 흐린 줄에서 뭉친 글자('물'·'를'이 한 덩어리)는 도형이 아니다: 못 읽은 긴 줄 안에 들어가면 그 줄의 획으로 남긴다
                for j_, f_ in enumerate(rej, 1):
                    if len(f_.ids) >= 8 and f_.x0 - 2 <= x and x + w <= f_.x0 + f_.W + 2 and f_.y0 - 3 <= y and y + h <= f_.y0 + f_.H + 3 and w <= 2.5 * f_.H:
                        gl = j_
                        break
        els = None if gl else fit_primitive(M, u)
        prim = els is not None
        if not prim:
            thin_ = min(w, h) < 4 * u or float(cv2.distanceTransform(M, cv2.DIST_L2, 3).max()) < 5 * u
            free_ = None
            if gl > 0:
                free_ = (cmap[Y0:Y1, X0:X1] == 0) | (rej_map[Y0:Y1, X0:X1] == gl)
            subs = trace_gray(M, flat_gray[Y0:Y1, X0:X1], free=free_) if thin_ and not over.any() else None
            if subs is None:
                subs = trace_mask(_glyph_core(M, flat_gray[Y0:Y1, X0:X1]) if gl > 0 else M)
            els = [dict(type="path", subpaths=subs)] if subs else []
        els = [dict(shift_el(e, X0, Y0), bgr=rej_bgr[gl - 1] if gl > 0 else pal_bgr[k - 1]) for e in els]
        if els and gl == -1:
            hand_items.append([0, float(Lp[k - 1]), int(area), els, False, int(level[i])])
        elif els and gl:
            glyphs[gl].append([0, float(Lp[k - 1]), int(area), els, False, int(level[i])])
        elif els:
            cl = int(cl_map[y, x + int(np.argmax(cmap[y, x:x + w] == i))])
            items.append([cl, float(Lp[k - 1]), int(area), els, prim, int(level[i])])
    by_cluster = defaultdict(list)
    for it in items:
        by_cluster[it[0]].append(it)
    shapes, groups_src, singles = [], [], []
    for cl, its in by_cluster.items():
        if len(its) == 1 and its[0][4]:
            singles.append((cl, its))
        else:
            groups_src.append((cl, its))
    # 일러스트 바로 옆의 외곽선 도형(지구의 검은 테두리 원+축)은 도형 층(일러스트 밑)에 두면 파란 칠에 가려진다
    # → 그 일러스트 묶음에 넣어 칠 위에 그린다(칠과 테두리 사이에 1px 틈이 있어 덩어리가 갈라진 경우)
    near_g = None
    if groups_src and singles:
        rr_ = int(round(6 * u)) * 2 + 1
        near_g = cv2.dilate(np.isin(cl_map, [cl for cl, _ in groups_src]).astype(np.uint8),
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (rr_, rr_)))
    for cl, its in singles:
        if near_g is not None and any(e.get("stroke") is not None for e in its[0][3]) and near_g[cl_map == cl].any():
            groups_src.append((cl, its))
        else:
            shapes += its[0][3]
    # 가까이 있는 조각들은 한 일러스트로 묶는다
    illus = []
    if groups_src:
        gm = np.isin(cl_map, [cl for cl, _ in groups_src]).astype(np.uint8)
        r = int(round(12 * u))
        gm = cv2.dilate(gm, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
        _, gcc = cv2.connectedComponents(gm, 8)
        merged = defaultdict(list)
        for cl, its in groups_src:
            yy, xx = np.nonzero(cl_map == cl)
            merged[int(gcc[yy[0], xx[0]])] += its
        for gi, (_, its) in enumerate(sorted(merged.items(), key=lambda kv: min(e_y(i[3][0]) for i in kv[1])), 1):
            its.sort(key=lambda it: (it[5], -it[1], -it[2]))  # 바탕 면 먼저. 같은 층에서는 밝은 면 먼저, 진한 외곽선이 위로
            illus.append(dict(type="group", id=f"illust-{gi}", items=[e for it in its for e in it[3]]))
    cl_map = gcc = cm2 = rej_map = near_g = gm = sl = lb_ = roi = None      # 다 쓴 쪽 크기 번호표(장마다 19MB)와 그 조각
    unread = []
    # 윤곽으로 남긴 글(필기 등)의 색: 색 나누기에서는 줄마다 '검정'과 '회색' 가운데 가까운 쪽으로 갈려, 같은 연필로 쓴 줄이
    # 어떤 줄은 까맣고 어떤 줄은 옅었다(1052) → 줄마다 실제 잉크색을 재고, 비슷한 것끼리는 가운데값 하나로 맞춘다
    lj = [j for j in glyphs if math.hypot(*(to_lab(np.uint8(pal_bgr[rej[j - 1].ink_label - 1])[None, None])[0, 0][1:] - WHITE[1:])) < 18]
    if lj:
        lc = np.array([to_lab(np.uint8(rej_bgr[j - 1])[None, None])[0, 0] for j in lj], np.float32)
        wt_ = np.array([rej[j - 1].mask.sum() for j in lj], np.float32)
        left_ = np.ones(len(lj), bool)
        while left_.any():
            o_ = np.nonzero(left_)[0][np.argsort(lc[left_][:, 0])]
            md = lc[o_[np.searchsorted(np.cumsum(wt_[o_]), wt_[o_].sum() / 2)]]
            grp_ = left_ & (np.linalg.norm(lc - md, axis=1) < 24)
            left_ &= ~grp_
            c_ = np.array([np.median(lc[grp_][:, a_]) for a_ in range(3)], np.float32)
            col_ = np.uint8([0, 0, 0]) if c_[0] < 60 and math.hypot(c_[1] - WHITE[1], c_[2] - WHITE[2]) < 10 else lab_to_bgr(c_)
            for i_ in np.nonzero(grp_)[0]:
                for it in glyphs[lj[i_]]:
                    for e in it[3]:
                        if "bgr" in e and np.ptp(np.asarray(e["bgr"], int)) < 40 and int(np.asarray(e["bgr"], int).sum()) < 560:
                            e["bgr"] = col_
    for j in sorted(glyphs, key=lambda j: (rej[j - 1].y0, rej[j - 1].x0)):
        its = sorted(glyphs[j], key=lambda it: (it[5], -it[1], -it[2]))
        f = rej[j - 1]
        unread.append(dict(type="group", items=[e for it in its for e in it[3]], ocr=f.text,
                           box=[int(f.x0), int(f.y0), int(f.x0 + f.W), int(f.y0 + f.H)], blk=getattr(f, "blk", None),
                           size=float(f.H)))
    hand = []
    if hand_items:  # 가까운 조각끼리(같은 빈칸) 한 묶음으로
        boxes = []
        for it in hand_items:
            b = [1e9, 1e9, -1e9, -1e9]
            for e in it[3]:
                bb = el_bbox(e, W, H, 0)
                b = [min(b[0], bb[0]), min(b[1], bb[1]), max(b[2], bb[2]), max(b[3], bb[3])]
            boxes.append(b)
        order_ = sorted(range(len(hand_items)), key=lambda i: (boxes[i][1], boxes[i][0]))
        grp = []
        for i in order_:
            b = boxes[i]
            for g in grp:
                gb = g["box"]
                if b[0] <= gb[2] + 25 * u and b[2] >= gb[0] - 25 * u and b[1] <= gb[3] + 6 * u and b[3] >= gb[1] - 6 * u:
                    g["its"].append(hand_items[i]); g["box"] = [min(gb[0], b[0]), min(gb[1], b[1]), max(gb[2], b[2]), max(gb[3], b[3])]
                    break
            else:
                grp.append(dict(its=[hand_items[i]], box=list(b)))
        for g in grp:
            hand.append(dict(type="group", items=[e for it in g["its"] for e in it[3]], box=[int(v) for v in g["box"]]))
    # 선 찾기에서 나온 상자·진한 선은 '도형' 층으로(옅은 선·모눈 층에는 옅은 선만)
    # 표의 선들(진한 선·옅은 괘선 모두)은 표 하나의 묶음으로 뺀다
    tbl_items = defaultdict(list)
    for ti, T_ in enumerate(tables):
        for k_ in T_["parts"]:
            rules[k_]["_tbl"] = ti
    rules = [e for e in rules if not e.get("_in_cell")]
    def tsnap(its):
        """표 선들의 끝을 만나는 선에 맞춘다: 세로선이 맨 위·아래 가로선보다 몇 px 삐져나오거나 모자라지 않게
        (사용자: "1쪽 표 자세히 보면 삐져나감"). 선 자리는 그대로 둔다(접힌 종이의 표는 선마다 몇 px씩 다르다)."""
        tl_ = max(4.0, 5.0 * u)
        hs_, vs_ = [], []   # 가로 (x0, x1, y) / 세로 (y0, y1, x)
        for e in its:
            if e["type"] == "line" and abs(e["y1"] - e["y2"]) < 1.5:
                hs_.append((min(e["x1"], e["x2"]), max(e["x1"], e["x2"]), 0.5 * (e["y1"] + e["y2"])))
            elif e["type"] == "line" and abs(e["x1"] - e["x2"]) < 1.5:
                vs_.append((min(e["y1"], e["y2"]), max(e["y1"], e["y2"]), 0.5 * (e["x1"] + e["x2"])))
            elif e["type"] == "rect":
                x, y, w, h = e["x"], e["y"], e["w"], e["h"]
                hs_ += [(x, x + w, y), (x, x + w, y + h)]
                vs_ += [(y, y + h, x), (y, y + h, x + w)]

        def end_y(x, y):   # 세로선 끝 (x, y) 가까이를 지나는 가로 요소의 y
            c = [h_[2] for h_ in hs_ if h_[0] - tl_ <= x <= h_[1] + tl_ and abs(h_[2] - y) <= tl_]
            return round(float(min(c, key=lambda v: abs(v - y))), 2) if c else y

        def end_x(x, y):
            c = [v_[2] for v_ in vs_ if v_[0] - tl_ <= y <= v_[1] + tl_ and abs(v_[2] - x) <= tl_]
            return round(float(min(c, key=lambda v: abs(v - x))), 2) if c else x
        out_ = []
        for e in its:
            e = dict(e)
            if e["type"] == "line" and abs(e["x1"] - e["x2"]) < 1.5:
                x = 0.5 * (e["x1"] + e["x2"])
                e.update(y1=end_y(x, e["y1"]), y2=end_y(x, e["y2"]))
            elif e["type"] == "line" and abs(e["y1"] - e["y2"]) < 1.5:
                y = 0.5 * (e["y1"] + e["y2"])
                e.update(x1=end_x(e["x1"], y), x2=end_x(e["x2"], y))
            out_.append(e)
        return out_
    for e in rules:
        if "_tbl" in e:
            tbl_items[e["_tbl"]].append({k_: v_ for k_, v_ in e.items() if k_ not in ("rule", "shape", "_tbl", "_fk")})
    for ti in list(tbl_items):
        tbl_items[ti] = table_lines(tbl_items[ti], tables[ti]["rows"], tables[ti]["cols"], u, flat)
    k_ = [i for i, e in enumerate(rules) if "_tbl" not in e]   # 표가 아닌 상자·선도 만나는 자리에서 끝나게
    for i, e in zip(k_, tsnap([rules[i] for i in k_])):
        rules[i] = e
    shapes = [{k_: v_ for k_, v_ in e.items() if k_ not in ("rule", "shape")} for e in rules
              if e.get("shape") and "_tbl" not in e] + shapes
    rules = [e for e in rules if not e.get("shape") and "_tbl" not in e]
    shapes = merge_dashes(shapes)
    shapes.sort(key=lambda e: -e_light(e) if e_light(e) < 254 else 1)
    for ti, its in sorted(tbl_items.items()):
        T_ = tables[ti]
        shapes.append(dict(type="group", items=its, _table=ti, table=dict(rows=T_["rows"], cols=T_["cols"], cells=T_["cells"])))
    if qrs:
        flat = flat_qr
        for q_ in qrs:
            shapes.append(dict(type="path", bgr=np.uint8([0, 0, 0]),
                               subpaths=[[sp[0]] + [("L", v) for v in sp[1:]] for sp in _qr.subpaths(q_)]))
    try:
        import fills
        n_ = fills.complete(shapes, illus, tables, flat, u, bool(stats.get("text_black_snapped")), sys.modules[__name__])
        stats["fills"] = n_
        if any(n_.values()):
            log(f"    채우기: 테두리를 새로 그린 도형 {n_['outline']}개, 둘레를 정리한 도형 {n_['tidy']}개, 속을 채운 도형 {n_['fill']}개, 표의 색칸 {n_['cells']}줄")
    except Exception as e:
        log(f"    ! 채우기 판단 실패({type(e).__name__}: {str(e)[:80]})")
    try:
        import drawing
        n_ = drawing.tidy([shapes, illus], flat, u, sys.modules[__name__])
        if n_:
            log(f"    번진 윤곽으로 남은 획 {n_}개를 깨끗한 선으로")
    except Exception as e:
        log(f"    ! 획 정리 실패({type(e).__name__}: {str(e)[:80]})")
    for e_ in heads:   # 화살표 하나 = 선 + 화살촉(양끝이면 둘). 한 묶음이라 함께 눌리고 움직인다
        for L_ in (shapes, rules):
            k_ = next((i for i, s_ in enumerate(L_) if s_.get("_arrow") == e_["_arrow"]), None)
            if k_ is not None:
                e_["items"].insert(0, {a: b for a, b in L_.pop(k_).items() if a not in ("rule", "shape", "_arrow", "_fk")})
                break
        e_.pop("_arrow")
    illus += heads
    try:
        import ranked
        ranked.number_faces([n_ for n_ in nums if not n_.get("disk")], texts, sys.modules[__name__])
    except Exception as e:
        log(f"    ! 번호 글꼴 맞추기 실패({type(e).__name__}: {str(e)[:80]})")
    for n_ in nums:   # 번호는 바로 오른쪽 줄과 같은 글상자
        cy_ = n_["y"] - 0.35 * n_["size"]
        near = [el for el in texts if el.get("fit") is not None and el["fit"].y0 - 4 <= cy_ <= el["fit"].y0 + el["fit"].H + 4
                and 0 < el["fit"].x0 - n_["x"] < 4 * n_["size"]]
        n_["blk"] = min(near, key=lambda el: el["fit"].x0).get("blk") if near else None
        texts.append(n_)
    if figs or nums:
        illus += figs
        flat = np.where(fig_at[..., None], fig_src, flat)
    try:
        n_ = fills.regions(shapes, illus, rules, tables, flat, u, sys.modules[__name__])
        if n_:
            log(f"    선으로 둘러싸인 옅은 칠 {n_}곳을 채움")
    except Exception as e:
        log(f"    ! 옅은 칠 채우기 실패({type(e).__name__}: {str(e)[:80]})")
    try:
        n_ = fills.faint_lines(shapes, illus, unread, rules, texts, flat, u, sys.modules[__name__])
        if n_:
            log(f"    그림 속 옅은 무늬를 선 {n_}개로 다시 그림")
    except Exception as e:
        log(f"    ! 옅은 무늬 그리기 실패({type(e).__name__}: {str(e)[:80]})")
    try:
        n_ = fills.alike(shapes, illus, unread, texts, flat, u, sys.modules[__name__])
        if n_:
            log(f"    되풀이된 같은 모양 {n_}개의 크기를 맞춤")
        n_ = fills.ovals(shapes, illus, u)
        if n_:
            log(f"    눌린 원을 동그랗게, 비슷한 원·타원끼리 같은 크기로: {n_}개")
    except Exception as e:
        log(f"    ! 같은 모양 맞추기 실패({type(e).__name__}: {str(e)[:80]})")
    try:
        import linetone
        n_ = linetone.underlines(texts, rules + shapes + illus + unread, flat, u, sys.modules[__name__])
        if n_:
            shapes += n_
            log(f"    글자에 붙은 밑줄 {len(n_)}개를 되살림")
    except Exception as e:
        log(f"    ! 밑줄 찾기 실패({type(e).__name__}: {str(e)[:80]})")
    try:
        n_ = ranked.kin(texts, shapes + illus, u)
        if any(n_):
            log(f"    같은 급끼리 맞춤: 제목 {n_[0]}개, 빠진 도 기호 {n_[1]}개, 막대 모서리 {n_[2]}개")
    except Exception as e:
        log(f"    ! 같은 급 맞추기 실패({type(e).__name__}: {str(e)[:80]})")
    try:
        fl_ = [q for e in shapes + illus for q in (e["items"] if e["type"] == "group" else [e])]
        n_ = (ranked.minus(texts), ranked.leads(texts), ranked.lost_marks(texts, unread, W, H), ranked.heavier(texts, fl_, stats.get("_bold") or ()))
        if any(n_):
            log(f"    같은 구실로 고침: 빼기표 {n_[0]}개, 줄에 붙은 문항 번호 {n_[1]}개, 못 읽은 선지 번호 {n_[2]}개, 굵은 숫자 {n_[3]}개")
    except Exception as e:
        log(f"    ! 빼기표·번호 고치기 실패({type(e).__name__}: {str(e)[:120]})")
    try:
        n_ = ranked.close(texts, [unread, shapes, illus], W, H, sys.modules[__name__])
        if any(n_):
            log(f"    짝 없는 괄호 {n_[0]}개를 닫고 빠진 마침표 {n_[1]}개를 채움")
    except Exception as e:
        log(f"    ! 괄호·마침표 마무리 실패({type(e).__name__}: {str(e)[:80]})")
    images = []
    for i, (x, y, w, h) in enumerate(photos, 1):
        images.append(dict(type="image", id=f"photo-{i}", x=x, y=y, bgr=scanned(flat[y:y + h, x:x + w].copy(), x, y),
                           alpha=(photo_mask[y:y + h, x:x + w] * 255).astype(np.uint8)))
    for q_, to_ in zip(pics, pictures.sizes(pics, u) if pics else []):
        x, y, im_ = pictures.flat(pic_src, q_, u, to_)
        h, w = im_.shape[:2]
        images.append(dict(type="image", id=f"photo-{len(images) + 1}", x=x, y=y, bgr=im_,
                           alpha=(pictures.oval(w, h) * 255).astype(np.uint8) if q_[4] else np.full((h, w), 255, np.uint8)))
    T["shapes"] = time.time() - t
    kinds = defaultdict(int)
    for e in shapes:
        kinds[e["type"] + ("(선)" if e.get("stroke") is not None and e["type"] != "line" else "")] += 1
    if rules:
        kinds["옅은 선"] = len(rules)
    progress(0.92, "도형·그림")
    log(f"[5] 기본 도형 {dict(kinds)} / 일러스트 묶음 {len(illus)}개(경로 {sum(len(g['items']) for g in illus)}개) / 이미지 {len(images)}개")

    try:
        n_ = fills.tone(shapes + illus, texts, flat, u, sys.modules[__name__])
        if n_:
            log(f"    까맣게 눌린 넓은 칠 {n_}개를 제 색으로")
        for x, y, w, h in fills.give_up(shapes, illus, unread, texts, flat, u, sys.modules[__name__], raw):
            images.append(dict(type="image", id=f"photo-{len(images) + 1}", x=x, y=y, bgr=scanned(flat[y:y + h, x:x + w].copy(), x, y), alpha=np.full((h, w), 255, np.uint8)))
            log(f"    도형으로 되살리지 못한 그림 {w}×{h}을 사진으로")
        n_ = fills.untangle(unread, shapes, rules, flat, u)
        if n_:
            log(f"    못 읽은 글에 딸려 간 긴 줄 {n_}개를 떼어 제 색으로")
        hold_ = [e for e in unread if any(b["fill"] is not None and badge.inside(b, e["box"]) for b in pills)]    # 칠한 이름표 속 글은 스캔 조각을 얹지 않는다
        unread[:] = [e for e in unread if not any(e is q for q in hold_)]
        n_ = fills.blurry(unread, texts, raw, u, sys.modules[__name__], (shapes, illus), [edit.bbox(g_, W, H) for g_ in illus if g_["type"] == "group" and len(g_["items"]) >= 4])
        unread += hold_
        for x, y, w, h in n_:
            images.append(dict(type="image", id=f"photo-{len(images) + 1}", x=x, y=y, bgr=raw[y:y + h, x:x + w].copy(), alpha=np.full((h, w), 255, np.uint8), _blur=True))
        if n_:
            log(f"    초점이 나가 못 읽은 줄 {len(n_)}개는 스캔 그대로")
    except Exception as e:
        log(f"    ! 칠 색·사진 되돌리기 실패({type(e).__name__}: {str(e)[:80]})")
    n_ = true_ink(shapes + illus + unread, flat, u, bool(stats.get("text_black_snapped")))
    if n_:
        log(f"    색이 잘못 든 검은 조각 {n_}개를 제 색으로")
    try:
        import drawing
        import tangent
        a_, b_ = tangent.under(illus, unread, W, H), tangent.join(illus, gray_full, u, drawing.band)
        if a_ or b_:
            log(f"    그래프: 축에 스치는 곡선 {b_}개를 이음, 선을 덮은 옅은 칠 {a_}개를 밑으로")
    except Exception as e:
        log(f"    ! 그래프 곡선 잇기 실패({type(e).__name__}: {str(e)[:120]})")
    font_ = getattr(MATH_BACKEND, "font", None)
    light_ = False
    try:   # 쪽 전체가 한 수식 글꼴을 쓴다. 글 속에서 새로 만드는 식도 그 글꼴로(1063까지는 언제나 STIX여서 x, y가 섞였다)
        import variables
        light_ = "latinmodern" in str(maths[0].get("font", "")).lower() if maths else variables.rounded(texts, faces or [], gray_full)
        if light_ and font_:
            import math_ocr
            font_ = math_ocr.light_font(font_) or font_
    except Exception as e:
        log(f"    ! 수식 글꼴 고르기 실패({type(e).__name__}: {str(e)[:80]})")
    try:
        import leftovers
        me_, pools_ = sys.modules[__name__], (shapes, unread, illus)
        a_, b_ = leftovers.frames(shapes, unread, gray_full, u, W, H, texts)
        if a_ or b_:
            log(f"    어긋난 네모 {a_}개를 스캔의 선 위로, 글에 딸려 간 변 {b_}토막을 뗌")
        n_ = leftovers.dashed(pools_, gray_full, u, W, H)
        if n_:
            log(f"    조각난 점선 상자 {n_}개를 네모 하나로")
        if font_ and maths:                                # 수식이 있는 쪽(시험지)에서만: 표의 화살표·⋯·낱글자 변수
            if LINE_READER is not None:
                n_ = leftovers.labels(maths, texts, unread, pools_, gray_full, u, W, H, LINE_READER.read, me_) + leftovers.limits(maths, texts, unread, pools_, gray_full, u, W, H, font_, LINE_READER.read, me_)
                if n_:
                    log(f"    획으로 남은 이름표·극한: {' '.join(n_)[:80]}")
            a_, b_ = leftovers.equals(maths, texts, images, pools_, gray_full, u, W, H, font_, me_), leftovers.origin(maths, texts, shapes, illus, gray_full, faces or [], u, W, H, font_, me_)
            if a_ or b_:
                log(f"    '=' {a_}개, 원점 O {b_}개를 되살림")
            n_ = [len(leftovers.arrows(maths, texts, pools_, gray_full, u, W, H, font_, me_)), leftovers.dots(maths, texts, pools_, gray_full, u, W, H, font_, me_),
                  len(leftovers.letters(maths, texts, unread, faces or [], gray_full, u, W, H, font_, me_)), leftovers.minus(maths, texts, shapes, u, W, H, font_, me_)]
            if any(n_):
                log(f"    기호로 되살림: 화살표 {n_[0]}, ⋯ {n_[1]}, 변수 {n_[2]}, − {n_[3]}")
    except Exception as e:
        log(f"    ! 남은 조각 되살리기 실패({type(e).__name__}: {str(e)[:120]})")
    try:
        import linetone
        n_ = linetone.fix([shapes, illus, rules], texts, flat, stats.get("blur", 1.0), u, sys.modules[__name__])
        if n_:
            log(f"    옅게 인쇄된 선 {n_}개의 진하기를 스캔대로")
    except Exception as e:
        log(f"    ! 선 진하기 재기 실패({type(e).__name__}: {str(e)[:80]})")
    try:
        n_ = ranked.faded(texts, raw, u, W, H)
        if n_:
            log(f"    흐려서 옅게 잡힌 글 {n_}줄을 나란한 줄과 같은 색으로")
    except Exception as e:
        log(f"    ! 글 색 맞추기 실패({type(e).__name__}: {str(e)[:80]})")
    try:
        import leftovers
        import onebox
        if LINE_READER is not None:
            n_ = leftovers.again(texts, unread, faces or [], gray_full, u, W, H, LINE_READER.read)
            if n_:
                log(f"    획으로 남은 글을 다시 읽음: {', '.join(n_)[:80]}")
        leftovers.bogi(texts)
        n_ = leftovers.rings(texts, gray_full) + leftovers.chemistry(maths, texts, gray_full, W, H, faces or [])
        if n_:
            log(f"    모양으로 고친 기호·화학식: {', '.join(n_)[:120]}")
    except Exception as e:
        log(f"    ! 남은 글 다시 읽기 실패({type(e).__name__}: {str(e)[:120]})")
    # 마지막 읽기·글꼴·굵기는 또렷하게 고치기 전의 스캔으로 잰다: 고친 그림은 획이 굵어져 보통 글이 굵게, 회색 제목이 얇게 나왔다
    gray_late = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)
    inkmap_, LineFit.inkmap = LineFit.inkmap, None         # 쪽의 검정에 맞춘 보정도 끈다(획이 굵어진다)
    for at_ in (pic_at, fig_at):                           # 사진·겹친 도형은 비운 채로
        if at_ is not None:
            gray_late[at_] = gray_full[at_]
    m_ = int(0.03 * W)
    rim_ = np.ones(gray_late.shape, bool)
    rim_[m_:H - m_, m_:W - m_] = False
    gray_late[rim_ & (gray_full >= 254)] = 255             # 쪽 끝에서 지운 다른 종이
    progress(0.93, "조각 모으기")
    try:
        import rejoin
        if LINE_READER is not None:
            t = time.time()
            n_ = rejoin.run(texts, maths, images, [shapes, unread, illus], gray_late, u, W, H, LINE_READER.read, sys.modules[__name__])
            for q_ in n_:
                log(f"    조각난 줄 다시 읽기: {q_}")
            log(f"    조각난 줄 {len(n_)}개 ({time.time() - t:.1f}s)")
    except Exception as e:
        log(f"    ! 조각난 줄 다시 읽기 실패({type(e).__name__}: {str(e)[:120]})")
    progress(0.94, "빠진 글")
    try:
        import sweep
        if LINE_READER is not None:
            t = time.time()
            n_ = sweep.relabel(texts, maths, [shapes, unread, illus, hand], gray_late, W, H, LINE_READER.read)
            if n_:
                log(f"    이름표를 스캔에서 다시 읽음: {', '.join(n_)[:160]}")
            n_ = sweep.run(texts, maths, images, [shapes, unread, illus, hand], gray_late, u, W, H, font_, LINE_READER.read, faces or [], sys.modules[__name__])
            log(f"    빠진 글 훑기: {', '.join(map(str, n_))[:160] or '없음'} ({time.time() - t:.1f}s)")
            import bands
            n_ = bands.run(texts, (shapes, unread, illus), gray_late, W, H, LINE_READER.read, sys.modules[__name__])
            if n_:
                log(f"    어두운 띠의 글을 다시 읽음: {', '.join(n_)[:120]}")
    except Exception as e:
        log(f"    ! 빠진 글 훑기 실패({type(e).__name__}: {str(e)[:120]})")
    progress(0.96, "마지막 대조")
    try:
        import proof
        if LINE_READER is not None:
            t = time.time()
            n_ = proof.run(texts, maths, gray_late, W, H, LINE_READER.read, sys.modules[__name__])
            log(f"    마지막 대조: {', '.join(n_)[:160] or '고칠 것 없음'} ({time.time() - t:.1f}s)")
    except Exception as e:
        log(f"    ! 마지막 대조 실패({type(e).__name__}: {str(e)[:120]})")
    progress(0.97, "글꼴 판정")
    try:
        import emphasis
        import facefix
        t = time.time()
        cut_ = emphasis.cut(texts, gray_late)
        facefix.WALL[:] = [edit.bbox(m_, W, H) for m_ in list(maths) + list(texts)]
        n_ = facefix.run(texts, faces or [], gray_late, sys.modules[__name__])
        cut_ = emphasis.join(texts, cut_)
        if cut_:
            log(f"    한 줄에 섞인 두 글꼴을 나눔: {', '.join(cut_)[:120]}")
        log(f"    글꼴 마지막 판정: {len(n_)}곳 바꿈 ({time.time() - t:.1f}s)")
    except Exception as e:
        log(f"    ! 글꼴 마지막 판정 실패({type(e).__name__}: {str(e)[:120]})")
    for el in texts:
        el.pop("first", None)
    progress(0.985, "저장")
    try:
        import onebox
        import bands
        n_ = bands.badges(texts, [shapes, unread, illus, hand], gray_late, u, W, H, LINE_READER.read, sys.modules[__name__]) if LINE_READER is not None else None
        if n_:
            log(f"    어두운 칸 속의 흰 글자: {', '.join(n_)[:80]}")
        n_ = bands.alike(texts, gray_late, u, W, H, sys.modules[__name__])
        if n_:
            log(f"    나란한 칸의 글자를 한 벌로: {', '.join(n_)[:80]}")
        n_ = bands.even(texts, gray_late)
        if n_:
            log(f"    한 띠에 나란한 글 {n_}개를 한 크기로")
        n_ = onebox.dots(texts, gray_late)
        if n_:
            log(f"    낱말 끝에 남은 마침표·쌍점을 채움: {', '.join(n_)[:120]}")
        n_ = onebox.colons(texts, gray_late)
        if n_:
            log(f"    마침표로 읽은 쌍점: {', '.join(n_)[:120]}")
        n_ = onebox.glue(texts, gray_late)
        if n_:
            log(f"    둘로 갈린 낱말을 붙임: {', '.join(n_)[:120]}")
        n_ = onebox.spaces(texts, gray_late)
        if n_:
            log(f"    붙여 읽은 띄어쓰기: {', '.join(n_)[:120]}")
        n_ = onebox.sizes(texts, gray_late, None, [edit.bbox(m_, W, H) for m_ in maths])
        if n_:
            log(f"    글상자 안의 글 {n_}개를 본문 크기로")
        n_ = onebox.ghosts(texts, (shapes, illus, unread), W, H)
        if n_:
            log(f"    글자에 겹쳐 남은 조각 {n_}개를 지움")
        n_ = onebox.ticks(texts, gray_late)
        if n_:
            log(f"    눈금 숫자 {n_}개를 한 크기로")
        n_ = onebox.numbers(texts)
        if n_:
            log(f"    문항 번호 {n_}개를 그 문항의 글 크기로")
        n_ = onebox.points(texts, gray_late)
        if n_:
            log(f"    배점 {n_}개의 크기를 하나로")
        n_ = onebox.twice(texts, maths, W, H)
        if n_:
            log(f"    식과 겹쳐 두 번 놓인 글을 지움: {', '.join(n_)[:80]}")
        n_ = onebox.natural(texts, gray_late, sys.modules[__name__])
        if n_:
            log(f"    낱말 사이가 벌어진 제목 {n_}개의 글자 크기를 바로잡음")
        n_ = onebox.edges(texts)
        if n_:
            log(f"    왼쪽 끝이 들쭉날쭉한 {n_}줄을 나란히")
        import emphasis
        n_ = emphasis.thin(texts, faces or [], gray_late)
        if n_:
            log(f"    굵은 토막에 딸려 온 보통 낱말을 뗌: {', '.join(n_)[:80]}")
        n_ = emphasis.pale(texts, gray_late, W, H)
        if n_:
            log(f"    회색으로 인쇄된 글: {', '.join(t_[:14] for t_ in n_)[:120]}")
        n_, k_ = emphasis.bold(texts, faces or [], gray_late), emphasis.strike(texts, gray_late, u)
        if n_ or k_:
            log(f"    줄 안의 강조: 굵게 {', '.join(n_)[:100] or '없음'} · 취소선 {', '.join(k_)[:60] or '없음'}")
    except Exception as e:
        log(f"    ! 글상자 크기 맞추기 실패({type(e).__name__}: {str(e)[:120]})")
    try:
        import tails
        if LINE_READER is not None:
            n_ = tails.rest(texts, (unread, shapes, illus), gray_late, u, W, H, LINE_READER.read)
            for t_ in n_:
                log(f"    떨어진 뒷토막을 이음: {t_[:60]}")
            n_ = tails.respace(texts, gray_late, u, LINE_READER.read)
            if n_:
                log(f"    띄어쓰기 {n_}줄을 바로잡음")
            n_ = tails.jamo(texts, (unread, shapes, illus), gray_late, W, H)
            if n_:
                log(f"    보기 번호 뒤의 점: {' '.join(n_)}")
            n_ = tails.josa(texts, maths, unread, gray_late, u, W, H, LINE_READER.read, (shapes, illus))
            if n_:
                log(f"    식 뒤에 남은 말을 읽음: {' '.join(n_)}")
        n_ = tails.arrows(texts, gray_late, W, H)
        if n_:
            log(f"    촉 없는 화살표를 줄표로: {' · '.join(n_)[:200]}")
        n_ = tails.stubs(shapes, gray_late, u, W, H, sys.modules[__name__])
        if n_:
            log(f"    끝만 남은 옅은 획 {n_}개를 되살림")
    except Exception as e:
        log(f"    ! 뒷토막 잇기 실패({type(e).__name__}: {str(e)[:120]})")
    try:
        import slips
        n_ = slips.run(texts, maths, font_, sys.modules[__name__])
        if n_:
            log(f"    흔한 잘못 읽기를 고침: {' · '.join(n_)[:200]}")
        n_ = slips.numbers(texts), slips.level(texts)
        if any(n_):
            log(f"    문항 번호 {n_[0]}개의 글꼴과 {n_[1]}토막의 크기를 쪽의 것으로")
    except Exception as e:
        log(f"    ! 잘못 읽기 고치기 실패({type(e).__name__}: {str(e)[:120]})")
    try:
        import variables
        if font_:
            n_ = variables.numbers(texts, faces or [], gray_late, light_)
            if n_:
                log(f"    보기·표의 수 {n_}개를 수식 글꼴로")
            n_ = variables.case(texts, faces or [], gray_late)
            if n_:
                log(f"    홀로 선 글자의 큰·작은 글자: {' '.join(n_)}")
            n_ = tails.period(maths, texts, W, H, font_, sys.modules[__name__])
            if n_:
                log(f"    식 끝에 잘못 붙은 마침표 {n_}개를 뗌")
            n_ = variables.slant(texts, maths, faces or [], gray_late, font_, sys.modules[__name__], light_)
            if n_:
                log(f"    글 속의 식 {len(n_)}개를 LaTeX로: {' '.join(n_)[:80]}")
        n_ = tails.clear(texts, maths, shapes, gray_late, u, W, H)
        if any(n_):
            log(f"    식과 겹친 말 {n_[0]}개를 식 뒤로, 두 번 그린 괄호 획 {n_[1]}개를 지움")
    except Exception as e:
        log(f"    ! 변수 글꼴 실패({type(e).__name__}: {str(e)[:120]})")
    LineFit.inkmap = inkmap_
    try:
        import ruling
        n_ = ruling.crumbs([e["table"] for z_ in (shapes, rules) for e in z_ if isinstance(e.get("table"), dict)], (shapes, illus, unread), W, H, u)
        if n_:
            log(f"    표의 선 위에 겹쳐 남은 토막 {n_}개를 지움")
    except Exception as e:
        log(f"    ! 표의 선 정리 실패({type(e).__name__}: {str(e)[:120]})")
    try:
        import dashes
        for q_ in dashes.frames([shapes, illus, unread, rules], raw, u):
            log(f"    점선으로 두른 칸 {q_[2] - q_[0]:.0f}×{q_[3] - q_[1]:.0f}을 점선 상자 하나로")
        for n_, k_ in dashes.run([shapes, illus, unread], flat, u):
            log(f"    비스듬한 점선 토막 {n_}개를 길이 {k_}의 점선 하나로")
    except Exception as e:
        log(f"    ! 점선 모으기 실패({type(e).__name__}: {str(e)[:120]})")
    try:
        import joints
        n_ = joints.run([shapes, illus, unread], gray_late, u, sys.modules[__name__])
        if any(n_):
            log(f"    점과 선: 잉크 조각 {n_[0]}개를 선·원으로, 닮은 것 {n_[1]}곳을 하나로 맞춤, 부스러기 {n_[2]}개 지움")
    except Exception as e:
        log(f"    ! 점과 선 다듬기 실패({type(e).__name__}: {str(e)[:120]})")
    try:
        import nodes
        g_ = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)         # 앞에서 도형으로 떼어 간 선도 보이는 스캔(사진 자리만 비운다)
        if pic_at is not None:
            g_[pic_at] = 255
        n_ = nodes.run(texts, [shapes, illus, unread, rules], g_, u, W, H, sys.modules[__name__])
        if n_:
            log(f"    점을 이은 그림을 스캔에서 다시 세움: 점 {n_[0]}개, 선 {n_[1]}개, 고리 {n_[2]}개")
        n_ = joints.rim([rules, shapes, illus, unread], u, W, H)
        if n_:
            log(f"    쪽 끝에 걸린 책상·옆 종이의 줄 {n_}개를 지움")
        n_ = joints.prolong([rules, shapes], texts, g_, u, W, H)
        if n_:
            log(f"    끊긴 줄 {n_}개를 스캔에 보이는 끝까지 이음")
        n_ = joints.grid((rules, shapes, illus, unread), texts, g_, u, W, H)
        if n_[0]:
            log(f"    엇갈린 격자선 {n_[0]}줄을 한 색으로 잇고 토막 {n_[1]}개를 합침")
        n_ = joints.corners([shapes, illus, unread, rules], gray_late, u)
        if n_:
            log(f"    둥근 상자 {n_}개의 귀를 둥글게")
    except Exception as e:
        log(f"    ! 점을 이은 그림 다시 세우기 실패({type(e).__name__}: {str(e)[:120]})")
    try:
        import onebox
        n_ = onebox.row(texts, shapes + rules, W, H)
        if n_:
            log(f"    한 줄 상자의 낱말 {n_}개를 한 모양으로")
        n_ = onebox.alike(texts, gray_late)
        if n_:
            log(f"    같은 부류의 이름표 {n_}개를 한 모양으로")
        n_ = onebox.marks(texts, gray_late)
        if n_:
            log(f"    회색으로 찍힌 차례 번호 {n_}개를 뗌")
        n_ = onebox.spread(texts, gray_late)
        if n_:
            log(f"    띄어쓰기만 벌어진 제목의 크기를 바로잡음: {', '.join(n_)[:80]}")
        n_ = onebox.named(texts)
        if n_:
            log(f"    이름 칸의 띄어쓰기·괄호 {n_}곳을 바로잡음")
        n_ = onebox.settle(texts, maths, gray_late, W, H)
        if n_:
            log(f"    밀려 놓인 글을 스캔의 자리로: {', '.join(str(k_[0]) for k_ in n_)[:160]}")
    except Exception as e:
        log(f"    ! 이름표 맞추기 실패({type(e).__name__}: {str(e)[:120]})")
    try:
        import lastlook
        for x_, y_, w_, h_, k_ in lastlook.run(texts, maths, images, shapes, illus, unread, rules, flat, u, sys.modules[__name__], scanned, hand):
            log(f"    스캔과 다르게 그려진 그림 {w_}×{h_}({100 * k_:.0f}%)을 사진으로")
        n_ = fills.poor(unread, [shapes, illus], list(images) + list(rules), texts + maths, flat, u, sys.modules[__name__])
        for x, y, w, h in n_:
            images.append(dict(type="image", id=f"photo-{len(images) + 1}", x=x, y=y, bgr=flat[y:y + h, x:x + w].copy(), alpha=np.full((h, w), 255, np.uint8), _blur=True))
        if n_:
            log(f"    따라 그린 획이 끊긴 못 읽은 글 {len(n_)}줄은 스캔 그대로")
    except Exception as e:
        log(f"    ! 그림 마지막 검사 실패({type(e).__name__}: {str(e)[:120]})")
    try:
        import linetone
        n_ = linetone.black_text(texts, flat, sys.modules[__name__])
        if n_:
            log(f"    흐려서 회색으로 보인 검은 글 {n_}줄을 검은색으로")
        n_ = linetone.gray_marks(texts, flat, sys.modules[__name__])
        if n_:
            log(f"    회색으로 찍힌 번호 {n_}개를 회색으로")
    except Exception as e:
        log(f"    ! 글 색 다시 재기 실패({type(e).__name__}: {str(e)[:120]})")
    try:
        import overlay
        n_ = overlay.whole(images, texts, maths, [shapes, illus, unread], flat, u, W, H)
        if n_:
            log(f"    이름표만 떼어 다시 그린 사진 그림 {n_}개를 원본 그대로")
        n_ = overlay.scraps(images, maths, W, H), overlay.marker([shapes, illus, unread], texts, maths, flat, u, W, H), overlay.tone(maths, texts, W, H)
        if any(n_):
            log(f"    식과 겹친 사진 조각 {n_[0]}개를 지우고, 쪼개진 형광 {n_[1]}줄을 띠로, 혼자 흐린 식 {n_[2]}개를 줄의 색으로")
    except Exception as e:
        log(f"    ! 겹친 것 정리 실패({type(e).__name__}: {str(e)[:120]})")
    try:
        import onebox
        n_ = onebox.tops(texts, [shapes, illus], W, H)
        if n_:
            log(f"    막대 위의 값 {n_}개를 옆 막대의 값과 같은 모양으로")
    except Exception as e:
        log(f"    ! 막대 값 맞추기 실패({type(e).__name__}: {str(e)[:120]})")
    inkmap_, LineFit.inkmap = LineFit.inkmap, None         # 굵기를 잴 때는 찍힌 그대로(켜 두면 잉크가 옅게 재져 800이 하나도 안 뽑혔다)
    try:
        import evenly
        S_ = sys.modules[__name__]
        if os.environ.get("SCAN2SVG_DUMP"):                 # 시험용: 마지막 단계만 되풀이해 볼 수 있게 들어온 값을 남긴다
            import pickle
            with open(os.environ["SCAN2SVG_DUMP"] + "_%d.pkl" % os.getpid(), "wb") as f_:
                pickle.dump(dict(texts=texts, maths=maths, images=images, shapes=shapes, unread=unread, illus=illus, rules=rules, hand=hand, gray=gray_late, flat=flat, u=u), f_)
        n_ = evenly.unseen(texts, gray_late, u)
        if n_:
            log(f"    흰 종이 위의 흰 글을 검정으로: {', '.join(n_)[:120]}")
        n_ = evenly.circled(texts, gray_late, images)
        if n_:
            log(f"    스캔에 동그라미가 없는 번호를 뺌: {', '.join(n_)[:120]}")
        n_ = evenly.closers(texts, maths) + evenly.shouts(texts, gray_late)
        if n_:
            log(f"    닫는 낫표·느낌표를 돌려줌: {', '.join(n_)[:160]}")
        n_ = evenly.bangs(texts, gray_late)
        if n_:
            log(f"    느낌표·물음표를 모양으로 바로잡음: {', '.join(n_)[:160]}")
        n_ = evenly.initials(texts, gray_late, S_)
        if n_:
            log(f"    AI로 바로잡음: {', '.join(n_)[:160]}")
        n_ = evenly.loose(texts, gray_late, S_)
        if n_:
            log(f"    붙여 읽은 낱말을 띄움: {', '.join(n_)[:160]}")
        n_ = evenly.serifs(texts, gray_late, S_, faces or [])
        if n_:
            log(f"    명조로 잘못 잡힌 고딕 본문 {n_}줄을 고딕으로")
        n_ = evenly.hues(texts, flat), evenly.bars(texts, gray_late), evenly.strikes(texts, [shapes], W, H, S_), evenly.faces(texts, flat, S_), \
            evenly.ends(texts, maths, [images, shapes, unread, illus, rules, hand], gray_late, W, H)
        k_ = evenly.labels(texts, gray_late, S_)
        if k_:
            log(f"    짝과 같은 굵기·크기로 바로잡은 이름표: {', '.join(k_)[:160]}")
        k_ = evenly.sizes(texts, gray_late)
        if k_:
            log(f"    한 단에서 혼자 큰 {k_}줄을 본문 크기로")
        k_ = evenly.heavier(texts, faces or [], gray_late, S_), evenly.titles(texts, faces or [])
        if any(k_):
            log(f"    제목 {k_[1]}줄을 짝과 같은 굵기로, 굵은 글 {k_[0]}줄을 더 굵은 글꼴로")
        k_ = evenly.slanted(texts, gray_late, S_)
        if k_:
            log(f"    기울임꼴로 찍힌 줄: {', '.join(k_)[:160]}")
        k_ = evenly.ands(texts, gray_late, S_)
        if k_:
            log(f"    &로 바로잡음: {', '.join(k_)[:160]}")
        k_ = evenly.narrow(texts, maths, [images, shapes, unread, illus, rules, hand], gray_late, W, H)
        if k_:
            log(f"    폭이 눌린 단 {k_}줄의 너비를 맞춤")
        k_ = evenly.outside(texts, W)
        if k_:
            log(f"    쪽 끝을 넘은 줄을 단의 끝에 맞춤: {', '.join(k_)[:120]}")
        k_ = evenly.loose(texts, gray_late, S_)            # 두 끝을 스캔에 맞추고 나서야 벌어진 것이 드러난 줄
        if k_:
            log(f"    너비를 맞춘 뒤 붙은 낱말을 띄움: {', '.join(k_)[:160]}")
        if any(n_):
            log(f"    쪽 전체를 고르게: 글자색 {n_[0]}줄, 세로 막대 {n_[1]}줄, 글자의 획을 줄로 본 것 {n_[2]}개, 글꼴·굵기 {n_[3]}줄, 두 끝 {n_[4]}줄")
    except Exception as e:
        log(f"    ! 쪽 전체 맞추기 실패({type(e).__name__}: {str(e)[:120]})")
    try:
        import lastlook
        n_ = lastlook.logos(texts, maths, images, [shapes, illus, unread], flat, u, W, H, sys.modules[__name__])
        if n_:
            log(f"    글꼴로 못 그리는 로고를 그림으로: {', '.join(n_)[:80]}")
        n_ = lastlook.tinted(images, flat)
        if n_:
            log(f"    스캔 그대로 남긴 조각 {n_}개에 색을 돌려줌")
        P_ = [shapes, illus, unread, rules]
        n_ = lastlook.margins(texts, P_, W, H), lastlook.folio(texts, images, [shapes, illus, unread], flat, u, W, H, sys.modules[__name__]), lastlook.inks(texts, P_, flat, W, H, sys.modules[__name__]), lastlook.corners(P_, flat, W, H, u)
        if any(n_):
            log(f"    종이 끝의 그늘 {n_[0]}개를 빼고, 쪽 번호 그림 {n_[1]}개는 스캔대로, 붉은 테두리·줄 {n_[2]}개의 색과 띠 {n_[3]}개의 모서리를 바로잡음")
    except Exception as e:
        log(f"    ! 로고 검사 실패({type(e).__name__}: {str(e)[:120]})")
    try:
        import oneline
        n_ = oneline.run(texts, maths, gray_late, sys.modules[__name__])
        if any(n_):
            log(f"    한 줄의 토막: 기준선 {n_[0]}개를 맞추고 {len(n_[1])}곳을 이음{': ' + ' · '.join(q_[:24] for q_ in n_[1][:6]) if n_[1] else ''}")
    except Exception as e:
        log(f"    ! 한 줄 맞추기 실패({type(e).__name__}: {str(e)[:120]})")
    LineFit.inkmap = inkmap_
    for m_ in maths:                                       # 식에 넣은 큰 중괄호가 선·그림으로도 남은 것
        b_ = m_.pop("_brace", None)
        if b_:
            for z_ in (shapes, illus, unread, rules):
                z_[:] = [e for e in z_ if "table" in e or not (lambda q: q[0] >= b_[0] - 4 and q[1] >= b_[1] - 4 and q[2] <= b_[2] + 4 and q[3] <= b_[3] + 4)(edit.bbox(e, W, H))]
    if heads_:
        try:
            n_ = badge.crumbs(heads_, (unread, shapes, illus), W, H)
            if n_:
                log(f"    제목 자리에 남은 부스러기 {n_}개를 지움")
        except Exception as e:
            log(f"    ! 제목 부스러기 지우기 실패({type(e).__name__}: {str(e)[:80]})")
    if pills:
        try:
            n_ = badge.unread_ones(pills, texts, images, (shapes, illus, unread), pill_src, W, H)
            if n_:
                log(f"    글을 못 읽은 이름표 {n_}개는 스캔 그대로")
            n_ = badge.finish(pills, texts, unread, W, H, (shapes, illus))
            log(f"    이름표 속의 글 {n_}개를 한 글꼴·한 크기로")
        except Exception as e:
            log(f"    ! 이름표 글 맞추기 실패({type(e).__name__}: {str(e)[:80]})")
        shapes[:0] = badge.shapes(pills)
        flat = np.where(pill_at[..., None], pill_src, flat)
    try:
        n_ = ranked.neutral((texts, shapes, illus, unread), flat, W, H)
        if n_:
            log(f"    잘못 묻은 색 {n_}곳을 회색으로")
    except Exception as e:
        log(f"    ! 묻은 색 빼기 실패({type(e).__name__}: {str(e)[:80]})")
    try:
        n_ = ranked.corners(shapes, raw, u)                # 선을 곧게 옮기면 둥근 귀가 각지게 바뀌므로 옮기기 전 스캔으로
        if n_:
            log(f"    모서리가 각진 상자 {n_}개를 바로잡음")
    except Exception as e:
        log(f"    ! 모서리 다시 보기 실패({type(e).__name__}: {str(e)[:80]})")
    try:
        n_ = ranked.ghosts(texts, (illus, unread, shapes), W, H)
        if n_:
            log(f"    글자 자리에 겹쳐 남은 획 {n_}개를 뺌")
    except Exception as e:
        log(f"    ! 겹친 획 빼기 실패({type(e).__name__}: {str(e)[:80]})")
    try:
        n_ = ranked.bar_scars(rules, (illus, unread, shapes), W, H)
        if n_:
            log(f"    막대에 남은 눈금선 자국 {n_}개를 뺌")
    except Exception as e:
        log(f"    ! 막대 자국 빼기 실패({type(e).__name__}: {str(e)[:80]})")
    try:
        n_ = ranked.inks(texts)
        if n_:
            log(f"    옅게 찍힌 본문 {n_}줄을 검정으로")
    except Exception as e:
        log(f"    ! 옅은 글자색 맞추기 실패({type(e).__name__}: {str(e)[:80]})")
    try:
        import finish
        for t_ in finish.run(texts, maths, (illus, unread, shapes), flat, gray_full, W, H):
            log("    " + t_)
    except Exception as e:
        log(f"    ! 마지막 손질 실패({type(e).__name__}: {str(e)[:80]})")
    if LINE_READER is not None:
        try:
            import sideways
            t0_ = time.time()
            n_ = sideways.run(texts, maths, images, (shapes, unread, illus), gray_full, W, H, LINE_READER.read, faces or [])
            if n_:
                log(f"    90도 돌아간 글 {len(n_)}개를 돌린 글자로({time.time() - t0_:.1f}초): " + ", ".join(n_)[:120])
        except Exception as e:
            log(f"    ! 돌아간 글 읽기 실패({type(e).__name__}: {str(e)[:80]})")
    try:   # 좌표축이 있는 그림의 곡선은 아는 함수(포물선, 삼차, 사인 …)로. 글 속의 식과 이름이 가리키는 모양을 먼저 맞춰 본다
        import drawing
        import families
        t0_ = time.time()
        w_ = [(edit.bbox(e, W, H), e["text"]) for e in texts] + [(edit.bbox(e, W, H), e.get("latex") or "") for e in maths]
        w_ += [(edit.bbox(e, W, H), "") for e in shapes if e.get("turned")]
        n_ = families.refit(illus, gray_full, w_, u, drawing.band)
        if n_:
            log(f"    그래프의 곡선을 함수로({time.time() - t0_:.1f}초): " + ", ".join("+".join(a) for a, _ in n_)[:120])
    except Exception as e:
        log(f"    ! 그래프 함수 맞추기 실패({type(e).__name__}: {str(e)[:80]})")
    # 6) 출력 + 검증
    grid = [dict(type="group", id="rules", items=rules)] if rules else []
    if back:
        try:
            q_ = lambda e: edit.bbox(e, W, H)
            n_ = backdrop.settle(back, texts + maths, [texts, maths, shapes, illus, unread, hand, images], q_)
            x, y, im_ = back.picture(n_)
            images.insert(0, dict(type="image", id=f"photo-{len(images) + 1}", x=x, y=y, bgr=im_, alpha=np.full(im_.shape[:2], 255, np.uint8)))
            log(f"    꾸민 바탕 위의 글 {len(n_)}줄을 글자로 바꾸고 그림에서 지움(남긴 줄 {len(back.lines) - len(n_)})")
        except Exception as e:
            log(f"    ! 꾸민 바탕 되돌리기 실패({type(e).__name__}: {str(e)[:80]})")
    layers = [("images", "이미지 조각(벡터화 안 함)", images), ("rules", "옅은 선·모눈", grid), ("shapes", "도형", shapes),
              ("illustrations", "일러스트", illus), ("unread", "읽지 못한 글자(윤곽)", unread), ("hand", "빈칸 손글씨", hand),
              ("math", "수식", maths), ("text", "글자", texts)]
    import edit as _edit
    _edit.assign_ids(layers)
    try:
        import axes
        n_ = axes.heads(dict(W=W, H=H, layers=layers))
        if n_:
            log(f"    뭉개진 축의 화살촉 {n_}개를 다른 축의 것과 같게")
            _edit.assign_ids(layers)
    except Exception as e:
        log(f"    ! 축의 화살촉 맞추기 실패({type(e).__name__}: {str(e)[:80]})")
    fk2id = {e["_fk"]: e["id"] for e in shapes if "_fk" in e}
    tb2id = {e["_table"]: e["id"] for e in shapes if "_table" in e}
    mem = defaultdict(list)
    for e in texts + unread:
        if e.get("blk") is not None:
            mem[e["blk"]].append(e["id"])
    blocks_out = [dict(id=f"b{bi + 1}", members=mem[bi],
                       frame=tb2id.get(B["table"]) if B.get("table") is not None else fk2id.get(B["frame"]),
                       cell=B.get("cell"))
                  for bi, B in enumerate(blocks) if mem[bi]]
    # 문항을 한 글상자로, ①~⑤는 한 묶음·같은 간격으로, 닮은 네모·원은 줄과 간격을 맞춰(1062)
    try:
        import questions
        import stations
        pg_ = dict(W=W, H=H, layers=layers, blocks=blocks_out)
        n_ = stations.bars(pg_), stations.doubled(pg_)
        if any(n_):
            log(f"    막대그래프의 막대 {n_[0]}개를 한 모양으로, 겹친 선 {n_[1]}개를 뺌")
        n_ = stations.settle(pg_)
        if n_[1]:
            log(f"    닮은 도형 {n_[0]}묶음의 줄과 간격을 맞춤({n_[1]}개)")
        n_ = questions.jamo(pg_)
        if n_:
            log("    <보기>의 ㄱㄴㄷ: " + " · ".join(n_[:8]))
        n_ = questions.choices(pg_)
        if n_[0]:
            log(f"    선지 {n_[0]}묶음, 간격 맞춘 선지 {n_[1]}개")
        n_ = questions.gather(pg_)
        if any(n_):
            log(f"    나뉘어 있던 문항 글 {n_[0]}조각과 따로 놓인 수식 {n_[1]}개를 제 글상자로")
        n_ = questions.unify(pg_)
        if n_:
            log(f"    한 문항 안에서 글꼴이 튀던 {n_}토막을 그 문항의 글꼴로")
        n_ = questions.align(pg_), questions.pairs(pg_)
        if any(n_):
            log(f"    번호 있는 글상자 {n_[0]}줄을 나란히, 짝인 (가)·(나)·ㄱ·ㄴ {n_[1]}곳을 한 모양으로")
        n_ = questions.center(pg_)
        if n_:
            log(f"    표의 글 {n_}곳을 칸 가운데·같은 높이로")
    except Exception as e:
        log(f"    ! 문항 묶기 실패({type(e).__name__}: {str(e)[:80]})")
    stats["blocks"] = len(blocks_out)
    if pic_at is not None:
        flat = np.where(pic_at[..., None], pic_src, flat)
    if back:
        flat = np.where(back.at[..., None], back.src, flat)
    single_groups([z_ for *_, z_ in layers])
    write_svg(out_svg, W, H, page_mm, layers, flat if embed_reference else None, review)
    try:
        _edit.save_elements(os.path.dirname(os.path.abspath(out_svg)), W, H, page_mm, layers, review, blocks_out)
    except Exception as e:
        log(f"    ! 편집용 요소 목록을 남기지 못함({type(e).__name__}: {e})")
    preview = render(images + rules + shapes + illus + unread + hand + maths + texts, W, H)
    diff = cv2.absdiff(cv2.GaussianBlur(flat, (0, 0), 1.5), cv2.GaussianBlur(preview, (0, 0), 1.5)).max(2)
    stats.update(mean_abs_diff=round(float(diff.mean()), 2), pixels_off=round(float((diff > 60).mean()) * 100, 3),
                 texts=text_report, palette=[to_hex(c) for c in pal_bgr],
                 counts=dict(text_lines=len(texts), shapes=len(shapes), illustration_groups=len(illus),
                             illustration_paths=sum(len(g["items"]) for g in illus), images=len(images), formulas=len(maths),
                             unread_lines=len(unread)),
                 seconds={k: round(v, 2) for k, v in T.items()}, stages=dict(STAGES), total_sec=round(time.time() - t0, 2), cpu_sec=round(time.process_time() - cpu0, 2))
    base = os.path.splitext(out_svg)[0]
    heat = cv2.applyColorMap(np.clip(diff.astype(np.float32) * 2, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    cv2.imwrite(base + "_compare.jpg", np.hstack([flat, preview, heat]), [cv2.IMWRITE_JPEG_QUALITY, 85])
    cv2.imwrite(base + "_preview.png", preview)
    cv2.imwrite(base + "_scan.jpg", flat, [cv2.IMWRITE_JPEG_QUALITY, 90])  # 펴고 보정한 원본(앱에서 확인·필기 배경용)
    stats["page_px"] = [int(W), int(H)]
    with open(base + "_report.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=1)
    if debug_dir:
        os.makedirs(debug_dir, exist_ok=True)
        cv2.imwrite(os.path.join(debug_dir, "1_flat.png"), flat)
        vis = np.full((H, W, 3), 255, np.uint8)
        for k, c in enumerate(pal_bgr, 1):
            vis[labels == k] = c
        cv2.imwrite(os.path.join(debug_dir, "2_labels_after_text_removal.png"), vis)
        if ocr_sheet is not None:
            cv2.imwrite(os.path.join(debug_dir, "3_ocr_input.png"), ocr_sheet)
    if getattr(LINE_READER, "asked", None):
        log(f"    줄 읽기: 새로 {LINE_READER.asked[0]}번, 기억에서 {LINE_READER.asked[1]}번")
        LINE_READER.asked[:] = [0, 0]
    log(f"[6] {os.path.basename(out_svg)} 저장 — 평균 차이 {stats['mean_abs_diff']}/255, 크게 다른 픽셀 {stats['pixels_off']}% (총 {stats['total_sec']}s, CPU {stats['cpu_sec']}s)")
    LineFit._lru.clear(); LineFit._lru_bytes = 0
    LineFit.inkmap = None
    _HAND[:] = [None, None]
    return stats


def merge_dashes(shapes):
    """한 줄로 늘어선 같은 색·같은 크기의 작은 토막들은 점선 하나로 바꾼다(토막 48개보다 점선 1개가 편집하기 좋다)."""
    def box(e):
        if e.get("stroke") is not None and e["type"] != "line" or e.get("angle"):
            return None
        if e["type"] == "rect":
            return e["x"], e["y"], e["x"] + e["w"], e["y"] + e["h"]
        if e["type"] == "ellipse":
            return e["cx"] - e["rx"], e["cy"] - e["ry"], e["cx"] + e["rx"], e["cy"] + e["ry"]
        if e["type"] == "line" and not e.get("dash"):
            hw = e["sw"] / 2
            if abs(e["y1"] - e["y2"]) < 0.5:
                return min(e["x1"], e["x2"]), e["y1"] - hw, max(e["x1"], e["x2"]), e["y1"] + hw
            if abs(e["x1"] - e["x2"]) < 0.5:
                return e["x1"] - hw, min(e["y1"], e["y2"]), e["x1"] + hw, max(e["y1"], e["y2"])
        return None

    out, used = [], set()
    for horiz in (True, False):
        items = []
        for i, e in enumerate(shapes):
            b = box(e)
            if i in used or b is None:
                continue
            x0, y0, x1, y1 = b if horiz else (b[1], b[0], b[3], b[2])  # 세로 점선은 축을 바꿔 같은 식으로
            if x1 - x0 >= 1.3 * (y1 - y0) and y1 - y0 <= 12:
                items.append((tuple(int(v) for v in e["bgr"]), x0, (y0 + y1) / 2, x1 - x0, y1 - y0, i))
        items.sort(key=lambda t: (t[0], round(t[2] / 3), t[1]))
        run = []

        def flush():
            if len(run) >= 4:
                ln = float(np.median([t[3] for t in run]))
                pitch = float(np.median(np.diff([t[1] for t in run])))
                a, b_, c = run[0][1], run[-1][1] + run[-1][3], float(np.median([t[2] for t in run]))
                sw = float(np.median([t[4] for t in run]))
                e = dict(type="line", sw=sw, stroke=1, bgr=shapes[run[0][5]]["bgr"], dash=(ln, max(1.0, pitch - ln)))
                e.update(dict(x1=a, y1=c, x2=b_, y2=c) if horiz else dict(x1=c, y1=a, x2=c, y2=b_))
                out.append(e)
                used.update(t[5] for t in run)
        for t in items:
            if run:
                p = run[-1]
                ok = (t[0] == p[0] and abs(t[2] - p[2]) <= 2.5 and 0.6 < t[3] / p[3] < 1.6 and 0 < t[1] - (p[1] + p[3]) < 2.5 * p[3])
                if ok and len(run) >= 2:  # 간격이 일정해야 점선이다
                    ok = abs((t[1] - p[1]) - (p[1] - run[-2][1])) <= 0.25 * (p[1] - run[-2][1]) + 2
                if not ok:
                    flush()
                    run = []
            run.append(t)
        flush()
    return [e for i, e in enumerate(shapes) if i not in used] + out


def e_y(el):
    for k in ("y", "cy", "y1"):
        if k in el:
            return el[k]
    return float(el["subpaths"][0][0][1])


def e_light(el):
    b, g, r = (int(v) for v in el["bgr"])
    return 0.114 * b + 0.587 * g + 0.299 * r


def main():
    ap = argparse.ArgumentParser(description="문서 사진 → 편집 가능한 SVG")
    ap.add_argument("image")
    ap.add_argument("-o", "--out", help="출력 SVG 경로 (기본: 입력이름.svg)")
    ap.add_argument("--lang", default="kor+eng", help="Tesseract 언어 (기본 kor+eng)")
    ap.add_argument("--fonts", action="append", default=[], help="추가 글꼴 폴더(여러 번 지정 가능)")
    ap.add_argument("--max-side", type=int, default=2400)
    ap.add_argument("--no-rectify", action="store_true", help="용지 검출·원근 보정 생략(이미 스캔본일 때)")
    ap.add_argument("--no-reference", action="store_true", help="원본 스캔을 참고 레이어로 넣지 않음")
    ap.add_argument("--debug", help="중간 결과 이미지를 저장할 폴더")
    ap.add_argument("--min-text-score", type=float, default=0.78,
                    help="이 일치도 미만인 줄은 글자로 바꾸지 않고 원래 모양(경로)으로 둔다 (기본 0.78, 높일수록 보수적)")
    a = ap.parse_args()
    out = a.out or os.path.splitext(a.image)[0] + ".svg"
    process(a.image, out, a.lang, a.fonts, a.max_side, not a.no_rectify, not a.no_reference, a.debug, a.min_text_score)


if __name__ == "__main__":
    main()
