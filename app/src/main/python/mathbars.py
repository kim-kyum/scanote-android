"""수식 속의 긴 가로줄(1064, 사용자: "긴 루트 인식을 못하네").
표의 선·밑줄은 글을 읽기 전에 먼저 떼어 낸다. 그래서 √(a² + b²)의 지붕과 (1 + cos θ)/2의 분수선도 75px이 넘으면 표의 선으로 떨어져 나가,
수식을 읽을 때는 루트에 지붕이 없었다. 수식을 찾은 자리 안에 든 줄은 그림에 되돌려 수식과 함께 읽고, 수식이 채택되지 않으면 다시 선으로 둔다."""
import cv2
import numpy as np


def _flat(r, u):
    return r.get("type") == "line" and abs(r["y1"] - r["y2"]) < 3 * u


def suspects(rules, flat, W, u):
    """수식의 줄일 수 있는 것: 짧고, 세로선·다른 선과 만나지 않고, 바로 아래에 글이 있는 가로줄"""
    gray = cv2.cvtColor(flat, cv2.COLOR_BGR2GRAY)
    ink = gray < np.percentile(gray[::4, ::4], 90) - 60
    out = []
    for r in rules:
        if not _flat(r, u):
            continue
        a, b, y = min(r["x1"], r["x2"]), max(r["x1"], r["x2"]), (r["y1"] + r["y2"]) / 2
        if b - a > 0.4 * W:
            continue
        met = False
        for q in rules:
            if q is r:
                continue
            if q.get("type") == "line" and abs(q["x1"] - q["x2"]) < 3 * u:
                met |= a - 5 * u < q["x1"] < b + 5 * u and min(q["y1"], q["y2"]) - 5 * u < y < max(q["y1"], q["y2"]) + 5 * u
            elif q.get("type") == "rect":
                met |= any(abs(y - v) < 6 * u for v in (q["y"], q["y"] + q["h"])) and q["x"] - 6 * u < a and b < q["x"] + q["w"] + 6 * u
        if met:
            continue
        y0, x0, x1 = int(y + 5 * u), int(a), int(b)
        below = ink[y0:int(y + 18 * u), x0:x1]              # 분모·루트 속은 줄에 바싹 붙어 있다(밑줄은 다음 글줄까지 멀다). 분모는 '2' 하나뿐일 수도 있다
        if below.size and below.any(0).sum() > 7 * u:
            out.append(r)
    return out


def hold(rules, flat, work, boxes, u):
    """수식 상자 안에 든 가로줄을 rules에서 빼고 work에 되돌린다 → [(줄, 자리, 지웠던 그림)]"""
    H, W = flat.shape[:2]
    held = []
    for r in suspects(rules, flat, W, u):
        a, b, y = min(r["x1"], r["x2"]), max(r["x1"], r["x2"]), (r["y1"] + r["y2"]) / 2
        if not any(q[0] - 8 * u <= a and b <= q[2] + 8 * u and q[1] - 6 * u <= y <= q[3] - 12 * u and q[4] >= 0.5 for q in boxes):
            continue
        k = int(np.ceil(4 * u))
        s = (slice(max(0, int(min(r["y1"], r["y2"])) - k), min(H, int(max(r["y1"], r["y2"])) + k + 1)), slice(max(0, int(a) - 3), min(W, int(b) + 4)))
        held.append((r, s, work[s].copy()))
        work[s] = flat[s]
    gone = {id(h[0]) for h in held}
    rules[:] = [r for r in rules if id(r) not in gone]
    return held


def settle(held, maths, rules, labels, box_of):
    """수식에 들지 못한 줄은 다시 선으로. 선으로 되돌린 수"""
    n = 0
    B = [box_of(m) for m in maths]
    for r, s, old in held:
        x, y = (r["x1"] + r["x2"]) / 2, (r["y1"] + r["y2"]) / 2
        if any(b[0] - 2 <= x <= b[2] + 2 and b[1] - 4 <= y <= b[3] + 4 for b in B):
            continue
        rules.append(r)
        g = old.min(2)
        labels[s][g > np.percentile(g, 75) - 25] = 0        # 선을 지웠던 그림에서 종이였던 곳
        n += 1
    return n
