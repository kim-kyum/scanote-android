"""그래프의 곡선이 축에 스치듯 닿는 곳(y = x²의 꼭짓점)을 한 곡선으로 잇는다(사용자, 1061: "그래프 인식도 실패했다").
축과 붙은 구간은 잉크로 가를 수 없어 왼쪽 꼬리는 곧은 토막이 되고, 오른쪽 곡선은 축에서 꺾여 시작했다 → 축에서 떨어져 있는 양쪽의 점들로 2차 곡선을 맞춰 메운다."""
import numpy as np

import edit


def centre(it):
    """띠로 그린 곡선(path 하나, 점만)의 가운데 줄. 아니면 None"""
    if it.get("type") != "path" or len(it.get("subpaths", ())) != 1:
        return None
    s = it["subpaths"][0]
    if len(s) < 16 or any(q[0] != "L" for q in s[1:]):
        return None
    P = np.array([s[0]] + [q[1] for q in s[1:]], float)
    if len(P) % 2:
        P = P[:-1]
    n = len(P) // 2
    a, b = P[:n], P[::-1][:n]
    w = np.linalg.norm(a - b, axis=1)
    if np.median(w) > 9 or np.percentile(w, 90) > 1.5 * np.median(w) + 1:
        return None
    return (a + b) / 2, float(np.median(w))


def _axis(it, u):
    """가로 축이면 (y, x0, x1)"""
    if it.get("type") == "line" and abs(it["y1"] - it["y2"]) < 0.02 * abs(it["x1"] - it["x2"]) and abs(it["x1"] - it["x2"]) > 140 * u:
        return (it["y1"] + it["y2"]) / 2, *sorted((float(it["x1"]), float(it["x2"])))
    if it.get("type") == "path" and len(it["subpaths"]) == 1:
        P = np.array([q if not isinstance(q[0], str) else q[1] for q in it["subpaths"][0] if not isinstance(q[0], str) or q[0] == "L"], float)
        if len(P) >= 3 and np.ptp(P[:, 0]) > 140 * u and np.ptp(P[:, 1]) < 9 * u:
            return float(P[:, 1].mean()), float(P[:, 0].min()), float(P[:, 0].max())
    return None


def _ridge(gray, x0, x1, ya, side, reach, sw):
    """x마다 축과 떨어져 있는 곡선의 가운데 높이. 축에 붙은 곳은 뺀다"""
    out = []
    for x in range(int(x0), int(x1) + 1):
        lo, hi = (int(ya - reach), int(ya + sw)) if side < 0 else (int(ya - sw), int(ya + reach))
        if not 0 <= x < gray.shape[1] or lo < 0 or hi >= gray.shape[0]:
            continue
        c = np.clip(225.0 - gray[lo:hi, x].astype(float), 0, None)
        on, runs, k = c > 45, [], 0
        while k < len(on):
            if on[k]:
                j = k
                while j < len(on) and on[j]:
                    j += 1
                runs.append((k, j))
                k = j
            k += 1
        far = [r for r in runs if r[1] - r[0] < 3.2 * sw and abs(lo + (r[0] + r[1]) / 2 - ya) > 1.5 * sw]
        if len(far) == 1 and any(r is not far[0] for r in runs):
            a, b = far[0]
            out.append((x + 0.5, lo + float((c[a:b] * (np.arange(a, b) + 0.5)).sum() / c[a:b].sum())))
    return np.array(out).reshape(-1, 2)


def join(groups, gray, u, band):
    """이은 곡선의 수"""
    n = 0
    for g in groups:
        items = g.get("items")
        if g.get("type") != "group" or not items or len(items) < 4:
            continue
        for ax in [a for a in (_axis(i, u) for i in items) if a]:
            ya, xa, xb = ax
            stubs, arcs = [], []
            for it in items:
                if it.get("type") == "line" and _axis(it, u) is None:
                    p, q = sorted(((float(it["x1"]), float(it["y1"])), (float(it["x2"]), float(it["y2"]))), key=lambda p: abs(p[1] - ya))
                    if abs(p[1] - ya) < 6 * u and 12 * u < abs(q[0] - p[0]) < 160 * u and abs(q[1] - p[1]) < 0.9 * abs(q[0] - p[0]):
                        stubs.append((it, np.array([p, q]), float(it.get("sw") or 3)))
                c = centre(it)
                if c is not None:
                    P, w = c
                    for Q in (P, P[::-1]):
                        if abs(Q[0][1] - ya) < 6 * u and xa < Q[0][0] < xb:
                            arcs.append((it, Q, w))
            for it, S, _ in stubs:
                side, d = np.sign(S[1][1] - ya), np.sign(S[1][0] - S[0][0])
                best = None
                for at, P, w in arcs:                      # 축 건너 이어지는 쪽: 같은 편(위·아래), 반대 방향으로 멀어지는 곡선
                    gap = (S[0][0] - P[0][0]) * d
                    if at is it or not 4 * u < gap < 150 * u or np.sign(P[min(12, len(P) - 1)][1] - ya) != side:
                        continue
                    out = (P[:, 0] - P[0][0]) * -d
                    near = P[(np.abs(P[:, 1] - ya) > 2.2 * w) & (out > 0) & (out < 130 * u)]
                    if len(near) < 5:
                        continue
                    R = _ridge(gray, min(S[:, 0]), max(S[:, 0]), ya, side, abs(S[1][1] - ya) + 4 * w, w)
                    if len(R) < 6:
                        R = np.array([S[0] + (S[1] - S[0]) * t for t in np.linspace(0.45, 1, 8)])
                    L = np.vstack([R, near])
                    wt = np.r_[np.full(len(R), 1 / len(R)), np.full(len(near), 1 / len(near))] ** 0.5
                    x0 = S[0][0]
                    k = np.polyfit((L[:, 0] - x0) / 50, L[:, 1], 2 if len(near) < 9 else 3, w=wt)
                    err = np.polyval(k, (L[:, 0] - x0) / 50) - L[:, 1]
                    ex = -d * np.linspace(0, gap, 30) + x0
                    low = np.polyval(k, (ex - x0) / 50)
                    miss = float(np.abs(low[np.argmin(np.abs(low - ya))] - ya))
                    r = float(np.sqrt(np.mean(err ** 2)))
                    if r < 1.6 * u and miss < 4 * u and ((low - ya) * side).min() > -4 * u and (best is None or r < best[0]):
                        best = (r, at, P, w, k, x0, near)
                if best is None:
                    continue
                r, at, P, w, k, x0, near = best
                xe = near[min(len(near) - 1, max(2, len(near) // 2))][0]      # 여기부터는 원래 곡선
                X = np.linspace(S[1][0], xe, max(12, int(abs(xe - S[1][0]) / (6 * u))))
                Y = np.polyval(k, (X - x0) / 50)
                i = int(np.argmin(np.abs(P[:, 0] - xe) + 1e3 * (np.abs(P[:, 1] - np.polyval(k, (xe - x0) / 50)) > 8 * u)))
                C = np.vstack([np.c_[X, Y], P[i + 1:]])
                at["subpaths"] = band(C, max(1.0, w))
                at["arc"] = True
                items[:] = [q for q in items if q is not it]
                n += 1
    return n


def under(groups, unread, W, H):
    """그래프 안에 남은 옅은 칠 조각은 검은 선 밑으로(선을 덮어 희게 끊겨 보였다). 옮긴 수"""
    n = 0
    for g in list(unread):
        if g.get("type") != "group" or not g.get("items") or min(int(np.min(i["bgr"])) for i in g["items"] if i.get("bgr") is not None) < 170:
            continue
        b = edit.bbox(g, W, H)
        for t in groups:
            q = edit.bbox(t, W, H)
            if t.get("type") == "group" and len(t["items"]) >= 4 and q[0] - 2 <= b[0] and q[1] - 2 <= b[1] and b[2] <= q[2] + 2 and b[3] <= q[3] + 2:
                fill = next((i for i in t["items"] if i.get("bgr") is not None and int(np.min(i["bgr"])) > 170), None)      # 이웃한 칠과 같은 색으로
                for i in g["items"]:
                    if fill is not None and abs(int(np.mean(fill["bgr"])) - int(np.mean(i["bgr"]))) < 30:
                        i["bgr"] = np.array(fill["bgr"], np.uint8)
                t["items"][:0] = g["items"]
                unread[:] = [k for k in unread if k is not g]
                n += 1
                break
    return n
