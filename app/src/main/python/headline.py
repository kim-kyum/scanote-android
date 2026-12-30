"""굵은 큰 제목은 글자끼리 붙어 한 덩어리가 되고, 그 덩어리는 '줄에 낀 그림'으로 여겨 줄에서 빠졌다 → 제목이 글자·그림 토막으로 나뉘어
색도 모양도 들쭉날쭉했다(신문 '수학이라는 세상의 설계도를 펼치다', 1061). 빠진 덩어리에서 옆으로 이어 가며 한 줄을 다시 모으고, 스캔에서 바로 읽어 말이 되면 한 줄로 삼는다."""
import numpy as np


def rows(lines, comps, cand, gray, u, reader, white=0, limit=12):
    """lines(find_text_lines의 결과)에서 토막 난 제목을 한 줄로 바꾼 것과, 모은 줄의 글들"""
    import ranked
    X0, Y0, X1, Y1 = comps[:, 1], comps[:, 2], comps[:, 1] + comps[:, 3], comps[:, 2] + comps[:, 4]
    used = np.zeros(len(comps), bool)
    for l in lines:
        used[l["ids"]] = True
    ok = cand.copy()
    if white:
        ok &= comps[:, 0] != white
    # 씨앗: 줄에서 빠진, 제목 글자 높이의 덩어리(속이 꽉 찬 것은 칠·막대다)
    seed = [i for i in np.nonzero(ok & ~used & (comps[:, 4] >= 22 * u) & (comps[:, 4] <= 130 * u) & (comps[:, 3] >= 0.5 * comps[:, 4]))[0]
            if comps[i, 5] < 0.72 * comps[i, 3] * comps[i, 4]]
    seed.sort(key=lambda i: -int(comps[i, 3]))
    got, said, tried = [], [], 0
    for i in seed:
        if used[i] or tried >= limit:
            continue
        h = float(comps[i, 4])
        mid = (Y0 + Y1) / 2
        band = np.nonzero(ok & (mid > Y0[i] - 0.05 * h) & (mid < Y1[i] + 0.05 * h) & (comps[:, 4] <= 1.35 * h) & (Y0 > Y0[i] - 0.3 * h) & (Y1 < Y1[i] + 0.3 * h))[0]
        a, b, grow = int(X0[i]), int(X1[i]), True
        while grow:
            m = band[(X1[band] > a - 0.9 * h) & (X0[band] < b + 0.9 * h)]
            na, nb = min(a, int(X0[m].min())), max(b, int(X1[m].max()))
            grow = (na, nb) != (a, b)
            a, b = na, nb
        ids = band[(X0[band] >= a) & (X1[band] <= b)]
        y0, y1 = int(Y0[ids].min()), int(Y1[ids].max())
        if b - a < 2.5 * h:
            continue
        # 이미 이 줄보다 넓은 줄이 덮고 있으면 건드리지 않는다
        over = [l for l in lines if min(l["box"][2], b) > max(l["box"][0], a) and min(l["box"][3], y1) - max(l["box"][1], y0) > 0.3 * (l["box"][3] - l["box"][1])]
        if any(l["box"][0] < a - 4 or l["box"][2] > b + 4 or l["box"][1] < y0 - 0.2 * h or l["box"][3] > y1 + 0.2 * h for l in over):
            continue
        tried += 1
        best = None
        # 받침이 떨어진 큰 글자('송련소식'이 '소려소시'로 읽혔다): 바로 위아래에 붙은 조각까지 넣은 것도 읽어 더 확실한 쪽을 쓴다
        side = np.nonzero(ok & (X0 >= a - 4) & (X1 <= b + 4) & (comps[:, 4] <= 1.35 * h) & (Y0 < y1 + 0.2 * h) & (Y1 > y0 - 0.2 * h) & (Y1 < y1 + 0.95 * h) & (Y0 > y0 - 0.95 * h))[0]
        for ids_ in [ids] + ([np.union1d(ids, side)] if len(np.setdiff1d(side, ids)) else []):
            q = (int(X0[ids_].min()), int(Y0[ids_].min()), int(X1[ids_].max()), int(Y1[ids_].max()))
            soft, _ = ranked.gray_line(gray, q)
            if soft is None:
                continue
            v = reader.read(soft)
            t = "".join(v["words"])
            n = sum(c.isalnum() for c in t)
            cjk = sum("가" <= c <= "힣" for c in t)
            w = (q[2] - q[0]) / max(1.0, q[3] - q[1]) / max(1.0, cjk + 0.55 * (len(t) - cjk) + 0.3 * max(0, len(v["words"]) - 1))
            if v["conf"] < 90 or n < 4 or n < 0.8 * len(t) or not 0.5 <= w <= 1.5:
                continue
            if best and not (v["conf"] > best[0] + 0.5 or v["conf"] > best[0] - 1.5 and cjk == best[4]):      # 글자 수가 같으면 잉크를 더 담은 쪽
                continue
            best = (v["conf"], ids_, q, v, cjk)
        if best is None:
            continue
        _, ids, (a, y0, b, y1), v, _ = best
        over = [l for l in lines if min(l["box"][2], b) > max(l["box"][0], a) and min(l["box"][3], y1) - max(l["box"][1], y0) > 0.3 * (l["box"][3] - l["box"][1])]
        lines = [l for l in lines if not any(l is o for o in over)]
        used[ids] = True
        got.append(dict(ids=ids, box=(a, y0, b, y1)))
        said.append(" ".join(v["words"]))
    if got:
        lines = sorted(lines + got, key=lambda l: ((l["box"][1] + l["box"][3]) / 2, l["box"][0]))
    return lines, said


def unpole(found, comps, u):
    """글 옆의 가는 세로줄(신문 인터뷰의 Q와 A를 잇는 선)에 묶여 두 줄이 한 덩어리가 된 것: 세로줄을 떼고 줄마다 나눈다.
    두 줄짜리 덩어리는 아무도 읽지 못해 질문 네 개가 통째로 사라졌다. (새 줄 목록, 나눈 수). 뗀 세로줄은 도형으로 남는다"""
    hs = [l["box"][3] - l["box"][1] for l in found if len(l["ids"]) >= 6]
    if len(hs) < 5:
        return found, 0
    hm, out, n = float(np.median(hs)), [], 0
    for l in found:
        x0, y0, x1, y1 = l["box"]
        ids = np.asarray(l["ids"])
        if y1 - y0 < 1.6 * hm or len(ids) < 6 or x1 - x0 < 3 * hm:
            out.append(l)
            continue
        w, h = comps[ids, 3], comps[ids, 4]
        pole = (w < 0.32 * hm) & (h > 1.25 * hm) & (h > 5 * w)
        rest = ids[~pole]
        if not pole.any() or pole.sum() > 3 or len(rest) < 4:
            out.append(l)
            continue
        a, b = comps[rest, 2], comps[rest, 2] + comps[rest, 4]
        rows = []
        for i in np.argsort(a):                           # 위아래로 겹치는 조각끼리 한 줄
            if rows and a[i] < rows[-1][1] - 0.1 * hm:
                rows[-1][1] = max(rows[-1][1], int(b[i]))
                rows[-1][2].append(int(rest[i]))
            else:
                rows.append([int(a[i]), int(b[i]), [int(rest[i])]])
        for r in list(rows):                              # 마침표·받침 조각만 떨어진 것은 가까운 줄로
            if len(rows) > 1 and r[1] - r[0] < 0.4 * hm:
                q = min((k for k in rows if k is not r), key=lambda k: max(k[0] - r[1], r[0] - k[1]))
                q[0], q[1], q[2] = min(q[0], r[0]), max(q[1], r[1]), q[2] + r[2]
                rows = [k for k in rows if k is not r]
        if any(r[1] - r[0] > 1.6 * hm for r in rows):
            out.append(l)
            continue
        for r in rows:
            k = np.array(sorted(r[2]), ids.dtype)
            out.append(dict(l, ids=k, box=(int(comps[k, 1].min()), int(comps[k, 2].min()), int((comps[k, 1] + comps[k, 3]).max()), int((comps[k, 2] + comps[k, 4]).max()))))
        n += 1
    return out, n
