"""폰용(arm64)에서만 꺼지는 계산을 하나씩 돌려 본다. 하나마다 새 프로세스에서 부른다"""
import os

import cv2
import numpy as np


def _lab(path):
    im = cv2.imread(path)
    k = 640.0 / max(im.shape[:2])
    sm = cv2.resize(im, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    return im, cv2.cvtColor(cv2.GaussianBlur(sm, (0, 0), 1.2).astype(np.float32) / 255, cv2.COLOR_BGR2LAB)


def names():
    return "neg hypstr hypcon hyp64 blur pct onepaper onepaper_nohyp paperish response paths halves smooth side quick_nohyp".split()


def _nohyp():
    np.hypot = lambda a, b: np.sqrt(np.ascontiguousarray(a) ** 2 + np.ascontiguousarray(b) ** 2)


def run(op, path):
    if op.startswith("guard"):
        import armguard
        i, n = op[5:].split("/")
        return armguard.run(os.path.join(os.path.dirname(path), "guard.json"), int(i), int(n))
    im, lab = _lab(path)
    h, w = im.shape[:2]
    gx, gy = np.meshgrid(np.linspace(0.1 * w, 0.9 * w, 31), np.linspace(0.1 * h, 0.9 * h, 45))
    G = np.stack([gx, gy], -1)
    if op == "neg":
        return str((-lab[..., 2]).mean())
    if op == "neg64":        # 여러 크기로 두 칸·세 칸 띄운 float64
        r = 0.0
        for n in (4096, 262144, 460800, 460802, 921600):
            for c in (2, 3):
                a = np.ones((n, c))
                r += (-a[:, c - 1]).sum() + np.abs(a[:, c - 1]).sum() + (a[:, c - 1] ** 2).sum()
        return str(r)
    if op == "hypstr":
        return str(np.hypot(lab[..., 1], lab[..., 2]).mean())
    if op == "hypcon":
        return str(np.hypot(lab[..., 1].copy(), lab[..., 2].copy()).mean())
    if op == "hyp64":
        return str(np.hypot(lab[..., 1].astype(np.float64), lab[..., 2].astype(np.float64)).mean())
    if op == "blur":
        return str(cv2.GaussianBlur(-lab[..., 2], (0, 0), 2).mean())
    if op == "pct":
        return str(np.percentile(lab[..., 0], (1, 99)))
    import onepaper as o
    if op == "onepaper":
        return str(type(o.quad(im, G)))
    _nohyp()
    if op == "onepaper_nohyp":
        return str(type(o.quad(im, G)))
    if op == "quick_nohyp":
        import quick
        return str(quick.scan(path, path + ".out.jpg", info={}))
    L, paper = lab[..., 0], o._paperish(lab)
    if op == "paperish":
        return str(paper.mean())
    L = np.ascontiguousarray(L)
    drop, step, gut, cut = o._response(L, paper)
    if op == "response":
        return str(drop.mean())
    W = L.shape[1]
    ps = o._paths(drop, W // 2, W - 9)
    if op == "paths":
        return str(len(ps))
    p = (np.linspace(0, 1, L.shape[0]) ** 2 * 60 + W * 0.6).astype(int)
    if op == "halves":
        return str(len(o._halves(drop, p, W // 2, W - 9)))
    if op == "smooth":
        return str(o._smooth(p.astype(np.float64), np.ones(len(p)))[:3])
    if op == "side":
        return str(len(o._side(L, paper)))
    return "?"
