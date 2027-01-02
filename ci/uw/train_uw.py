"""종이 펴기 모델(UVDoc, PaddlePaddle/UVDoc_onnx, Apache-2.0)을 만든 사진으로 이어 배운다: 옆쪽이 딸려 온 펼친 책·신문에서 골까지만, 골 쪽 급한 휨까지.
모델 구조는 그대로 두고 값만 바꿔 원래 ONNX에 되넣는다.
사용: python train_uw.py --model unwarp.onnx --fonts <폴더> --out <폴더> --minutes 65 [--init 지난.npz | --avg a.npz b.npz …]"""
import argparse, math, os, time
import cv2
import numpy as np
import onnx
from onnx import helper, numpy_helper as nh
import torch
import torch.nn.functional as TF
from torch.utils.data import DataLoader, Dataset
import gen_uw

OUT = "Add.83"


class Net(torch.nn.Module):
    def __init__(s, m):
        super().__init__()
        s.k, P, s.nodes = {}, {}, []
        for t in m.graph.initializer:
            v = nh.to_array(t)
            if v.dtype == np.float32 and v.size > 1: P[t.name] = v.copy()
            else: s.k[t.name] = torch.from_numpy(np.array(v))
        need, use = {OUT}, []
        for n in reversed(m.graph.node):                            # 격자까지 필요한 마디만
            if set(n.output) & need:
                need |= set(n.input); use.append(n)
        for n in reversed(use):
            s.nodes.append((n.op_type, list(n.input), list(n.output), {a.name: helper.get_attribute_value(a) for a in n.attribute}))
        of = {o[0]: i[0] for t, i, o, _ in s.nodes if t == "Identity" and i}          # 값이 Identity를 거쳐 들어간다
        def root(x):
            while x in of: x = of[x]
            return x
        stat = {root(i) for t, a, _, _ in s.nodes if t == "BatchNormalization" for i in a[3:]}
        s.names = [k for k in P if k in need]
        s.p = torch.nn.ParameterList([torch.nn.Parameter(torch.from_numpy(P[k]), requires_grad=k not in stat) for k in s.names])

    def forward(s, x):
        e = dict(s.k); e.update(zip(s.names, s.p)); e["image"] = x
        for t, i, o, a in s.nodes:
            v = [e[q] if q else None for q in i]
            if t == "Identity": r = v[0]
            elif t == "Conv": r = TF.conv2d(v[0], v[1], v[2] if len(v) > 2 else None, a["strides"], a["pads"][:2], a["dilations"], a["group"])
            elif t == "BatchNormalization": r = TF.batch_norm(v[0], v[3], v[4], v[1], v[2], False, 0.1, a["epsilon"])
            elif t == "Add": r = v[0] + v[1]
            elif t == "Relu": r = v[0].relu()
            elif t == "PRelu": r = torch.where(v[0] > 0, v[0], v[0] * v[1].reshape(1, -1, 1, 1) if v[1].numel() > 1 else v[0] * v[1].reshape(()))
            elif t == "Pad":
                p = [int(q) for q in v[1]]; n = len(p) // 2
                q = [z for d in range(n - 1, -1, -1) for z in (p[d], p[d + n])]
                md = a.get("mode", b"constant").decode()
                if md == "constant": r = TF.pad(v[0], q)
                else:                                                # 5차원 그림(paddle의 pad3d)은 4차원으로 펴서 채운다. 앞쪽 차원은 채울 것이 없어야 한다
                    assert not any(q[4:]), q
                    h = v[0].shape; r = TF.pad(v[0].flatten(0, -4) if len(h) > 4 else v[0], q[:4], mode={"edge": "replicate", "reflect": "reflect"}[md])
                    r = r.reshape(*h[:-2], *r.shape[-2:])
            elif t == "Shape": r = torch.tensor(v[0].shape)
            elif t == "Slice":
                r = v[0]
                ax = v[3].tolist() if len(v) > 3 and v[3] is not None else range(len(v[1]))
                for d, b, c in zip(ax, v[1].tolist(), v[2].tolist()): r = r[(slice(None),) * d + (slice(b, c),)]
            elif t == "Concat": r = torch.cat([torch.as_tensor(q) for q in v], a["axis"])
            elif t == "Reshape": r = v[0].reshape([v[0].shape[j] if int(q) == 0 else int(q) for j, q in enumerate(v[1])])
            elif t == "Transpose": r = v[0].permute(a["perm"])
            elif t in ("Squeeze", "Unsqueeze"):
                r = v[0]
                for q in sorted(v[1].reshape(-1).tolist(), reverse=t == "Squeeze"): r = r.squeeze(q) if t == "Squeeze" else r.unsqueeze(q)
            elif t == "Resize":
                r = TF.interpolate(v[0], size=[int(q) for q in v[3][-2:]], mode="bilinear", align_corners=a["coordinate_transformation_mode"] == b"align_corners")
            else: raise NotImplementedError(t)
            e[o[0]] = r
        return e[OUT]


def save(m, vals, path):
    q = onnx.ModelProto(); q.CopyFrom(m)
    for t in q.graph.initializer:
        if t.name in vals: t.CopyFrom(nh.from_array(vals[t.name], t.name))
    onnx.save(q, path)


def tests(P, n):
    q = np.random.default_rng(12345)
    return {k + ("·흰 책상" if d else ""): [gen_uw.sample(q, P, k, d) for _ in range(n)] for d in (False, True) for k in ("spread", "single")}


def ev(path, S, note):
    """격자의 평균 어긋남(그림 폭의 %), 옆쪽을 넣거나 덜 넣은 쪽(골 쪽 변이 3% 넘게 어긋남), 줄이 굽은 만큼(가로 격자선의 남은 휨 px)"""
    import onnxruntime as ort
    s = ort.InferenceSession(path); L = []
    for k, T in S.items():
        d, side, big = [], [], 0
        for im, y, w in T:
            g = s.run([OUT], {"image": (im.astype(np.float32) / 255).transpose(2, 0, 1)[None]})[0].reshape(2, 45, 31)
            e = (g.transpose(1, 2, 0) + 1) / 2 - y
            d.append(float((np.abs(e).mean(-1) * w).sum() / w.sum()))
            b = max(float(np.abs(e[:, c, 0]).mean()) for c in (0, -1)); side.append(b); big += b > .03
        L.append(f"{k} 어긋남 {100 * np.mean(d):.2f}% 옆 변 {100 * np.mean(side):.2f}% 틀린 쪽 {big}/{len(T)}")
    print(f"[{note}] " + " | ".join(L), flush=True)


class DS(Dataset):
    def __init__(s, fonts, seed, bs): s.f, s.seed, s.bs, s.P = fonts, seed, bs, None
    def __len__(s): return 10 ** 7
    def __getitem__(s, i):
        if s.P is None: s.P = gen_uw.Pages(s.f, s.seed * 100 + i)
        q = np.random.default_rng(s.seed * 1000003 + i)
        B = [gen_uw.sample(q, s.P) for _ in range(s.bs)]
        x = np.stack([b[0] for b in B]).astype(np.float32).transpose(0, 3, 1, 2) / 255
        return torch.from_numpy(x), torch.from_numpy(np.stack([b[1] for b in B]) * 2 - 1).permute(0, 3, 1, 2), torch.from_numpy(np.stack([b[2] for b in B]))[:, None]


def main():
    ap = argparse.ArgumentParser()
    for a in ("model", "fonts", "out", "init"): ap.add_argument("--" + a, default="")
    ap.add_argument("--minutes", type=float, default=5); ap.add_argument("--lr", type=float, default=2e-4); ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--n", type=int, default=60); ap.add_argument("--seed", type=int, default=1); ap.add_argument("--span", type=float, nargs=2, default=(0, 1))
    ap.add_argument("--avg", nargs="*", default=[]); ap.add_argument("--check", type=int, default=0)
    o = ap.parse_args()
    if o.out: os.makedirs(o.out, exist_ok=True)
    cv2.setNumThreads(1); torch.manual_seed(o.seed)
    m = onnx.load(o.model); net = Net(m)
    import onnxruntime as ort
    if o.check:                                                    # 글꼴을 받기 전에: 옮긴 모델이 원래와 같고 기울기가 흐르는가
        q = np.random.default_rng(1)
        x = np.stack([cv2.GaussianBlur(q.random((712, 488, 3), np.float32), (0, 0), 9) for _ in range(2)]).transpose(0, 3, 1, 2)
        x = (x - x.min()) / (x.max() - x.min())
    else:
        T = tests(gen_uw.Pages(o.fonts, 4242, 24), o.n)
        x = np.stack([(b[0].astype(np.float32) / 255).transpose(2, 0, 1) for b in T["spread"][:2]])
    with torch.no_grad(): a = np.stack([net(torch.from_numpy(z[None])).numpy().reshape(2, 45, 31) for z in x])
    b = np.stack([ort.InferenceSession(o.model).run([OUT], {"image": z[None]})[0].reshape(2, 45, 31) for z in x])
    print("옮긴 모델과 원래 모델의 가장 큰 차이", float(np.abs(a - b).max()), "배우는 값", sum(p.numel() for p in net.p if p.requires_grad), flush=True)
    assert np.abs(a - b).max() < 2e-3
    if o.check:
        g = net(torch.from_numpy(x)); g.square().mean().backward()
        print("두 장 한꺼번에", tuple(g.shape), "차이", float(np.abs(g.detach().numpy().reshape(2, 2, 45, 31) - a).max()), "기울기 없는 값", sum(p.requires_grad and p.grad is None for p in net.p)); return
    ev(o.model, T, "배우기 전")
    if o.avg:
        Z = [np.load(p) for p in o.avg]
        v = {k: np.mean([z[k] for z in Z], 0).astype(np.float32) for k in net.names}
        save(m, v, o.out + "/unwarp.onnx"); np.savez(o.out + "/last.npz", **v); ev(o.out + "/unwarp.onnx", T, f"{len(Z)}대 평균"); return
    if o.init:
        z = np.load(o.init)
        for k, p in zip(net.names, net.p): p.data.copy_(torch.from_numpy(z[k]))
    ema = [p.detach().clone() for p in net.p]
    opt = torch.optim.AdamW([p for p in net.p if p.requires_grad], o.lr, weight_decay=0)
    dl = DataLoader(DS(o.fonts, o.seed, o.bs), None, num_workers=2, prefetch_factor=4, timeout=600, worker_init_fn=lambda _: cv2.setNumThreads(1))
    torch.set_num_threads(max(1, (os.cpu_count() or 2) - 1)); torch.set_flush_denormal(True)
    t0 = tl = time.time(); end = t0 + o.minutes * 60; tot = cnt = 0
    dx = lambda t: t[..., 1:] - t[..., :-1]
    dy = lambda t: t[..., 1:, :] - t[..., :-1, :]
    for it, (x, y, w) in enumerate(dl):
        fr = 1 - (end - time.time()) / (o.minutes * 60)
        if fr >= 1: break
        lr = o.lr * min(1, (it + 1) / 80) * (.5 + .5 * math.cos(math.pi * (o.span[0] + (o.span[1] - o.span[0]) * fr))) + 1e-6
        for g in opt.param_groups: g["lr"] = lr
        g = net(x).reshape(y.shape)
        ew = w.clone(); ew[..., [0, -1]] *= 2.5; ew[..., [0, -1], :] *= 2       # 테두리(어디까지가 이 쪽인가)를 더 무겁게
        l1 = ((g - y).abs() * ew).mean()
        # 이웃 칸과의 차이(휜 방향·정도)
        l2 = ((dx(g) - dx(y)).abs() * w[..., 1:]).mean() * 5 + ((dy(g) - dy(y)).abs() * w[..., 1:, :]).mean() * 5
        loss = l1 + l2
        opt.zero_grad(); loss.backward()
        gn = torch.nn.utils.clip_grad_norm_([p for p in net.p if p.requires_grad], 1.0)
        if not torch.isfinite(gn): continue
        opt.step()
        with torch.no_grad():
            q = min(.998, (it + 1) / (it + 10))
            for p, e in zip(net.p, ema): e.lerp_(p, 1 - q)
        tot += float(l1.detach()); cnt += 1
        if time.time() - tl > 180:
            print(f"{(time.time() - t0) / 60:.0f}분 {it}걸음 {it * o.bs}장 어긋남 {100 * tot / cnt / 2:.2f}% lr {lr:.1e}", flush=True); tot = cnt = 0; tl = time.time()
    v = {k: p.numpy().astype(np.float32) for k, p in zip(net.names, ema)}
    save(m, v, o.out + "/unwarp.onnx"); np.savez(o.out + "/last.npz", **v); ev(o.out + "/unwarp.onnx", T, "배운 뒤"); print("걸음", it, flush=True)


if __name__ == "__main__":
    main()
