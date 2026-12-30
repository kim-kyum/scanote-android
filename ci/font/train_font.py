"""글꼴 고르기 모델: 글자 줄 그림(높이 48) → 128칸 숫자(닮은 글꼴끼리 가깝다). 처음부터 배운다. 앱은 이 숫자를 글꼴마다의 대표값(font_proto)과 견줘 후보를 고른다.
사용: python train_font.py --fonts <폴더> --lex <py 폴더> --out <폴더> --minutes 85 [--init 지난.npz] [--avg a.npz b.npz …]"""
import argparse, math, os, random, time
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as TF
from torch.utils.data import DataLoader, Dataset
import gen_font

HERE = os.path.dirname(os.path.abspath(__file__))


class Block(nn.Module):
    def __init__(s, a, b, st):
        super().__init__()
        s.c1, s.n1 = nn.Conv2d(a, a, 5, st, 2, groups=a, bias=False), nn.GroupNorm(1, a)
        s.c2, s.c3 = nn.Conv2d(a, 3 * a, 1), nn.Conv2d(3 * a, b, 1)
        s.sk = nn.Conv2d(a, b, 1) if a != b else None
        s.g = nn.Parameter(torch.full((1, b, 1, 1), .3)); s.st = st

    def forward(s, x):
        y = s.c3(TF.relu(s.c2(s.n1(s.c1(x))))) * s.g
        if s.st != 1: x = TF.avg_pool2d(x, 2, 2, ceil_mode=False)
        return y[..., :x.shape[-2], :x.shape[-1]] + (s.sk(x) if s.sk is not None else x)


class Net(nn.Module):
    def __init__(s, dim=128):
        super().__init__()
        s.stem = nn.Conv2d(1, 32, 5, 2, 2)                       # 48 → 24. 획의 끝 모양을 보아야 하므로 천천히 줄인다
        s.a = nn.ModuleList([Block(32, 48, 1), Block(48, 48, 1), Block(48, 96, 2), Block(96, 96, 1), Block(96, 96, 1), Block(96, 192, 2), Block(192, 192, 1), Block(192, 192, 1)])
        s.n = nn.GroupNorm(1, 192); s.p = nn.Conv2d(192, 256, 1)
        s.f = nn.Linear(512, dim)

    def forward(s, x, w=None):
        """w: 줄마다 참 너비(뒤는 빈 채움)"""
        x = TF.relu(s.stem(x))
        for b in s.a: x = b(x)
        x = TF.relu(s.p(s.n(x))).flatten(2)                     # (B, 256, 6*W')
        if w is None:
            m = x.mean(2); v = (x * x).mean(2) - m * m
        else:
            W = x.shape[2] // 6
            k = (torch.arange(W)[None] < (w[:, None] + 7) // 8).float().repeat(1, 6)[:, None]
            c = k.sum(2); m = (x * k).sum(2) / c; v = (x * x * k).sum(2) / c - m * m
        z = s.f(torch.cat([m, (v.clamp(min=0) + 1e-4).sqrt()], 1))
        return z / (z * z).sum(1, keepdim=True).clamp(min=1e-8).sqrt()


class DS(Dataset):
    def __init__(s, o, bs): s.o, s.bs, s.L = o, bs, None
    def __len__(s): return 10 ** 8
    def __getitem__(s, i):
        if s.L is None: s.L = gen_font.Lines(s.o.fonts, s.o.lex, HERE + "/classes.txt")
        r = random.Random(s.o.seed * 1000003 + i)
        return pack([s.L.sample(r) for _ in range(s.bs)])


def pack(B):
    W = max(b[0].shape[1] for b in B); W = -(-W // 8) * 8
    x = np.ones((len(B), 1, 48, W), np.float32)
    for k, (im, _) in enumerate(B): x[k, 0, :, :im.shape[1]] = im
    return torch.from_numpy(x), torch.tensor([b[0].shape[1] for b in B]), torch.tensor([b[1] for b in B])


def family(n): return n.split("-")[0].lower()


@torch.no_grad()
def ev(net, C, T, L, note):
    """한 줄로 맞힌 비율, 같은 집안(굵기만 다름)까지, 다섯·열둘 안에 든 비율, 같은 글꼴 다섯 줄을 모아 맞힌 비율"""
    net.eval(); E, Y = [], []
    for i in range(0, len(T), 32):
        x, w, y = pack(T[i:i + 32]); E.append(net(x, w)); Y.append(y)
    E, Y = torch.cat(E), torch.cat(Y); ok = torch.tensor(L.ok); Cn = TF.normalize(C, dim=1)
    S = torch.full((len(Y), len(C)), -9.); S[:, ok] = (E @ Cn.T)[:, ok]
    top = S.topk(12, 1)[1]; hit = top == Y[:, None]
    fam = np.mean([family(L.cls[a]) == family(L.cls[b]) for a, b in zip(top[:, 0].tolist(), Y.tolist())])
    g = S.view(-1, 5, S.shape[1]).mean(1); gy = Y[::5]; gt = g.topk(5, 1)[1] == gy[:, None]
    kk = torch.tensor([y in L.ko for y in Y.tolist()])
    print(f"[{note}] 한 줄 {100 * hit[:, 0].float().mean():.1f}% 집안 {100 * fam:.1f}% 5안 {100 * hit[:, :5].any(1).float().mean():.1f}% 12안 {100 * hit.any(1).float().mean():.1f}% | "
          f"한글 글꼴 한 줄 {100 * hit[kk, 0].float().mean():.1f}% 12안 {100 * hit[kk].any(1).float().mean():.1f}% | 다섯 줄 모아 {100 * gt[:, 0].float().mean():.1f}% 5안 {100 * gt.any(1).float().mean():.1f}%", flush=True)
    net.train()


def dump(net, C, out, P):
    v = {k: t.detach().numpy().astype(np.float32) for k, t in P.items()}
    np.savez(out + "/last.npz", **v)
    net.eval()
    torch.onnx.export(net, (torch.ones(1, 1, 48, 160),), out + "/font.onnx", input_names=["x"], output_names=["e"], dynamic_axes={"x": {0: "n", 3: "w"}, "e": {0: "n"}}, opset_version=13, dynamo=False)
    import onnxruntime as ort
    x = torch.rand(1, 1, 48, 232) * 2 - 1
    with torch.no_grad(): d = float(np.abs(ort.InferenceSession(out + "/font.onnx").run(None, {"x": x.numpy()})[0] - net(x).numpy()).max())
    print("ONNX와 차이", d, "크기", os.path.getsize(out + "/font.onnx"), flush=True)


def main():
    ap = argparse.ArgumentParser()
    for a in ("fonts", "lex", "out", "init"): ap.add_argument("--" + a, default="")
    ap.add_argument("--minutes", type=float, default=5); ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--bs", type=int, default=48)
    ap.add_argument("--n", type=int, default=400); ap.add_argument("--seed", type=int, default=1); ap.add_argument("--span", type=float, nargs=2, default=(0, 1)); ap.add_argument("--avg", nargs="*", default=[])
    o = ap.parse_args()
    os.makedirs(o.out, exist_ok=True); cv2.setNumThreads(1); torch.manual_seed(7)
    L = gen_font.Lines(o.fonts, o.lex, HERE + "/classes.txt"); r = random.Random(4242)
    T = [L.sample(r, j) for j in [r.choice(L.ok) for _ in range(o.n)] for _ in range(5)]      # 글꼴 하나에 다섯 줄씩
    net, C = Net(), nn.Parameter(TF.normalize(torch.randn(len(L.cls), 128), dim=1))
    P = dict(net.state_dict(keep_vars=True)); P["_C"] = C
    print("글꼴", len(L.ok), "한글", len(L.ko), "값", sum(p.numel() for p in net.parameters()), flush=True)
    if o.avg or o.init:
        Z = [np.load(p) for p in (o.avg or [o.init])]
        for k, p in P.items(): p.data.copy_(torch.from_numpy(np.mean([z[k] for z in Z], 0)))
        ev(net, C.data, T, L, f"{len(o.avg)}대 평균" if o.avg else "받은 것")
        if o.avg: dump(net, C, o.out, P); return
    ema = {k: p.detach().clone() for k, p in P.items()}
    opt = torch.optim.AdamW([dict(params=[p for k, p in P.items() if p.dim() > 1 and k != "_C"], weight_decay=.02), dict(params=[p for k, p in P.items() if p.dim() <= 1 or k == "_C"], weight_decay=0)], o.lr)
    dl = DataLoader(DS(o, o.bs), None, num_workers=3, prefetch_factor=6, timeout=600, worker_init_fn=lambda _: cv2.setNumThreads(1))
    torch.set_num_threads(max(1, (os.cpu_count() or 2) - 1)); torch.set_flush_denormal(True)
    t0 = tl = time.time(); end = t0 + o.minutes * 60; tot = acc = cnt = 0
    bad = torch.ones(len(L.cls), dtype=torch.bool); bad[L.ok] = False
    for it, (x, w, y) in enumerate(dl):
        fr = 1 - (end - time.time()) / (o.minutes * 60)
        if fr >= 1: break
        lr = o.lr * min(1, (it + 1) / 200) * (.5 + .5 * math.cos(math.pi * (o.span[0] + (o.span[1] - o.span[0]) * fr))) + 1e-6
        for g in opt.param_groups: g["lr"] = lr
        s = 24 * net(x, w) @ TF.normalize(C, dim=1).T
        loss = TF.cross_entropy(s.masked_fill(bad, -1e4), y)
        opt.zero_grad(); loss.backward()
        gn = nn.utils.clip_grad_norm_(list(P.values()), 2.0)
        if not torch.isfinite(gn): continue
        opt.step()
        with torch.no_grad():
            q = min(.999, (it + 1) / (it + 10))
            for k, p in P.items(): ema[k].lerp_(p, 1 - q)
        tot += float(loss.detach()); acc += float((s.argmax(1) == y).float().mean()); cnt += 1
        if time.time() - tl > 180:
            print(f"{(time.time() - t0) / 60:.0f}분 {it}걸음 {it * o.bs}줄 loss {tot / cnt:.3f} 맞힘 {100 * acc / cnt:.1f}% lr {lr:.1e}", flush=True); tot = acc = cnt = 0; tl = time.time()
    for k, p in P.items(): p.data.copy_(ema[k])
    ev(net, C.data, T, L, "배운 뒤"); dump(net, C, o.out, P); print("줄", it * o.bs, flush=True)


if __name__ == "__main__":
    main()
