"""앱의 한국어 줄 읽기 모델(PP-OCRv5 korean mobile rec, Apache-2.0)을 합성 시험지 줄로 이어 배운다. CI(.github/workflows/rec.yml)에서 돌린다.
모델 구조는 그대로 두고 값만 바꾼다: ONNX 그래프를 그대로 torch로 돌리며 배우고, 배운 값을 원래 ONNX에 되넣는다(앱 실행 코드는 그대로).
글자표에 없던 기호(⑪, ㉠, △ …)는 마지막 층에 칸을 더한다. 띄어쓰기는 늘 끝 칸이다.
사용: python train_rec.py --model ko_rec.onnx --dict ko_rec_dict.txt --fonts <폴더> --lex <py 폴더> --out <폴더> --minutes 300 [--init 지난.npz]"""
import argparse, math, os, random, time
import cv2
import numpy as np
import onnx
from onnx import helper, numpy_helper as nh
import torch
import torch.nn.functional as TF
from torch.utils.data import DataLoader, Dataset
import gen

FC = ("linear_8.w_0", "linear_8.b_0")
JM = {0x1100 + i: ord(c) for i, c in enumerate("ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ")}


class Net(torch.nn.Module):
    def __init__(self, m, extra):
        super().__init__()
        self.nodes, self.k, P = [], {}, {}
        for n in m.graph.node:
            if n.op_type == "Constant":
                v = nh.to_array(n.attribute[0].t)
                if v.dtype == np.float32 and v.size > 1:
                    P[n.output[0]] = v.copy()
                else:
                    self.k[n.output[0]] = torch.from_numpy(np.array(v))
            else:
                self.nodes.append((n.op_type, list(n.input), list(n.output), {a.name: helper.get_attribute_value(a) for a in n.attribute}))
        stat = {i for t, a, _, _ in self.nodes if t == "BatchNormalization" for i in a[3:]}      # 묶음 정규화의 통계는 얼린다
        w, b = P[FC[0]], P[FC[1]]
        rs = np.random.RandomState(0)
        add = np.stack([w[:, near] * .6 + rs.randn(w.shape[0]) * w.std() * .3 for near in extra], 1).astype(np.float32) if extra else w[:, :0]
        P[FC[0]] = np.concatenate([w[:, :-1], add, w[:, -1:]], 1)
        P[FC[1]] = np.concatenate([b[:-1], np.float32([b[n] - 1 for n in extra]), b[-1:]])
        self.names = list(P)
        self.p = torch.nn.ParameterList([torch.nn.Parameter(torch.from_numpy(P[k]), requires_grad=k not in stat) for k in self.names])

    def forward(self, x, logits=True):
        e = dict(self.k)
        e.update(zip(self.names, self.p))
        e["x"] = x
        for t, i, o, a in self.nodes:
            v = [e[q] for q in i]
            if t == "Identity": r = v[0]
            elif t == "Conv": r = TF.conv2d(v[0], v[1], v[2] if len(v) > 2 else None, a["strides"], a["pads"][:2], a["dilations"], a["group"])
            elif t == "BatchNormalization": r = TF.batch_norm(v[0], v[3], v[4], v[1], v[2], False, 0.1, a["epsilon"])
            elif t == "Reshape":
                s = [int(q) for q in v[1]]
                r = v[0].reshape([v[0].shape[j] if q == 0 else q for j, q in enumerate(s)])
            elif t == "Add": r = v[0] + v[1]
            elif t == "Sub": r = v[0] - v[1]
            elif t == "Mul": r = v[0] * v[1]
            elif t == "Div": r = v[0] / v[1]
            elif t == "Pow": r = v[0] ** v[1]
            elif t == "Sqrt": r = v[0].clamp_min(0).sqrt()
            elif t == "MatMul": r = v[0] @ v[1]
            elif t == "HardSigmoid": r = (v[0] * a["alpha"] + a["beta"]).clamp(0, 1)
            elif t == "Sigmoid": r = v[0].sigmoid()
            elif t == "Relu": r = v[0].relu()
            elif t == "GlobalAveragePool": r = v[0].mean((2, 3), keepdim=True)
            elif t == "AveragePool": r = TF.avg_pool2d(v[0], a["kernel_shape"], a["strides"], count_include_pad=False)
            elif t == "ReduceMean": r = v[0].mean(tuple(a["axes"]), keepdim=bool(a.get("keepdims", 1)))
            elif t == "Unsqueeze":
                r = v[0]
                for q in sorted(a["axes"]): r = r.unsqueeze(q)
            elif t == "Squeeze":
                r = v[0]
                for q in sorted(a["axes"], reverse=True): r = r.squeeze(q)
            elif t == "Shape": r = torch.tensor(v[0].shape)
            elif t == "Slice":
                r = v[0]
                for ax, s, q in zip(a["axes"], a["starts"], a["ends"]): r = r[(slice(None),) * ax + (slice(s, q),)]
            elif t == "Concat": r = torch.cat([torch.as_tensor(q).to(v[0].dtype) for q in v], a["axis"])
            elif t == "Transpose": r = v[0].permute(a["perm"])
            elif t == "Softmax":
                if o[0] == "fetch_name_0" and logits:
                    return v[0]
                # opset 7의 Softmax는 그 축부터 뒤를 한 줄로 펴서 센다(여기서는 늘 마지막 축이라 같다)
                r = v[0].softmax(a["axis"])
            else: raise NotImplementedError(t)
            e[o[0]] = r
        return e["fetch_name_0"]


def save(m, net, path, names_vals):
    q = onnx.ModelProto(); q.CopyFrom(m)
    for n in q.graph.node:
        if n.op_type == "Constant" and n.output[0] in names_vals:
            n.attribute[0].t.CopyFrom(nh.from_array(names_vals[n.output[0]], n.attribute[0].t.name))
    q.graph.output[0].type.tensor_type.shape.dim[2].dim_value = names_vals[FC[1]].shape[0]
    onnx.save(q, path)


def decode(ids, table):
    out, last = [], 0
    for c in ids:
        if c and c != last:
            out.append(table[c].translate(JM))
        last = c
    return "".join(out)


def dist(a, b):
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        p, d[0] = d[0], i
        for j, y in enumerate(b, 1):
            p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (x != y))
    return d[-1]


def ev(path, table, sets, note):
    """합성 시험 줄 점수: 글자 틀림 %, 빈칸 틀림, 기호마다 맞힌 비율"""
    import onnxruntime as ort
    s, sym, line = ort.InferenceSession(path), {}, []
    for k, S in sets.items():
        e = n = e2 = 0
        for im, t in S:
            w = -(-max(im.shape[1], 64) // 32) * 32
            x = np.ones((1, 3, 48, w), np.float32); x[0, :, :, :im.shape[1]] = im
            y = decode(s.run(None, {"x": x})[0][0].argmax(-1).tolist(), table)
            a, b = t.replace(" ", ""), y.replace(" ", "")
            e += dist(a, b); n += len(a); e2 += abs(t.count(" ") - y.strip().count(" "))
            for c in set(a) & set(gen.NEW + gen.JAMO):
                q = sym.setdefault(c, [0, 0]); q[0] += min(a.count(c), b.count(c)); q[1] += a.count(c)
        line.append(f"{k} {100 * e / max(1, n):.2f}% (빈칸 {e2 / len(S):.2f})")
    g = sum(v[0] for v in sym.values()) / max(1, sum(v[1] for v in sym.values()))
    bad = sorted(sym.items(), key=lambda v: v[1][0] / v[1][1])[:25]
    print(f"[{note}] 글자 틀림: " + ", ".join(line) + f" | 기호 맞힘 {100 * g:.1f}% | 약한 기호 " + " ".join(f"{c}{v[0]}/{v[1]}" for c, v in bad), flush=True)


class DS(Dataset):
    def __init__(s, o, idx, seed): s.o, s.idx, s.seed, s.F = o, idx, seed, None
    def __len__(s): return 10 ** 7
    def __getitem__(s, i):
        if s.F is None:
            s.F, s.W = gen.Fonts(s.o.fonts), gen.Words(s.o.lex + "/ko_lex.txt.gz", s.o.lex + "/ko_school.txt")
        r = random.Random(s.seed * 7919 + i * 1000003)
        n = r.choice((2, 5, 5, 9, 9, 16, 16, 28, 28))
        S, tot, mx = [], 0, 0
        while len(S) < 40:
            im, t = gen.sample(r, s.F, s.W, n=n)
            y = [s.idx[c] for c in t if c in s.idx]
            if not y: continue
            mx = max(mx, im.shape[1])
            if S and mx * (len(S) + 1) > 13000: break
            S.append((im, y))
        mx = max(im.shape[1] for im, _ in S)
        w = -(-max(mx + r.choice((0, 0, 32)), 64) // 32) * 32
        x = np.ones((len(S), 1, 48, w), np.float32)
        for k, (im, _) in enumerate(S): x[k, 0, :, :im.shape[1]] = im
        return torch.from_numpy(x), torch.tensor([c for _, y in S for c in y]), torch.tensor([len(y) for _, y in S])


def main():
    ap = argparse.ArgumentParser()
    for a in ("model", "dict", "fonts", "lex", "out", "init"): ap.add_argument("--" + a, default="")
    ap.add_argument("--minutes", type=float, default=5); ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--n", type=int, default=250); ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--span", type=float, nargs=2, default=(0, 1))      # 여러 회로 나눠 배울 때 전체 진도에서 이번 회의 처음과 끝
    ap.add_argument("--avg", nargs="*", default=[])       # 배우지 않고, 여러 대가 배운 값(npz)을 평균 내 채점만
    o = ap.parse_args()
    os.makedirs(o.out, exist_ok=True); cv2.setNumThreads(1); torch.manual_seed(o.seed)
    d = open(o.dict, encoding="utf-8").read().split("\n")
    old = [""] + d + [" "]
    new = [c for c in gen.NEW if c not in d]
    near = [old.index("①") if c in gen.CIRC + gen.HANC + gen.HANG + "ⓐⓑⓒⓓⓔ○◎" else old.index("□") for c in new]
    table = [""] + d + new + [" "]
    idx = {}
    for i, c in enumerate(table):
        if i: idx.setdefault(c, i)
    print("더한 글자", len(new), "".join(new), "모두", len(table), flush=True)
    open(o.out + "/ko_rec_dict.txt", "w", encoding="utf-8", newline="\n").write("\n".join(d + new))
    m = onnx.load(o.model)
    # 그래프를 옮긴 것이 원래와 같은지
    import onnxruntime as ort
    x = np.random.RandomState(0).rand(2, 3, 48, 160).astype(np.float32) * 2 - 1
    with torch.no_grad(): a = Net(m, [])(torch.from_numpy(x), logits=False).numpy()
    b = ort.InferenceSession(o.model).run(None, {"x": x})[0]
    print("옮긴 모델과 원래 모델의 가장 큰 차이", float(np.abs(a - b).max()), flush=True); assert np.abs(a - b).max() < 1e-3
    F, W, sets = gen.Fonts(o.fonts), gen.Words(o.lex + "/ko_lex.txt.gz", o.lex + "/ko_school.txt"), {}
    for k, kind, hard in (("본문", "ko", False), ("흐린 본문", "ko", True), ("기호", "sym", False), ("선지", "choice", False), ("낱기호", "soup", False), ("영어", "en", False)):
        r = random.Random(99); sets[k] = [gen.sample(r, F, W, kind, None, hard) for _ in range(o.n)]
    ev(o.model, old, sets, "배우기 전")
    net = Net(m, near)
    if o.init:
        z = np.load(o.init)
        for n_, p in zip(net.names, net.p): p.data.copy_(torch.from_numpy(z[n_]))
        print("이어서 배움", o.init, flush=True)
    if o.avg:
        Z = [np.load(p) for p in o.avg]
        v = {n_: np.mean([z[n_] for z in Z], 0).astype(np.float32) for n_ in net.names}
        for i, z in enumerate(Z[:1]):
            save(m, net, o.out + "/ko_rec.onnx", {n_: z[n_].astype(np.float32) for n_ in net.names}); ev(o.out + "/ko_rec.onnx", table, sets, f"한 대만 {len(Z)}대 중")
        save(m, net, o.out + "/ko_rec.onnx", v); np.savez(o.out + "/last.npz", **v); ev(o.out + "/ko_rec.onnx", table, sets, "평균")
        return
    P0 = [p.detach().clone() for p in net.p]
    ema = [p.detach().clone() for p in net.p]
    opt = torch.optim.AdamW([{"params": [p for n_, p in zip(net.names, net.p) if p.requires_grad and n_ not in FC], "k": 1},
                             {"params": [p for n_, p in zip(net.names, net.p) if n_ in FC], "k": 3}], o.lr, weight_decay=0)     # 새 기호 칸이 든 마지막 층은 빨리
    dl = DataLoader(DS(o, idx, o.seed), None, num_workers=2, prefetch_factor=4, timeout=300, worker_init_fn=lambda _: cv2.setNumThreads(1))
    torch.set_num_threads(max(1, (os.cpu_count() or 2) - 1)); torch.set_flush_denormal(True)
    t0 = time.time(); end = t0 + o.minutes * 60; tot = seen = cnt = 0; tl = t0; evn = 1
    vals = lambda q: {n_: v.numpy().astype(np.float32) for n_, v in zip(net.names, q)}
    for it, (x, y, ln) in enumerate(dl):
        fr = 1 - (end - time.time()) / (o.minutes * 60)
        if fr >= 1: break
        lr = o.lr * min(1, (it + 1) / 60) * (.5 + .5 * math.cos(math.pi * (o.span[0] + (o.span[1] - o.span[0]) * fr))) + 2e-6
        for g in opt.param_groups: g["lr"] = lr * g["k"]
        lp = net(x.expand(-1, 3, -1, -1)).log_softmax(-1).transpose(0, 1)
        loss = TF.ctc_loss(lp, y, torch.full((x.shape[0],), lp.shape[0]), ln, blank=0, zero_infinity=True)
        opt.zero_grad(); loss.backward()
        gn = torch.nn.utils.clip_grad_norm_([p for p in net.p if p.requires_grad], 2.0)
        if not torch.isfinite(gn): print("건너뜀", it, flush=True); continue
        opt.step()
        with torch.no_grad():
            q = min(.999, (it + 1) / (it + 10))
            for p, p0, e, n_ in zip(net.p, P0, ema, net.names):
                if p.requires_grad and n_ not in FC: p.lerp_(p0, lr * .2)      # 처음 값에서 너무 멀어지지 않게(배운 것을 잊지 않게)
                e.lerp_(p, 1 - q)
        tot += float(loss); cnt += 1; seen += x.shape[0]
        if time.time() - tl > 120:
            print(f"{(time.time() - t0) / 60:.0f}분 {it}걸음 {seen}줄 loss {tot / cnt:.4f} lr {lr:.1e}", flush=True); tot = cnt = 0; tl = time.time()
        if o.minutes > 100 and fr > evn / 5:
            evn += 1; save(m, net, o.out + "/ko_rec.onnx", vals(ema)); np.savez(o.out + "/last.npz", **vals(ema)); ev(o.out + "/ko_rec.onnx", table, sets, f"{fr * 100:.0f}%")
    save(m, net, o.out + "/ko_rec.onnx", vals(ema)); np.savez(o.out + "/last.npz", **vals(ema))
    ev(o.out + "/ko_rec.onnx", table, sets, "배운 뒤")
    print("줄", seen, "분당", seen / ((time.time() - t0) / 60), flush=True)


if __name__ == "__main__":
    main()
