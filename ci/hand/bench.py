"""학습 속도 재기: 구조마다 한 걸음(앞+뒤)이 몇 초인지. GitHub 실행기에서만 뜻이 있다"""
import sys
import time

import torch
from train_hand import build_net, build_net2

torch.set_num_threads(int(sys.argv[1]) if len(sys.argv) > 1 else 4)
torch.set_flush_denormal(True)
print(open("/proc/cpuinfo").read().split("model name")[1].split("\n")[0], torch.__version__, torch.backends.mkldnn.is_available(), torch.get_num_threads())
for name, mk in (("old", build_net), ("c24", lambda: build_net2((24, 48, 80, 112))), ("c16", lambda: build_net2((16, 40, 64, 96))), ("c32", lambda: build_net2((32, 64, 96, 128)))):
    for cl in (0, 1):
        n = mk(); fmt = torch.channels_last if cl else torch.contiguous_format
        n = n.to(memory_format=fmt); x = torch.rand(8, 3, 320, 320).to(memory_format=fmt)
        o = torch.optim.AdamW(n.parameters())
        for i in range(6):
            if i == 2: t = time.time()
            o.zero_grad(); (n(x) ** 2).mean().backward(); o.step()
        print(f"{name} cl{cl} {sum(p.numel() for p in n.parameters())} {(time.time() - t) / 4:.3f}s/8장", flush=True)
