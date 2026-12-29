"""한국어 글자 읽기 두 번째 눈: PP-OCRv5 korean mobile rec (PaddlePaddle, Apache-2.0).

첫 읽기는 기기 OCR(ML Kit)이 하고, 여기서는 줄 그림 하나를 글자로 다시 읽어 '후보'만 낸다. 어느 읽기가 맞는지는
scan2svg가 그려 보고 원본과의 겹침으로 정한다. 모델 실행은 math_ocr의 runner(PC: LocalRunner, 앱: DeviceRunner)에 맡긴다.
"""
import os

import cv2
import numpy as np

MODEL = "ko_rec"
H = 48
MAX_W = 2400


# 글자표의 첫소리·가운뎃소리 낱자(U+1100대)는 보통 쓰는 낱자(ㄱ, U+3131대)로
_JAMO = {0x1100 + i: ord(c) for i, c in enumerate("ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ")}
_JAMO.update({0x1161 + i: 0x314F + i for i in range(21)})


def available(model_dir):
    return bool(model_dir) and all(os.path.exists(os.path.join(str(model_dir), n)) for n in (MODEL + ".onnx", MODEL + "_dict.txt"))


class LineReader:
    def __init__(self, runner, model_dir):
        self.r = runner
        with open(os.path.join(str(model_dir), MODEL + "_dict.txt"), encoding="utf-8") as fp:
            self.table = [""] + fp.read().split("\n") + [" "]   # 0번은 CTC의 '빈칸 없음', 끝은 띄어쓰기

    def read(self, soft):
        """줄 그림(잉크 0..1) → dict(words, conf 0~100, chars=[(글자, 왼쪽 x, 오른쪽 x)], probs=글자마다의 확신 0~1) — scan2svg._ocr_stack과 같은 꼴"""
        h, w = soft.shape
        m = max(2, int(round(0.12 * h)))
        k = H / (h + 2 * m)
        nw = int(np.clip(round((w + 2 * m) * k), 16, MAX_W))
        im = cv2.resize(cv2.copyMakeBorder(1.0 - soft.astype(np.float32), m, m, m, m, cv2.BORDER_CONSTANT, value=1.0), (nw, H),
                        interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)
        im = np.clip(im, 0, 1) * 2.0 - 1.0
        pw = -(-max(nw, 64) // 32) * 32   # 32의 배수로 맞춰 그림 폭 가짓수를 줄인다
        x = np.ones((1, 3, H, pw), np.float32)
        x[0, :, :, :nw] = im
        idx, prob = self.r.run(MODEL, {"x": x}, ["fetch_name_0"], topk_seq=("fetch_name_0",))["fetch_name_0"]   # 칸마다 1~8순위
        return self._decode(idx, prob, pw / max(1, len(idx)) / k, m, w)

    def _decode(self, idx, prob, step, m, w):
        rank, rp = idx, prob
        idx, prob = rank[:, 0], rp[:, 0]
        text, chars, ps, alts, i, n = "", [], [], [], 0, len(idx)
        while i < n:
            c = int(idx[i])
            j = i
            while j + 1 < n and int(idx[j + 1]) == c:
                j += 1
            if c and c < len(self.table):
                ch = self.table[c].translate(_JAMO)
                text += ch
                if ch.strip():
                    ps.append(float(np.max(prob[i:j + 1])))
                    chars.append((ch, (i + j + 1) / 2 * step - m))
                    top = {}
                    for a, p in zip(rank[i:j + 1].ravel().tolist(), rp[i:j + 1].ravel().tolist()):
                        if a and a < len(self.table) and self.table[a].strip():
                            a = self.table[a].translate(_JAMO)
                            top[a] = max(top.get(a, 0.0), float(p))
                    alts.append(sorted(top.items(), key=lambda t: -t[1])[:8])
            i = j + 1
        out = []
        for q, (ch, cx) in enumerate(chars):   # CTC는 글자의 가운데쯤만 안다 → 이웃과의 중간까지를 그 글자 칸으로
            a = (chars[q - 1][1] + cx) / 2 if q else max(0.0, cx - (chars[1][1] - cx) / 2 if len(chars) > 1 else 0.0)
            b = (cx + chars[q + 1][1]) / 2 if q + 1 < len(chars) else min(float(w), cx + (cx - a))
            out.append((ch, a, b))
        return dict(words=text.split(), conf=100 * float(np.mean(ps)) if ps else 0.0, chars=out, probs=ps, alts=alts)
