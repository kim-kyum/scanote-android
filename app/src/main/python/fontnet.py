"""글꼴 고르기 모델(1061, 사용자: "글꼴도 학습을 시키자"). 줄 그림 하나를 숫자 128개로 바꾼다 — 닮은 글꼴끼리 가까운 숫자가 되게 배웠다(ci/font).
글꼴마다의 대표 숫자(font_proto.npz)와 견주면 수백 글꼴을 하나씩 그려 보지 않고도 후보가 나온다. 마지막 결정은 지금처럼 직접 그려 맞춰 본다.
한 줄은 우연에 흔들리므로 같은 구실의 줄 여럿을 모아 평균한다(사용자: "통계적으로 글꼴을 골라")."""
import os

import cv2
import numpy as np

H, WMAX, MODEL = 48, 384, "font"


def picture(soft):
    """줄 그림(잉크 0..1) → 배울 때와 같은 꼴의 48×w (-1 잉크 … 1 종이). 긴 줄은 가운데를 쓴다"""
    h, w = soft.shape
    m = max(2, int(round(0.12 * h)))
    k = H / (h + 2 * m)
    nw = max(16, int(round((w + 2 * m) * k)))
    im = cv2.resize(cv2.copyMakeBorder(1.0 - soft.astype(np.float32), m, m, m, m, cv2.BORDER_CONSTANT, value=1.0), (nw, H),
                    interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)
    return np.clip(im, 0, 1) * 2.0 - 1.0


class FontNet:
    def __init__(self, runner, model_dir):
        self.r = runner
        z = np.load(os.path.join(model_dir, "font_proto.npz"))
        self.names = [str(n) for n in z["names"]]
        self.proto = z["proto"].astype(np.float32)               # 글꼴 × 128
        self.at = {n: i for i, n in enumerate(self.names)}
        self.memo = {}

    def embed(self, soft):
        im = picture(soft)
        w = im.shape[1]
        cut = [im] if w <= WMAX else [im[:, x:x + WMAX] for x in np.linspace(0, w - WMAX, min(3, 1 + w // WMAX)).astype(int)]
        out = []
        for c in cut:
            pw = -(-c.shape[1] // 32) * 32                        # 폭 가짓수를 줄인다
            x = np.ones((1, 1, H, pw), np.float32)
            x[0, 0, :, :c.shape[1]] = c
            out.append(self.r.run(MODEL, {"x": x}, ["e"])["e"][0])
        v = np.mean(out, 0)
        return v / max(1e-6, float(np.linalg.norm(v)))

    def rank(self, softs, faces):
        """줄 그림들(같은 글꼴로 여겨지는 것) → [(닮은 정도, 글꼴)] 높은 것부터. 대표값이 없는 글꼴(사용자가 넣은 것)은 빠진다"""
        if not softs:
            return []
        v = np.mean([self.embed(s) for s in softs], 0)
        v /= max(1e-6, float(np.linalg.norm(v)))
        s = self.proto @ v
        got = [(float(s[self.at[os.path.basename(fc.path)]]), fc) for fc in faces if os.path.basename(fc.path) in self.at]
        return sorted(got, key=lambda t: -t[0])
