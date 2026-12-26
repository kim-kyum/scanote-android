"""손글씨 찾기 모델을 정답이 있는 사진으로 채점한다: python eval_hand.py <hand.onnx> <im/·gt/가 든 폴더> [그림을 남길 폴더]
- 찾음: 정답 손글씨 화소 가운데 찾은 비율(1px 어긋남은 봐준다)   - 정확: 손글씨라 한 화소 가운데 맞은 비율
- 인쇄 다침: 인쇄 잉크 화소 가운데 손글씨로 잘못 지울 비율(가장 중요: 문제 글자가 지워지면 안 된다)"""
import glob
import os
import sys
import time

import cv2
import numpy as np


def predict(sess, bgr, scale=1.0):
    h, w = bgr.shape[:2]
    if scale != 1:
        bgr = cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    a, b = bgr.shape[:2]
    H, W = -(-a // 32) * 32, -(-b // 32) * 32
    x = cv2.copyMakeBorder(bgr, 0, H - a, 0, W - b, cv2.BORDER_REPLICATE)[..., ::-1].astype(np.float32) / 255
    y = sess.run(None, {"x": x.transpose(2, 0, 1)[None]})[0][0, 0][:a, :b]
    return cv2.resize(y, (w, h), interpolation=cv2.INTER_LINEAR) if scale != 1 else y


def main(model, real, keep=None, scale=1.0):
    import onnxruntime as ort
    so = ort.SessionOptions(); so.log_severity_level = 3
    s = ort.InferenceSession(model, so, providers=["CPUExecutionProvider"])
    ker = np.ones((3, 3), np.uint8)
    res, t0 = {}, time.time()
    files = sorted(glob.glob(os.path.join(real, "im", "*.jpg")))
    for f in files:
        im = cv2.imread(f)
        g = cv2.imread(os.path.join(real, "gt", os.path.basename(f)[:-4] + ".png"), 0) > 127
        p = predict(s, im, scale)
        gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32)
        bg = cv2.GaussianBlur(cv2.dilate(gray, np.ones((15, 15))), (0, 0), 9)
        gd = cv2.dilate(g.astype(np.uint8), ker, iterations=2) > 0
        ink = (gray < .72 * bg) & ~gd
        for th in (.3, .5, .7):
            q = p > th
            qd = cv2.dilate(q.astype(np.uint8), ker) > 0
            v = res.setdefault(th, np.zeros(6))
            v += [(g & qd).sum(), g.sum(), (q & gd).sum(), q.sum(), (ink & q).sum(), ink.sum()]
        if keep:
            os.makedirs(keep, exist_ok=True)
            o = im.copy(); o[p > .5] = (0, 0, 255)
            cv2.imwrite(os.path.join(keep, os.path.basename(f)), np.hstack([im, o]))
    for th, v in res.items():
        print(f"문턱 {th}: 찾음 {100 * v[0] / max(1, v[1]):.1f}%  정확 {100 * v[2] / max(1, v[3]):.1f}%  인쇄 다침 {100 * v[4] / max(1, v[5]):.2f}%", flush=True)
    print(f"{len(files)}장 {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:4])
