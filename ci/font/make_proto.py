"""글꼴마다의 대표 숫자(font_proto.npz)를 만든다. 배우지 않은 글꼴(함초롬처럼 CI에 올릴 수 없는 것)도 여기서는 넣을 수 있다.
사용: python make_proto.py --model font.onnx --fonts <폴더> --lex <py 폴더> --out font_proto.npz [--n 24]"""
import argparse, glob, os, random, time
import numpy as np
import onnxruntime as ort
import gen_font


def main():
    ap = argparse.ArgumentParser()
    for a in ("model", "fonts", "lex", "out"): ap.add_argument("--" + a, required=True)
    ap.add_argument("--n", type=int, default=24)
    o = ap.parse_args()
    names = sorted(os.path.basename(p) for p in glob.glob(o.fonts + "/*.[ot]tf"))
    cls = o.out + ".names"
    open(cls, "w", encoding="utf-8").write("\n".join(names))
    L = gen_font.Lines(o.fonts, o.lex, cls); os.remove(cls)
    so = ort.SessionOptions(); so.log_severity_level = 3; s = ort.InferenceSession(o.model, so)
    P, N, t0 = [], [], time.time()
    for i in L.ok:
        r, v = random.Random(1000 + i), []
        for _ in range(o.n):
            im, _ = L.sample(r, i)
            x = np.ones((1, 1, 48, -(-im.shape[1] // 32) * 32), np.float32); x[0, 0, :, :im.shape[1]] = im
            v.append(s.run(None, {"x": x})[0][0])
        m = np.mean(v, 0); P.append(m / np.linalg.norm(m)); N.append(L.cls[i])
        if len(P) % 40 == 0: print(len(P), round(time.time() - t0), "초", flush=True)
    np.savez_compressed(o.out, names=np.array(N), proto=np.float16(P)); print("글꼴", len(N), os.path.getsize(o.out))


if __name__ == "__main__":
    main()
