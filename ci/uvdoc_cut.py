"""UVDoc(PaddlePaddle/UVDoc_onnx, Apache-2.0)의 출력을 '편 그림' 대신 '펴기 격자'(마지막 grid_sample 바로 앞, Add.83)로 바꾼다.
onnx 라이브러리 없이 protobuf를 직접 읽는다.  python ci/uvdoc_cut.py inference.onnx unwarp.onnx"""
import hashlib
import sys

SOURCE = "54cab30d"      # 받은 파일의 sha256 앞자리. 다르면 이름이 바뀌었을 수 있으니 멈춘다
GRID = b"Add.83"


def varint(b, i):
    r = s = 0
    while True:
        c = b[i]
        i += 1
        r |= (c & 127) << s
        s += 7
        if c < 128:
            return r, i


def enc(n):
    o = b""
    while True:
        c = n & 127
        n >>= 7
        if n:
            o += bytes([c | 128])
        else:
            return o + bytes([c])


def fields(b):
    i = 0
    while i < len(b):
        a = i
        t, i = varint(b, i)
        w, v = t & 7, None
        if w == 0:
            _, i = varint(b, i)
        elif w == 2:
            n, i = varint(b, i)
            v = b[i:i + n]
            i += n
        else:
            i += 4 if w == 5 else 8
        yield t >> 3, v, b[a:i]


def main(src, dst):
    b = open(src, "rb").read()
    h = hashlib.sha256(b).hexdigest()
    if not h.startswith(SOURCE):
        raise SystemExit(f"UVDoc 모델이 바뀌었어요: {h}")
    out, name = b"", bytes([0x0a]) + enc(len(GRID)) + GRID
    for f, v, raw in fields(b):
        if f == 7:                    # 그래프: 출력(12) 목록만 바꾼다
            g = b"".join(r for a, _, r in fields(v) if a != 12) + bytes([12 << 3 | 2]) + enc(len(name)) + name
            raw = bytes([7 << 3 | 2]) + enc(len(g)) + g
        out += raw
    open(dst, "wb").write(out)


if __name__ == "__main__":
    main(*sys.argv[1:3])
