"""목업용: 예시 문서(합성)를 펴진 상태 그대로 작은 그림으로 저장한다."""
import os, random, sys
sys.path.insert(0, "D:/Projects/AndroidBuild/scan2svg-android/dev/tests")
import make_samples as M

out = sys.argv[1]
os.makedirs(out, exist_ok=True)
r = random.Random(2026)
for i, (fn, kind) in enumerate(M.DOCS):
    im = fn(r)
    M.photo(r, im, kind)          # 같은 난수 순서를 지키려고(결과는 버림)
    w = 420
    sm = im.convert("RGB").resize((w, int(im.height * w / im.width)))
    sm.save(os.path.join(out, f"{i + 2:02d}_{fn.__name__[4:]}.png"))
    print(i, fn.__name__, im.size)

