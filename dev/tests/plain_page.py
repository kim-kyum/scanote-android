"""글만 있는 쪽(두꺼운 색 면이 없어 흐림을 잴 데가 없는 쪽)도 끝까지 변환되는지. 1060은 여기서 멈췄다.
만든 쪽만 쓴다. 멈추지 않는지만 보고, 글자를 옳게 읽는지는 보지 않는다(글자 인식은 빈 답). 저장소 맨 위에서: python dev/tests/plain_page.py"""
import sys, tempfile, os
import cv2, numpy as np
from PIL import Image, ImageDraw, ImageFont
sys.path.insert(0, 'app/src/main/python')
import scan2svg as S

FONTS = os.path.abspath('app/src/main/assets/fonts')
S.default_font_dirs = lambda: [FONTS]
S.CACHE_DIR = tempfile.mkdtemp()
LINES = ['달은 스스로 빛나지 않는다.', '우리가 보는 달빛은 햇빛이다.', '그래서 달은 모양이 바뀐다.']
W, H, SIZE = 800, 1130, 26
im = Image.new('RGB', (W, H), 'white')
d, f = ImageDraw.Draw(im), ImageFont.truetype(os.path.join(FONTS, 'HCRBatang-Regular.ttf'), SIZE)
for i, t in enumerate(LINES):
    d.text((90, 120 + 60 * i), t, font=f, fill=(40, 40, 40))
page = cv2.GaussianBlur(np.array(im)[:, :, ::-1], (0, 0), 0.8)
seen = []
real = S.estimate_blur


def blur(*a):
    seen.append(real(*a))
    return seen[-1]


S.estimate_blur, S.OCR_BACKEND = blur, lambda img, single_line, lang: ([], [])
out = tempfile.mkdtemp()
src = os.path.join(out, 'src.png')
cv2.imwrite(src, page)
st = S.process(src, os.path.join(out, 'result.svg'), do_rectify=False, prepared=(page, (210, 297), True))
ok = seen == [None] and isinstance(st, dict) and os.path.getsize(os.path.join(out, 'result.svg')) > 0   # 흐림을 못 재는 쪽이 맞아야 이 시험이 뜻이 있다
print('통과' if ok else '실패', '흐림', seen)
sys.exit(not ok)
