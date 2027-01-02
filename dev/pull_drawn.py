"""직접 그린 글꼴 받아 오기(1063). 새 판을 만들기 전에 한 번 돌린다: python dev/pull_drawn.py [받는 폴더]

받는 폴더(기본 D:/Projects/AndroidBuild/fonts-drawn)에 <이름>-<굵기>.ttf와 <이름>.json이 짝으로 있으면
열리는지·한글이 있는지 보고 assets/fonts에 넣는다. 바뀐 것만 옮긴다. '작업중' 폴더는 보지 않는다."""
import json
import os
import shutil
import sys

from fontTools.ttLib import TTFont

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = sys.argv[1] if len(sys.argv) > 1 else "D:/Projects/AndroidBuild/fonts-drawn"
DST = os.path.join(HERE, "..", "app", "src", "main", "assets", "fonts")
# 아직 안 넣는 것(1066): 원본이 앱에 남아 있어 거의 같은 모양이 둘이 된다. 굵게·기울임(River)이나 한글(Console)까지 나와 원본을 뺄 수 있을 때 넣는다
WAIT = {"MonunRiver", "MonunConsole"}


def check(path):
    f = TTFont(path)
    f.getGlyphSet()
    cmap = f.getBestCmap() or {}
    name = f["name"].getBestFamilyName()
    if not name:
        return "이름이 없어요"
    if len(cmap) < 60:
        return f"글자가 {len(cmap)}개뿐이에요"
    return None


def main():
    got, bad = [], []
    for fn in sorted(os.listdir(SRC)) if os.path.isdir(SRC) else []:
        if not fn.lower().endswith((".ttf", ".otf")) or fn.rsplit("-", 1)[0] in WAIT:
            continue
        p = os.path.join(SRC, fn)
        info = os.path.join(SRC, fn.rsplit("-", 1)[0].rsplit(".", 1)[0] + ".json")
        try:
            why = check(p) if os.path.exists(info) else "설명 파일(.json)이 없어요"
            if why is None:
                json.load(open(info, encoding="utf-8"))
        except Exception as e:
            why = f"{type(e).__name__}: {e}"
        if why:
            bad.append((fn, why))
            continue
        q = os.path.join(DST, fn)
        if not os.path.exists(q) or open(p, "rb").read() != open(q, "rb").read():
            shutil.copyfile(p, q)
            got.append(fn)
    print("넣은 글꼴", got or "없음", "| 못 넣은 글꼴", bad or "없음")


if __name__ == "__main__":
    main()
