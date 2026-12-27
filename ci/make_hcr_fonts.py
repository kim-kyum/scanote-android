#!/usr/bin/env python3
"""함초롬바탕·함초롬돋움(한글과컴퓨터)을 줄여 앱 글꼴 폴더에 넣는다. 받는 주소가 따로 없어 CI가 아니라 PC에서 한 번 돌린다.
조건: 무료 사용, 자유 배포 가능(상업 목적의 배포·수정 금지), 출처 표기 권장 — ci/licenses/hcr.txt.
사용: make_hcr_fonts.py <한컴 글꼴이 있는 폴더(C:/Windows/Fonts)> <출력 폴더>"""
import os
import sys

from fontTools.ttLib import TTFont

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_static_fonts as M

for src, fam, w, ks in (("HANBatang.ttf", "HCR Batang", 400, False), ("HANBatangB.ttf", "HCR Batang", 700, True),
                        ("HANDotum.ttf", "HCR Dotum", 400, True), ("HANDotumB.ttf", "HCR Dotum", 700, True)):
    tt = TTFont(os.path.join(sys.argv[1], src))
    if not ks:   # 음절 11172자는 두고 옛한글 자모(대치표가 수만 자를 끌고 온다)만 뺀다
        ks_, M._ks = M._ks, lambda u: True
        M.shrink(tt, True)
        M._ks = ks_
    else:
        M.shrink(tt, True)
    ps = M.set_names(tt, fam, w, False)
    out = os.path.join(sys.argv[2], ps + ".ttf")
    tt.save(out)
    print(ps, os.path.getsize(out) // 1024, "KB", tt["maxp"].numGlyphs)
