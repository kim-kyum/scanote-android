"""PP-OCRv5 inference.yml의 character_dict를 한 줄에 한 글자씩: python ko_dict.py <inference.yml> <글자표.txt>"""
import re
import sys

t = open(sys.argv[1], encoding="utf-8").read()
out = []
for line in t[t.index("character_dict"):].split("\n")[1:]:
    m = re.match(r"^\s*- ?(.*)$", line)
    if not m:
        break
    v = m.group(1)
    if len(v) >= 2 and v[0] == v[-1] == "'":
        v = v[1:-1].replace("''", "'")
    elif len(v) >= 2 and v[0] == v[-1] == '"':
        v = v[1:-1].replace('\\"', '"').replace("\\\\", "\\")
    out.append(v)
if len(out) != 11945 or any(len(c) != 1 for c in out):
    sys.exit(f"글자표가 예상과 다름: {len(out)}자")
open(sys.argv[2], "w", encoding="utf-8", newline="\n").write("\n".join(out))
