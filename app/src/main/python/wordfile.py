"""변환한 쪽을 워드 문서(.docx)로. 원칙은 '사진을 문서로 바꾸기'가 아니라 '원래 문서였던 것을 되살리기'다(사용자, 1060):
글상자를 제자리에 흩뿌리지 않고 여백·단·문단·탭·표·수식·그림이 제 구실을 하는 문서로 쓴다. 그래야 글을 고치면 뒤가 밀리고 표에 줄이 는다.

요소 목록(elements.pkl에 편집을 다시 적용한 것)에서 덩이(문단·표·상자·그림·줄)를 만들고, 단을 가른 뒤 위에서 아래로 흘려 쓴다."""
import io
import json
import math
import os
import re
import zipfile
from xml.sax.saxutils import escape, quoteattr

import cv2
import numpy as np

import edit
import hwp
import objects
import omml
import scan2svg as S

NS = ('xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
      'xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math" xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing" '
      'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture"')
HEAD = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
JOIN = False         # 시험용: 낱말 묶는 글자를 넣어, 낱말 단위 줄바꿈을 모르는 보기 도구에서도 워드처럼 보이게 한다(앱에서는 쓰지 않는다)
_ITEM = re.compile(r"\s*([①-⑳㉠-㉭]\s*\S|\(?\d{1,2}[.)]\s|[ㄱ-ㅎ]\s?[.)]|[가-하][.)]\s|[-•·▪◦]\s)")      # 항목의 머리
_PAGE_NO = re.compile(r"[-–—\s]*\d{1,4}\s*(/\s*\d{1,4}\s*)?[-–—\s]*")


def _hex(c):
    b = np.asarray(c, float).ravel()[:3]
    return "%02X%02X%02X" % tuple(int(min(255, max(0, round(v)))) for v in b[::-1])


class _Docx:
    def __init__(self, title):
        self.title, self.body, self.media, self.rels, self.foot, self.fonts = title or "", [], [], [], [], {}
        self.n = 0

    def picture(self, img):
        """그림을 넣고 관계 id를 돌려준다. img: BGR 또는 BGRA"""
        ok, data = cv2.imencode(".png", img)
        ext = "png"
        if img.ndim == 3 and img.shape[2] == 4 and img[:, :, 3].min() == 255:
            img = img[:, :, :3]
        if len(data) > 30000 and (img.ndim == 2 or img.shape[2] == 3):      # 사진은 JPEG로(1064): PNG로 담아 파일이 몇 배로 컸다
            ok, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
            if ok and len(jpg) < 0.6 * len(data):
                data, ext = jpg, "jpeg"
        name = f"image{len(self.media) + 1}.{ext}"
        self.media.append((name, data.tobytes()))
        rid = f"rId{len(self.rels) + 10}"
        self.rels.append(f'<Relationship Id="{rid}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="media/{name}"/>')
        return rid

    def footer(self, xml):
        name = f"footer{len(self.foot) + 1}.xml"
        self.foot.append((name, xml))
        rid = f"rId{len(self.rels) + 10}"
        self.rels.append(f'<Relationship Id="{rid}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/footer" Target="{name}"/>')
        return rid

    def drawing(self, img, w, h, anchor=None, alt="그림", low=0):
        """w, h: EMU. anchor가 없으면 글자처럼, 있으면 dict(x, y, hrel, vrel, wrap, front)"""
        self.n += 1
        rid = self.picture(img)
        w, h = max(1, int(w)), max(1, int(h))
        core = (f'<wp:docPr id="{self.n}" name="그림 {self.n}" descr={quoteattr(alt)}/><wp:cNvGraphicFramePr><a:graphicFrameLocks noChangeAspect="1"/></wp:cNvGraphicFramePr>'
                f'<a:graphic><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture"><pic:pic><pic:nvPicPr><pic:cNvPr id="{self.n}" name="그림 {self.n}"/>'
                f'<pic:cNvPicPr/></pic:nvPicPr><pic:blipFill><a:blip r:embed="{rid}"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill><pic:spPr><a:xfrm><a:off x="0" y="0"/>'
                f'<a:ext cx="{w}" cy="{h}"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr></pic:pic></a:graphicData></a:graphic>')
        if anchor is None:
            return f'<w:r>{f"<w:rPr><w:position w:val={chr(34)}{-int(low)}{chr(34)}/></w:rPr>" if low >= 1 else ""}<w:drawing><wp:inline distT="0" distB="0" distL="0" distR="0"><wp:extent cx="{w}" cy="{h}"/>{core}</wp:inline></w:drawing></w:r>'
        wrap = {"square": '<wp:wrapSquare wrapText="bothSides"/>', "none": "<wp:wrapNone/>"}[anchor.get("wrap", "square")]
        return (f'<w:r><w:drawing><wp:anchor distT="0" distB="0" distL="90000" distR="90000" simplePos="0" relativeHeight="{100 + self.n}" behindDoc="0" locked="0" '
                f'layoutInCell="1" allowOverlap="1"><wp:simplePos x="0" y="0"/><wp:positionH relativeFrom="{anchor["hrel"]}"><wp:posOffset>{int(anchor["x"])}</wp:posOffset></wp:positionH>'
                f'<wp:positionV relativeFrom="{anchor["vrel"]}"><wp:posOffset>{int(anchor["y"])}</wp:posOffset></wp:positionV><wp:extent cx="{w}" cy="{h}"/>'
                f'<wp:effectExtent l="0" t="0" r="0" b="0"/>{wrap}{core}</wp:anchor></w:drawing></w:r>')

    def save(self, path):
        types = ('<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
                 '<Default Extension="xml" ContentType="application/xml"/><Default Extension="png" ContentType="image/png"/><Default Extension="jpeg" ContentType="image/jpeg"/>'
                 '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
                 '<Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/>'
                 '<Override PartName="/word/settings.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.settings+xml"/>'
                 '<Override PartName="/word/fontTable.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.fontTable+xml"/>'
                 '<Override PartName="/docProps/core.xml" ContentType="application/vnd.openxmlformats-package.core-properties+xml"/>'
                 + "".join(f'<Override PartName="/word/{n}" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.footer+xml"/>' for n, _ in self.foot) + "</Types>")
        main = max(self.fonts.items(), key=lambda kv: kv[1][0])[0] if self.fonts else "맑은 고딕"
        heads = "".join(f'<w:style w:type="paragraph" w:styleId="Heading{k}"><w:name w:val="heading {k}"/><w:basedOn w:val="Normal"/><w:next w:val="Normal"/><w:qFormat/>'
                        f'<w:pPr><w:keepNext/><w:outlineLvl w:val="{k - 1}"/></w:pPr></w:style>' for k in (1, 2, 3))
        styles = (f'<w:styles {NS}><w:docDefaults><w:rPrDefault><w:rPr><w:rFonts w:ascii={quoteattr(main)} w:hAnsi={quoteattr(main)} w:eastAsia={quoteattr(main)} w:cs={quoteattr(main)}/>'
                  '<w:sz w:val="20"/><w:szCs w:val="20"/><w:lang w:val="en-US" w:eastAsia="ko-KR"/></w:rPr></w:rPrDefault><w:pPrDefault><w:pPr><w:spacing w:after="0" w:line="240" w:lineRule="auto"/>'
                  '</w:pPr></w:pPrDefault></w:docDefaults><w:style w:type="paragraph" w:default="1" w:styleId="Normal"><w:name w:val="Normal"/><w:qFormat/></w:style>'
                  '<w:style w:type="table" w:default="1" w:styleId="TableNormal"><w:name w:val="Normal Table"/><w:tblPr><w:tblInd w:w="0" w:type="dxa"/><w:tblCellMar><w:top w:w="0" w:type="dxa"/>'
                  '<w:left w:w="60" w:type="dxa"/><w:bottom w:w="0" w:type="dxa"/><w:right w:w="60" w:type="dxa"/></w:tblCellMar></w:tblPr></w:style>' + heads + "</w:styles>")
        # 그 글꼴이 없는 컴퓨터에서는 명조는 바탕, 고딕은 맑은 고딕으로 보이게 적어 둔다
        fonts = f"<w:fonts {NS}>" + "".join(
            f'<w:font w:name={quoteattr(n)}><w:altName w:val="{"바탕" if serif else "맑은 고딕"}"/><w:family w:val="{"roman" if serif else "swiss"}"/></w:font>'
            for n, (_, serif) in self.fonts.items()) + "</w:fonts>"
        R = '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        T = "http://schemas.openxmlformats.org/officeDocument/2006/relationships/"
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr("[Content_Types].xml", HEAD + types)
            z.writestr("_rels/.rels", HEAD + R + f'<Relationship Id="rId1" Type="{T}officeDocument" Target="word/document.xml"/><Relationship Id="rId2" '
                       'Type="http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties" Target="docProps/core.xml"/></Relationships>')
            z.writestr("docProps/core.xml", HEAD + '<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" '
                       f'xmlns:dc="http://purl.org/dc/elements/1.1/"><dc:title>{escape(self.title)}</dc:title></cp:coreProperties>')
            z.writestr("word/document.xml", HEAD + f"<w:document {NS}><w:body>{''.join(self.body)}</w:body></w:document>")
            z.writestr("word/styles.xml", HEAD + styles)
            z.writestr("word/fontTable.xml", HEAD + fonts)
            z.writestr("word/settings.xml", HEAD + f'<w:settings {NS}><w:compat><w:compatSetting w:name="compatibilityMode" w:uri="http://schemas.microsoft.com/office/word" w:val="15"/></w:compat></w:settings>')
            z.writestr("word/_rels/document.xml.rels", HEAD + R + f'<Relationship Id="rId1" Type="{T}styles" Target="styles.xml"/><Relationship Id="rId2" Type="{T}settings" Target="settings.xml"/>'
                       f'<Relationship Id="rId3" Type="{T}fontTable" Target="fontTable.xml"/>' + "".join(self.rels) + "</Relationships>")
            for n, xml in self.foot:
                z.writestr("word/" + n, HEAD + f"<w:ftr {NS}>{xml}</w:ftr>")
                ids = set(re.findall(r'r:embed="(rId\d+)"', xml))    # 꼬리말의 그림은 꼬리말의 관계 파일에 적는다
                if ids:
                    z.writestr(f"word/_rels/{n}.rels", HEAD + R + "".join(q for q in self.rels if re.search(r'Id="(rId\d+)"', q)[1] in ids) + "</Relationships>")
            for n, b in self.media:
                z.writestr(zipfile.ZipInfo("word/media/" + n), b)


# ───────────── 한 쪽
def _turned(items, M):
    """돌린 것(글·네모·사진)은 워드의 글 흐름에 넣을 수 없어 그림 한 장으로"""
    far = 1 << 15
    got = []
    for q in items:
        r = None if q.get("deleted") else edit._el_alpha(q, far, far, M)
        if r is None:
            continue
        x, y, al = r
        h, w = al.shape[:2]
        if q["type"] == "image":
            m = edit._mul(M, q["xf"]) if q.get("xf") else M
            A = np.float32([[m[0], m[2], m[0] * q["x"] + m[2] * q["y"] + m[4] - x + (m[0] + m[2] - 1) / 2], [m[1], m[3], m[1] * q["x"] + m[3] * q["y"] + m[5] - y + (m[1] + m[3] - 1) / 2]])
            col = cv2.warpAffine(q["bgr"], A, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        else:
            col = np.full((h, w, 3), np.asarray(q.get("bgr", (0, 0, 0)), np.uint8), np.uint8)
        got.append((x, y, w, h, col, al))
    if not got:
        return []
    x0, y0 = min(g[0] for g in got), min(g[1] for g in got)
    w, h = max(g[0] + g[2] for g in got) - x0, max(g[1] + g[3] for g in got) - y0
    rgb, a = np.full((h, w, 3), 255, np.float32), np.zeros((h, w), np.float32)
    for x, y, w1, h1, col, al in got:
        at = np.s_[y - y0:y - y0 + h1, x - x0:x - x0 + w1]
        k = np.clip(al, 0, 1)[..., None]
        rgb[at] = rgb[at] * (1 - k) + col * k
        a[at] = np.maximum(a[at], k[..., 0])
    return [dict(type="image", id=items[0]["id"], x=x0, y=y0, bgr=rgb.round().astype(np.uint8), alpha=(a * 255).round().astype(np.uint8))]


def _placed(el, M=None):
    """편집에서 옮기고 키운 값(xf)을 좌표에 넣은 요소들. 그림으로 그릴 때(S.render) xf는 보지 않으므로 먼저 넣어 둔다"""
    m = el.get("xf")
    m = (edit._mul(M, m) if m else M) if M is not None else m
    if el["type"] == "group":
        if m and abs(m[1]) > 1e-3 * abs(m[0]) + 1e-9 and any(q["type"] in ("text", "math", "rect", "image") for q in el["items"]):
            return _turned(el["items"], m)
        out = []
        for q in el["items"]:
            if not q.get("deleted"):
                out += _placed(q, m)
        return out if m else [el]
    if not m or not any(abs(v - w) > 1e-6 for v, w in zip(m, (1, 0, 0, 1, 0, 0))):
        return [el]
    a, b, c, d, e, f = m
    if abs(b) > 1e-3 * abs(a) + 1e-9 and el["type"] in ("rect", "image"):
        return _turned([dict(el, xf=None)], m)
    sx, sy = math.hypot(a, b), math.hypot(c, d)
    p = lambda x, y: edit._xf_apply(m, [(x, y)])[0]
    el = {k: v for k, v in el.items() if k not in ("xf", "_bb")}
    t = el["type"]
    if t == "path":
        el["subpaths"] = [[p(*sp[0])] + [(s[0],) + tuple(p(*q) for q in s[1:]) for s in sp[1:]] for sp in el["subpaths"]]
    elif t == "line":
        (el["x1"], el["y1"]), (el["x2"], el["y2"]) = p(el["x1"], el["y1"]), p(el["x2"], el["y2"])
    elif t == "rect":
        x, y = p(el["x"] + 0.5 * el["w"], el["y"] + 0.5 * el["h"])
        el.update(w=el["w"] * sx, h=el["h"] * sy)
        if el.get("gap"):
            el["gap"] = (el["gap"][0], el["gap"][1] * sx, el["gap"][2] * sx)
        el.update(x=x - 0.5 * el["w"], y=y - 0.5 * el["h"])
    elif t == "ellipse":
        el["cx"], el["cy"] = p(el["cx"], el["cy"])
        el.update(rx=el["rx"] * sx, ry=el["ry"] * sy, angle=el.get("angle", 0.0) + math.degrees(math.atan2(b, a)))
    elif t == "text":
        el["x"], el["y"] = p(el["x"], el["y"])
        el["size"] *= sy
    elif t == "math":
        el["tx"], el["ty"] = p(el["tx"], el["ty"])
        el["s"] *= sy
    elif t == "image":
        x, y = p(el["x"], el["y"])
        el.update(x=max(0, int(round(x))), y=max(0, int(round(y))))
    if el.get("sw") and t != "group":
        el["sw"] *= math.sqrt(max(1e-6, sx * sy))
    return [el]


class _Page:
    def __init__(self, d, page, objs, faces, page_dir):
        self.d, self.p, self.W, self.H = d, page, page["W"], page["H"]
        self.mm = page.get("page_mm") or (210, 297)
        self.k = self.mm[0] / 25.4 * 1440 / self.W                 # 쪽 좌표 1 = 트윕 몇
        self.emu = self.k * 635
        self.pg = edit._Page(page, faces, page_dir)
        self.used = set()
        self.debt = 0.0                                             # 원본보다 길어진 만큼. 다음 빈틈에서 갚아 쪽이 넘치지 않게 한다
        self.num = False
        self.step = 0                                               # 줄 번호를 몇 줄마다 다는가
        self.objs = objs or []
        T = [e for lid, _, els in page["layers"] if lid == "text" for e in els if not e.get("deleted")]
        n = sorted((e["size"], len(e["text"])) for e in T)
        cw = np.cumsum([q[1] for q in n]) if n else [0]
        self.main = n[int(np.searchsorted(cw, cw[-1] / 2))][0] if n else 0.0125 * self.H      # 본문 글자 크기
        self.T = T
        for e in T:
            fc = e["face"]
            q = d.fonts.setdefault(fc.family, [0, bool(S.is_serif(fc))])
            q[0] += len(e["text"])

    def tw(self, v):
        return int(round(v * self.k))

    # ── 덩이 만들기
    def things(self):
        page, W, H = self.p, self.W, self.H
        G = []                                                      # 그림이 될 수 있는 요소
        for lid, _, els in page["layers"]:
            for e in els:
                if not e.get("deleted") and lid != "text" and e["type"] != "text":
                    G.append((lid, e, tuple(float(v) for v in edit.bbox(e, W, H))))
        inl = edit.inline(page)
        held = {r["id"] for o in inl for r in o["refs"]}
        cells = edit._cells(page)
        out = []
        # 표
        tabs, charts, drawn = [], [], []
        for lid, e, b in G:
            if e["type"] == "group" and isinstance(e.get("table"), dict):
                T = hwp._parse(self.pg, e)
                if T is None:
                    continue
                if self._chart(e, b, T, G):                         # 모눈 위에 그린 그림(성도·그래프)은 표가 아니다
                    charts.append((e, b))
                    continue
                mine = {c["k"]: c for c in cells if c["table"] == e["id"] and c["kind"] == "cell"}
                if not any(c["els"] for c in mine.values()) and sum(q is not e and q["type"] != "math" and bq[0] > b[0] - 6 and bq[1] > b[1] - 6 and bq[2] < b[2] + 6 and bq[3] < b[3] + 6 for _, q, bq in G) >= 3:
                    drawn.append((e, b))                            # 글은 없고 그림 조각만 든 선 틀(비커·기구)은 표가 아니다
                    continue
                self.used.add(e["id"])
                for c in mine.values():
                    self.used |= {q["id"] for q in c["els"] + c["more"]}
                for lid2, q, bq in G:                               # 칸을 칠한 네모와 표 안의 부스러기
                    if q is e or q["id"] in self.used or q["type"] == "group" and isinstance(q.get("table"), dict):
                        continue
                    if bq[0] > b[0] - 6 and bq[1] > b[1] - 6 and bq[2] < b[2] + 6 and bq[3] < b[3] + 6:
                        self.used.add(q["id"])
                        if q["type"] in ("rect", "path") and objects.role(q) == "fill":
                            for kk, c in enumerate(T["cells"]):
                                if c and (min(bq[2], T["xs"][c[3]]) - max(bq[0], T["xs"][c[2]])) * (min(bq[3], T["ys"][c[1]]) - max(bq[1], T["ys"][c[0]])) > \
                                        0.6 * (T["xs"][c[3]] - T["xs"][c[2]]) * (T["ys"][c[1]] - T["ys"][c[0]]):
                                    x, y = 0.5 * (T["xs"][c[2]] + T["xs"][c[3]]), 0.5 * (T["ys"][c[0]] + T["ys"][c[1]])
                                    if bq[0] < x < bq[2] and bq[1] < y < bq[3]:
                                        T["fill"].setdefault(kk, q["bgr"])
                tabs.append(dict(kind="table", x0=b[0], y0=b[1], x1=b[2], y1=b[3], T=T, cells=mine))
        # 글이 든 상자·배지
        boxes = []
        for c in cells:
            e = c["g"]
            if c["kind"] == "cell" or e["id"] in self.used or not c["els"]:
                continue
            b = tuple(float(v) for v in edit.bbox(e, W, H))
            if any(self._out(self._bbox(m, G), b) for o in self.objs if e["id"] in o["members"] for m in o["members"] if m != e["id"] and not m.startswith("t")):
                continue                                            # 그림의 일부(순서도의 상자)
            pair = [q for _, q, bq in G if q is not e and q["type"] in ("rect", "path") and q["id"] not in self.used and max(abs(u - v) for u, v in zip(b, bq)) < 8]
            line = next((q for q in [e] + pair if objects.role(q) == "line"), None)
            fill = next((q for q in [e] + pair if objects.role(q) == "fill"), None)
            self.used |= {q["id"] for q in [e] + pair}
            t = c["els"]
            size = max(q["size"] for q in t)
            look = dict(line=line, fill=fill)
            if len(edit._line_groups(t)) == 1 and b[3] - b[1] < 2.4 * size and b[2] - b[0] < 0.22 * W and sum(len(q["text"]) for q in t) <= 10:
                for q in t:                                         # 배지: 바탕을 칠하거나 테두리를 두른 글자
                    q["_badge"] = look
                continue
            boxes.append(dict(kind="box", x0=b[0], y0=b[1], x1=b[2], y1=b[3], **look, kids=[]))
        # 그림(글이 딸린 것은 글까지 한 장)
        figs, taken = [[b, [e]] for e, b in drawn], set()
        self.used |= {e["id"] for e, _ in drawn}
        text0 = self._prose(page, [])
        for e, b in charts:
            m = 0.6 * self.main
            els = [q for lid2, q, bq in G if lid2 != "rules" and q["id"] not in self.used and 0.5 * (bq[0] + bq[2]) > b[0] - m and 0.5 * (bq[0] + bq[2]) < b[2] + m and b[1] - m < 0.5 * (bq[1] + bq[3]) < b[3] + m]
            for lid2, g, _ in G:                                    # 가는 선 묶음(rules)은 쪽 전체에 걸친다: 이 그림 안의 선만
                for q in g["items"] if lid2 == "rules" else []:
                    bq = edit.bbox(q, W, H)
                    if not q.get("deleted") and b[0] - m < bq[0] and bq[2] < b[2] + m and b[1] - m < bq[1] and bq[3] < b[3] + m:
                        els.append(q)
                        taken.add(id(q))
            for t in self.T:                                        # 모눈 안의 이름과 축의 눈금
                x0, x1, ym = t["x"], edit._right(t), t["y"] - 0.35 * t["size"]
                if t["id"] not in self.used and x1 > b[0] - 5 * self.main and x0 < b[2] + 5 * self.main and b[1] - 2 * self.main < ym < b[3] + 2 * self.main and (
                        b[0] < 0.5 * (x0 + x1) < b[2] and b[1] < ym < b[3] or len(t["text"]) <= 12):
                    els.append(t)
            if els:
                bb = [edit.bbox(q, W, H) for q in els]
                figs.append([(min(q[0] for q in bb), min(q[1] for q in bb), max(q[2] for q in bb), max(q[3] for q in bb)), els])
                self.used |= {q["id"] for q in els if q.get("id")}
        for o in self.objs:
            m = [q for q in G if q[1]["id"] in o["members"] and q[1]["id"] not in self.used and q[1]["id"] not in held]
            if not m:
                continue
            t = [e for e in self.T if e["id"] in o["members"] and e["id"] not in self.used and "_badge" not in e]
            g = [q[2] for q in m]
            b = (min(q[0] for q in g), min(q[1] for q in g), max(q[2] for q in g), max(q[3] for q in g))
            if min(b[2] - b[0], b[3] - b[1]) < 0.35 * self.main or max(b[2] - b[0], b[3] - b[1]) < 1.5 * self.main and not t:
                continue                                            # 줄·점은 아래에서
            if all(any(e is q for q in text0) for e in t) and b[3] - b[1] < 2.8 * self.main and any(b[1] - 0.2 * self.main < e["y"] - 0.35 * e["size"] < b[3] + 0.2 * self.main and
                                                              -0.5 * self.main < max(e["x"] - b[2], b[0] - edit._right(e)) < 1.0 * self.main for e in text0):
                continue                                            # 글줄에 낀 조각
            figs.append([b, [q[1] for q in m] + t])
            self.used |= {e["id"] for e in figs[-1][1]}
        rules, vr, small = [], [], []
        M = [b for _, e, b in G if e["type"] == "math"]
        for lid, e, b in G:
            if e["type"] != "math" and any(q[0] - 6 < b[0] and b[2] < q[2] + 6 and q[1] - 6 < b[1] and b[3] < q[3] + 6 for q in M):
                continue                                            # 수식이 이미 그린 분수선
            parts = [(q, tuple(float(v) for v in edit.bbox(q, W, H))) for q in e["items"] if not q.get("deleted")] if lid == "rules" or e["type"] == "group" and all(
                q["type"] == "line" for q in e["items"]) and not e.get("xf") else [(e, b)]
            if e["id"] in self.used or e["id"] in held or e["type"] == "math":
                continue
            for q, bq in parts:
                if id(q) in taken:
                    continue
                w, h = bq[2] - bq[0], bq[3] - bq[1]
                if h < 0.4 * self.main and w > 1.2 * self.main:
                    rules.append(dict(kind="rule", x0=bq[0], y0=bq[1], x1=bq[2], y1=bq[3], sw=max(1.0, float(q.get("sw") or h)), bgr=q.get("bgr", (0, 0, 0)), dash=bool(q.get("dash")), el=q))
                elif w < 0.4 * self.main and h > 2.0 * self.main:
                    vr.append(bq + (q,))
                elif max(w, h) >= 0.3 * self.main or lid == "unread":
                    small.append([bq, [q]])
        for q in list(small):                                       # 잘게 끊겨 남은 점선
            b, z = q[0], [edit.bbox(e, W, H) for g in q[1] if g["type"] == "group" for e in g["items"]]
            if len(z) >= 10 and b[2] - b[0] > 6 * self.main and b[3] - b[1] < 0.7 * self.main and max(max(e[2] - e[0], e[3] - e[1]) for e in z) < 0.8 * self.main:
                y = float(np.median([0.5 * (e[1] + e[3]) for e in z]))
                rules.append(dict(kind="rule", x0=b[0], y0=y - 1, x1=b[2], y1=y + 1, sw=2.0, bgr=q[1][0]["items"][0].get("bgr", (0, 0, 0)), dash=True, el=q[1][0]))
                small.remove(q)
        # 읽은 글자 위의 부스러기(다시 읽어 낸 글자의 옛 조각)는 버린다
        tb = [(e["x"], e["y"] - 0.85 * e["size"], edit._right(e), e["y"] + 0.25 * e["size"]) for e in self.T]
        def covered(b):
            a = max(1.0, (b[2] - b[0]) * (b[3] - b[1]))
            return any(max(0.0, min(b[2], q[2]) - max(b[0], q[0])) * max(0.0, min(b[3], q[3]) - max(b[1], q[1])) > 0.55 * a for q in tb)
        small = [q for q in small if not covered(q[0])]
        edges = [b for _, e, b in G if e["type"] == "rect" and e.get("stroke") and b[2] - b[0] > 1.5 * self.main]
        def onedge(b):
            cx, cy = 0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3])
            return b[2] - b[0] < 0.35 * self.main and any(min(abs(cx - q[0]), abs(cx - q[2])) < 0.25 * self.main and q[1] - 6 < cy < q[3] + 6 for q in edges) or \
                b[3] - b[1] < 0.35 * self.main and any(min(abs(cy - q[1]), abs(cy - q[3])) < 0.25 * self.main and q[0] - 6 < cx < q[2] + 6 for q in edges)
        small = [q for q in small if not onedge(q[0])]
        prose = {e["id"] for e in self._prose(page, vr)}
        small, pics = self._inline_pieces(small, self._prose(page, vr), vr)
        heads = [e for e in self.T if e["id"] not in self.used and re.match(r"\s*[①-⑳]", e["text"])]
        def inrow(b):                                               # 보기 번호(①…⑤)와 나란한 분수·기호, 긴 글의 줄에 이어진 조각
            if b[3] - b[1] < 1.6 * self.main and b[2] - b[0] < 9 * self.main and any(
                    e["id"] in prose and e["id"] not in self.used and abs(0.5 * (b[1] + b[3]) - e["y"] + 0.35 * e["size"]) < 0.4 * self.main and
                    -0.3 * self.main < max(e["x"] - b[2], b[0] - edit._right(e)) < 1.0 * self.main for e in self.T):
                return True
            return b[3] - b[1] < 2.5 * self.main and b[2] - b[0] < 4 * self.main and any(
                abs(0.5 * (b[1] + b[3]) - e["y"] + 0.35 * e["size"]) < 0.4 * self.main and abs(b[0] - e["x"]) < 0.45 * W and
                not any(v[1] < e["y"] < v[3] and min(b[0], e["x"]) < v[0] < max(b[2], e["x"]) for v in vr) for e in heads)
        rowp = []
        for b, els in sorted((q for q in small if inrow(q[0]) or any(abs(0.5 * (q[0][0] + q[0][2] - z[0][0] - z[0][2])) < 0.5 * self.main and
                              q[0][1] < z[0][3] + 0.6 * self.main and z[0][1] < q[0][3] + 0.6 * self.main and q[0][2] - q[0][0] < 1.6 * self.main for z in small if inrow(z[0]))), key=lambda q: q[0][0]):
            z = next((z for z in rowp if b[1] < z[0][3] + 0.6 * self.main and z[0][1] < b[3] + 0.6 * self.main and b[0] < z[0][2] + 0.25 * self.main and z[0][0] < b[2] + 0.25 * self.main and min(z[0][2] - z[0][0], b[2] - b[0]) < 1.6 * self.main), None)
            if z is None:
                rowp.append([b, list(els)])
            else:
                z[0] = (min(z[0][0], b[0]), min(z[0][1], b[1]), max(z[0][2], b[2]), max(z[0][3], b[3]))
                z[1] += els
        got = {id(e) for z in rowp for e in z[1]}
        small = [q for q in small if not any(id(e) in got for e in q[1])]
        boxes += self._frames(rules, vr, small)
        # 그림에 닿은 선은 그림의 것, 가까운 조각 그림은 하나로
        figs += small
        near = lambda a, b, gx, gy: a[0] < b[2] + gx and b[0] < a[2] + gx and a[1] < b[3] + gy and b[1] < a[3] + gy
        def join(f, b, els):
            f[0] = (min(f[0][0], b[0]), min(f[0][1], b[1]), max(f[0][2], b[2]), max(f[0][3], b[3]))
            f[1] += els
        inbox = lambda b: next((q for q in boxes if q["x0"] - 3 < b[0] and b[2] < q["x1"] + 3 and q["y0"] - 3 < b[1] and b[3] < q["y1"] + 3), None)
        more = True
        while more:
            more = False
            for f in figs:
                if max(f[0][2] - f[0][0], f[0][3] - f[0][1]) < 1.6 * self.main:
                    continue
                for q in [q for q in rules if near(f[0], (q["x0"], q["y0"], q["x1"], q["y1"]), 4, 4) and (
                        q["x1"] - q["x0"] < 2.2 * (f[0][2] - f[0][0]) + 4 * self.main or sum(near(g[0], (q["x0"], q["y0"], q["x1"], q["y1"]), 4, 4) for g in figs) > 1)]:
                    b = (q["x0"], q["y0"], q["x1"], q["y1"])
                    if inbox(b) is inbox(f[0]):
                        rules.remove(q)
                        join(f, b, [q["el"]])
                        more = True
                for b in [b for b in vr if near(f[0], b[:4], 4, 4) and b[3] - b[1] < 1.8 * (f[0][3] - f[0][1]) + 4 * self.main]:
                    vr.remove(b)
                    join(f, b[:4], [b[4]])
                    more = True
        more = True
        while more:
            more = False
            for i in range(len(figs)):
                for j in range(i + 1, len(figs)):
                    a, b = figs[i][0], figs[j][0]
                    g = (0.5 if min(max(q[2] - q[0], q[3] - q[1]) for q in (a, b)) < 1.6 * self.main else 1.6) * self.main
                    if inbox(a) is not inbox(b):
                        continue
                    if a[0] < b[2] + g and b[0] < a[2] + g and a[1] < b[3] + g and b[1] < a[3] + g:
                        figs[i] = [(min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])), figs[i][1] + figs[j][1]]
                        del figs[j]
                        more = True
                        break
                if more:
                    break
        for q in list(boxes):
            f = next((f for f in figs if f[0][0] < q["x0"] and q["x1"] < f[0][2] and f[0][1] < q["y0"] and q["y1"] < f[0][3] and
                      (q["x1"] - q["x0"]) * (q["y1"] - q["y0"]) < 0.3 * (f[0][2] - f[0][0]) * (f[0][3] - f[0][1])), None)
            if f is None:
                continue
            t = [e for e in self.T if e["id"] not in self.used and q["x0"] < e["x"] + 2 and edit._right(e) < q["x1"] + 3 and q["y0"] < e["y"] - 0.35 * e["size"] < q["y1"]]
            f[1] += [z for z in (q["fill"], q["line"]) if z is not None and z.get("type")] + t
            self.used |= {e["id"] for e in t}
            boxes.remove(q)
        for q in list(boxes):                                       # 테두리를 두른 그림은 글상자가 아니라 그림이다
            mine = [f for f in figs if inbox(f[0]) is q]
            t = [e for e in self.T if e["id"] not in self.used and q["x0"] < e["x"] and edit._right(e) < q["x1"] + 3 and q["y0"] < e["y"] - 0.35 * e["size"] < q["y1"]]
            a = (q["x1"] - q["x0"]) * (q["y1"] - q["y0"])
            if sum((f[0][2] - f[0][0]) * (f[0][3] - f[0][1]) for f in mine) < 0.45 * a or sum(len(e["text"]) for e in t) > 60:
                continue
            edge = lambda b, m=0.4 * self.main: q["x0"] - m < b[0] and b[2] < q["x1"] + m and q["y0"] - m < b[1] and b[3] < q["y1"] + m
            r = [z for z in rules if edge((z["x0"], z["y0"], z["x1"], z["y1"]))]
            v = [z for z in vr if edge(z[:4])]
            boxes.remove(q)
            for z in r:
                rules.remove(z)
            vr[:] = [z for z in vr if all(z is not k for k in v)]
            figs = [f for f in figs if all(f is not k for k in mine)] + [[(q["x0"], q["y0"], q["x1"], q["y1"]), [z for z in (q["fill"], q["line"]) if z is not None and z.get("type")] + [
                e for f in mine for e in f[1]] + [z["el"] for z in r] + [z[4] for z in v] + t]]
            self.used |= {e["id"] for e in t}
        for a in sorted(figs, key=lambda f: (f[0][2] - f[0][0]) * (f[0][3] - f[0][1])):      # 그림 안에 통째로 든 그림은 한 장
            b = next((b for b in figs if b is not a and b[0][0] <= a[0][0] and a[0][2] <= b[0][2] and b[0][1] <= a[0][1] and a[0][3] <= b[0][3]), None)
            if b is not None:
                b[1] += a[1]
                figs = [f for f in figs if f is not a]
        # 글줄 사이에 낀 수식: 편집기가 줄에 묶지 못한 것도 문서에서는 글자처럼
        loose = []
        for _, e, b in G:
            if e["type"] != "math" or e["id"] in held or e["id"] in self.used or b[3] - b[1] > 3.2 * self.main:
                continue
            ym = 0.5 * (b[1] + b[3])
            by_ = [t for t in self.T if t["id"] not in self.used and abs(ym - t["y"] + 0.35 * t["size"]) < 0.45 * t["size"] and max(t["x"] - b[2], b[0] - edit._right(t)) < 1.1 * t["size"]
                   and min(edit._right(t), b[2]) - max(t["x"], b[0]) < 0.4 * t["size"] and len(t["text"]) > 1]
            if by_:
                t = min(by_, key=lambda t: max(t["x"] - b[2], b[0] - edit._right(t)))
                loose.append(dict(type="obj", id=t["id"], text=edit.OBJ, x=b[0], w=b[2] - b[0], y=t["y"], up=max(1.0, t["y"] - b[1]), down=max(0.0, b[3] - t["y"]), size=t["size"], face=t["face"],
                                  bgr=t["bgr"], refs=[e], blk=None))
                self.used.add(e["id"])
        for f in figs:                                              # 그래프에 붙은 식(y = f(x))은 그림의 이름표
            for _, e, b in G:
                if e["type"] == "math" and e["id"] not in held and e["id"] not in self.used and near(f[0], b, 1.2 * self.main, 0.8 * self.main) and b[3] - b[1] < 2 * self.main and \
                        min(f[0][2] - f[0][0], f[0][3] - f[0][1]) > 5 * self.main and b[2] - b[0] < 0.6 * (f[0][2] - f[0][0]):
                    self.used.add(e["id"])
                    join(f, b, [e])
        # 그림의 이름표(축의 눈금, 부분의 이름, 그림에 붙은 짧은 설명)
        lab = [e for e in self.T if e["id"] not in self.used and "_badge" not in e]
        for f in sorted(figs, key=lambda f: -(f[0][2] - f[0][0]) * (f[0][3] - f[0][1])):
            if min(f[0][2] - f[0][0], f[0][3] - f[0][1]) < 2.5 * self.main:
                continue
            g0 = f[0]                                               # 그림 자체의 자리(이름표를 붙이며 넓어지기 전)
            side = [q for q in lab if len(q["text"]) > 14 and g0[1] < q["y"] < g0[3] and (0 < q["x"] - g0[2] < 4 * self.main or 0 < g0[0] - edit._right(q) < 4 * self.main)]
            for _ in range(3):
                got = False
                for e in lab:
                    if e["id"] in self.used or len(e["text"]) > 45 or e["size"] > 1.25 * self.main:
                        continue
                    b = (e["x"], e["y"] - 0.8 * e["size"], edit._right(e), e["y"] + 0.2 * e["size"])
                    alone = not any(q is not e and abs(q["y"] - e["y"]) < 0.35 * e["size"] and max(q["x"] - b[2], b[0] - edit._right(q)) < 1.2 * e["size"] and len(q["text"]) > 14 for q in lab)
                    word = len(e["text"]) <= 14 and e["id"] not in prose and near(g0, b, 4 * self.main, 3 * self.main) and not re.match(r"[①-⑳<]|\d{1,2}\s?\.\s|[ㄱ-ㅎ]\s?\.", e["text"]) and near(f[0], b, 1.6 * self.main, 1.1 * self.main)
                    inside = f[0][0] - 1.2 * self.main < b[0] and b[2] < f[0][2] + 1.2 * self.main
                    under = inside and near(g0, b, 0, 1.1 * self.main) and e["size"] < 0.97 * self.main and len(side) >= 3      # 본문 옆에 놓인 그림의 설명
                    core = g0[0] < 0.5 * (b[0] + b[2]) < g0[2] and g0[1] < 0.5 * (b[1] + b[3]) < g0[3]
                    axis = inside and len(e["text"]) <= 14 and 0 < b[1] - f[0][3] < 2.0 * self.main and abs(0.5 * (b[0] + b[2] - g0[0] - g0[2])) < 0.12 * (g0[2] - g0[0]) and e["size"] < self.main    # 가로축의 이름
                    if alone and (word or under or core or axis) and inbox(b) is inbox(f[0]):
                        self.used.add(e["id"])
                        join(f, b, [e])
                        got = True
                if not got:
                    break
        bars = []
        for b, els in figs:
            w, h = b[2] - b[0], b[3] - b[1]
            if w < 0.7 * self.main and 0.7 * self.main < h < 3 * self.main and len(els) == 1 and els[0].get("bgr") is not None:
                bars.append((b, els[0]["bgr"]))                     # 제목 앞의 세로 막대
                continue
            if max(w, h) < 0.45 * self.main:
                continue                                            # 티
            if all(e["type"] == "math" for e in els):
                self.used -= {e["id"] for e in els}
                continue
            out.append(dict(kind="fig", x0=b[0], y0=b[1], x1=b[2], y1=b[3], els=els))
        out += [dict(kind="fig", x0=b[0], y0=b[1], x1=b[2], y1=b[3], els=els, row=True) for b, els in rowp if max(b[2] - b[0], b[3] - b[1]) >= 0.45 * self.main]
        # 글
        T = [e for e in self.T if e["id"] not in self.used] + [e for e in pics if e["id"] not in self.used]
        free = [o for o in inl if o["id"] not in self.used and not any(r["id"] in self.used for r in o["refs"])]
        self._blanks(T, rules)
        for t in [t for t in out if t["kind"] == "fig" and (t.get("row") or t["y1"] - t["y0"] < 1.5 * self.main) and t["x1"] - t["x0"] < 9 * self.main]:
            ym = 0.5 * (t["y0"] + t["y1"])
            on = next((e for e in T if e.get("ul") and e["type"] == "obj" and not e["refs"] and e["x"] < 0.5 * (t["x0"] + t["x1"]) < e["x"] + e["w"] and e["y"] - 1.1 * e["size"] < ym < e["y"] + 0.4 * e["size"]), None)
            if on is not None:
                n, read = len(on["text"]), "".join(str(q.get("ocr") or "") for q in t["els"]).strip()
                k = max(0, min(n, int(round(n * (0.5 * (t["x0"] + t["x1"]) - on["x"]) / on["w"]))))
                if re.fullmatch(r"\(\w\)", read):
                    on["text"] = on["text"][:k] + read + on["text"][k:]
                else:
                    on["text"] = on["text"][:k] + edit.OBJ + on["text"][k:]
                    on["refs"] = [dict(type="pic", els=t["els"])]
                out.remove(t)
                continue
            near_ = [e for e in T if e["type"] == "text" and e["y"] - 0.85 * e["size"] < ym < e["y"] + 0.15 * e["size"]
                     and max(e["x"] - t["x1"], t["x0"] - edit._right(e)) < 1.0 * e["size"] and min(edit._right(e), t["x1"]) - max(e["x"], t["x0"]) < 0.3 * e["size"]]
            if t.get("row"):
                near_ = [e for e in T if e["type"] == "text" and abs(ym - e["y"] + 0.35 * e["size"]) < 0.4 * self.main and abs(e["x"] - t["x0"]) < 0.45 * W] or near_
            if near_:
                e = min(near_, key=lambda e: max(e["x"] - t["x1"], t["x0"] - edit._right(e)))
                read = " ".join(str(q.get("ocr") or "") for q in t["els"])
                T.append(dict(type="obj", id=e["id"], text=edit.OBJ, x=t["x0"], w=t["x1"] - t["x0"], y=e["y"], up=max(1.0, e["y"] - t["y0"]), down=max(0.0, t["y1"] - e["y"]), size=e["size"],
                              face=e["face"], bgr=e["bgr"], refs=[dict(type="pic", els=t["els"])], blk=None, read=read))
                out.remove(t)
        by = {}
        for B in page.get("blocks") or []:
            for m in B["members"]:
                by[edit._base(m)] = B["id"]
        for w in self._columns_of_text(T + free + loose, by, vr, boxes, [t for t in out if t["kind"] == "fig" and t["y1"] - t["y0"] > 3 * self.main] + tabs):
            for P in w:
                cut = [0] + [i for i, l in enumerate(P) if i and _ITEM.match(" ".join(e.get("read") or e["text"] for e in l) + " ")] + [len(P)]
                out += [self._para(P[a:b]) for a, b in zip(cut, cut[1:])]      # 항목(①·ㄱ.·1.)은 언제나 새 문단
        for lid, e, b in G:                                         # 홀로 선 수식
            if e["type"] == "math" and e["id"] not in held and e["id"] not in self.used:
                out.append(dict(kind="math", x0=b[0], y0=b[1], x1=b[2], y1=b[3], el=e))
        for b, col in bars:
            c = [t for t in out if t["kind"] == "text" and 0 < t["x0"] - b[2] < 2.5 * self.main and t["y0"] < 0.5 * (b[1] + b[3]) < t["y1"]]
            if c:
                t = min(c, key=lambda t: t["x0"])
                t["bar"], t["y0"], t["y1"] = (b, col), min(t["y0"], b[1]), max(t["y1"], b[3])
        self.vr = vr
        self._line_numbers(out)
        out += tabs + rules
        # 상자 안에 든 것은 상자의 것(작은 상자부터)
        boxes.sort(key=lambda q: (q["x1"] - q["x0"]) * (q["y1"] - q["y0"]))
        for i, B in enumerate(boxes):
            for t in out + boxes[:i]:
                if t.get("in"):
                    continue
                cx, cy = 0.5 * (t["x0"] + t["x1"]), 0.5 * (t["y0"] + t["y1"])
                if B["x0"] < cx < B["x1"] and B["y0"] - 0.7 * self.main < cy < B["y1"] and t["x1"] - t["x0"] < 1.04 * (B["x1"] - B["x0"]):
                    t["in"] = True
                    B["kids"].append(t)
        return [t for t in out + boxes if not t.get("in")]

    def _chart(self, e, b, T, G):
        """표로 읽힌 모눈이 실은 그림의 바탕인가: 칸막이를 넘나드는 비스듬한 선이나 그림이 여럿이고, 글이 칸에 맞춰 들어 있지 않다"""
        n = 0
        for _, q, bq in G:
            if q is e or not (bq[0] > b[0] - 6 and bq[1] > b[1] - 6 and bq[2] < b[2] + 6 and bq[3] < b[3] + 6):
                continue
            for z in q["items"] if q["type"] == "group" else [q]:
                if z["type"] == "math" or objects.role(z) == "fill" and z["type"] == "rect":
                    continue
                x0, y0, x1, y1 = edit.bbox(z, self.W, self.H)
                if min(x1 - x0, y1 - y0) < 0.5 * self.main:
                    continue
                n += any(x0 < v < x1 for v in T["xs"][1:-1]) or any(y0 < v < y1 for v in T["ys"][1:-1])
        return n >= 3

    def _bbox(self, id_, G):
        return next((b for _, e, b in G if e["id"] == id_), None)

    @staticmethod
    def _out(b, box):
        return b is not None and (b[0] < box[0] - 12 or b[1] < box[1] - 12 or b[2] > box[2] + 12 or b[3] > box[3] + 12)

    def _frames(self, rules, vr, small):
        """선 넷으로 그린 상자(제목이 윗선에 걸쳐 끊긴 <보기> 상자까지)를 상자로 모은다"""
        out, m = [], self.main
        pool = [(r["x0"], r["y0"], r["x1"], r["y1"], r) for r in rules]
        for q in list(small):                                       # ㄷ자로 이어 그린 테두리
            b = q[0]
            if b[2] - b[0] > 8 * m and b[3] - b[1] > 2.5 * m and all(objects.role(e) == "line" for e in q[1]) and len(q[1]) == 1:
                small.remove(q)
                e = q[1][0]
                out.append(dict(kind="box", x0=b[0], y0=b[1], x1=b[2], y1=b[3], line=e, fill=None, kids=[]))
        # 옆선 하나가 끊겨 사라진 상자: 윗선과 아랫선의 두 끝이 맞으면 빠진 옆선을 채워 준다
        for a in list(vr):
            if any(v is not a and abs(v[1] - a[1]) < m and abs(v[3] - a[3]) < m and abs(v[0] - a[0]) > 6 * m for v in vr):
                continue
            ends = []
            for y in (a[1], a[3]):
                q = [r for r in rules if abs(0.5 * (r["y0"] + r["y1"]) - y) < 0.6 * m and r["x1"] - r["x0"] > 2 * m]
                ends.append((min((r["x0"] for r in q), default=1e9), max((r["x1"] for r in q), default=-1e9)))
            (l0, r0), (l1, r1) = ends
            if abs(l0 - l1) < m and abs(r0 - r1) < m and r1 - l1 > 6 * m and min(abs(a[0] - l1), abs(a[2] - r1)) < m:
                x = l1 if abs(a[2] - r1) < m else r1
                vr.append((x - 1, a[1], x + 1, a[3], a[4]))
        done = True
        while done:
            done = False
            for i, a in enumerate(vr):
                for b in vr:
                    if b[0] - a[0] < 6 * m or abs(a[1] - b[1]) > m or abs(a[3] - b[3]) > m:
                        continue
                    y0, y1, x0, x1 = 0.5 * (a[1] + b[1]), 0.5 * (a[3] + b[3]), a[0], b[2]
                    at = lambda y: [q for q in pool if abs(0.5 * (q[1] + q[3]) - y) < 0.6 * m and q[0] > x0 - m and q[2] < x1 + m]
                    up, dn = at(y0), at(y1)
                    if sum(q[2] - q[0] for q in dn) < 0.8 * (x1 - x0) or sum(q[2] - q[0] for q in up) < 0.3 * (x1 - x0):
                        continue
                    if any(v is not a and v is not b and x0 + m < v[0] < x1 - m and v[1] < y1 and v[3] > y0 for v in vr):
                        continue                                    # 안이 나뉘었다: 표에 가깝다
                    e = dn[0][4]
                    out.append(dict(kind="box", x0=x0, y0=y0, x1=x1, y1=y1, line=dict(sw=e["sw"], bgr=e["bgr"], dash=e["dash"]), fill=None, kids=[]))
                    for q in up + dn:
                        if q[4] in rules:
                            rules.remove(q[4])
                        pool = [z for z in pool if z is not q]
                    vr.remove(a)
                    vr.remove(b)
                    done = True
                    break
                if done:
                    break
        return out

    def _prose(self, page, vr):
        """긴 글의 줄에 든 글 조각들"""
        size_of = {}                                                # 글상자마다 글자 수: 긴 글의 한 줄은 그림의 이름표가 아니다
        owner = {edit._base(m): B["id"] for B in page.get("blocks") or [] for m in B["members"]}
        for e in self.T:
            k = owner.get(edit._base(e["id"]), e["id"])
            size_of[k] = size_of.get(k, 0) + len(e["text"])
        prose = {e["id"] for e in self.T if size_of[owner.get(edit._base(e["id"]), e["id"])] > 24}
        for e in self.T:                                            # 글상자가 잘게 나뉘었어도 한 줄에 글자가 많으면 글이다
            line = sorted([q for q in self.T if q["id"] not in self.used and abs(q["y"] - e["y"]) < 0.3 * e["size"]], key=lambda q: q["x"])
            k, on = next((i for i, q in enumerate(line) if q is e), 0), [e]
            for way in (1, -1):
                i = k + way
                while 0 <= i < len(line) and max(line[i]["x"] - edit._right(line[i - way]), line[i - way]["x"] - edit._right(line[i])) < 5.5 * e["size"] and not any(
                        v[1] < e["y"] < v[3] and min(line[i]["x"], line[i - way]["x"]) < v[0] < max(line[i]["x"], line[i - way]["x"]) for v in vr):
                    on.append(line[i])
                    i += way
            if e["id"] not in self.used and sum(len(q["text"].replace(" ", "")) for q in on) >= 14:
                prose.add(e["id"])
        return [e for e in self.T if e["id"] in prose and e["id"] not in self.used]

    def _inline_pieces(self, small, prose, vr):
        """긴 글의 줄에 낀 못 읽은 조각 → 글자처럼 줄 안에 놓는 그림. (남은 조각, 줄 안의 그림들)"""
        W, H = self.W, self.H
        rows = []
        for e in sorted(prose, key=lambda e: e["x"]):
            r = next((r for r in rows if abs(r[-1]["y"] - e["y"]) < 0.3 * e["size"] and e["x"] - edit._right(r[-1]) < 12 * e["size"] and
                      not any(v[1] < e["y"] < v[3] and edit._right(r[-1]) - 2 < v[0] < e["x"] + 2 for v in vr)), None)
            r.append(e) if r is not None else rows.append([e])
        if not rows:
            return small, []
        mid = lambda b, r: abs(0.5 * (b[1] + b[3]) - min(r, key=lambda e: max(e["x"] - b[2], b[0] - edit._right(e)))["y"] + 0.35 * r[0]["size"])
        cut = []
        for b, els in small:                                        # 위아래 두 줄에 걸쳐 묶인 조각은 줄마다 나눈다
            q = els[0]
            if len(els) == 1 and q["type"] == "group" and not q.get("xf") and b[3] - b[1] > 1.3 * self.main and len(q["items"]) > 1:
                bb = [edit.bbox(z, W, H) for z in q["items"]]
                near = [[k for k, r in enumerate(rows) if z[3] - z[1] < 1.4 * r[0]["size"] and mid(z, r) < 0.5 * r[0]["size"] and r[0]["x"] - r[0]["size"] < z[2] and z[0] < edit._right(r[-1]) + 1.0 * r[0]["size"]] for z in bb]
                sure = [i for i, n in enumerate(near) if n]
                if len(sure) > 0.4 * len(near) and len({near[i][0] for i in sure}) > 1:
                    near = [n or near[min(sure, key=lambda j: abs(bb[i][1] + bb[i][3] - bb[j][1] - bb[j][3]))] for i, n in enumerate(near)]
                    for k in sorted({k[0] for k in near}):
                        z = [i for i, n in enumerate(near) if n[0] == k]
                        g = [bb[i] for i in z]
                        cut.append([(min(v[0] for v in g), min(v[1] for v in g), max(v[2] for v in g), max(v[3] for v in g)), [dict(q, items=[q["items"][i] for i in z])]])
                    continue
            cut.append([b, els])
        small, mine = cut, [[] for _ in rows]
        more = True
        while more:
            more = False
            for z in list(small):
                b = z[0]
                for k, r in enumerate(rows):
                    s = r[0]["size"]
                    if b[3] - b[1] > 1.35 * s or b[2] - b[0] > 9 * s or mid(b, r) > 0.5 * s:
                        continue
                    span = [(e["x"], edit._right(e)) for e in r] + [(q[0][0], q[0][2]) for q in mine[k]]
                    if min(q[0] for q in span) - 0.9 * s < b[2] and b[0] < max(q[1] for q in span) + 0.9 * s:
                        mine[k].append(z)
                        small.remove(z)
                        more = True
                        break
        pics = []
        for r, zs in zip(rows, mine):
            one = []
            for b, els in sorted(zs, key=lambda z: z[0][0]):
                p = one[-1] if one else None
                if p and b[0] - p[0][2] < 0.3 * r[0]["size"] and not any(p[0][2] - 3 < 0.5 * (e["x"] + edit._right(e)) < b[0] + 3 for e in r):
                    p[0] = (p[0][0], min(p[0][1], b[1]), max(p[0][2], b[2]), max(p[0][3], b[3]))
                    p[1] += els
                else:
                    one.append([b, list(els)])
            for b, els in one:
                if max(b[2] - b[0], b[3] - b[1]) < 0.3 * r[0]["size"]:
                    continue
                e = min(r, key=lambda e: max(e["x"] - b[2], b[0] - edit._right(e)))
                pics.append(dict(type="obj", id=e["id"], text=edit.OBJ, x=b[0], w=b[2] - b[0], y=e["y"], up=max(1.0, e["y"] - b[1]), down=max(0.0, b[3] - e["y"]), size=e["size"], face=e["face"], bgr=e["bgr"],
                                 refs=[dict(type="pic", els=els)], blk=None, read=" ".join(str(q.get("ocr") or "") for q in els)))
        return small, pics

    def _columns_of_text(self, els, by, vr, boxes, blocks=()):
        """글 조각 → 문단들의 묶음. 글상자가 달라도 한 줄에 이어진 조각은 한 묶음으로 본다"""
        up = {}

        def find(k):
            while up.setdefault(k, k) != k:
                k = up[k]
            return k
        key = {id(e): (e.get("blk") if e["type"] == "obj" and e.get("blk") else by.get(edit._base(e["id"]), e["id"])) for e in els}
        box = lambda e: next((i for i, q in enumerate(boxes) if q["x0"] < e["x"] + 2 and edit._right(e) < q["x1"] + 4 and q["y0"] < e["y"] - 0.35 * e["size"] < q["y1"]), None)
        where = {id(e): box(e) for e in els}
        L = sorted(els, key=lambda e: e["x"])
        for i, a in enumerate(L):
            r = edit._right(a)
            for b in L[i + 1:]:
                if b["x"] - r > 1.3 * a["size"]:
                    break
                if abs(a["y"] - b["y"]) < 0.3 * max(a["size"], b["size"]) and b["x"] > a["x"] + 2 and where[id(a)] == where[id(b)]:
                    up[find(key[id(a)])] = find(key[id(b)])
        G = {}
        for e in els:
            G.setdefault((find(key[id(e)]), where[id(e)]), []).append(e)
        out = []
        for (_, w), g in G.items():
            left, right = min(e["x"] for e in g), max(edit._right(e) for e in g)
            y0, y1 = min(e["y"] - e["size"] for e in g), max(e["y"] for e in g)
            edge = [v[0] for v in vr if v[0] > right - 2 and v[1] < y1 and v[3] > y0] + [e["x"] for e in els if e["x"] > right and y0 < e["y"] < y1 + 2]
            edge += [boxes[w]["x1"]] if w is not None else []
            room = min(edge, default=right) - 1.2 * self.main
            if right - left < 0.6 * (room - left):                  # 자리가 많이 남는데 바뀐 줄은 일부러 바꾼 줄이다
                right = room
            ends = {}                                               # 옆에 그림이 있는 줄의 오른쪽 끝: 그 그림 옆 줄들 가운데 가장 긴 것
            last = None
            for l in edit._line_groups(g):
                e, ym = edit._right(l[-1]), l[0]["y"] - 0.35 * l[0]["size"]
                k = next((i for i, q in enumerate(blocks) if q["x0"] > e - 0.5 * self.main and q["y0"] - 0.5 * self.main < ym < q["y1"] + 0.5 * self.main), None)
                if k is None and last is not None and l[0]["y"] - blocks[last]["y1"] < 2.2 * self.main and abs(e - ends[last]) < 0.6 * self.main:
                    k = last                                        # 그림 바로 아래 한 줄도 비켜 쓴다
                last = None
                if k is not None and right > blocks[k]["x0"]:
                    last = k
                    ends[k] = max(ends.get(k, 0.0), e)
                    ends[id(l[-1])] = k
            P = edit._paragraphs(g, None, (lambda l, r=right, m=ends: m[m[id(l[-1])]] if id(l[-1]) in m else r) if ends else right)
            rows = edit._line_groups(g)
            if len(rows) > 1 and max(sum(len(e["text"]) for e in q) for q in rows) <= 18 and room + 0.4 * self.main > max(edit._right(e) for e in g):
                P = [[q] for q in rows]                             # 짧은 줄들(학년도·학기·시험 이름)은 저마다 한 줄
            out.append(P)
        return out

    def _blanks(self, T, rules):
        """글자 바로 밑의 줄은 밑줄로, 글자 사이의 빈 줄은 밑줄 친 빈칸으로"""
        for r in list(rules):
            if r["x1"] - r["x0"] > 0.45 * self.W:
                continue
            near = [e for e in T if -0.45 * e["size"] < r["y0"] - e["y"] < 0.45 * e["size"]]
            on = [e for e in near if e["x"] > r["x0"] - 0.4 * e["size"] and edit._right(e) < r["x1"] + 0.4 * e["size"]]
            over = [e for e in near if e not in on and min(edit._right(e), r["x1"]) - max(e["x"], r["x0"]) > 0.6 * (r["x1"] - r["x0"])]
            if over:
                xs = edit.char_layout(over[0])[0]
                a = [i for i, (u, v) in enumerate(xs) if r["x0"] - 3 < 0.5 * (u + v) < r["x1"] + 3]
                if a:
                    over[0]["_ul"] = over[0].get("_ul", []) + [(a[0], a[-1] + 1)]
                    rules.remove(r)
                continue
            beside = [e for e in near if e not in on and (0 <= r["x0"] - edit._right(e) < 3 * e["size"] or 0 <= e["x"] - r["x1"] < 3 * e["size"])]
            if not beside:
                continue
            a = min(beside, key=lambda e: min(abs(r["x0"] - edit._right(e)), abs(e["x"] - r["x1"])))
            read = lambda e: re.fullmatch(r"\s*(\(\w\))\s*", str(e.get("read") or ""))
            word = " ".join(e["text"] if not e.get("refs") else read(e)[1] if read(e) else e["text"] for e in on)
            pic = [r2 for e in on if e.get("refs") and not read(e) for r2 in e["refs"]]
            n = max(2, int(round(((r["x1"] - r["x0"]) / a["size"] - 0.5 * len(word)) / 0.28 / 2)))
            for e in on:
                T.remove(e)
            T.append(dict(type="obj", id=a["id"], text="\u00a0" * n + word + "\u00a0" * n, x=r["x0"], w=r["x1"] - r["x0"], y=a["y"], up=a["size"], down=2.0, size=a["size"], face=a["face"],
                          bgr=a["bgr"], refs=pic, blk=None, ul=True))
            rules.remove(r)

    def _line_numbers(self, out):
        """본문 옆의 5·10·15는 글이 아니라 줄 번호다: 문서의 줄 번호 기능으로 넘긴다"""
        N = sorted([(t["lines"][0][0]["y"], int(s), t) for t in out if t["kind"] == "text" and len(t["lines"]) == 1 and t["size"] < 0.95 * self.main
                    for s in ["".join(e["text"] for e in t["lines"][0]).strip()] if re.fullmatch(r"\d{1,2}", s)], key=lambda q: q[0])
        if len(N) < 2 or N[0][1] < 2 or any(b[1] - a[1] != N[0][1] or abs(b[2]["x1"] - a[2]["x1"]) > 0.6 * self.main for a, b in zip(N, N[1:])):
            return
        step, right = N[0][1], max(q[2]["x1"] for q in N)
        L = sorted([(l[0]["y"], t) for t in out if t["kind"] == "text" and t["x0"] > right and t["size"] > N[0][2]["size"] for l in t["lines"] if l[0]["x"] < right + 6 * self.main], key=lambda q: q[0])
        i = [min(range(len(L)), key=lambda i: abs(L[i][0] - q[0]), default=None) for q in N]
        if not L or any(abs(L[a][0] - q[0]) > 0.6 * self.main for a, q in zip(i, N)) or any(b - a != step for a, b in zip(i, i[1:])) or i[0] < step - 1:
            return
        a, b = i[0] - step + 1, i[-1]
        while b + 1 < len(L) and L[b + 1][0] - L[b][0] < 1.6 * (L[i[-1]][0] - L[i[-1] - 1][0]) and abs(L[b + 1][1]["size"] - L[b][1]["size"]) < 0.1 * self.main:
            b += 1
        for _, t in L[a:b + 1]:
            t["num"] = True
        self.step, gone = step, {id(q[2]) for q in N}
        out[:] = [t for t in out if id(t) not in gone]

    def _para(self, P):
        xs = [e for L in P for e in L]
        gaps = [b[0]["y"] - a[0]["y"] for a, b in zip(P, P[1:])]
        size = float(np.median([e["size"] for e in xs]))
        pitch = float(np.median(gaps)) if gaps else 1.35 * size
        up = max([0.8 * e["size"] for e in xs] + [e["up"] for e in xs if e["type"] == "obj"])
        return dict(kind="text", lines=P, size=size, pitch=pitch, x0=min(e["x"] for e in xs), x1=max(edit._right(e) for e in xs), y0=P[0][0]["y"] - up, y1=P[-1][0]["y"] + 0.22 * size)

    # ── 글자
    def rpr(self, e, ul=False):
        fc, sz = e["face"], max(2, int(round(e["size"] * self.k / 10)))              # 반 포인트
        c = _hex(e["bgr"])
        F = quoteattr(fc.family)
        q = f"<w:rFonts w:ascii={F} w:hAnsi={F} w:eastAsia={F} w:cs={F}/>"
        if fc.weight >= 600 or e.get("fb"):
            q += "<w:b/><w:bCs/>"
        if fc.italic or e.get("sk"):
            q += "<w:i/><w:iCs/>"
        if e.get("st"):
            q += "<w:strike/>"
        if c != "000000":
            q += f'<w:color w:val="{c}"/>'
        if e.get("sup"):
            sz = int(round(sz / 0.62))
        q += f'<w:sz w:val="{sz}"/><w:szCs w:val="{sz}"/>'
        if e.get("ul") or ul:
            q += '<w:u w:val="single"/>'
        b = e.get("_badge") or {}
        if b.get("line") is not None:
            q += f'<w:bdr w:val="single" w:sz="{self._sz(b["line"])}" w:space="0" w:color="{_hex(b["line"]["bgr"])}"/>'
        fill = b["fill"]["bgr"] if b.get("fill") is not None else e.get("hl")
        if fill is not None:
            q += f'<w:shd w:val="clear" w:color="auto" w:fill="{str(fill).lstrip("#").upper() if isinstance(fill, str) else _hex(fill)}"/>'
        if e.get("sup"):
            q += f'<w:vertAlign w:val="{"superscript" if e["sup"] > 0 else "subscript"}"/>'
        return f"<w:rPr>{q}</w:rPr>"

    def _sz(self, line):
        return max(2, min(96, int(round(float(line.get("sw") or 2) * self.k / 20 * 8))))

    def runs(self, text, src):
        """글과 글자마다의 조각 → 런들"""
        out, i, pos = [], 0, {}
        while i < len(text):
            e = src[i]
            if e["type"] == "obj" and e["refs"] and text[i] == edit.OBJ:
                for r in e["refs"]:
                    out.append(omml.math(r["latex"], self.rpr(e)) if r["type"] == "math" else self.crop(r["els"] if r["type"] == "pic" else [r], base=e["y"])[0])
                i += 1
                continue
            if text[i] == edit.OBJ:                                 # 가리키는 것이 없는 자리표
                i += 1
                continue
            j, at = i, pos.get(id(e), 0)
            U = e.get("_ul") or []
            u0 = any(a <= at < b for a, b in U)
            while j < len(text) and src[j] is e and text[j] != edit.OBJ and any(a <= at + j - i < b for a, b in U) == u0:
                j += 1
            pos[id(e)] = at + j - i
            t = text[i:j]
            if e.get("_badge"):
                t = "\u00a0" + t.strip() + "\u00a0"
            pr = self.rpr(e, u0)
            for k, piece in enumerate(re.split(r"(\t|\n)", t)):
                if piece == "\t":
                    out.append("<w:r><w:tab/></w:r>")
                elif piece == "\n":
                    out.append("<w:r><w:br/></w:r>")
                elif piece:
                    if JOIN:
                        piece = re.sub(r"(?<=[^\s])(?=[^\s])", "\u2060", piece)
                    out.append(f'<w:r>{pr}<w:t xml:space="preserve">{escape(piece)}</w:t></w:r>')
            i = j
        return "".join(out)

    def crop(self, els, pad=2, anchor=None, base=None):
        """요소들을 그림 한 장으로. (xml, 폭, 높이)"""
        b = [edit.bbox(e, self.W, self.H) for e in els]
        x0, y0 = max(0, int(min(q[0] for q in b)) - pad), max(0, int(min(q[1] for q in b)) - pad)
        x1, y1 = min(self.W, int(math.ceil(max(q[2] for q in b))) + pad), min(self.H, int(math.ceil(max(q[3] for q in b))) + pad)
        im = S.render([q for e in els for q in _placed(e)], self.W, self.H)[y0:y1, x0:x1]
        alt = " ".join(e["text"] for e in els if e["type"] == "text")[:200] or "그림"
        if anchor is not None:
            anchor = dict(anchor, x=(x0 - anchor["x"]) * self.emu, y=(y0 - anchor["y"]) * self.emu)
        low = 0 if base is None else round((y1 - base) * self.k / 10)       # 글줄 아래로 내려온 만큼(반 포인트)
        return self.d.drawing(im, (x1 - x0) * self.emu, (y1 - y0) * self.emu, anchor, alt, low), x1 - x0, y1 - y0

    # ── 흘려 쓰기
    def ppr(self, before=0.0, line=None, exact=True, left=0.0, first=0.0, right=0.0, jc=None, tabs=(), extra="", style=None):
        if before > 1.2 * self.main:                                # 문제 사이의 큰 빈칸은 조금 줄여, 글꼴이 달라 길어져도 쪽이 넘치지 않게
            before -= 0.12 * before
        before -= self.debt
        self.debt = max(0.0, -before)
        q = f'<w:pStyle w:val="{style}"/>' if style else ""
        if self.step and not self.num:
            q += "<w:suppressLineNumbers/>"
        q += extra + "<w:wordWrap/>"                                 # 낱말 한가운데서 줄을 바꾸지 않는다(한글 단어 잘림 허용 끔)
        if tabs:
            q += "<w:tabs>" + "".join(f'<w:tab w:val="left" w:pos="{self.tw(t)}"/>' for t in tabs) + "</w:tabs>"
        sp = f'w:before="{max(0, self.tw(before))}" w:after="0"'
        if line:
            sp += f' w:line="{max(20, self.tw(line))}" w:lineRule="{"exact" if exact else "atLeast"}"'
        q += f"<w:spacing {sp}/>"
        a, b, c = self.tw(left), self.tw(first), self.tw(right)
        if a or b or c:
            q += f'<w:ind w:left="{a}" w:right="{c}"' + (f' w:firstLine="{b}"' if b > 0 else f' w:hanging="{-b}"' if b < 0 else "") + "/>"
        if jc:
            q += f'<w:jc w:val="{jc}"/>'
        return f"<w:pPr>{q}</w:pPr>"

    def flow(self, things, x0, x1, y):
        """위에서 아래로. 돌려주는 값: (xml 목록, 마지막 y)"""
        out = []
        for band in self.bands(things):
            xml, y = self.band(band, x0, x1, y)
            out += xml
        return out, y

    def bands(self, things):
        out = []
        for t in sorted(things, key=lambda t: (t["y0"], t["x0"])):
            if out:
                b = out[-1]
                lo, hi = min(q["y0"] for q in b), max(q["y1"] for q in b)
                if t["kind"] == "rule" and any(q["kind"] in ("table", "box", "fig") and q["y0"] < t["y0"] < q["y1"] and (t["x0"] > q["x1"] - 3 or t["x1"] < q["x0"] + 3) for q in b):
                    b.append(t)                                     # 표 옆에 놓인 답 쓰는 줄
                    continue
                if min(hi, t["y1"]) - max(lo, t["y0"]) > 0.3 * min(hi - lo, t["y1"] - t["y0"]) and t["kind"] != "rule" and any(q["kind"] != "rule" for q in b):
                    b.append(t)
                    continue
            out.append([t])
        return out

    def band(self, B, x0, x1, y):
        if len(B) == 1:
            return getattr(self, "put_" + B[0]["kind"])(B[0], x0, x1, y)
        line = lambda t: t["kind"] == "text" and len(t["lines"]) == 1 or t["kind"] in ("math", "fig") and t["y1"] - t["y0"] < 2.6 * self.main
        if all(line(t) for t in B) and any(t["kind"] == "text" for t in B):
            base = lambda t: t["lines"][0][0]["y"] if t["kind"] == "text" else 0.5 * (t["y0"] + t["y1"]) + 0.35 * self.main
            low = [t for t in B if t["kind"] == "text" and t["size"] < 1.4 * self.main]
            two = [t for t in low if any(abs(base(t) - base(q)) > 0.9 * self.main for q in low)]
            if two and len(low) < sum(t["kind"] == "text" for t in B):
                return self._beside(B, x0, x1, y, 2.5 * self.main)
            rows = []                                               # 큰 제목 옆에 두 줄로 놓인 머리글은 줄마다 따로
            head = [t for t in B if t["kind"] == "text" and re.fullmatch(r"\d{1,2}\s*[.)]", "".join(e["text"] for e in t["lines"][0]).strip())]
            for t in sorted([t for t in B if t["kind"] == "text" and (t not in head or len(head) != 1 or len(B) == 1)], key=base) + (head if len(head) == 1 and len(B) > 1 else []):
                if t in head and len(head) == 1 and rows:           # 문항 번호는 옆 수식의 가운데에 맞춰 조금 높이 놓일 수 있다
                    min(rows, key=lambda q: abs(base(q[0]) - base(t))).append(t)
                    continue
                if rows and base(t) - base(rows[-1][0]) < 0.45 * min(t["size"], rows[-1][0]["size"]):
                    rows[-1].append(t)
                else:
                    rows.append([t])
            if len(rows) > 1:
                small = [q for q in rows if max(t["size"] for t in q) < 1.4 * self.main] or rows
                for t in [t for q in rows if q not in small for t in q] + [t for t in B if t["kind"] != "text"]:
                    min(small, key=lambda q: abs(base(q[0]) - base(t))).append(t)
                out = []
                for q in small:
                    xml, y = self.one_line(q, x0, x1, y)
                    out += xml
                return out, y
            return self.one_line(B, x0, x1, y)
        if all(t["kind"] == "text" for t in B) and max(len(t["lines"]) for t in B) <= 3:
            base = [[l[0]["y"] for l in t["lines"]] for t in B]     # 줄이 서로 나란한 머리글(학년·반·번·이름): 줄마다 탭으로
            long_ = max(base, key=len)
            if len(long_) > 1 and all(any(abs(u - v) < 0.35 * self.main for v in long_) for q in base for u in q):
                out = []
                for v in long_:
                    row = [self._para([l]) for t in B for l in t["lines"] if abs(l[0]["y"] - v) < 0.35 * self.main]
                    xml, y = self.one_line(row, x0, x1, y)
                    out += xml
                return out, y
        figs = [t for t in B if t["kind"] == "fig"]
        rest = [t for t in B if t["kind"] != "fig"]
        if len(figs) == 1 and rest and all(t["kind"] == "text" for t in rest):
            f = figs[0]
            if min(t["y0"] for t in rest) > f["y0"] + 0.5 * (f["y1"] - f["y0"]):       # 그림 아래쪽에 걸친 줄은 옆 글이 아니라 다음 줄이다
                xml, y = self.put_fig(f, x0, x1, y)
                more, y = self.flow(rest, x0, x1, y)
                return xml + more, y
            by = [(l[0]["x"], edit._right(l[-1]), l) for t in rest for l in t["lines"] if f["y0"] - 0.2 * self.main < l[0]["y"] - 0.35 * l[0]["size"] < f["y1"] + 0.2 * self.main]
            if by and (f["x0"] > max(q[1] for q in by) - self.main or f["x1"] < min(q[0] for q in by) + self.main):
                top = min(rest, key=lambda t: t["y0"])              # 글 옆의 그림: 글이 비켜 흐르게
                end, full = max(q[1] for q in by), max(t["x1"] for t in rest)
                by += [(0, 0, l) for t in rest for l in t["lines"] if 0 <= l[0]["y"] - 0.35 * l[0]["size"] - f["y1"] - 0.2 * self.main < 2.0 * self.main and abs(edit._right(l[-1]) - end) < 0.6 * self.main]
                for t in rest:
                    t["ends"] = [edit._right(l[-1]) + (full - end if any(l is q[2] for q in by) else 0.0) for l in t["lines"]]
                top["float"] = f
                xml, y2 = self.flow(rest, x0, x1, y)
                return xml, y2
        return self._beside(B, x0, x1, y, -0.5 * self.main)

    def _beside(self, B, x0, x1, y, room):
        """나란한 것들. room보다 좁은 틈은 같은 칸으로"""
        cols = []
        for t in sorted(B, key=lambda t: t["x0"]):
            if cols and t["x0"] < max(q["x1"] for q in cols[-1]) + room:
                cols[-1].append(t)
            else:
                cols.append([t])
        if len(cols) == 1:                                          # 겹쳐서 나눌 수 없다: 차례로
            out = []
            for t in sorted(B, key=lambda t: (t["y0"], t["x0"])):
                xml, y = getattr(self, "put_" + t["kind"])(t, x0, x1, y)
                out += xml
            return out, y
        # 나란한 것들: 테두리 없는 표
        lo = [min(t["x0"] for t in c) for c in cols]
        hi = [max(t["x1"] for t in c) for c in cols]
        xs = [min(x0, lo[0])] + [0.5 * (a + b) for a, b in zip(hi, lo[1:])] + [max(x1, hi[-1])]
        top = max(y, min(min(t["y0"], t["lines"][0][0]["y"] - 0.78 * t["pitch"]) if t["kind"] == "text" else t["y0"] for t in B))
        tc, end = [], max(t["y1"] for t in B)
        tail = end
        for a, b, c in zip(xs, xs[1:], cols):
            tc.append(self.tc(b - a, self.inside(c, a, b, top), mar=0))
            tail = max(tail, self.tail)
        gap = self.gap(top - y)
        self.debt += tail - end                                     # 칸이 길어진 만큼 아래에서 당긴다
        return [gap, self.tbl([b - a for a, b in zip(xs, xs[1:])], [(None, tc)], xs[0] - x0)], end

    def closed(self, xml):
        """칸은 문단으로 끝나야 한다"""
        return xml + ([self.gap(0)] if not xml or xml[-1].rstrip().endswith("</w:tbl>") else [])

    def gap(self, h):
        h -= self.debt
        real = max(20 / self.k, h)                                  # 줄 높이는 1포인트보다 작을 수 없다
        self.debt = 0.0
        q = f"<w:p>{self.ppr(line=real)}</w:p>"
        self.debt = real - h
        return q

    def inside(self, things, x0, x1, y):
        """칸 안을 흘려 쓴다(밖의 밀린 길이는 그대로 둔다)"""
        keep, self.debt = self.debt, 0.0
        xml, end = self.flow(things, x0, x1, y)
        xml = "".join(self.closed(xml))
        self.tail = end + self.debt                                 # 칸 안의 글이 실제로 끝나는 곳
        self.debt = keep
        return xml

    def tbl(self, cols, rows, ind):
        grid = "".join(f'<w:gridCol w:w="{self.tw(c)}"/>' for c in cols)
        tr = "".join("<w:tr>" + (f'<w:trPr><w:trHeight w:val="{self.tw(h)}" w:hRule="atLeast"/></w:trPr>' if h else "") + "".join(tc) + "</w:tr>" for h, tc in rows)
        return (f'<w:tbl><w:tblPr><w:tblW w:w="{self.tw(sum(cols))}" w:type="dxa"/><w:tblInd w:w="{self.tw(ind)}" w:type="dxa"/><w:tblLayout w:type="fixed"/></w:tblPr>'
                f"<w:tblGrid>{grid}</w:tblGrid>{tr}</w:tbl>")

    def tc(self, w, xml, span=1, merge=None, edges=None, fill=None, valign=None, mar=None):
        q = f'<w:tcW w:w="{self.tw(w)}" w:type="dxa"/>'
        if span > 1:
            q += f'<w:gridSpan w:val="{span}"/>'
        if merge:
            q += '<w:vMerge w:val="restart"/>' if merge == "restart" else "<w:vMerge/>"
        if edges:
            q += "<w:tcBorders>" + "".join(
                f'<w:{k} w:val="{"dashed" if st.get("dash") else "single"}" w:sz="{self._sz(st)}" w:space="0" w:color="{_hex(st["bgr"])}"/>' if st else f'<w:{k} w:val="nil"/>'
                for k, st in ((k, edges.get(k)) for k in ("top", "left", "bottom", "right"))) + "</w:tcBorders>"
        if fill is not None:
            q += f'<w:shd w:val="clear" w:color="auto" w:fill="{_hex(fill)}"/>'
        if mar is not None:
            q += f'<w:tcMar><w:left w:w="{self.tw(mar)}" w:type="dxa"/><w:right w:w="{self.tw(mar)}" w:type="dxa"/></w:tcMar>'
        if valign:
            q += f'<w:vAlign w:val="{valign}"/>'
        return f"<w:tc><w:tcPr>{q}</w:tcPr>{xml}</w:tc>"

    def _style(self, t):
        """본문보다 크고 굵은 짧은 줄은 제목(문서 탐색 창에 뜬다)"""
        if t["kind"] != "text" or len(t["lines"]) > 2:
            return None
        xs = [e for L in t["lines"] for e in L if e["type"] == "text"]
        n = sum(len(e["text"]) for e in xs)
        if not xs or n > 45 or n < 2 or sum(len(e["text"]) for e in xs if e["face"].weight >= 600) < 0.6 * n:
            return None
        r = t["size"] / self.main
        return "Heading1" if r > 1.5 else "Heading2" if r > 1.18 else None

    def put_text(self, t, x0, x1, y):
        self.num = bool(t.get("num"))
        out = self._text(t, x0, x1, y)
        self.num = False
        return out

    def _text(self, t, x0, x1, y):
        L = t["lines"]
        if len(L) == 1:
            return self.one_line([t], x0, x1, y)
        text, src = edit._seq(L)
        obj = any(e["type"] == "obj" and e["refs"] and (e["up"] > 0.8 * t["pitch"] or e["down"] > 0.24 * t["pitch"]) for l in L for e in l)
        rest = min(l[0]["x"] for l in L[1:])
        ends = t.get("ends") or [edit._right(l[-1]) for l in L]
        right = max(ends)
        a0 = next((e.get("al") for l in L for e in l if e.get("al")), None)
        mids = [0.5 * (l[0]["x"] + e) for l, e in zip(L, ends)]
        if a0:
            jc = {"justify": "both"}.get(a0, a0)
        elif len(L) > 1 and max(mids) - min(mids) < 0.4 * t["size"] and max(l[0]["x"] for l in L) - min(l[0]["x"] for l in L) > 0.8 * t["size"]:
            jc = "center"
        else:
            jc = "both" if len(L) > 2 and max(ends[:-1]) - min(ends[:-1]) < 0.35 * t["size"] else None
        slack = 0.0 if jc == "both" else 1.0 * t["size"]
        top = L[0][0]["y"] - 0.78 * t["pitch"]
        pr = self.ppr(top - y, t["pitch"], not obj, 0 if jc == "center" else rest - x0, 0 if jc == "center" else L[0][0]["x"] - rest,
                      max(0.0, x1 - right - slack) if jc != "center" else 0.0, jc, style=self._style(t), extra=self._bar(t, x0))
        return [f"<w:p>{pr}{self._float(t, top, x0)}{self.runs(text, src)}</w:p>"], L[-1][0]["y"] + 0.22 * t["pitch"]

    def _bar(self, t, x0):
        if not t.get("bar"):
            return ""
        b, col = t["bar"]
        return f'<w:pBdr><w:left w:val="single" w:sz="{max(6, min(96, int(round((b[2] - b[0]) * self.k / 20 * 8))))}" w:space="{max(1, min(31, int((t["x0"] - b[2]) * self.k / 20)))}" w:color="{_hex(col)}"/></w:pBdr>'

    def _float(self, t, top, x0):
        f = t.pop("float", None)
        return "" if f is None else self.crop(f["els"], anchor=dict(x=x0, y=top, hrel="column", vrel="paragraph"))[0]

    def one_line(self, B, x0, x1, y):
        """한 줄에 놓인 것들: 틈이 크면 탭으로"""
        items = []
        for t in B:
            if t["kind"] == "text":
                items += [(e["x"], edit._right(e), e) for e in t["lines"][0]]
            else:
                items.append((t["x0"], t["x1"], t))
        items.sort(key=lambda q: q[0])
        txt = [t for t in B if t["kind"] == "text"]
        size = max(t["size"] for t in txt)
        base = float(np.median([t["lines"][0][0]["y"] for t in txt]))
        big = lambda up, down: up > 1.08 * size or down > 0.33 * size
        tall = [t for t in B if t["kind"] != "text" and big(base - t["y0"], t["y1"] - base)] or [
            e for _, _, e in items if e.get("type") == "obj" and e["refs"] and big(e["up"], e["down"])]
        up = max([1.16 * size] + [base - t["y0"] for t in B if t["kind"] != "text"] + [e["up"] for _, _, e in items if e.get("type") == "obj" and e["refs"]])
        line = 1.35 * size
        tabs, xml, prev = [], "", None
        a, b = items[0][0], items[-1][1]
        jc = None
        al = next((e.get("al") for t in txt for e in t["lines"][0] if e.get("al")), None)
        wide = max((q[0] - p[1] for p, q in zip(items, items[1:])), default=0.0)
        if al:
            jc = {"justify": None, "left": None}.get(al, al)
        elif wide < 1.6 * size and a - x0 > 0.08 * (x1 - x0) and abs((a - x0) - (x1 - b)) < 0.03 * (x1 - x0) + 0.3 * size:
            jc = "center"
        elif wide < 1.6 * size and x1 - b < 0.5 * size and a - x0 > 0.35 * (x1 - x0):
            jc = "right"
        for u, v, e in items:
            if prev is not None:
                g = u - prev[1]
                if g > 1.6 * size:
                    tabs.append(u - x0)
                    xml += "<w:r><w:tab/></w:r>"
                elif g > 0.13 * size:
                    q = prev[2] if prev[2].get("type") == "text" and not prev[2].get("_badge") else e if e.get("type") == "text" and not e.get("_badge") else txt[0]["lines"][0][0]
                    n = max(1, int(round(g / (0.3 * size)))) if g > 0.75 * size else 1
                    xml += f'<w:r>{self.rpr(dict(q, _badge=None))}<w:t xml:space="preserve">{" " * n}</w:t></w:r>'
            if e.get("kind") == "fig":
                xml += self.crop(e["els"], base=base)[0]
            elif e.get("kind") == "math":
                xml += omml.math(e["el"]["latex"], "")
            else:
                xml += self.runs(e["text"], [e] * len(e["text"]))
            prev = (u, v, e)
        top = base - 0.78 * line if not tall else base - up
        t0 = next((t for t in B if t.get("bar")), None)
        fl = "".join(self._float(t, top, x0) for t in B)
        pr = self.ppr(top - y, line, not tall, 0 if jc else max(0.0, a - x0), 0, 0, jc, tabs, extra=self._bar(t0, x0) if t0 else "", style=self._style(txt[0]) if len(B) == 1 else None)
        return [f"<w:p>{pr}{fl}{xml}</w:p>"], base + (0.29 * size if tall else 0.22 * line)

    def put_math(self, t, x0, x1, y):
        jc = "center" if t["x0"] - x0 > 0.12 * (x1 - x0) else None
        return [f'<w:p>{self.ppr(t["y0"] - y, left=0 if jc else t["x0"] - x0, jc=jc)}<m:oMathPara><m:oMathParaPr><m:jc m:val="{jc or "left"}"/></m:oMathParaPr>{omml.math(t["el"]["latex"], "")}</m:oMathPara></w:p>'], t["y1"]

    def put_fig(self, t, x0, x1, y):
        xml, w, h = self.crop(t["els"])
        mid = abs((t["x0"] - x0) - (x1 - t["x1"])) < 0.06 * (x1 - x0)
        pr = self.ppr(t["y0"] - y, left=0 if mid else max(0.0, t["x0"] - x0), jc="center" if mid else None)
        return [f'<w:p>{pr[:-8]}<w:rPr><w:sz w:val="2"/><w:szCs w:val="2"/></w:rPr></w:pPr>{xml}</w:p>'], t["y1"]       # 문단 기호가 그림 아래에 자리를 차지하지 않게

    def put_rule(self, t, x0, x1, y):
        e = f'<w:pBdr><w:top w:val="{"dashed" if t["dash"] else "single"}" w:sz="{self._sz(t)}" w:space="0" w:color="{_hex(t["bgr"])}"/></w:pBdr>'
        pr = self.ppr(t["y0"] - y, 3.0, True, max(0.0, t["x0"] - x0), 0, max(0.0, x1 - t["x1"]), extra=e)
        return [f"<w:p>{pr}</w:p>"], t["y0"] + 3.0

    def put_box(self, t, x0, x1, y):
        pad = 0.45 * self.main
        kids, w = t["kids"], t["x1"] - t["x0"]
        lines = [k for k in kids if k["kind"] == "text"]
        title = next((k for k in lines if len(k["lines"]) == 1 and abs(k["lines"][0][0]["y"] - 0.35 * k["size"] - t["y0"]) < 0.6 * k["size"]), None)     # 테두리에 걸친 제목(<보기>)
        st = dict(sw=float(t["line"].get("sw") or 2), bgr=t["line"]["bgr"], dash=t["line"].get("dash")) if t["line"] is not None else None
        cut = sorted({round(0.5 * (v[0] + v[2])) for v in self.vr if t["x0"] + self.main < v[0] < t["x1"] - self.main and v[1] < t["y0"] + self.main and v[3] > t["y1"] - self.main})
        if cut:                                                     # 세로줄로 나뉜 상자는 한 줄짜리 표
            xs, tc = [t["x0"]] + cut + [t["x1"]], []
            for a, b in zip(xs, xs[1:]):
                xml = self.inside([k for k in kids if a < 0.5 * (k["x0"] + k["x1"]) <= b], a + 0.3 * pad, b - 0.3 * pad, t["y0"])
                tc.append(self.tc(b - a, xml, edges={k: st for k in ("top", "left", "bottom", "right")}, fill=t["fill"]["bgr"] if t["fill"] is not None else None, mar=0.3 * pad))
            return [self.gap(t["y0"] - y), self.tbl([b - a for a, b in zip(xs, xs[1:])], [(t["y1"] - t["y0"], tc)], t["x0"] - x0), self.gap(1)], t["y1"] + 1
        xml = self.inside(kids, t["x0"] + pad, t["x1"] - pad, t["y0"] - (0.6 * self.main if title else 0))
        over = max(0.0, self.tail + (0.6 * self.main if title else 0) - t["y1"])
        cell = self.tc(w, xml, edges={k: st for k in ("top", "left", "bottom", "right")}, fill=t["fill"]["bgr"] if t["fill"] is not None else None,
                       valign="center" if len(lines) == len(kids) == 1 else None, mar=pad)
        gap = self.gap(t["y0"] - y)
        h = t["y1"] - t["y0"] - (float(st["sw"]) if st else 0)
        room = max(0.0, t["y1"] - max([k["y1"] for k in kids] + [t["y0"]]) - 0.6 * self.main)       # 비어 있는 아래쪽(풀이 칸)은 밀린 만큼 줄인다
        cut = min(0.35 * room, self.debt + 0.04 * h)
        self.debt = max(0.0, self.debt - cut) + over
        return [gap, self.tbl([w], [(h - cut, [cell])], t["x0"] - x0), self.gap(1)], t["y1"] + 1

    def put_table(self, t, x0, x1, y):
        T, C = t["T"], t["cells"]
        xs, ys = T["xs"], T["ys"]
        all_ = list(C.values())
        keep, self.debt = self.debt, 0.0
        sw = float(np.median([float(q.get("sw") or 2) for q in T["h"].values() if q] or [0]))
        at = {}
        for k, c in enumerate(T["cells"]):
            if c:
                for r in range(c[0], c[1]):
                    at[r, c[2]] = (k, c, r == c[0])
        rows = []
        for r in range(len(ys) - 1):
            j, tc = 0, []
            while j < len(xs) - 1:
                q = at.get((r, j))
                if q is None:
                    tc.append(self.tc(xs[j + 1] - xs[j], self.gap(0)))
                    j += 1
                    continue
                k, c, first = q
                e = dict(top=T["h"].get((c[0], j)) if first else None, bottom=T["h"].get((c[1], j)) if r == c[1] - 1 else None, left=T["v"].get((r, c[2])), right=T["v"].get((r, c[3])))
                xml, va = (self.cell(C[k], all_) if first and k in C else (self.gap(0), None))
                tc.append(self.tc(xs[c[3]] - xs[c[2]], xml, c[3] - c[2], None if c[1] - c[0] == 1 else "restart" if first else "go", e, T["fill"].get(k), va))
                j = c[3]
            rows.append((ys[r + 1] - ys[r] - sw, tc))
        self.debt = keep
        return [self.gap(t["y0"] - y), self.tbl([b - a for a, b in zip(xs, xs[1:])], rows, t["x0"] - x0), self.gap(1)], t["y1"] + 1

    def cell(self, c, all_):
        pic = "".join(self.crop([e])[0] for e in c["more"] if e["type"] != "math")
        if not c["els"]:
            m = "".join(omml.math(e["latex"], "") for e in c["more"] if e["type"] == "math")
            return f'<w:p>{self.ppr(jc="center" if pic or m else None)}{m}{pic}</w:p>', "center"
        look = edit._cell_look(c, all_)
        _, text, src = edit._cell_lines(c)
        jc = {"left": None, "justify": "both"}.get(look[1], look[1])
        size = look[0]["size"]
        left = max(0.0, look[4] - 60 / self.k) if jc is None else 0.0
        n = text.count("\n") + 1
        line = min(max(1.15, look[3]) * size, max(1.12 * size, 0.94 * (c["box"][3] - c["box"][1]) / n))      # 줄이 칸보다 크면 표가 길어진다
        pr = self.ppr(line=line, exact=not any(e["type"] == "obj" and e["refs"] for e in c["els"]), left=left, jc=jc)
        out, i = "", 0
        for part in text.split("\n"):
            out += f"<w:p>{pr}{self.runs(part, src[i:i + len(part)])}{pic if i + len(part) >= len(text) else ''}</w:p>"
            i += len(part) + 1
        return out, {"top": None}.get(look[2], look[2])

    # ── 쪽 전체
    def columns(self, things):
        """두 단으로 짠 곳: (위 끝, 아래 끝, 왼 단 오른쪽 끝, 오른 단 왼쪽 끝) 또는 None"""
        best = None
        T = [t for t in things if t["kind"] != "rule" or t["x1"] - t["x0"] > 3 * self.main]
        n = lambda ts: sum(len(t["lines"]) if t["kind"] == "text" else 3 for t in ts)
        for x in np.linspace(0.2, 0.8, 61) * self.W:
            cross = sorted([(t["y0"], t["y1"]) for t in T if t["x0"] < x - 3 and t["x1"] > x + 3])
            cuts = [0.0] + [v for q in cross for v in q] + [float(self.H)]
            for lo, hi in zip(cuts[::2], cuts[1::2]):
                a = [t for t in T if t["x1"] <= x + 3 and lo - 3 <= t["y0"] and t["y1"] <= hi + 3]
                b = [t for t in T if t["x0"] >= x - 3 and lo - 3 <= t["y0"] and t["y1"] <= hi + 3]
                if n(a) < 4 or n(b) < 4:
                    continue
                y0, y1 = max(min(t["y0"] for t in q) for q in (a, b)), min(max(t["y1"] for t in q) for q in (a, b))
                g = min(t["x0"] for t in b) - max(t["x1"] for t in a)
                same = sum(abs(p["lines"][0][0]["y"] - q["lines"][0][0]["y"]) < 0.3 * self.main for p in a if p["kind"] == "text" and len(p["lines"]) == 1
                           for q in b if q["kind"] == "text" and len(q["lines"]) == 1)
                if y1 - y0 > 0.3 * self.H and g > 0.6 * self.main and (best is None or y1 - y0 + g > best[0]) and same < 0.8 * min(len(a), len(b)):
                    best = (y1 - y0 + g, a, b)
        return best and best[1:]

    def write(self, last, ink=None):
        d, W, H = self.d, self.W, self.H
        th = self.things()
        # 종이 끝에 걸린 가는 조각(책상, 다음 장의 모서리)은 글이 아니다
        rim = lambda t: t["y1"] < 0.018 * H or t["y0"] > 0.982 * H or t["x1"] < 0.018 * W or t["x0"] > 0.982 * W
        horn = lambda t: (t["x0"] < 0.03 * W or t["x1"] > 0.97 * W) and (t["y0"] < 0.03 * H or t["y1"] > 0.97 * H) and t["x1"] - t["x0"] < 0.2 * W and t["y1"] - t["y0"] < 0.2 * H      # 말린 모서리
        th = [t for t in th if not (t["kind"] == "fig" and horn(t)) and not (t["kind"] in ("fig", "rule") and rim(t) and min(t["x1"] - t["x0"], t["y1"] - t["y0"]) < 1.0 * self.main)]
        # 쪽 맨 아래에 떨어져 있는 짧은 것(쪽 번호, 상자에 든 '1 / 4')은 꼬리말로
        low = [t for t in th if t["y0"] > 0.915 * H and t["y1"] - t["y0"] < 0.045 * H and t["kind"] != "rule"]
        body_end = max([t["y1"] for t in th if t not in low] + [0.0])
        words = lambda t: " ".join(e["text"] for l in t["lines"] for e in l) if t["kind"] == "text" else " ".join(words(k) for k in t.get("kids", []))
        foot = low if low and len(low) <= 3 and min(t["y0"] for t in low) > body_end + 0.6 * self.main and all(len(words(t)) < 40 for t in low) else []
        if not foot:
            foot = [t for t in low if _PAGE_NO.fullmatch(words(t)) and words(t).strip()][:1]
        th = [t for t in th if t not in foot]
        x0 = min([t["x0"] for t in th] + [0.12 * W])
        x1 = max([t["x1"] for t in th] + [0.88 * W])
        top = max(0.0, min([t["y0"] for t in th] + [0.12 * H]))
        x0, x1 = max(0.02 * W, x0), min(0.98 * W, x1)
        end = max([t["y1"] for t in th] + [0.5 * H])
        fr = ""
        if foot:
            keep, self.debt = self.debt, 0.0
            xml, _ = self.flow(foot, x0, x1, min(t["y0"] for t in foot))
            fr = f'<w:footerReference w:type="default" r:id="{d.footer("".join(self.closed(xml)))}"/>'
            self.debt = keep
        elif d.foot:
            fr = f'<w:footerReference w:type="default" r:id="{d.footer(f"<w:p>{self.ppr()}</w:p>")}"/>'
        # 다른 글꼴로 열려 조금 길어져도 다음 쪽으로 넘치지 않게 아래 여백은 남은 자리의 반만
        bottom = max(0.012 * H, 0.3 * (H - end))
        pg = (f'<w:pgSz w:w="{self.tw(W)}" w:h="{self.tw(H)}"' + (' w:orient="landscape"' if W > H else "") + f'/><w:pgMar w:top="{self.tw(top)}" w:right="{self.tw(W - x1)}" w:bottom="{self.tw(bottom)}" '
              f'w:left="{self.tw(x0)}" w:header="0" w:footer="{max(120, self.tw(H - max(t["y1"] for t in foot))) if foot else 300}" w:gutter="0"/>')
        num = f'<w:lnNumType w:countBy="{self.step}" w:restart="newPage"/>' if self.step else ""
        mute = "<w:suppressLineNumbers/>" if self.step else ""
        col = self.columns(th)
        secs = []
        if col is None:
            xml, _ = self.flow(th, x0, x1, top)
            secs.append((xml, ""))
        else:
            a, b = col
            ids = {id(t) for t in a + b}
            y0, y1 = min(t["y0"] for t in a + b), max(t["y1"] for t in a + b)
            up = [t for t in th if id(t) not in ids and t["y1"] <= y0 + 0.5 * self.main]
            dn = [t for t in th if id(t) not in ids and t not in up]
            y = top
            if up:
                xml, y = self.flow(up, x0, x1, y)
                secs.append((xml, ""))
            ax, bx = max(t["x1"] for t in a), min(t["x0"] for t in b)
            sep = any(ax - 0.5 * self.main < 0.5 * (v[0] + v[2]) < bx + 0.5 * self.main for v in self.vr)
            A, _ = self.flow(a, x0, ax, y)
            self.debt = 0.4 * self.main                             # 단 나누는 문단이 차지하는 높이
            Bx, _ = self.flow(b, bx, x1, y)
            Bx = [f'<w:p><w:pPr>{mute}<w:spacing w:before="0" w:after="0" w:line="20" w:lineRule="exact"/></w:pPr><w:r><w:br w:type="column"/></w:r></w:p>'] + Bx
            wa, wb, g = self.tw(ax - x0), self.tw(x1 - bx), self.tw(bx - ax)
            secs.append((A + Bx, f'<w:cols w:num="2"{" w:sep=" + chr(34) + "1" + chr(34) if sep else ""} w:equalWidth="0"><w:col w:w="{wa}" w:space="{g}"/><w:col w:w="{wb}"/></w:cols>'))
            if dn:
                xml, _ = self.flow(dn, x0, x1, y1)
                secs.append((xml, ""))
        if ink is not None:
            im = d.drawing(ink, W * self.emu, H * self.emu, dict(x=0, y=0, hrel="page", vrel="page", wrap="none"), "필기")
            secs[0][0].insert(0, f'<w:p>{self.ppr(line=1.0)}{im}</w:p>')
        for i, (xml, cols) in enumerate(secs):
            kind = "nextPage" if i == 0 else "continuous"
            sp = f'<w:sectPr>{fr if i == 0 else ""}<w:type w:val="{kind}"/>{pg}{num}{cols}</w:sectPr>'
            d.body += xml
            if last and i == len(secs) - 1:
                if not xml or xml[-1].endswith("</w:tbl>"):
                    d.body.append(self.gap(0))
                d.body.append(sp)
            else:
                d.body.append(f'<w:p><w:pPr>{mute}<w:spacing w:before="0" w:after="0" w:line="20" w:lineRule="exact"/>{sp}</w:pPr></w:p>')


def ink_image(path, W, H):
    """필기를 바탕이 비치는 그림으로. 앱은 화면과 같은 그림(png)을 만들어 준다. ink.json이면 펜 획만 여기서 그린다. 없으면 None"""
    import svg2pdf
    if path.endswith(".png"):
        im = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_UNCHANGED) if os.path.exists(path) else None
        return cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA) if im is not None and im.ndim == 3 and im.shape[2] == 4 and im[..., 3].any() else None
    try:
        with open(path, encoding="utf-8") as f:
            strokes = json.load(f).get("strokes") or []
    except Exception:
        return None
    if not strokes:
        return None
    im = np.zeros((H, W, 4), np.uint8)
    for hl in (True, False):
        for s in strokes:
            if s.get("t") in ("shape", "tape", "text", "pic") or (s.get("t") == "hl") != hl:
                continue
            c = str(s.get("c", "#000000")).lstrip("#")[-6:]
            bgr = (int(c[4:6], 16), int(c[2:4], 16), int(c[0:2], 16))
            p, m = s["pts"], np.zeros((H, W), np.uint8)
            n = len(p) // 3
            w = [float(s["w"])] * n if hl else svg2pdf.stroke_widths(s.get("t", "pen"), p, float(s["w"]))
            q = lambda v: int(round(v * 16))
            for i in range(n):
                if s.get("t") == "dash" and (i // 6) % 2:
                    continue
                cv2.circle(m, (q(p[3 * i]), q(p[3 * i + 1])), max(8, q(w[i] / 2)), 255, -1, cv2.LINE_AA, 4)
                if i:
                    cv2.line(m, (q(p[3 * i - 3]), q(p[3 * i - 2])), (q(p[3 * i]), q(p[3 * i + 1])), 255, max(1, int(round(w[i]))), cv2.LINE_AA, 4)
            a = m.astype(np.float32) / 255 * (0.4 if hl else 1.0)
            keep = im[..., 3].astype(np.float32) / 255
            tot = a + keep * (1 - a)
            on = tot > 0
            for k in range(3):
                im[..., k][on] = ((bgr[k] * a + im[..., k] * keep * (1 - a))[on] / tot[on]).round()
            im[..., 3] = (tot * 255).round()
    return im


def sheet(d, path, mm, last):
    """변환하지 않은 쪽(노트·PDF 쪽): 그림 한 장으로"""
    im = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    w, h = mm[0] / 25.4 * 1440, mm[1] / 25.4 * 1440
    pic = d.drawing(im, w * 635, h * 635, dict(x=0, y=0, hrel="page", vrel="page", wrap="none"), "쪽 그림")
    sp = f'<w:sectPr><w:type w:val="nextPage"/><w:pgSz w:w="{int(w)}" w:h="{int(h)}"/><w:pgMar w:top="720" w:right="720" w:bottom="720" w:left="720" w:header="0" w:footer="0" w:gutter="0"/></w:sectPr>'
    d.body.append(f"<w:p>{pic}</w:p>" if last else f"<w:p><w:pPr>{sp}</w:pPr>{pic}</w:p>")
    if last:
        d.body.append(sp)


def pages_to_docx(pages, path, faces, title=None, tell=None):
    """pages: [{"dir": 쪽 폴더, "edits": 작업 목록 파일 또는 None, "ink": 파일 또는 None} 또는 {"image": 그림 파일, "mm": [폭, 높이]}, …]"""
    d = _Docx(title)
    for i, q in enumerate(pages):
        last = i == len(pages) - 1
        if tell is not None:
            tell.page(i + 1, len(pages))
        if q.get("image"):
            sheet(d, q["image"], q.get("mm") or (210, 297), last)
            continue
        edits = []
        if q.get("edits") and os.path.exists(q["edits"]):
            with open(q["edits"], encoding="utf-8") as f:
                edits = json.load(f)
        page, _ = edit.edited(q["dir"], edits, faces)
        with open(os.path.join(q["dir"], "elements.json"), encoding="utf-8") as f:
            objs = json.load(f).get("objs") or []
        ink = ink_image(q["ink"], page["W"], page["H"]) if q.get("ink") else None
        _Page(d, page, objs, faces, q["dir"]).write(last, ink)
    d.save(path)
    return dict(pages=len(pages), pictures=len(d.media))
