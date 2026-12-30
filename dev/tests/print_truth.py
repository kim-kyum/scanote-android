#!/usr/bin/env python3
"""우리가 만든 프린트(samples/*.html)의 정답: 글줄마다 글자·글꼴·굵기·크기·자리, 수식의 LaTeX, 그리고 쪽 그림.
사용자(1061): "최소한 네가 만든 프린트에 대한 스캔은 완벽히 성공시킬 수 있어야 한다" → against_print.py가 이것과 맞대어 틀린 곳을 센다.
같은 원본도 화면(배율 2)과 인쇄(PDF)는 글자 폭의 반올림이 달라 줄바꿈까지 다르다: 종이로 뽑아 찍은 스캔은 --print로 만든 정답과 견준다
(그림은 Edge가 만든 PDF를 pymupdf로 찍는다. 없으면 json만).
사용: python dev/tests/print_truth.py <폴더> [--print] [문서…]   → <폴더>/<문서>.json, .png"""
import html
import json
import os
import pathlib
import re
import subprocess
import sys
import tempfile

out = sys.argv[1]
PRINT = "--print" in sys.argv
docs = [a for a in sys.argv[2:] if a != "--print"]
sys.argv = sys.argv[:1]
import make_samples as M

JS = r"""<script>
document.fonts.ready.then(()=>{
 const cv=document.createElement('canvas').getContext('2d'),R=[],A=[];
 const asc=c=>{cv.font=`${c.fontStyle} ${c.fontWeight} 100px ${c.fontFamily}`;const m=cv.measureText('가x');return [m.fontBoundingBoxAscent,m.fontBoundingBoxDescent]};
 const w=document.createTreeWalker(document.body,NodeFilter.SHOW_TEXT);
 for(let n;n=w.nextNode();){
  const p=n.parentElement;if(!p||['SCRIPT','STYLE'].includes(p.tagName)||p.closest('svg.m'))continue;
  const c=getComputedStyle(p);if(c.visibility=='hidden'||c.opacity=='0')continue;
  let cur=null;const r=document.createRange();
  for(let i=0;i<n.length;i++){
   r.setStart(n,i);r.setEnd(n,i+1);const q=[...r.getClientRects()].pop(),ch=n.data[i];
   if(!q||!q.width&&!/\s/.test(ch)){continue}
   if(/\s/.test(ch)&&!q.width)continue;
   const a=asc(c),k=q.height/(a[0]+a[1]);
   const base=q.top+a[0]*k;
   if(cur&&Math.abs(cur.y-base)<2&&q.left>=cur.x1-6){cur.t+=ch;cur.x1=q.right;cur.c.push([q.left,q.right])}
   else{cur={t:ch,x0:q.left,x1:q.right,y:base,top:q.top,bot:q.bottom,fam:c.fontFamily,w:+c.fontWeight,it:c.fontStyle!='normal',size:parseFloat(c.fontSize),col:p.namespaceURI.includes('svg')?c.fill:c.color,ul:c.textDecorationLine,c:[[q.left,q.right]]};
    if(p.namespaceURI.includes('svg')){const z=p.getScreenCTM();cur.size*=Math.hypot(z.a,z.b);cur.rot=Math.atan2(z.b,z.a)*57.3}
    R.push(cur)}
  }}
 for(const m of document.querySelectorAll('svg.m')){const q=m.getBoundingClientRect();A.push({tex:m.dataset.t,x0:q.left,x1:q.right,top:q.top,bot:q.bottom,size:parseFloat(getComputedStyle(m).fontSize)})}
 const s=document.createElement('pre');s.id='TRUTH';s.textContent=JSON.stringify({text:R,math:A,pseudo:[...document.querySelectorAll('*')].flatMap(e=>['::before','::after'].map(k=>getComputedStyle(e,k).content)).filter(c=>/^".+"$/.test(c)).map(c=>c.slice(1,-1))});document.body.appendChild(s)})
</script>"""


def make(name, size):
    old = M.math_svg
    svg = lambda m: old(m).replace("<svg", '<svg data-t="%s"' % html.escape(html.unescape(m[1]), quote=True), 1)
    src = open(os.path.join(M.HERE, "samples", name + ".html"), encoding="utf-8").read()
    if "<script" not in src:
        src = re.sub(r"\$([^$]+)\$", svg, src)
    css = open(os.path.join(M.HERE, "samples", "base.css"), encoding="utf-8").read().replace("FONTS", pathlib.Path(M.FONTS).resolve().as_uri())
    src = "<!doctype html><meta charset=utf-8>" + src.replace("<link rel=stylesheet href=base.css>", "<style>" + css + "</style>")
    src += JS
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as t:
        p = os.path.join(t, "p.html")
        open(p, "w", encoding="utf-8").write(src)
        r = subprocess.run([M.browser(), "--headless=new", "--disable-gpu", "--no-sandbox", "--hide-scrollbars", "--allow-file-access-from-files", "--user-data-dir=" + os.path.join(t, "u"),
                            "--force-device-scale-factor=" + ("1" if PRINT else "2"), "--virtual-time-budget=8000", f"--window-size={size[0]},{size[1]}", "--dump-dom", pathlib.Path(p).as_uri()], check=True, timeout=90, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        T = json.loads(html.unescape(re.search(r'<pre id="TRUTH">(.*?)</pre>', r.stdout.decode("utf-8"), re.S)[1]))
        T["size"] = size
    im = None if PRINT else M.page(name, size)
    return T, im


if __name__ == "__main__":
    os.makedirs(out, exist_ok=True)
    for n, _, z in M.DOCS:
        if docs and n not in docs:
            continue
        T, im = make(n, z)
        json.dump(T, open(os.path.join(out, n + ".json"), "w", encoding="utf-8"), ensure_ascii=False)
        if im is not None:
            im.save(os.path.join(out, n + ".png"))
        print(n, z, "글", len(T["text"]), "수식", len(T["math"]), flush=True)
