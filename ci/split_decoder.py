"""mfr_decoder를 둘로: 그림에만 달린 계산(mfr_cross, 식 하나에 한 번)과 글자마다의 계산(mfr_step). split.py <들어온 모델> <나갈 폴더>"""
import os
import sys

import onnxmini as mini

src,out=sys.argv[1:3]
m=mini.M(src)
const=set(m.init)|{o for n in m.nodes if n.op=="Constant" for o in n.o}; enc={"encoder_hidden_states"}; E=set()
for k,n in enumerate(m.nodes):
    if n.op!="Constant" and n.i and all(x in enc or x in const or not x for x in n.i):
        if any(x in enc for x in n.i): enc.update(n.o); E.add(k)
        else: const.update(n.o)
cut=[o for k in sorted(E) for o in m.nodes[k].o if any(o in q.i for j,q in enumerate(m.nodes) if j not in E)]
short={c:"c%s%s"%(c.split("layers.")[1].split("/")[0], "k" if "k_proj" in c else "v") for c in cut}
assert len(cut)==12 and len(set(short.values()))==12, cut
def prune(nodes,outs):
    need,keep=set(outs),[]
    for n in reversed(nodes):
        if any(o in need for o in n.o): keep.append(n); need.update(n.i)
    return keep[::-1],need
ren=lambda nodes:[(setattr(n,"i",[short.get(x,x) for x in n.i]),setattr(n,"o",[short.get(x,x) for x in n.o]),n)[2] for n in nodes]
V=[mini.vinfo(short[c],1,["batch_size","encoder_sequence_length",256]) for c in cut]
a,b=mini.M(src),mini.M(src)
a.nodes,na=prune(ren(a.nodes),list(short.values()))
a.init={k:v for k,v in a.init.items() if k in na}; a.inp=[x for x in a.inp if mini.vshow(x)[0] in na]; a.out=V
b.nodes,nb=prune(ren([n for k,n in enumerate(b.nodes) if k not in E]),["logits"])
b.init={k:v for k,v in b.init.items() if k in nb}; b.inp=[x for x in b.inp if mini.vshow(x)[0] in nb]+V
print("cross",len(a.nodes),[mini.vshow(x) for x in a.inp]); print("step",len(b.nodes),[mini.vshow(x)[0] for x in b.inp])
a.save(os.path.join(out,"mfr_cross.onnx")); b.save(os.path.join(out,"mfr_step.onnx"))
