"""글자 읽기 모델 둘의 가중치를 섞는다(1061). 같은 모델에서 출발해 따로 배운 둘은 틀리는 글자가 달라, 반씩 섞으면 하나씩 쓸 때보다 훨씬 덜 틀린다.
실제 스캔 5,606글자: 받은 그대로 1.34% · 배운 것 하나 0.45% · 또 하나 0.66% · 반씩 섞음 0.20%. 크기와 빠르기는 그대로다.
사용: python blend.py a.onnx b.onnx 0.5 out.onnx  (onnx 꾸러미 없이 돈다)"""
import sys,numpy as np
def vi(b,p):
    r=s=0
    while 1:
        c=b[p]; p+=1; r|=(c&127)<<s; s+=7
        if c<128: return r,p
def fields(b,p,e):
    while p<e:
        k,p=vi(b,p); t=k&7
        if t==0: v,q=vi(b,p); yield k>>3,p,q; p=q
        elif t==2: n,p=vi(b,p); yield k>>3,p,p+n; p+=n
        elif t==5: yield k>>3,p,p+4; p+=4
        elif t==1: yield k>>3,p,p+8; p+=8
        else: raise ValueError(t)
def tensors(b):
    out={}
    def T(x,y,name=None):
        nm=name;ty=0;raw=None
        for f,p,q in fields(b,x,y):
            if f==2: ty=vi(b,p)[0]
            elif f==8 and name is None: nm=bytes(b[p:q]).decode()
            elif f==9: raw=(p,q)
        if raw: out[nm]=(ty,)+raw
    for f,p,q in fields(b,0,len(b)):
        if f!=7: continue
        for g,x,y in fields(b,p,q):
            if g==5: T(x,y)
            elif g==1:
                o=None;at=[]
                for h,u,v in fields(b,x,y):
                    if h==2 and o is None: o=bytes(b[u:v]).decode()
                    if h==5: at.append((u,v))
                for u,v in at:
                    for h,c,d in fields(b,u,v):
                        if h==5: T(c,d,"const:"+str(o))
    return out
a=bytearray(open(sys.argv[1],"rb").read()); b=open(sys.argv[2],"rb").read(); r=float(sys.argv[3]); A,B=tensors(a),tensors(b)
n=m=0
for k,(ty,p,q) in A.items():
    if k not in B or B[k][0]!=ty or B[k][2]-B[k][1]!=q-p: m+=1; continue
    d={1:np.float32,10:np.float16}.get(ty)
    if d is None: continue
    x=np.frombuffer(bytes(a[p:q]),d).astype(np.float64); y=np.frombuffer(b[B[k][1]:B[k][2]],d).astype(np.float64)
    a[p:q]=(x*(1-r)+y*r).astype(d).tobytes(); n+=1
open(sys.argv[4],"wb").write(a); print("섞은 텐서",n,"안 맞는 것",m)
