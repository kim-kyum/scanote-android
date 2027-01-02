"""onnx 패키지 없이 ONNX 파일을 읽고 쓰는 최소 도구(protobuf를 직접). 모르는 칸은 바이트 그대로 둔다"""
import numpy as np
def vi(b,p):
    r=s=0
    while True:
        c=b[p]; p+=1; r|=(c&127)<<s; s+=7
        if c<128: return r,p
def ev(n):
    n&=(1<<64)-1; o=bytearray()
    while True:
        c=n&127; n>>=7
        if n: o.append(c|128)
        else: o.append(c); return bytes(o)
def fields(b):
    b=memoryview(b); p=0; out=[]
    while p<len(b):
        k,p=vi(b,p); f,w=k>>3,k&7
        if w==0: v,p=vi(b,p)
        elif w==2: n,p=vi(b,p); v=bytes(b[p:p+n]); p+=n
        elif w==5: v=bytes(b[p:p+4]); p+=4
        else: v=bytes(b[p:p+8]); p+=8
        out.append((f,w,v))
    return out
def pack(F):
    o=bytearray()
    for f,w,v in F:
        o+=ev(f<<3|w)
        if w==0: o+=ev(v)
        elif w==2:
            v=v.encode() if isinstance(v,str) else v; o+=ev(len(v)); o+=v
        else: o+=v
    return bytes(o)
g1=lambda F,n,d=None: next((v for f,w,v in F if f==n),d)
ga=lambda F,n:[v for f,w,v in F if f==n]
DT={1:np.float32,2:np.uint8,3:np.int8,6:np.int32,7:np.int64,9:np.bool_,10:np.float16,11:np.float64}
class T:
    def __init__(s,raw): s.F=fields(raw)
    name=property(lambda s:g1(s.F,8,b"").decode())
    @property
    def dims(s):
        d=[]
        for f,w,v in s.F:
            if f==1:
                if w==0: d.append(v)
                else:
                    p=0
                    while p<len(v): x,p=vi(v,p); d.append(x)
        return d
    @property
    def arr(s):
        t=DT[g1(s.F,2)]; r=g1(s.F,9)
        if r is not None: return np.frombuffer(r,t).reshape(s.dims)
        o=[]
        for f,w,v in s.F:
            if f in(5,7):
                if w==0: o.append(v)
                else:
                    p=0
                    while p<len(v): x,p=vi(v,p); o.append(x-(1<<64) if x>>63 else x)
            if f==4: o+=list(np.frombuffer(v,np.float32))
        return np.array(o,t).reshape(s.dims)
def tensor(name,a):
    a=np.asarray(a); c=next(k for k,v in DT.items() if v==a.dtype.type)
    return pack([(1,0,int(d)) for d in a.shape]+[(2,0,c),(8,2,name),(9,2,a.tobytes())])
class A:
    def __init__(s,raw): s.F=fields(raw); s.name=g1(s.F,1).decode()
    @property
    def val(s):
        ty=g1(s.F,20)
        if ty==2: v=g1(s.F,3,0); return v-(1<<64) if v>>63 else v
        if ty==1: return float(np.frombuffer(g1(s.F,2,b"\0\0\0\0"),np.float32)[0])
        if ty==3: return g1(s.F,4,b"").decode("utf8","replace")
        if ty==4: return T(g1(s.F,5)).arr
        if ty==7:
            o=[]
            for f,w,v in s.F:
                if f==8:
                    if w==0: o.append(v)
                    else:
                        p=0
                        while p<len(v): x,p=vi(v,p); o.append(x)
            return [x-(1<<64) if x>>63 else x for x in o]
        return "?%s"%ty
def attr(name,v):
    if isinstance(v,int): return pack([(1,2,name),(3,0,v),(20,0,2)])
    if isinstance(v,list): return pack([(1,2,name)]+[(8,0,x) for x in v]+[(20,0,7)])
    return pack([(1,2,name),(5,2,tensor("",v)),(20,0,4)])
class N:
    def __init__(s,raw=None,op=None,i=(),o=(),a=None,name="",domain=""):
        if raw is not None:
            F=fields(raw); s.i=[x.decode() for x in ga(F,1)]; s.o=[x.decode() for x in ga(F,2)]; s.name=g1(F,3,b"").decode(); s.op=g1(F,4).decode(); s.at=ga(F,5); s.domain=g1(F,7,b"").decode()
        else: s.op,s.i,s.o,s.name,s.domain=op,list(i),list(o),name or o[0],domain; s.at=[attr(k,v) for k,v in (a or {}).items()]
    attrs=property(lambda s:{x.name:x.val for x in map(A,s.at)})
    def raw(s): return pack([(1,2,x) for x in s.i]+[(2,2,x) for x in s.o]+[(3,2,s.name),(4,2,s.op)]+[(5,2,x) for x in s.at]+([(7,2,s.domain)] if s.domain else []))
def vinfo(name,ty,dims):
    sh=pack([(1,2,pack([(1,0,d)] if isinstance(d,int) else [(2,2,d)])) for d in dims]); return pack([(1,2,name),(2,2,pack([(1,2,pack([(1,0,ty),(2,2,sh)]))]))])
def vshow(raw):
    F=fields(raw); t=fields(g1(fields(g1(F,2)),1)); return g1(F,1).decode(),g1(t,1),[(lambda q:g1(q,2).decode() if g1(q,2) else g1(q,1))(fields(d)) for d in ga(fields(g1(t,2,b"")),1)]
class M:
    def __init__(s,path):
        s.F=fields(open(path,"rb").read()); s.G=fields(g1(s.F,7)); s.nodes=[N(x) for x in ga(s.G,1)]; s.init={T(x).name:x for x in ga(s.G,5)}; s.inp=ga(s.G,11); s.out=ga(s.G,12)
    def save(s,path):
        G=[(1,2,n.raw()) for n in s.nodes]+[x for x in s.G if x[0] not in(1,5,11,12,13)]+[(5,2,v) for v in s.init.values()]+[(11,2,x) for x in s.inp]+[(12,2,x) for x in s.out]
        open(path,"wb").write(pack([x if x[0]!=7 else (7,2,pack(G)) for x in s.F]))
