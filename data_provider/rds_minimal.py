import gzip, io, struct
from dataclasses import make_dataclass
import numpy as np


NILSXP=0; SYMSXP=1; LISTSXP=2; CLOSXP=3; ENVSXP=4; PROMSXP=5; LANGSXP=6
SPECIALSXP=7; BUILTINSXP=8; CHARSXP=9; LGLSXP=10; INTSXP=13; REALSXP=14
CPLXSXP=15; STRSXP=16; DOTSXP=17; ANYSXP=18; VECSXP=19; EXPRSXP=20
BCODESXP=21; EXTPTRSXP=22; WEAKREFSXP=23; RAWSXP=24; S4SXP=25
ALTREP_SXP=238; EMPTYENV_SXP=242; BCREPREF=243; BCREPDEF=244; GENERICREFSXP=245
CLASSREFSXP=246; PERSISTSXP=247; PACKAGESXP=248; NAMESPACESXP=249
BASENAMESPACE_SXP=250; MISSINGARG_SXP=251; UNBOUNDVALUE_SXP=252; GLOBALENV_SXP=253
NILVALUE_SXP=254; REFSXP=255

RObj = make_dataclass(
    "RObj",
    [
        "type",
        "value",
        "attrs",
        "tag",
        "flags",
    ],
    namespace={
        "attrs": None,
        "tag": None,
        "flags": 0,
    },
    module=__name__,
)

class RDSReader:
    def __init__(self, data, debug=False):
        self.f=io.BytesIO(data); self.refs=[]; self.debug=debug; self.depth=0
    def pos(self): return self.f.tell()
    def read_i32(self):
        b=self.f.read(4)
        if len(b)!=4: raise EOFError(f'EOF at {self.pos()}')
        return struct.unpack('>i',b)[0]
    def read_u32(self):
        b=self.f.read(4)
        if len(b)!=4: raise EOFError
        return struct.unpack('>I',b)[0]
    def read_f64(self,n=1):
        b=self.f.read(8*n)
        if len(b)!=8*n: raise EOFError
        a=np.frombuffer(b,dtype='>f8').astype(float)
        return a[0] if n==1 else a
    def read_bytes(self,n):
        b=self.f.read(n)
        if len(b)!=n: raise EOFError
        return b
    def add_ref(self,obj):
        self.refs.append(obj); return obj
    def read_header(self):
        fmt=self.read_bytes(2)
        if fmt not in (b'X\n',b'A\n',b'B\n'): raise ValueError(fmt)
        version=self.read_i32(); writer=self.read_i32(); minr=self.read_i32()
        enc=None
        if version>=3:
            n=self.read_i32(); enc=self.read_bytes(n).decode('ascii','replace')
        return fmt,version,writer,minr,enc
    def read_item(self):
        start=self.pos(); flags=self.read_u32(); typ=flags & 0xff
        has_attr=bool(flags & (1<<9)); has_tag=bool(flags & (1<<10)); objbit=bool(flags&(1<<8)); gp=flags>>12
        if self.debug:
            print('  '*self.depth, start, hex(flags), 'type',typ,'attr',has_attr,'tag',has_tag,'obj',objbit,'gp',gp)
        if typ==REFSXP:
            idx=flags>>8
            if idx==0: idx=self.read_i32()
            if idx<=0 or idx>len(self.refs):
                raise ValueError(f'bad ref {idx} at {start}, have {len(self.refs)}')
            return self.refs[idx-1]
        if typ in (NILVALUE_SXP,NILSXP): return None
        if typ==GLOBALENV_SXP: return RObj(typ,'GLOBALENV',flags=flags)
        if typ==BASEENV_SXP if False else False: pass
        if typ in (UNBOUNDVALUE_SXP,MISSINGARG_SXP,BASENAMESPACE_SXP,EMPTYENV_SXP): return RObj(typ,None,flags=flags)
        self.depth+=1
        try:
            if typ==SYMSXP:
                holder=RObj(typ,None,flags=flags); self.add_ref(holder)
                holder.value=self.read_item()
                return holder
            if typ==CHARSXP:
                n=self.read_i32()
                if n==-1: val=None
                else: val=self.read_bytes(n).decode('utf-8','replace')
                return RObj(typ,val,flags=flags)
            if typ in (LGLSXP,INTSXP):
                n=self.read_i32(); vals=np.array([self.read_i32() for _ in range(n)],dtype=np.int64)
                attrs=self.read_item() if has_attr else None
                return RObj(typ,vals,attrs=attrs,flags=flags)
            if typ==REALSXP:
                n=self.read_i32(); vals=self.read_f64(n)
                attrs=self.read_item() if has_attr else None
                return RObj(typ,vals,attrs=attrs,flags=flags)
            if typ==CPLXSXP:
                n=self.read_i32(); vals=np.array([complex(self.read_f64(),self.read_f64()) for _ in range(n)])
                attrs=self.read_item() if has_attr else None
                return RObj(typ,vals,attrs=attrs,flags=flags)
            if typ==RAWSXP:
                n=self.read_i32(); vals=self.read_bytes(n)
                attrs=self.read_item() if has_attr else None
                return RObj(typ,vals,attrs=attrs,flags=flags)
            if typ in (STRSXP,VECSXP,EXPRSXP):
                n=self.read_i32(); vals=[self.read_item() for _ in range(n)]
                attrs=self.read_item() if has_attr else None
                return RObj(typ,vals,attrs=attrs,flags=flags)
            if typ in (LISTSXP,LANGSXP,DOTSXP):
                attrs=self.read_item() if has_attr else None
                tag=self.read_item() if has_tag else None
                car=self.read_item(); cdr=self.read_item()
                return RObj(typ,(car,cdr),attrs=attrs,tag=tag,flags=flags)
            if typ==S4SXP:
                attrs=self.read_item() if has_attr else None
                return RObj(typ,None,attrs=attrs,flags=flags)
            if typ==ALTREP_SXP:
                info=self.read_item(); state=self.read_item(); attrs=self.read_item()
                return RObj(typ,(info,state),attrs=attrs,flags=flags)
            raise NotImplementedError(f'type {typ} flags {hex(flags)} at {start}')
        finally:
            self.depth-=1

def read_rds(path,debug=False):
    with gzip.open(path,'rb') as f: data=f.read()
    r=RDSReader(data,debug=debug); h=r.read_header(); obj=r.read_item()
    return h,obj,r

if __name__=='__main__':
 import sys
 h,o,r=read_rds(sys.argv[1],debug=True)
 print(h,'end',r.pos())
