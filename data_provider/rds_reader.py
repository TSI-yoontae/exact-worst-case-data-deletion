from dataclasses import make_dataclass
from pathlib import Path
import gzip
import io
import math
import struct

import numpy as np
import pandas as pd


NILSXP = 0
SYMSXP = 1
LISTSXP = 2
CLOSXP = 3
ENVSXP = 4
PROMSXP = 5
LANGSXP = 6
SPECIALSXP = 7
BUILTINSXP = 8
CHARSXP = 9
LGLSXP = 10
INTSXP = 13
REALSXP = 14
CPLXSXP = 15
STRSXP = 16
DOTSXP = 17
VECSXP = 19
EXPRSXP = 20
RAWSXP = 24
S4SXP = 25


REFSXP = 255
NILVALUE_SXP = 254
GLOBALENV_SXP = 253
UNBOUNDVALUE_SXP = 252
MISSINGARG_SXP = 251
BASENAMESPACE_SXP = 250
NAMESPACESXP = 249
PACKAGESXP = 248
PERSISTSXP = 247
CLASSREFSXP = 246
GENERICREFSXP = 245
BCREPDEF = 244
BCREPREF = 243
EMPTYENV_SXP = 242
BASEENV_SXP = 241
ATTRLANGSXP = 240
ATTRLISTSXP = 239

OBJECT_BIT = 1 << 8
HAS_ATTR_BIT = 1 << 9
HAS_TAG_BIT = 1 << 10
TYPE_MASK = 0xFF
R_INT_NA = -(2**31)


RObj = make_dataclass(
    "RObj",
    [
        "rtype",
        "value",
        "attrs",
        "tag",
        "object_flag",
    ],
    namespace={
        "attrs": None,
        "tag": None,
        "object_flag": False,
    },
    module=__name__,
)


class RDSParseError(RuntimeError):
    pass


class RDSReader:
    def __init__(self, data):
        self.data = memoryview(data)
        self.pos = 0
        self.refs = []
        self.version = None
        self.writer_version = None
        self.min_reader_version = None
        self.encoding = None

    def _need(self, n):
        if self.pos + n > len(self.data):
            raise RDSParseError(
                f"Unexpected end of stream at {self.pos}; need {n} bytes, "
                f"have {len(self.data) - self.pos}."
            )

    def read_i32(self):
        self._need(4)
        out = struct.unpack_from(">i", self.data, self.pos)[0]
        self.pos += 4
        return out

    def read_f64(self):
        self._need(8)
        out = struct.unpack_from(">d", self.data, self.pos)[0]
        self.pos += 8
        return out

    def read_bytes(self, n):
        self._need(n)
        out = self.data[self.pos : self.pos + n].tobytes()
        self.pos += n
        return out

    def read_header(self):
        magic = self.read_bytes(2)
        if magic != b"X\n":
            raise RDSParseError(f"Only XDR RDS streams are supported, got {magic!r}.")
        self.version = self.read_i32()
        self.writer_version = self.read_i32()
        self.min_reader_version = self.read_i32()
        if self.version >= 3:
            n = self.read_i32()
            if n < 0 or n > 10_000:
                raise RDSParseError(f"Invalid native-encoding length {n}.")
            self.encoding = self.read_bytes(n).decode("ascii", errors="replace")

    def _read_length(self):

        n = self.read_i32()
        if n != -1:
            if n < 0:
                raise RDSParseError(f"Invalid vector length {n} at {self.pos - 4}.")
            return n
        hi = self.read_i32()
        lo = self.read_i32() & 0xFFFFFFFF
        n64 = (hi << 32) | lo
        if n64 < 0:
            raise RDSParseError(f"Invalid long-vector length {n64}.")
        return n64

    def read_obj(self):
        start = self.pos
        flags = self.read_i32()
        rtype = flags & TYPE_MASK

        if rtype == REFSXP:
            idx = flags >> 8
            if idx == 0:
                idx = self.read_i32()
            if idx <= 0 or idx > len(self.refs):
                raise RDSParseError(
                    f"Invalid reference index {idx} at byte {start}; "
                    f"reference table has {len(self.refs)} entries."
                )
            return self.refs[idx - 1]

        if rtype in (NILVALUE_SXP, NILSXP):
            return None
        if rtype in (GLOBALENV_SXP, BASEENV_SXP, EMPTYENV_SXP,
                     UNBOUNDVALUE_SXP, MISSINGARG_SXP, BASENAMESPACE_SXP):
            return RObj(rtype, None)
        if rtype in (NAMESPACESXP, PACKAGESXP, PERSISTSXP,
                     CLASSREFSXP, GENERICREFSXP, BCREPDEF, BCREPREF):
            raise RDSParseError(
                f"Unsupported serialization pseudo-type {rtype} at byte {start}."
            )

        has_attr = bool(flags & HAS_ATTR_BIT)
        has_tag = bool(flags & HAS_TAG_BIT)
        object_flag = bool(flags & OBJECT_BIT)

        if rtype == SYMSXP:

            name_obj = self.read_obj()
            name = None if name_obj is None else name_obj.value
            out = RObj(rtype, name, object_flag=object_flag)
            self.refs.append(out)
            return out

        if rtype in (LISTSXP, LANGSXP, DOTSXP, ATTRLISTSXP, ATTRLANGSXP):
            attrs = self.read_obj() if has_attr or rtype in (ATTRLISTSXP, ATTRLANGSXP) else None
            tag = self.read_obj() if has_tag else None
            car = self.read_obj()
            cdr = self.read_obj()
            return RObj(rtype, (car, cdr), attrs=attrs, tag=tag, object_flag=object_flag)

        if rtype == CHARSXP:
            n = self.read_i32()
            if n == -1:
                val = None
            else:
                if n < 0:
                    raise RDSParseError(f"Invalid CHARSXP length {n} at {self.pos - 4}.")
                raw = self.read_bytes(n)
                enc = self.encoding or "utf-8"
                try:
                    val = raw.decode(enc)
                except (LookupError, UnicodeDecodeError):
                    val = raw.decode("utf-8", errors="replace")
            attrs = self.read_obj() if has_attr else None
            return RObj(rtype, val, attrs=attrs, object_flag=object_flag)

        if rtype in (LGLSXP, INTSXP):
            n = self._read_length()
            self._need(4 * n)
            vals = np.frombuffer(self.data, dtype=">i4", count=n, offset=self.pos).astype(np.int64)
            self.pos += 4 * n
            vals = vals.astype(float)
            vals[vals == R_INT_NA] = np.nan
            attrs = self.read_obj() if has_attr else None
            return RObj(rtype, vals, attrs=attrs, object_flag=object_flag)

        if rtype == REALSXP:
            n = self._read_length()
            self._need(8 * n)
            vals = np.frombuffer(self.data, dtype=">f8", count=n, offset=self.pos).astype(float)
            self.pos += 8 * n
            attrs = self.read_obj() if has_attr else None
            return RObj(rtype, vals, attrs=attrs, object_flag=object_flag)

        if rtype == CPLXSXP:
            n = self._read_length()
            self._need(16 * n)
            raw = np.frombuffer(self.data, dtype=">f8", count=2 * n, offset=self.pos).astype(float)
            self.pos += 16 * n
            vals = raw[0::2] + 1j * raw[1::2]
            attrs = self.read_obj() if has_attr else None
            return RObj(rtype, vals, attrs=attrs, object_flag=object_flag)

        if rtype in (STRSXP, VECSXP, EXPRSXP):
            n = self._read_length()
            vals = [self.read_obj() for _ in range(n)]
            attrs = self.read_obj() if has_attr else None
            return RObj(rtype, vals, attrs=attrs, object_flag=object_flag)

        if rtype == RAWSXP:
            n = self._read_length()
            vals = self.read_bytes(n)
            attrs = self.read_obj() if has_attr else None
            return RObj(rtype, vals, attrs=attrs, object_flag=object_flag)

        if rtype in (CLOSXP, PROMSXP, ENVSXP, SPECIALSXP, BUILTINSXP, S4SXP):
            raise RDSParseError(f"Unsupported SEXPTYPE {rtype} at byte {start}.")

        raise RDSParseError(f"Unknown SEXPTYPE {rtype} (flags 0x{flags:x}) at byte {start}.")

    def parse(self):
        self.read_header()
        obj = self.read_obj()
        if self.pos != len(self.data):
            trailing = len(self.data) - self.pos

            raise RDSParseError(f"Parsed object but {trailing} trailing bytes remain at {self.pos}.")
        return obj


def _pairlist_to_dict(obj):
    out = {}
    cur = obj
    seen = 0
    while cur is not None:
        if cur.rtype not in (LISTSXP, LANGSXP, DOTSXP, ATTRLISTSXP, ATTRLANGSXP):
            raise RDSParseError(f"Expected attribute pairlist, got SEXPTYPE {cur.rtype}.")
        car, cdr = cur.value
        tag = cur.tag.value if cur.tag is not None else f"_{seen}"
        out[str(tag)] = car
        cur = cdr
        seen += 1
        if seen > 100_000:
            raise RDSParseError("Attribute pairlist appears cyclic or unreasonably long.")
    return out


def _string_vector(obj):
    if obj is None:
        return []
    if obj.rtype == CHARSXP:
        return [obj.value]
    if obj.rtype != STRSXP:
        raise RDSParseError(f"Expected STRSXP, got SEXPTYPE {obj.rtype}.")
    return [None if x is None else x.value for x in obj.value]


def _vector_value(obj):
    if obj is None:
        return None
    if obj.rtype in (REALSXP, INTSXP, LGLSXP, CPLXSXP, RAWSXP):
        return obj.value
    if obj.rtype == STRSXP:
        return _string_vector(obj)
    if obj.rtype == CHARSXP:
        return obj.value
    if obj.rtype == VECSXP:
        return [_vector_value(x) for x in obj.value]
    return obj.value


def r_dataframe_to_pandas(obj):
    if obj.rtype != VECSXP:
        raise RDSParseError(f"Expected VECSXP data frame, got SEXPTYPE {obj.rtype}.")
    attrs = _pairlist_to_dict(obj.attrs)
    classes = _string_vector(attrs.get("class"))
    if "data.frame" not in classes:
        raise RDSParseError(f"Object is not an R data.frame; class={classes!r}.")
    names = _string_vector(attrs.get("names"))
    if len(names) != len(obj.value):
        raise RDSParseError(
            f"Column-name count {len(names)} differs from column count {len(obj.value)}."
        )
    data = {str(name): _vector_value(col) for name, col in zip(names, obj.value)}
    return pd.DataFrame(data)


def read_rds(path):
    path = Path(path)
    raw = path.read_bytes()
    if raw.startswith(b"\x1f\x8b"):
        raw = gzip.decompress(raw)
    return RDSReader(raw).parse()


def read_named_dataframe_list(path):
    obj = read_rds(path)
    if obj is None or obj.rtype != VECSXP:
        raise RDSParseError("Top-level RDS object is not a list.")
    attrs = _pairlist_to_dict(obj.attrs)
    names = _string_vector(attrs.get("names"))
    if not names:
        names = [str(i) for i in range(len(obj.value))]
    if len(names) != len(obj.value):
        raise RDSParseError("Top-level names and element count do not match.")
    return {str(name): r_dataframe_to_pandas(item) for name, item in zip(names, obj.value)}


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("path")
    args = parser.parse_args()
    dfs = read_named_dataframe_list(args.path)
    for name, df in dfs.items():
        print(name, df.shape, df.dtypes.to_dict())
        print(df.head())
