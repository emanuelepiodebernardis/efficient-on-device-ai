"""ctypes binding of the integer engine. Build first: python engine/build.py"""
import ctypes as C, hashlib, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
QKV, O, GU, DOWN, HEAD, ALL = 1, 2, 4, 8, 16, 31
_i32, _u32, _p = C.POINTER(C.c_int32), C.POINTER(C.c_uint32), C.c_void_p


def lib(name="ioai"):
    l = C.CDLL(os.path.join(HERE, "lib" + name + (".dll" if sys.platform == "win32" else ".so")))
    l.ioai_load.restype, l.ioai_load.argtypes = _p, [C.c_char_p]
    l.ioai_free.argtypes = [_p]
    l.ioai_info.argtypes = [_p, C.c_int]
    l.ioai_seek.argtypes = [_p, C.c_int]
    l.ioai_kernel.restype = C.c_char_p
    l.ioai_set_abits.argtypes = [_p, C.c_int, C.c_int]
    l.ioai_forward.argtypes = [_p, _p, C.c_int, _p, C.c_int]
    return l


class Engine:
    def __init__(self, path, name="ioai"):
        self.l, self.path = lib(name), path
        self.m = self.l.ioai_load(os.fsencode(path))
        if not self.m:
            raise OSError(f"cannot load {path}")
        self.vocab, self.dim, self.layers, self.ctx = (self.l.ioai_info(self.m, i) for i in range(4))

    def close(self):
        if self.m:
            self.l.ioai_free(self.m); self.m = None

    pos = property(lambda s: s.l.ioai_info(s.m, 4))
    peak_residual = property(lambda s: s.l.ioai_info(s.m, 5) / 2 ** s.l.ioai_info(s.m, 6))
    kernel = property(lambda s: s.l.ioai_kernel().decode())

    def seek(self, pos=0):
        self.l.ioai_seek(self.m, pos)

    def abits(self, mask, layer=-1):
        self.l.ioai_set_abits(self.m, layer, mask)

    def forward(self, ids, mode="last"):
        """Append ids; returns Q16 int32 logits: (vocab,) for 'last', (n, vocab) for 'all'."""
        ids = np.ascontiguousarray(ids, np.int32)
        out = None if mode == "none" else np.empty((len(ids) if mode == "all" else 1, self.vocab), np.int32)
        r = self.l.ioai_forward(self.m, ids.ctypes.data, len(ids), None if out is None else out.ctypes.data,
                                {"none": 0, "last": 1, "all": 2}[mode])
        if r:
            raise ValueError("bad token id, or context full")
        return out if mode == "all" or out is None else out[0]


def _exp2(self, x):
    """2^(-x / 65536) in Q30, the engine's own exponential"""
    x = np.ascontiguousarray(x, np.uint32); y = np.empty(len(x), np.int32)
    self.l.ioai_op_exp2(x.ctypes.data_as(_u32), y.ctypes.data_as(_i32), len(x))
    return y


Engine.op_exp2 = _exp2


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(1 << 22):
            h.update(b)
    return h.hexdigest()
