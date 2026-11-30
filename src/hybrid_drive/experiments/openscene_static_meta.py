"""Data-only reader for the pinned OpenScene Mini protocol-4 NumPy format.

This is not a general-purpose pickle loader. Constructor names are inert tags;
no global lookup, object method dispatch or archive-supplied calls are made.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto
from hashlib import sha256
from math import isfinite, prod
import re
from struct import Struct

import numpy as np


MAX_MEMBER_BYTES = 48 * 1024**2
_MAX_BYTES = 16 * 1024**2
_MAX_OPS = 3_000_000
_MAX_MEMO = 1_200_000
_MAX_STACK = 4096
_MAX_DEPTH = 64
_MAX_ITEMS = 3_000_000
_MAX_LIST = 8192
_MAX_DICT = 256
_MAX_EXPANDED_BYTES = 192 * 1024**2
_MAX_DIM = 65_536
_MAX_ITEMS_ARRAY = 1_000_000
_MAX_NUMPY_BYTES = 64 * 1024**2
_MAX_ARRAYS = 100_000
_MARK = object()
_U16 = Struct("<H")
_U32 = Struct("<I")
_U64 = Struct("<Q")
_I32 = Struct("<i")
_F64 = Struct(">d")
_DIGEST = re.compile(r"[0-9a-f]{64}\Z")
_DTYPE = re.compile(r"(?:b1|[iu][1248]|f[248]|U[1-9][0-9]{0,2})\Z")


class OpenSceneFormatError(ValueError):
    """Invalid pin, unsupported format or a resource bound exceeded."""


class _Tag(Enum):
    RECONSTRUCT = auto()
    NDARRAY = auto()
    DTYPE = auto()


_GLOBALS = {
    ("numpy.core.multiarray", "_reconstruct"): _Tag.RECONSTRUCT,
    ("numpy", "ndarray"): _Tag.NDARRAY,
    ("numpy", "dtype"): _Tag.DTYPE,
}


@dataclass(eq=False, slots=True)
class _Dtype:
    spec: str
    complete: np.dtype | None = None


@dataclass(eq=False, slots=True)
class _Array:
    complete: np.ndarray | None = None


def decode_open_scene_member(raw: bytes, *, sha256_hex: str, size_bytes: int) -> list[dict]:
    """Read one exact archive member as frame dictionaries and primitive arrays."""
    if (
        type(raw) is not bytes
        or type(size_bytes) is not int
        or len(raw) != size_bytes
        or not 1 <= size_bytes <= MAX_MEMBER_BYTES
        or type(sha256_hex) is not str
        or not _DIGEST.fullmatch(sha256_hex)
        or sha256(raw).hexdigest() != sha256_hex
    ):
        raise OpenSceneFormatError("OpenScene archive member differs from its size/SHA-256 pin")
    return _Reader(raw).decode()


class _Reader:
    def __init__(self, raw):
        self.raw = raw
        self.pos = 0
        self.frame_end = None
        self.stack = []
        self.marks = []
        self.memo = []
        self.items = 0
        self.array_bytes = 0
        self.arrays = 0

    def _take(self, count):
        end = self.pos + count
        limit = self.frame_end if self.frame_end is not None else len(self.raw)
        if count < 0 or end > limit:
            raise OpenSceneFormatError("Truncated opcode or field crosses its frame")
        data = self.raw[self.pos:end]
        self.pos = end
        return data

    def _byte(self):
        return self._take(1)[0]

    def _number(self, layout):
        return layout.unpack(self._take(layout.size))[0]

    def _push(self, value):
        if len(self.stack) >= _MAX_STACK:
            raise OpenSceneFormatError("OpenScene stack limit exceeded")
        self.stack.append(value)

    def _pop(self):
        if not self.stack or self.stack[-1] is _MARK:
            raise OpenSceneFormatError("Invalid OpenScene stack")
        return self.stack.pop()

    def _top(self):
        if not self.stack or self.stack[-1] is _MARK:
            raise OpenSceneFormatError("Invalid OpenScene stack")
        return self.stack[-1]

    def _bump_items(self, n):
        self.items += n
        if self.items > _MAX_ITEMS:
            raise OpenSceneFormatError("OpenScene item limit exceeded")

    def _marked(self):
        if not self.marks:
            raise OpenSceneFormatError("Missing OpenScene mark")
        start = self.marks.pop()
        if self.stack[start] is not _MARK:
            raise OpenSceneFormatError("Invalid OpenScene mark")
        tail = self.stack[start + 1:]
        del self.stack[start:]
        return tail

    def decode(self):
        if self._take(2) != b"\x80\x04":
            raise OpenSceneFormatError("Only the pinned protocol-4 OpenScene layout is supported")
        for _ in range(_MAX_OPS):
            if self.pos == self.frame_end:
                self.frame_end = None
            op = self._byte()
            if op == 0x2E:  # STOP
                if self.pos != len(self.raw) or self.marks or len(self.stack) != 1:
                    raise OpenSceneFormatError("The archive member does not end at one root")
                root = self._pop()
                if type(root) is not list or not 2 <= len(root) <= 4096 or any(type(x) is not dict for x in root):
                    raise OpenSceneFormatError("Expected a bounded list of frames")
                return self._materialize(root, 0, set(), {})[0]
            self._step(op)
        raise OpenSceneFormatError("OpenScene opcode limit exceeded")

    def _step(self, op):
        if op == 0x95:  # FRAME
            if self.frame_end is not None:
                raise OpenSceneFormatError("Nested OpenScene frame")
            size = self._number(_U64)
            if not 0 < size <= len(self.raw) - self.pos:
                raise OpenSceneFormatError("Invalid OpenScene frame length")
            self.frame_end = self.pos + size
        elif op == 0x28:  # MARK
            if len(self.marks) >= _MAX_DEPTH:
                raise OpenSceneFormatError("OpenScene nested mark limit exceeded")
            self.marks.append(len(self.stack))
            self._push(_MARK)
        elif op == 0x94:  # MEMOIZE
            if len(self.memo) >= _MAX_MEMO:
                raise OpenSceneFormatError("OpenScene memo limit exceeded")
            self.memo.append(self._top())
        elif op in (0x68, 0x6A):  # BINGET, LONG_BINGET
            pointer = self._byte() if op == 0x68 else self._number(_U32)
            if pointer >= len(self.memo):
                raise OpenSceneFormatError("Unbound OpenScene memo")
            self._push(self.memo[pointer])
        elif op == 0x4B:  # BININT1
            self._push(self._byte())
        elif op == 0x4D:  # BININT2
            self._push(self._number(_U16))
        elif op == 0x4A:  # BININT
            self._push(self._number(_I32))
        elif op == 0x8A:  # LONG1
            count = self._byte()
            if count > 8:
                raise OpenSceneFormatError("Integer exceeds the signed 64-bit bound")
            self._push(int.from_bytes(self._take(count), "little", signed=True))
        elif op == 0x47:  # BINFLOAT
            value = self._number(_F64)
            if not isfinite(value):
                raise OpenSceneFormatError("Nonfinite Python scalar in the frame record")
            self._push(value)
        elif op == 0x4E:
            self._push(None)
        elif op == 0x88:
            self._push(True)
        elif op == 0x89:
            self._push(False)
        elif op == 0x8C:  # SHORT_BINUNICODE
            try:
                self._push(self._take(self._byte()).decode("utf-8", errors="strict"))
            except UnicodeError as exc:
                raise OpenSceneFormatError("Invalid UTF-8 in frame record") from exc
        elif op in (0x42, 0x43):  # BINBYTES, SHORT_BINBYTES
            size = self._number(_U32) if op == 0x42 else self._byte()
            if size > _MAX_BYTES:
                raise OpenSceneFormatError("Frame byte array exceeds its bound")
            self._push(self._take(size))
        elif op == 0x5D:
            self._push([])
        elif op == 0x7D:
            self._push({})
        elif op in (0x61, 0x65):  # APPEND, APPENDS
            values = [self._pop()] if op == 0x61 else self._marked()
            target = self._top()
            self._bump_items(len(values))
            if type(target) is not list or len(target) + len(values) > _MAX_LIST:
                raise OpenSceneFormatError("Invalid list append batch")
            target.extend(values)
        elif op == 0x75:  # SETITEMS
            values = self._marked()
            target = self._top()
            self._bump_items(len(values))
            if type(target) is not dict or len(values) % 2 or len(target) + len(values)//2 > _MAX_DICT:
                raise OpenSceneFormatError("Invalid dictionary batch")
            for key, value in zip(values[::2], values[1::2], strict=True):
                if type(key) is not str or key in target:
                    raise OpenSceneFormatError("Expected distinct string frame keys")
                target[key] = value
        elif op == 0x74:  # TUPLE
            values = self._marked()
            self._bump_items(len(values))
            self._push(tuple(values))
        elif op in (0x85, 0x86, 0x87):  # TUPLE1..3
            values = [self._pop() for _ in range(op - 0x84)]
            self._bump_items(len(values))
            self._push(tuple(reversed(values)))
        elif op == 0x93:  # STACK_GLOBAL
            name = self._pop()
            module = self._pop()
            if type(module) is not str or type(name) is not str or (module, name) not in _GLOBALS:
                raise OpenSceneFormatError("Unapproved constructor identifier")
            self._push(_GLOBALS[module, name])
        elif op == 0x52:  # REDUCE -- no callable is resolved or run
            args, tag = self._pop(), self._pop()
            self._reduce(tag, args)
        elif op == 0x62:  # BUILD -- never invokes object state hooks
            state = self._pop()
            self._build(self._top(), state)
        else:
            raise OpenSceneFormatError("Opcode outside the pinned OpenScene format")

    def _reduce(self, tag, args):
        if type(args) is not tuple:
            raise OpenSceneFormatError("Invalid constructor data")
        if tag is _Tag.DTYPE:
            if (len(args) != 3 or type(args[0]) is not str or not _DTYPE.fullmatch(args[0])
                    or args[1] is not False or args[2] is not True
                    or (args[0].startswith("U") and int(args[0][1:]) > 128)):
                raise OpenSceneFormatError("Only bounded numeric and Unicode NumPy dtypes are supported")
            self._push(_Dtype(args[0]))
        elif tag is _Tag.RECONSTRUCT:
            if (len(args) != 3 or args[0] is not _Tag.NDARRAY or type(args[1]) is not tuple
                    or len(args[1]) != 1 or type(args[1][0]) is not int or args[1][0] != 0
                    or type(args[2]) is not bytes or args[2] != b"b"):
                raise OpenSceneFormatError("Unsupported ndarray constructor layout")
            self.arrays += 1
            if self.arrays > _MAX_ARRAYS:
                raise OpenSceneFormatError("OpenScene array count exceeds bound")
            self._push(_Array())
        else:
            raise OpenSceneFormatError("Unapproved constructor structure")

    def _build(self, obj, state):
        if type(state) is not tuple:
            raise OpenSceneFormatError("Expected a structured NumPy state")
        if type(obj) is _Dtype:
            if (obj.complete is not None or len(state) != 8 or type(state[0]) is not int or state[0] != 3
                    or type(state[1]) is not str or any(v is not None for v in state[2:5])
                    or any(type(v) is not int for v in state[5:])):
                raise OpenSceneFormatError("Unapproved dtype state")
            if obj.spec.startswith("U"):
                if state[1] not in ("<", ">") or state[5:] != (4 * int(obj.spec[1:]), 4, 8):
                    raise OpenSceneFormatError("Unsupported fixed-width Unicode state")
            elif (state[1] not in ("<", ">", "|", "=") or state[5:] != (-1, -1, 0)
                    or (state[1] == "|") != (obj.spec[-1] == "1")):
                raise OpenSceneFormatError("Unsupported numeric byte order or dtype state")
            obj.complete = np.dtype(obj.spec).newbyteorder(state[1])
        elif type(obj) is _Array:
            if obj.complete is not None or len(state) != 5:
                raise OpenSceneFormatError("Missing or repeated ndarray state")
            version, shape, dtype, fortran, buffer = state
            if (type(version) is not int or version != 1
                    or type(shape) is not tuple or len(shape) > 4
                    or any(type(n) is not int or not 0 <= n <= _MAX_DIM for n in shape)
                    or type(dtype) is not _Dtype or dtype.complete is None
                    or type(fortran) is not bool or type(buffer) is not bytes):
                raise OpenSceneFormatError("Unapproved numeric ndarray state")
            items = prod(shape)
            byte_count = items * dtype.complete.itemsize
            if (items > _MAX_ITEMS_ARRAY or byte_count != len(buffer) or byte_count > _MAX_BYTES):
                raise OpenSceneFormatError("Numeric array shape/byte count exceeds its bound")
            self.array_bytes += byte_count
            if self.array_bytes > _MAX_NUMPY_BYTES:
                raise OpenSceneFormatError("OpenScene numeric arrays exceed the total byte budget")
            if dtype.spec.startswith("U"):
                units = np.frombuffer(buffer, dtype=dtype.complete.byteorder + "u4")
                if (units > 0x10FFFF).any() or ((units >= 0xD800) & (units <= 0xDFFF)).any():
                    raise OpenSceneFormatError("Invalid code point in fixed-width Unicode")
            obj.complete = np.frombuffer(buffer, dtype=dtype.complete).reshape(shape, order="F" if fortran else "C")
        else:
            raise OpenSceneFormatError("State object is not a recognized inert NumPy record")

    def _materialize(self, obj, depth, active, memo):
        """Bound the expanded data tree even when the pickle aliases subtrees."""
        if depth > _MAX_DEPTH:
            raise OpenSceneFormatError("OpenScene output depth exceeds its bound")
        kind = type(obj)
        if kind in (str, int, float, bool, bytes, type(None)):
            size = len(obj) * (4 if kind is str else 1) if kind in (str, bytes) else 8
            return obj, 1, size, 0
        if kind is _Array and obj.complete is not None:
            return obj.complete, obj.complete.size + 1, obj.complete.nbytes, 0
        identity = id(obj)
        if identity in active:
            raise OpenSceneFormatError("Cyclic frame records are not supported")
        if identity in memo:
            found = memo[identity]
            if depth + found[3] > _MAX_DEPTH:
                raise OpenSceneFormatError("OpenScene aliased subtree exceeds the depth bound")
            return found
        active.add(identity)
        nodes, size, height = 1, 0, 0

        def convert(value):
            nonlocal nodes, size, height
            data, count, nbytes, child_height = self._materialize(value, depth + 1, active, memo)
            nodes += count
            size += nbytes
            height = max(height, 1 + child_height)
            if nodes > _MAX_ITEMS or size > _MAX_EXPANDED_BYTES:
                raise OpenSceneFormatError("OpenScene expanded frame data exceeds its bound")
            return data

        if kind is dict:
            size = sum(4 * len(key) for key in obj)
            nodes += len(obj)
            output = {key: convert(value) for key, value in obj.items()}
        elif kind in (list, tuple):
            items = [convert(value) for value in obj]
            output = items if kind is list else tuple(items)
        else:
            raise OpenSceneFormatError("Unbuilt or non-data node in the frame record")
        active.remove(identity)
        result = output, nodes, size, height
        memo[identity] = result
        return result
