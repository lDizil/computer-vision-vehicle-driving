from hashlib import sha256
import pickle
from struct import pack
import sys

import numpy as np
import pytest

from hybrid_drive.experiments import openscene_static_meta as reader


def read(raw):
    return reader.decode_open_scene_member(raw, sha256_hex=sha256(raw).hexdigest(), size_bytes=len(raw))


def short_text(text):
    data = text.encode("utf-8")
    return b"\x8c" + bytes([len(data)]) + data


def tag(module, name):
    return short_text(module) + short_text(name) + b"\x93"


def number(n):
    return b"J" + pack("<i", n)


def frame(pairs):
    return b"}(" + b"".join(short_text(key) + value for key, value in pairs) + b"u"


def program(a,b):
    payload = b"](" + a + b + b"e."
    return b"\x80\x04\x95" + pack("<Q", len(payload)) + payload


def array(shape, data, spec, *, byteorder="<", fortran=False, state_tail=None):
    placeholder = tag("numpy.core.multiarray", "_reconstruct")
    placeholder += tag("numpy","ndarray") + b"K\0\x85C\x01b\x87R"
    init = tag("numpy","dtype") + short_text(spec) + b"\x89\x88\x87R"
    if state_tail is None:
        state_tail = (4 * int(spec[1:]), 4, 8) if spec.startswith("U") else (-1, -1, 0)
    init += b"(K\x03" + short_text(byteorder) + b"NNN" + b"".join(map(number, state_tail)) + b"tb"
    return (placeholder + b"(K\x01(" + b"".join(map(number, shape)) + b"t" + init
            + (b"\x88" if fortran else b"\x89") + b"B" + pack("<I", len(data)) + data + b"tb")


def test_bounded_numpy_records_restore_layout_and_primitive_types():
    values = np.array([[1.5, 2.5], [3.5, 4.5]], dtype=">f8")
    f_order = values.tobytes(order="F")
    names = np.array(["A", "Б"], dtype="<U3")
    raw = program(frame([("example", array((2, 2), f_order, "f8", fortran=True, byteorder=">")),
                         ("names", array((2,), names.tobytes(), "U3"))]),
                  frame([("empty", array((0,3), b"", "f4"))]))
    data = read(raw)
    np.testing.assert_array_equal(data[0]["example"], values)
    np.testing.assert_array_equal(data[0]["names"], names)
    assert data[0]["example"].dtype == values.dtype
    assert not data[0]["example"].flags.writeable
    assert data[0]["example"].flags.f_contiguous
    assert data[1]["empty"].shape == (0, 3)


def test_master_pin_checked_before_decoding():
    raw = program(frame([("a", b"K\0")]), frame([("b", b"K\x01")]))
    with pytest.raises(reader.OpenSceneFormatError, match="size/SHA"):
        reader.decode_open_scene_member(raw, sha256_hex="0"*64, size_bytes=len(raw))
    with pytest.raises(reader.OpenSceneFormatError, match="size/SHA"):
        reader.decode_open_scene_member(raw, sha256_hex=sha256(raw).hexdigest(), size_bytes=len(raw)+1)


@pytest.mark.parametrize("raw", [
    b"\x80\x04cfixture\nnametag\n.",  # GLOBAL is outside the whitelist
    b"\x80\x04" + tag("fixture_never_imported", "unknown") + b".",
    b"\x80\x04Q.",  # BINPERSID
    b"\x80\x04h\0.",  # unbound memo
    b"\x80\x04" + tag("numpy", "dtype") + b".",  # inert tag cannot escape to output
    b"\x80\x04K\0K\0R.",  # non-tag/non-value REDUCE
])
def test_rejects_unapproved_operation_or_name_without_any_import(raw):
    with pytest.raises(reader.OpenSceneFormatError):
        read(raw)
    assert "fixture_never_imported" not in sys.modules


@pytest.mark.parametrize(("spec","shape","buf","state"), [
    ("O8", (1,), b"\0"*8, None),
    ("f8", (1_000_000,), b"", None),
    ("f8", (1,), b"\0"*7, None),
    ("f8", (1,), b"\0"*8, (8,8,0)),
    ("U129", (0,), b"", None),
    ("U1", (1,), pack("<I", 0x110000), None),
    ("U1", (1,), pack("<I", 0xD800), None),
])
def test_refuses_object_and_unbounded_or_inconsistent_array_metadata(spec, shape, buf, state):
    value = array(shape, buf, spec, state_tail=state)
    with pytest.raises(reader.OpenSceneFormatError):
        read(program(frame([("a",value)]), frame([("b",b"K\0")])))


def test_raw_container_bound_and_aliases():
    value = list(range(3))
    fixture = [{"values":value, "timestamps":[10000000001, 10000000002]},
               {"values":value, "state":[True,False,None,2.3]}]
    data = read(pickle.dumps(fixture, protocol=4))
    assert data == fixture and data[0]["values"] is data[1]["values"]


def test_parser_rejects_cycles_duplicates_and_invalid_frame_boundary():
    cycle=[]
    cycle.extend((1,cycle))
    fixture=[{"loop":cycle,"n":1},{"loop":[2,3],"n":2}]
    with pytest.raises(reader.OpenSceneFormatError, match="Cyclic"):
        read(pickle.dumps(fixture, protocol=4))

    bad = program(frame([("x",b"K\0"),("x",b"K\0")]), frame([("a",b"K\0")]))
    with pytest.raises(reader.OpenSceneFormatError, match="distinct string"):
        read(bad)

    good = program(frame([("a",b"K\0")]), frame([("b",b"K\0")]))
    malformed=good[:3]+pack("<Q",6)+good[11:]  # short unicode argument crosses first frame
    with pytest.raises(reader.OpenSceneFormatError, match="crosses"):
        read(malformed)
    with pytest.raises(reader.OpenSceneFormatError, match="does not end"):
        read(good+b"trailing bytes")


def test_reader_stops_explicit_opcode_and_memo_limits(monkeypatch):
    data=[{"a":1,"b":[1,2]},{"a":2,"b":[2,3]}]
    raw=pickle.dumps(data,protocol=4)
    with monkeypatch.context() as ctx:
        ctx.setattr(reader,"_MAX_OPS",3)
        with pytest.raises(reader.OpenSceneFormatError,match="opcode limit"):
            read(raw)
    with monkeypatch.context() as ctx:
        ctx.setattr(reader,"_MAX_MEMO",1)
        with pytest.raises(reader.OpenSceneFormatError,match="memo limit"):
            read(raw)



def test_logically_expanding_alias_is_bounded():
    shared = [4, 5]
    for _ in range(21):
        shared = [shared, shared]
    raw = pickle.dumps([{"a": shared, "b": 1}, {"a": 2, "b": 3}], protocol=4)
    assert len(raw) < 4096
    with pytest.raises(reader.OpenSceneFormatError, match="expanded frame data"):
        read(raw)



def test_single_item_append_uses_the_same_plain_list_bound(monkeypatch):
    singleton = b"]K\x07a"
    raw = program(frame([("a", singleton)]), frame([("b", b"K\0")]))
    assert read(raw) == [{"a": [7]}, {"b": 0}]
    bad_target = program(frame([("a", b"}K\x07a")]), frame([("b", b"K\0")]))
    with pytest.raises(reader.OpenSceneFormatError, match="list append"):
        read(bad_target)
    over_bound = b"]K\x07aK\x08aK\x09a"
    over_limit = program(frame([("a", over_bound)]), frame([("b", b"K\0")]))
    monkeypatch.setattr(reader, "_MAX_LIST", 2)
    with pytest.raises(reader.OpenSceneFormatError, match="list append"):
        read(over_limit)
