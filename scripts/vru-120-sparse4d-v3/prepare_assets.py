"""Verify or restore the public source/checkpoint pinned by the Sparse4D trial.

No dataset, credentials, User site-packages, or training code gets accessed.
Python 3.11+ standard library. The default operation is verification only.
"""
from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import tarfile
from tempfile import NamedTemporaryFile
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parent
RELEASE = "4ec96edf0e7d9e80fbd75ef22e1d51a937d3a750"
SOURCE_MANIFEST_SHA = "61e58302c2dbbfe5b3ca1820bed966d81598ae25017c93efce7a8acee3753bd4"
ARCHIVE = f"https://codeload.github.com/HorizonRobotics/Sparse4D/tar.gz/{RELEASE}"
CHECKPOINT = (
    "https://github.com/HorizonRobotics/Sparse4D/releases/download/v3.0/sparse4dv3_r50.pth",
    "5beed4d4933ca6448d72586b0f8812863574289ff3c4192de71dc9f46a42f0ed", 577164226,
)
DEPS_BASE = "https://raw.githubusercontent.com/open-mmlab/"
DEPS = {
    "conv_module.py": ("mmcv/v1.7.1/mmcv/cnn/bricks/conv_module.py",
                       "c06d66ecc6e51fb16df318e4e908a28764f8259a024afb6dcffb3896345c1051"),
    "fpn.py": ("mmdetection/v2.28.2/mmdet/models/necks/fpn.py",
               "bb28cd8bc3b32b5b184341b316cd199414cc85de46818e75634f6990d0935717"),
    "resnet.py": ("mmdetection/v2.28.2/mmdet/models/backbones/resnet.py",
                  "dce1c414062e6f1878378aa964cd8893d8c0da92b5390ca87d7a54735e38c34d"),
    "res_layer.py": ("mmdetection/v2.28.2/mmdet/models/utils/res_layer.py",
                     "2451e28089c456e53a0cf9fe4376e16cb384692654c9fd86b00e16cdcbd9f113"),
    "transformer.py": ("mmcv/v1.7.1/mmcv/cnn/bricks/transformer.py",
                       "cec9f53d82b7c0ff1d3b744305a09f58a882c845dc7f54b18df5037b3068e858"),
}


def validate_file(path, digest, size=None):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"expected a regular file: {path}")
    if size is not None and path.stat().st_size != size:
        raise ValueError(f"bad byte count: {path}")
    with path.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != digest:
            raise ValueError(f"wrong SHA-256: {path}")


def fetch(target, url, digest=None, size=None):
    if target.is_symlink() or target.exists():
        if digest:
            validate_file(target, digest, size)
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=target.parent, prefix=".download-", delete=False) as out:
        partial = Path(out.name)
        try:
            with urlopen(Request(url, headers={"User-Agent": "MV-Sparse4D-Offline-Trial"}),
                         timeout=45) as response:
                shutil.copyfileobj(response, out)
            out.flush()
            if digest:
                validate_file(partial, digest, size)
            partial.rename(target)
        finally:
            if partial.is_file():
                partial.unlink()


def pinned_blobs():
    manifest = ROOT / "source.json"
    validate_file(manifest, SOURCE_MANIFEST_SHA)
    roots = json.loads(manifest.read_bytes())
    if roots["commit"] != RELEASE:
        raise ValueError("unexpected publisher commit")
    return {PurePosixPath(path): (blob_sha, sha) for path, blob_sha, sha in roots["blobs"]}


def unpack_source(archive, blobs):
    read = set()
    with tarfile.open(archive) as tar:
        for member in tar:
            if member.isdir():
                continue
            path = PurePosixPath(member.name)
            rel = PurePosixPath(*path.parts[1:])
            if (not member.isfile() or path.is_absolute() or ".." in path.parts
                    or not path.parts or path.parts[0] != f"Sparse4D-{RELEASE}"
                    or rel not in blobs or rel in read):
                raise ValueError(f"unexpected publisher archive member: {member.name}")
            data = tar.extractfile(member).read()
            git_hash = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
            if (git_hash, hashlib.sha256(data).hexdigest()) != blobs[rel]:
                raise ValueError(f"publisher blob checksum mismatch: {rel}")
            target = ROOT / "official" / rel
            if target.resolve() != target:
                raise ValueError("path escapes official source directory")
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                validate_file(target, blobs[rel][1])
            else:
                with target.open("xb") as out:
                    out.write(data)
            read.add(rel)
    if read != blobs.keys():
        raise ValueError("incomplete source archive")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true", help="allow downloads from publishers")
    parser.add_argument("--extract-source", type=Path, help="use this cached official source tar")
    parser.add_argument("--source-only", action="store_true", help="skip checkpoint verification")
    options = parser.parse_args()
    blobs = pinned_blobs()
    archive = options.extract_source
    if options.fetch:
        if archive is None and not all((ROOT / "official" / rel).is_file() for rel in blobs):
            archive = ROOT / "official-source.tar.gz"
            fetch(archive, ARCHIVE)
        for name, (path, digest) in DEPS.items():
            fetch(ROOT / "deps" / name, DEPS_BASE + path, digest)
        if not options.source_only:
            fetch(ROOT / "official.pth", *CHECKPOINT)
    if archive is not None:
        unpack_source(archive, blobs)
    for rel, (_, digest) in blobs.items():
        validate_file(ROOT / "official" / rel, digest)
    for name, (_, digest) in DEPS.items():
        validate_file(ROOT / "deps" / name, digest)
    if not options.source_only:
        validate_file(ROOT / "official.pth", *CHECKPOINT[1:])
    print(f"Verified {len(blobs)} publisher blobs, {len(DEPS)} dependency sources"
          + ("" if options.source_only else ", and the exact R50 asset."))


if __name__ == "__main__":
    main()
