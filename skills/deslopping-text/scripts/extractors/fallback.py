"""The extractor for text files no other module handles.

If the whole file reads as prose (a `NOTES` file, an unknown doc format), it is read as plain
text, one block per heading. Otherwise the comment marker that starts the most lines (`#`,
`//`, `--`, `;` or `%`) is taken as the file's comment syntax, and only the comment blocks that
read as prose are kept, so data, paths and commented-out code are left out.

Binary files, lockfiles, minified files and very large files are skipped (`skip`).
"""

from __future__ import annotations

from pathlib import PurePosixPath

from . import plain_text
from ._common import Block, line_comment_blocks, looks_like_prose

SUFFIXES = ()
NAMES = ()

MAX_BYTES = 1_000_000

_MARKERS = ("#", "//", "--", ";", "%")

_BINARY = frozenset(
    ".png .jpg .jpeg .gif .webp .bmp .ico .tif .tiff .pdf .zip .gz .tgz .bz2 .xz .zst .7z .tar "
    ".whl .egg .jar .war .so .dylib .dll .exe .o .a .lib .pyc .pyo .class .wasm .bin .dat .npy "
    ".npz .pt .pth .ckpt .safetensors .gguf .onnx .h5 .parquet .arrow .feather .sqlite .db "
    ".mp3 .mp4 .wav .ogg .flac .mov .avi .webm .ttf .otf .woff .woff2 .eot".split()
)
_DATA = frozenset(".json .jsonl .ndjson .csv .tsv .lock .sum .map .snap .pem .crt .key".split())
_SKIP_NAMES = frozenset(
    "package-lock.json yarn.lock pnpm-lock.yaml poetry.lock uv.lock Cargo.lock go.sum "
    "Gemfile.lock composer.lock Pipfile.lock LICENSE LICENSE.txt LICENSE.md COPYING".split()
)


def skip(path: str) -> bool:
    """True for files that never hold prose worth scoring."""
    p = PurePosixPath(path)
    suffix = p.suffix.lower()
    return (
        p.name in _SKIP_NAMES
        or suffix in _BINARY
        or suffix in _DATA
        or p.name.endswith((".min.js", ".min.css"))
    )


def extract(source: str) -> list[Block]:
    if len(source) > MAX_BYTES or "\x00" in source or "\ufffd" in source:
        return []
    if looks_like_prose(source, 0.8):
        return plain_text.extract(source)
    lines = [s.lstrip() for s in source.splitlines() if s.strip()]
    counts = {m: sum(s.startswith(m) for s in lines) for m in _MARKERS}
    marker = max(_MARKERS, key=lambda m: counts[m])
    if counts[marker] == 0:
        return []
    return [
        b
        for b in line_comment_blocks(source, marker, skip_first_line=True)
        if looks_like_prose(b.text)
    ]
