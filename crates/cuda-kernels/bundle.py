#!/usr/bin/env python3
"""bundle.py OUT chip=file...: a clang offload bundle of AMD code objects,
compressed with zlib. The format is LLVM's (ClangOffloadBundler): a magic, a
count, an entry (offset, size, length of the name, name) for each, and the
objects, aligned to a page as HIP wants them."""
import struct
import sys
import zlib

out, *given = sys.argv[1:]
# The host's entry comes first and is empty.
entries = [("host-x86_64-unknown-linux-gnu-", b"")]
for g in given:
    chip, path = g.split("=", 1)
    entries.append((f"hipv4-amdgcn-amd-amdhsa--{chip}", open(path, "rb").read()))
head = 24 + 8 + sum(24 + len(name) for name, _ in entries)
table, body, at = b"", b"", (head + 4095) & ~4095
for name, data in entries:
    table += struct.pack("<QQQ", at + len(body), len(data), len(name)) + name.encode()
    body += data + bytes(-len(data) % 4096)
raw = b"__CLANG_OFFLOAD_BUNDLE__" + struct.pack("<Q", len(entries)) + table
raw = raw.ljust(at, b"\0") + body
packed = zlib.compress(raw, 9)
open(out, "wb").write(packed)
print(f"{out}: {len(given)} chips, {len(raw)} bytes, {len(packed)} compressed")
