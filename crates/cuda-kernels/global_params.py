#!/usr/bin/env python3
"""global_params.py IN.ll OUT.ll: gives AMD's entry points a pointer to global
memory, as clang's have, where rustc gives a generic one.

HIP takes either. OpenCL reads the address space from the object's notes and
takes shared memory only for an argument that says global or constant. Stops
at an entry point that is not as `entry_points!` (src/lib.rs) makes them.
"""
import re
import sys

text = open(sys.argv[1]).read()
entry = re.compile(
    r"^(define [^\n]*amdgpu_kernel void @\w+\()ptr([^,\n]*) %params"
    r"(, i32[^,\n]* %first, i32[^,\n]* %count\)[^\n]*\{\nstart:\n)", re.M)
text, made = entry.subn(
    r"\1ptr addrspace(1)\2 %params.global\3"
    r"  %params = addrspacecast ptr addrspace(1) %params.global to ptr\n", text)
entries = len(re.findall(r"^define [^\n]*amdgpu_kernel ", text, re.M))
if not made or made != entries:
    sys.exit(f"{sys.argv[1]}: {entries} entry points, {made} as expected")
open(sys.argv[2], "w").write(text)
