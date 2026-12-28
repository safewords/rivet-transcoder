#!/usr/bin/env bash
# Unpacks Intel's OpenCL for CPUs into a directory and prints that of its
# libraries, with a list of drivers for the loader (`vendors`) in it:
#
#   .github/ci/intel-opencl.sh <directory>
#
# It runs the kernels that Intel cards get, through the compiler front end
# those cards have, on a runner that has none. (The distribution's pocl takes
# no SPIR-V.) Four pinned packages of Intel's own repository, about 105 MB,
# unpacked and not installed: apt cannot always read that repository's index.
set -euo pipefail
dir=$1
from=https://apt.repos.intel.com/oneapi/pool/main
mkdir -p "$dir/control"
while read -r sum deb; do
  curl -fsSL --retry 3 -o "$dir/$deb" "$from/$deb"
  echo "$sum  $dir/$deb" | sha256sum --check --quiet >&2
  dpkg -x "$dir/$deb" "$dir"
  dpkg -e "$dir/$deb" "$dir/control/$deb"
  rm "$dir/$deb"
done <<'PACKAGES'
7cfb8f2a1ba3d7c30d518f3ccf451e0d036d33fd0b4b5c562263a47bbaef3c5e intel-oneapi-runtime-dpcpp-sycl-opencl-cpu-2024-2024.2.3-35_amd64.deb
0736440bbf62a0e45e7a81621417a8f99f48f7441a2de0c621fb3ad7ced49c63 intel-oneapi-runtime-tbb-2021-2021.13.1-12_amd64.deb
ee10eadf9e61469231546ca9b2b6e0d265cae4c4b19d6a75cf6cbbfcb241a736 intel-oneapi-runtime-compilers-2024-2024.2.3-35_amd64.deb
fbcfa385b65b01dc5fd088457c93fa3bd7720ba21c73c09f1701ab054124f9c0 intel-oneapi-runtime-openmp-opencl-shared-2024-2024.2.3-35_amd64.deb
PACKAGES
# One directory for all of them, so that one path finds them.
lib=$dir/all
mkdir -p "$lib"
find "$dir" -path "$lib" -prune -o \( -type f -o -type l \) -print | grep -E '/lib/|/redist/' | while read -r f; do
  [ -e "$lib/$(basename "$f")" ] || cp -P "$f" "$lib/"
done
found=$(find "$lib" -name 'libintelocl.so*' | sort | head -1)
[ -n "$found" ] || { echo "no libintelocl.so in Intel's packages" >&2; exit 1; }
# Said here, since the loader only skips a driver that does not load.
if LD_LIBRARY_PATH=$lib ldd "$found" | grep 'not found' >&2; then ls "$lib" >&2; exit 1; fi
mkdir -p "$lib/vendors"
# Its settings, which these packages leave out: without them it has no device.
echo 'CL_CONFIG_DEVICES = cpu' > "$lib/cl.cfg"
echo "$found" > "$lib/vendors/intel-cpu.icd"
# Nor does it say when a driver loads and lists no device.
export OCL_ICD_VENDORS=$lib/vendors LD_LIBRARY_PATH=$lib
if ! clinfo -l | tee /dev/stderr | grep -q Device; then
  {
    OCL_ICD_DEBUG=15 clinfo | head -60 || true
    grep -aoE 'CL_CONFIG_[A-Z_]+' "$found" | sort -u
    tail -n +1 "$dir"/control/*/{post,pre}inst 2>/dev/null
    CL_CONFIG_DEVICES=cpu clinfo -l || true
    strace -f clinfo -l 2>&1 | grep -v ENOENT | tail -60
  } >&2
  exit 1
fi
echo "$lib"
