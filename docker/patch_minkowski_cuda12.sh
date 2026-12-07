#!/bin/bash
# MinkowskiEngine 0.5.4 (02fc608) predates CUDA 12, whose Thrust no longer
# pulls these headers in transitively. Add them before each file's first
# #include where they are used.
set -euo pipefail
cd "$1"
python - <<'PY'
from pathlib import Path

HEADERS = {
    "src/3rdparty/concurrent_unordered_map.cuh": ["thrust/execution_policy.h"],
    "src/convolution_kernel.cuh": ["thrust/execution_policy.h"],
    "src/coordinate_map_gpu.cu": ["thrust/unique.h", "thrust/remove.h", "thrust/execution_policy.h"],
    "src/spmm.cu": ["thrust/execution_policy.h", "thrust/reduce.h", "thrust/sort.h"],
}
for name, headers in HEADERS.items():
    path = Path(name)
    text = path.read_text()
    missing = "".join(f"#include <{h}>\n" for h in headers if f"#include <{h}>" not in text)
    at = text.index("#include")
    path.write_text(text[:at] + missing + text[at:])
    print(f"{name}: added {missing.count('#include')} headers")

# The bundled cudf nvtx3.hpp clashes with the nvtx3 that CUDA 12 and torch 2
# headers bring in ("nvtx3::domain is ambiguous"). It only adds a profiler
# range marker to one function, so drop the include and the marker.
path = Path("src/3rdparty/concurrent_unordered_map.cuh")
text = path.read_text()
for old in ("#include <cudf/detail/nvtx/ranges.hpp>\n", "    CUDF_FUNC_RANGE();\n"):
    assert text.count(old) == 1, old
    text = text.replace(old, "")
path.write_text(text)
print(f"{path}: removed the nvtx range marker")

# shared_ptr = unique_ptr calls an unqualified __to_address, which CUDA 12's
# libcu++ (cuda::std, found by ADL through Thrust types) makes ambiguous.
# Build the shared_ptr from the released pointer and the same deleter.
path = Path("src/coordinate_map_gpu.cuh")
text = path.read_text()
old = """      m_map = map_type::create(
          compute_hash_table_size(size, m_hashtable_occupancy),
          m_unused_element, m_unused_key, m_hasher, m_equal, m_map_allocator);
"""
new = """      auto created = map_type::create(
          compute_hash_table_size(size, m_hashtable_occupancy),
          m_unused_element, m_unused_key, m_hasher, m_equal, m_map_allocator);
      auto deleter = created.get_deleter();
      m_map = std::shared_ptr<map_type>(created.release(), deleter);
"""
assert text.count(old) == 1
path.write_text(text.replace(old, new))
print(f"{path}: shared_ptr built from the released map pointer")
PY
