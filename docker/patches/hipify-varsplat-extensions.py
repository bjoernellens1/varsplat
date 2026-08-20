#!/usr/bin/env python3
"""Backend-only HIP compatibility for VarSplat's exact CUDA extension gitlinks.

PyTorch CUDAExtension handles CUDA->HIP translation. These edits only guard
CUDA-specific convenience/cooperative-group headers and normalize launch syntax.
No renderer or KNN algorithm is replaced.
"""
from __future__ import annotations

from pathlib import Path


def patch(path: Path) -> None:
    text = path.read_text()
    original = text
    replacements = {
        "#include <cooperative_groups.h>": (
            "#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)\n"
            "#include <hip/hip_cooperative_groups.h>\n"
            "#else\n#include <cooperative_groups.h>\n#endif"
        ),
        "#include <cooperative_groups/reduce.h>": (
            "#if !defined(__HIPCC__) && !defined(__HIP_PLATFORM_AMD__)\n"
            "#include <cooperative_groups/reduce.h>\n#endif"
        ),
        "#include <device_launch_parameters.h>": (
            "#if !defined(__HIPCC__) && !defined(__HIP_PLATFORM_AMD__)\n"
            "#include <device_launch_parameters.h>\n#endif"
        ),
    }
    for needle, replacement in replacements.items():
        if needle in text:
            text = text.replace(needle, replacement)
    text = text.replace("<< <", "<<<").replace(">> >", ">>>")
    if text != original:
        path.write_text(text)


for candidate in Path(".").rglob("*"):
    if candidate.is_file() and candidate.suffix in {".cu", ".cuh", ".h", ".hpp"}:
        patch(candidate)
