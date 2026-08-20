#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from pathlib import Path

OCI = re.compile(r"^sha256:[0-9a-f]{64}$")
SHA = re.compile(r"^[0-9a-f]{64}$")
CAPABILITIES = [
    "faiss_gpu_torch_interop",
    "open3d_tensor_gpu",
    "open3d_rgbd_odometry_gpu",
    "simple_knn_gpu",
    "varsplat_variance_rasterizer_gpu",
    "varsplat_pose_rasterizer_gpu",
]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--image", required=True)
    p.add_argument("--digest", required=True)
    p.add_argument("--gpu-arch", required=True)
    p.add_argument("--backend", choices=("rocm", "cuda"), required=True)
    p.add_argument("--backend-version", required=True)
    p.add_argument("--amd-port-audit-sha256")
    p.add_argument("--output", required=True)
    a = p.parse_args()
    if not OCI.fullmatch(a.digest):
        raise SystemExit("--digest must be OCI sha256")
    if a.backend == "rocm":
        if not a.amd_port_audit_sha256 or not SHA.fullmatch(a.amd_port_audit_sha256):
            raise SystemExit("ROCm qualification requires --amd-port-audit-sha256")
    elif a.amd_port_audit_sha256 is not None:
        raise SystemExit("CUDA qualification must not carry an AMD port audit")

    payload = {
        "schema_version": "researchflow-container-qualification/v1",
        "method": "varsplat",
        "backend": a.backend,
        "backend_version": a.backend_version,
        "image": a.image,
        "digest": a.digest,
        "gpu_arch": a.gpu_arch,
        "status": "qualified",
        "upstream_revision": "65e3623b9e0e602be9176e41bc914bde8bf48411",
        "capabilities": CAPABILITIES,
        "dependencies": {
            "hloc": {
                "repository": "cvg/Hierarchical-Localization",
                "revision": "c13273bd0ecc2917a35910fd843712a1c6243193",
            },
            "gaussian_rasterizer_var": {
                "repository": "anhthuan1999/gaussian_rasterizer_var",
                "revision": "b7f9982db6d8d7e80c953670181b9d2e721ea8f2",
            },
            "pose_rasterizer": {
                "repository": "anhthuan1999/diff-gaussian-rasterization-w-pose-var",
                "revision": "0a828ff840a2cd60a807b94430277591586d717a",
            },
            "simple_knn": {
                "repository": "anhthuan1999/simple-knn",
                "revision": "9b72c4110eb6326b8c81d0321ef172600774b22a",
            },
        },
        "github": {
            "repository": os.getenv("GITHUB_REPOSITORY"),
            "sha": os.getenv("GITHUB_SHA"),
            "run_id": os.getenv("GITHUB_RUN_ID"),
        },
    }
    if a.backend == "rocm":
        payload.update(
            {
                "scope": "controlled_or_stress_portability",
                "base_image": "rocm/pytorch:rocm7.2.4_ubuntu22.04_py3.10_pytorch_release_2.9.1",
                "base_image_digest": "sha256:9c9592175fece788d6c0b86059012f49b568dc95c98c13879dfdf89c30342559",
                "amd_port_audit_sha256": a.amd_port_audit_sha256,
                "moat_revision": "f69bb67d70e7a47af00095dab7029c230a30be73",
            }
        )
        payload["dependencies"].update(
            {
                "faiss": {
                    "repository": "AMD-Ecosystem/faiss",
                    "revision": "01a09e824b4792d1ef4f14ef5cdb99c37737c353",
                },
                "open3d": {
                    "repository": "AMD-Ecosystem/Open3D",
                    "revision": "50bb2505be991392f7cdfd040802db7bbf6ef2a8",
                    "author_version": "0.18.0",
                    "portability_version": "0.19.0",
                    "scientific_adaptation": True,
                },
            }
        )
    else:
        payload.update(
            {
                "scope": "cuda_reference_author_stack_with_explicit_unpublished_pins",
                "base_image": "nvidia/cuda:12.6.3-devel-ubuntu22.04",
                "author_environment": {
                    "os": "Rocky Linux 8.10",
                    "python": "3.10.1",
                    "cuda": "12.6",
                    "gpu": "A100 80GB",
                    "torch": "unpublished",
                },
                "qualification_pins": {
                    "torch": "2.6.0+cu126",
                    "faiss": "v1.9.0",
                    "container_os": "Ubuntu 22.04",
                },
            }
        )
        payload["dependencies"].update(
            {
                "faiss": {
                    "repository": "facebookresearch/faiss",
                    "revision": "v1.9.0",
                    "provenance": "qualification-pin-author-unpublished",
                },
                "open3d": {
                    "package": "open3d==0.18.0",
                    "provenance": "author-requirement",
                },
            }
        )

    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    payload["qualification_id"] = hashlib.sha256(raw).hexdigest()
    Path(a.output).write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
