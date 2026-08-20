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


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--image", required=True)
    p.add_argument("--digest", required=True)
    p.add_argument("--gpu-arch", required=True)
    p.add_argument("--amd-port-audit-sha256", required=True)
    p.add_argument("--output", required=True)
    a = p.parse_args()
    if not OCI.fullmatch(a.digest):
        raise SystemExit("--digest must be OCI sha256")
    if not SHA.fullmatch(a.amd_port_audit_sha256):
        raise SystemExit("--amd-port-audit-sha256 must be 64 hex")

    payload = {
        "schema_version": "researchflow-container-qualification/v1",
        "method": "varsplat",
        "backend": "rocm",
        "backend_version": "7.2.4",
        "image": a.image,
        "digest": a.digest,
        "gpu_arch": a.gpu_arch,
        "status": "qualified",
        "scope": "controlled_or_stress_portability",
        "base_image_digest": "sha256:9c9592175fece788d6c0b86059012f49b568dc95c98c13879dfdf89c30342559",
        "amd_port_audit_sha256": a.amd_port_audit_sha256,
        "moat_revision": "f69bb67d70e7a47af00095dab7029c230a30be73",
        "upstream_revision": "65e3623b9e0e602be9176e41bc914bde8bf48411",
        "dependencies": {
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
        "capabilities": [
            "faiss_gpu_torch_interop",
            "open3d_tensor_gpu",
            "open3d_rgbd_odometry_gpu",
            "simple_knn_gpu",
            "varsplat_variance_rasterizer_gpu",
            "varsplat_pose_rasterizer_gpu",
        ],
        "github": {
            "repository": os.getenv("GITHUB_REPOSITORY"),
            "sha": os.getenv("GITHUB_SHA"),
            "run_id": os.getenv("GITHUB_RUN_ID"),
        },
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    payload["qualification_id"] = hashlib.sha256(raw).hexdigest()
    Path(a.output).write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
