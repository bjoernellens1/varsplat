#!/usr/bin/env python3
"""Real-GPU qualification for VarSplat's CUDA or ROCm execution capsule."""
from __future__ import annotations

import json
import os

import faiss
import faiss.contrib.torch_utils  # noqa: F401: installs torch tensor interop hooks
import numpy as np
import open3d as o3d
import torch
from simple_knn._C import distCUDA2
from gaussian_rasterizer import (
    GaussianRasterizationSettings as VarSettings,
    GaussianRasterizer as VarRasterizer,
)
from diff_gaussian_rasterization import (
    GaussianRasterizationSettings as PoseSettings,
    GaussianRasterizer as PoseRasterizer,
)

backend = os.environ.get("EXPECT_BACKEND", "").strip().lower()
assert backend in {"rocm", "cuda"}, "EXPECT_BACKEND must be rocm or cuda"
assert torch.cuda.is_available(), "torch GPU backend unavailable"
if backend == "rocm":
    assert torch.version.hip, "ROCm image must expose torch.version.hip"
else:
    assert torch.version.hip is None, "CUDA image unexpectedly exposes HIP"
device = torch.device("cuda:0")

# 1. Exact FAISS behavior used by src/gsr/overlap.py: CPU index promoted to
# GPU, then device-resident torch tensors passed directly to add/search.
target = torch.tensor(
    [[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.1, 0.0], [0.0, 0.0, 0.1]],
    device=device,
    dtype=torch.float32,
)
query = target + 0.001
cpu_index = faiss.IndexFlatL2(3)
gpu_index = faiss.index_cpu_to_all_gpus(cpu_index)
gpu_index.add(target)
distances, indices = gpu_index.search(query, 1)
assert isinstance(distances, torch.Tensor), type(distances)
assert isinstance(indices, torch.Tensor), type(indices)
assert distances.is_cuda and indices.is_cuda
assert torch.isfinite(distances).all() and torch.equal(indices.flatten(), torch.arange(4, device=device))

# 2. Open3D Tensor + exact RGB-D odometry surface used by VisualOdometer.
assert o3d.core.cuda.is_available(), "Open3D GPU backend unavailable"
o3d_device = o3d.core.Device("CUDA:0")
tensor = o3d.core.Tensor([[1.0, 2.0], [3.0, 4.0]], o3d.core.Dtype.Float32, o3d_device)
assert abs(float((tensor * 2.0 + 1.0).sum().cpu().numpy()) - 24.0) < 1e-5
h = w = 32
image_np = np.zeros((h, w, 3), dtype=np.float32)
image_np[..., 0] = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
image_np[..., 1] = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
depth_np = np.full((h, w), 1.5, dtype=np.float32)
rgbd = o3d.t.geometry.RGBDImage(
    o3d.t.geometry.Image(image_np).to(o3d_device),
    o3d.t.geometry.Image(depth_np).to(o3d_device),
)
intrinsics = o3d.core.Tensor(
    [[40.0, 0.0, 15.5], [0.0, 40.0, 15.5], [0.0, 0.0, 1.0]],
    o3d.core.Dtype.Float64,
)
criteria = [o3d.t.pipelines.odometry.OdometryConvergenceCriteria(5) for _ in range(3)]
odom = o3d.t.pipelines.odometry.rgbd_odometry_multi_scale(
    rgbd,
    rgbd.clone(),
    intrinsics,
    o3d.core.Tensor(np.eye(4)),
    1.0,
    10.0,
    criteria,
    o3d.t.pipelines.odometry.Method.Hybrid,
)
assert np.isfinite(odom.transformation.cpu().numpy()).all()

# 3. Exact simple-knn gitlink.
d2 = distCUDA2(target)
assert d2.is_cuda and torch.isfinite(d2).all()


def gaussian_inputs():
    return {
        "means3d": torch.tensor([[0.0, 0.0, 1.0]], device=device, requires_grad=True),
        "means2d": torch.zeros((1, 3), device=device, requires_grad=True),
        "opacities": torch.tensor([[0.8]], device=device, requires_grad=True),
        "colors": torch.tensor([[0.25, 0.5, 0.75]], device=device, requires_grad=True),
        "scales": torch.tensor([[0.05, 0.05, 0.05]], device=device, requires_grad=True),
        "rotations": torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=device, requires_grad=True),
    }


# 4. VarSplat variance rasterizer forward/backward.
a = gaussian_inputs()
var_settings = VarSettings(
    image_height=16,
    image_width=16,
    tanfovx=1.0,
    tanfovy=1.0,
    bg=torch.zeros(3, device=device),
    scale_modifier=1.0,
    viewmatrix=torch.eye(4, device=device),
    projmatrix=torch.eye(4, device=device),
    sh_degree=0,
    campos=torch.zeros(3, device=device),
    prefiltered=False,
    debug=False,
)
var_outputs = VarRasterizer(var_settings)(
    means3D=a["means3d"],
    means2D=a["means2d"],
    opacities=a["opacities"],
    colors_precomp=a["colors"],
    scales=a["scales"],
    rotations=a["rotations"],
)
assert len(var_outputs) == 4
assert all(torch.isfinite(x).all() for x in var_outputs if isinstance(x, torch.Tensor) and x.is_floating_point())
(var_outputs[0].sum() + var_outputs[1].sum() * 1e-3 + var_outputs[2].sum() * 1e-3).backward()
assert a["means3d"].grad is not None and torch.isfinite(a["means3d"].grad).all()

# 5. Pose-variance rasterizer forward/backward, including pose gradient path.
b = gaussian_inputs()
theta = torch.zeros((1, 3), device=device, requires_grad=True)
rho = torch.zeros((1, 3), device=device, requires_grad=True)
pose_settings = PoseSettings(
    image_height=16,
    image_width=16,
    tanfovx=1.0,
    tanfovy=1.0,
    bg=torch.zeros(3, device=device),
    scale_modifier=1.0,
    viewmatrix=torch.eye(4, device=device),
    projmatrix=torch.eye(4, device=device),
    projmatrix_raw=torch.eye(4, device=device),
    sh_degree=0,
    campos=torch.zeros(3, device=device),
    prefiltered=False,
    debug=False,
)
pose_outputs = PoseRasterizer(pose_settings)(
    means3D=b["means3d"],
    means2D=b["means2d"],
    opacities=b["opacities"],
    colors_precomp=b["colors"],
    scales=b["scales"],
    rotations=b["rotations"],
    theta=theta,
    rho=rho,
)
assert len(pose_outputs) == 5
assert all(torch.isfinite(x).all() for x in pose_outputs if isinstance(x, torch.Tensor) and x.is_floating_point())
(pose_outputs[0].sum() + pose_outputs[2].sum() * 1e-3 + pose_outputs[3].sum() * 1e-3).backward()
assert b["means3d"].grad is not None and torch.isfinite(b["means3d"].grad).all()
assert theta.grad is not None and rho.grad is not None
assert torch.isfinite(theta.grad).all() and torch.isfinite(rho.grad).all()

print(json.dumps({
    "backend": backend,
    "hip": torch.version.hip,
    "cuda": torch.version.cuda,
    "torch": torch.__version__,
    "torch_device": torch.cuda.get_device_name(0),
    "open3d_version": o3d.__version__,
    "capabilities": [
        "faiss_gpu_torch_interop",
        "open3d_tensor_gpu",
        "open3d_rgbd_odometry_gpu",
        "simple_knn_gpu",
        "varsplat_variance_rasterizer_gpu",
        "varsplat_pose_rasterizer_gpu",
    ],
}, sort_keys=True))
