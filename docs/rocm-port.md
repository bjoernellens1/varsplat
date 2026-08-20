# VarSplat ROCm portability candidate

Scientific parent: `65e3623b9e0e602be9176e41bc914bde8bf48411`.

Exact VarSplat gitlinks retained:

- `gaussian_rasterizer_var`: `b7f9982db6d8d7e80c953670181b9d2e721ea8f2`
- `diff-gaussian-rasterization-w-pose-var`: `0a828ff840a2cd60a807b94430277591586d717a`
- `simple-knn`: `9b72c4110eb6326b8c81d0321ef172600774b22a`
- reconstruction evaluator: `9b3cc08be5440db9c375cc21e3bd65bb4a337db7`

AMD/MOAT work is reused before local porting:

- FAISS ROCm: `AMD-Ecosystem/faiss@01a09e824b4792d1ef4f14ef5cdb99c37737c353`
- Open3D HIP: `AMD-Ecosystem/Open3D@50bb2505be991392f7cdfd040802db7bbf6ef2a8`
- Gaussian-Splatting ROCm reference: `AMD-Ecosystem/gaussian_splatting@dfb1dd1cbcc508e08c7395b27953620121dad1fc`
- MOAT audit revision: `f69bb67d70e7a47af00095dab7029c230a30be73`

FAISS is mapping-critical in VarSplat: `compute_overlap_gaussians()` promotes an
`IndexFlatL2` with `faiss.index_cpu_to_all_gpus` and adds/searches GPU-resident
PyTorch tensors. The qualification smoke executes that same interface.

The AMD Open3D port is based on 0.19.0 while the author environment pins 0.18.0.
This is therefore an explicit controlled/stress portability adaptation and must
not be silently presented as the CUDA paper environment. ResearchFlow records
that distinction and requires Open3D Tensor + RGB-D odometry GPU capability.

The two VarSplat rasterizers and the exact simple-knn gitlink are not replaced.
They receive only guarded build/backend portability changes and are tested with
actual GPU forward/backward execution.
