#!/usr/bin/env bash
# Launch ClusterLens through the dedicated CUDA 12.1 source runtime.
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "$script_dir/.." && pwd)"
runtime_python="$repo_root/.venv-gpu-cu121/bin/python"

if [[ ! -x "$runtime_python" ]]; then
    printf '%s\n' "GPU runtime is not installed. Run: bash scripts/setup_gpu_runtime.sh" >&2
    exit 2
fi

for variable in CLUSTERLENS_RUNTIME_ROOT IMAGE_CLUSTERING_APP_DIR; do
    value="${!variable:-}"
    if [[ "$value" == /tmp/* ]]; then
        unset "$variable"
    fi
done

# CuPy loads NVRTC by name when compiling kernels for GPU clustering.
nvrtc_lib="$repo_root/.venv-gpu-cu121/lib/python3.12/site-packages/nvidia/cuda_nvrtc/lib"
if [[ -r "$nvrtc_lib/libnvrtc.so.12" ]]; then
    export LD_LIBRARY_PATH="$nvrtc_lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

cd "$repo_root"
if [[ "${1:-}" == "--verify-runtime" ]]; then
    exec "$runtime_python" "$script_dir/verify_gpu_runtime.py"
fi
printf '%s\n' "ClusterLens: dedicated CUDA runtime selected; the app will verify Torch CUDA, CUDA ONNX, and cuML HDBSCAN in the background."
printf '%s\n' "ClusterLens: this runtime reuses the normal per-user model cache and does not download duplicate GPU model files."
exec "$runtime_python" -m apps.pyqt_production "$@"
