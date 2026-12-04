#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "$script_dir/.." && pwd)"
gpu_python="$repo_root/.venv-gpu-cu121/bin/python"

if [[ "${1:-}" == "--hard-ram-mib" ]]; then
    ram_mib="${2:-}"
    if [[ ! "$ram_mib" =~ ^[0-9]{3,6}$ ]] || (( 10#$ram_mib < 512 || 10#$ram_mib > 262144 )); then
        printf '%s\n' "Use --hard-ram-mib with 512 to 262144 MiB." >&2
        exit 2
    fi
    if ! command -v systemd-run >/dev/null 2>&1; then
        printf '%s\n' "The hard RAM ceiling requires a Linux systemd user session." >&2
        exit 2
    fi
    shift 2
    exec systemd-run --user --scope --quiet -p "MemoryMax=${ram_mib}M" -- bash "$script_dir/run.sh" "$@"
fi

for argument in "$@"; do
    if [[ "$argument" == "--small-machine" ]]; then
        export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
        exec bash "$script_dir/run_app.sh" "$@"
    fi
done

# The dedicated CUDA environment is opt-in at setup time, but once present it
# is the canonical desktop launcher.  Do not create it here: a normal launch
# must never install packages or cause models to be downloaded again.
if [[ -x "$gpu_python" ]]; then
    printf '%s\n' "ClusterLens: using the installed dedicated CUDA runtime."
    printf '%s\n' "ClusterLens: existing model files stay in the shared per-user runtime; this launch does not download models."
    exec bash "$script_dir/run_app_gpu.sh" "$@"
fi

printf '%s\n' "ClusterLens: dedicated CUDA runtime is not installed; using the CPU-compatible source runtime."
printf '%s\n' "ClusterLens: Settings > Support > Rescan GPU Resources explains the resources detected by this process."
exec bash "$script_dir/run_app.sh" "$@"
