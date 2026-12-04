#!/usr/bin/env bash
# Launch source builds with the normal per-user application-data directory.
# Temporary overrides are useful for automated tests, but must not make model
# downloads disappear after a regular desktop restart.
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "$script_dir/.." && pwd)"

for variable in CLUSTERLENS_RUNTIME_ROOT IMAGE_CLUSTERING_APP_DIR; do
    value="${!variable:-}"
    if [[ "$value" == /tmp/* ]]; then
        unset "$variable"
    fi
done

cd "$repo_root"
uv_bin="uv"
if ! command -v "$uv_bin" >/dev/null 2>&1; then
    uv_bin="$repo_root/build/toolchain/uv/uv"
    if [[ ! -x "$uv_bin" ]]; then
        printf '%s\n' "ClusterLens needs uv to start its CPU source environment. See BUILD.md." >&2
        exit 2
    fi
    if [[ -d "$repo_root/build/uv-cache" && -z "${UV_CACHE_DIR:-}" ]]; then
        export UV_CACHE_DIR="$repo_root/build/uv-cache"
    fi
fi
exec "$uv_bin" run --locked python -m apps.pyqt_production "$@"
