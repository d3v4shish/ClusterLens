from __future__ import annotations

import ctypes
import os
from dataclasses import dataclass, replace
from pathlib import Path


SMALL_MACHINE_PROFILE = "small_machine"
CUSTOM_PROFILE = "custom"
CUSTOM_BUDGET_KEYS = (
    "custom_ram_mib", "custom_cpu_slots", "custom_jobs",
    "custom_thumbnail_mib", "custom_embedding_mib",
)


@dataclass(frozen=True)
class ResourceBudgets:
    ram_mib: int = 0
    cpu_slots: int = 0
    jobs: int = 0
    thumbnail_mib: int = 0
    embedding_mib: int = 0


_active_budgets = ResourceBudgets()


def set_active_resource_budgets(budgets: ResourceBudgets) -> None:
    """Update the desktop process budget used at the next safe checkpoint."""
    global _active_budgets
    _active_budgets = budgets


def active_resource_budgets() -> ResourceBudgets:
    return _active_budgets


def resource_usage_bytes(root_pid: int) -> int | None:
    """Sum Linux RSS for the desktop and its children. Shared pages count conservatively."""
    if not Path("/proc/self/statm").is_file():
        return None
    page_size = os.sysconf("SC_PAGE_SIZE")
    pending = [root_pid]
    seen = set()
    pages = 0
    while pending:
        pid = pending.pop()
        if pid in seen:
            continue
        seen.add(pid)
        process = Path("/proc") / str(pid)
        try:
            pages += int((process / "statm").read_text().split()[1])
        except (OSError, ValueError, IndexError):
            continue
        try:
            for task in (process / "task").iterdir():
                try:
                    pending.extend(int(value) for value in (task / "children").read_text().split())
                except (OSError, ValueError):
                    continue
        except OSError:
            pass
    return pages * page_size if pages else None
SMALL_MACHINE_THUMBNAIL_BYTES = 8 * 1024**2
SMALL_MACHINE_MAX_DECODE_PIXELS = 25_000_000


@dataclass(frozen=True)
class SystemResources:
    logical_cpu_count: int
    total_memory_bytes: int
    available_memory_bytes: int


@dataclass(frozen=True)
class PerformanceProfile:
    name: str
    logical_cpu_count: int
    total_memory_bytes: int
    available_memory_bytes: int
    thumbnail_workers: int
    thumbnail_prefetch_rows: int
    embedding_preprocess_workers: int
    embedding_memory_cache_size: int
    qimage_cache_size: int
    pixmap_cache_size: int
    backend_worker_cap: int | None
    cpu_batch_size: int
    gpu_batch_size: int
    vram_headroom_mb: int

    def backend_workers_for(self, backend_count: int) -> int:
        backend_count = max(1, int(backend_count))
        if self.backend_worker_cap is None:
            return backend_count
        return max(1, min(int(self.backend_worker_cap), backend_count))


def detect_system_resources() -> SystemResources:
    logical_cpus = max(1, int(os.cpu_count() or 1))
    total_memory = 0
    available_memory = 0

    try:
        import psutil  # type: ignore

        memory = psutil.virtual_memory()
        total_memory = int(memory.total or 0)
        available_memory = int(memory.available or 0)
    except Exception:
        if os.name == "nt":
            total_memory, available_memory = _windows_memory()
        else:
            total_memory, available_memory = _posix_memory()

    return SystemResources(
        logical_cpu_count=logical_cpus,
        total_memory_bytes=max(0, int(total_memory)),
        available_memory_bytes=max(0, int(available_memory)),
    )


def _memory_cgroup_paths() -> tuple[Path, ...]:
    try:
        groups = Path("/proc/self/cgroup").read_text().splitlines()
        relative = next(line[3:] for line in groups if line.startswith("0::"))
    except (OSError, StopIteration):
        return ()
    root = Path("/sys/fs/cgroup")
    group = root / relative.lstrip("/")
    return tuple(path for path in (group, *group.parents) if path == root or root in path.parents)


def linux_memory_ceiling_bytes() -> int | None:
    """Return the tightest visible cgroup ceiling, including inherited limits."""
    limits = []
    for path in _memory_cgroup_paths():
        try:
            limits.append(int((path / "memory.max").read_text().strip()))
        except (OSError, ValueError):
            continue
    return min(limits, default=None)


def small_machine_memory_pressure() -> bool:
    """Check physical and cgroup memory headroom before starting another batch."""
    reserve = 192 * 1024**2
    budget_mib = int(os.environ.get("CLUSTERLENS_WORKER_RAM_MIB", "0")) or _active_budgets.ram_mib
    if budget_mib:
        usage = resource_usage_bytes(int(os.environ.get("CLUSTERLENS_BUDGET_OWNER_PID", str(os.getpid()))))
        limit = budget_mib * 1024**2
        if usage is not None and usage >= limit - min(reserve, limit // 10):
            return True
    resources = detect_system_resources()
    if resources.total_memory_bytes and resources.available_memory_bytes < reserve:
        return True
    for current in _memory_cgroup_paths():
        try:
            limit = (current / "memory.max").read_text().strip()
            if limit == "max":
                continue
            usage = int((current / "memory.current").read_text())
            try:
                statistics = dict(line.split() for line in (current / "memory.stat").read_text().splitlines())
                usage -= int(statistics.get("inactive_file", "0"))
            except (OSError, ValueError):
                pass
            if int(limit) - max(0, usage) < reserve:
                return True
        except (OSError, ValueError):
            continue
    return False


def select_performance_profile(profile_name: str | None, resources: SystemResources | None = None) -> PerformanceProfile:
    resources = resources or detect_system_resources()
    profile = str(profile_name or "balanced").strip().lower()
    if profile not in {SMALL_MACHINE_PROFILE, CUSTOM_PROFILE, "low_memory", "balanced", "max_speed"}:
        profile = "balanced"

    logical = max(1, int(resources.logical_cpu_count))
    available_gb = max(1.0, float(resources.available_memory_bytes or resources.total_memory_bytes or 0) / (1024**3))

    if profile in {SMALL_MACHINE_PROFILE, CUSTOM_PROFILE}:
        return PerformanceProfile(
            name=profile,
            logical_cpu_count=min(2, logical),
            total_memory_bytes=resources.total_memory_bytes,
            available_memory_bytes=resources.available_memory_bytes,
            thumbnail_workers=1,
            thumbnail_prefetch_rows=1,
            embedding_preprocess_workers=1,
            embedding_memory_cache_size=64,
            qimage_cache_size=32,
            pixmap_cache_size=32,
            backend_worker_cap=1,
            cpu_batch_size=1,
            gpu_batch_size=1,
            vram_headroom_mb=1536,
        )

    if profile == "low_memory":
        return PerformanceProfile(
            name="low_memory",
            logical_cpu_count=logical,
            total_memory_bytes=resources.total_memory_bytes,
            available_memory_bytes=resources.available_memory_bytes,
            thumbnail_workers=max(1, min(2, logical)),
            thumbnail_prefetch_rows=2,
            embedding_preprocess_workers=max(1, min(2, logical)),
            embedding_memory_cache_size=max(512, int(available_gb * 192)),
            qimage_cache_size=max(80, int(available_gb * 24)),
            pixmap_cache_size=max(120, int(available_gb * 32)),
            backend_worker_cap=1,
            cpu_batch_size=max(4, min(8, logical)),
            gpu_batch_size=max(8, min(16, logical * 2)),
            vram_headroom_mb=1536,
        )

    if profile == "max_speed":
        return PerformanceProfile(
            name="max_speed",
            logical_cpu_count=logical,
            total_memory_bytes=resources.total_memory_bytes,
            available_memory_bytes=resources.available_memory_bytes,
            thumbnail_workers=max(1, min(logical, 12)),
            thumbnail_prefetch_rows=max(8, min(max(8, logical), 16)),
            embedding_preprocess_workers=max(1, min(logical, 8)),
            embedding_memory_cache_size=max(8192, int(available_gb * 2048)),
            qimage_cache_size=max(600, int(available_gb * 180)),
            pixmap_cache_size=max(800, int(available_gb * 220)),
            backend_worker_cap=None,
            cpu_batch_size=max(16, min(24, logical)),
            gpu_batch_size=max(24, logical * 2),
            vram_headroom_mb=1024,
        )

    return PerformanceProfile(
        name="balanced",
        logical_cpu_count=logical,
        total_memory_bytes=resources.total_memory_bytes,
        available_memory_bytes=resources.available_memory_bytes,
        thumbnail_workers=max(2, min(logical, max(3, logical // 2))),
        thumbnail_prefetch_rows=max(4, min(12, max(4, logical // 2))),
        embedding_preprocess_workers=max(2, min(logical, max(3, logical // 2))),
        embedding_memory_cache_size=max(2048, int(available_gb * 768)),
        qimage_cache_size=max(250, int(available_gb * 90)),
        pixmap_cache_size=max(320, int(available_gb * 120)),
        backend_worker_cap=max(1, min(3, max(1, logical // 4))),
        cpu_batch_size=max(8, min(24, logical)),
        gpu_batch_size=max(16, min(48, logical * 2)),
        vram_headroom_mb=1024,
    )


def apply_performance_overrides(
    profile: PerformanceProfile,
    *,
    cpu_batch_size: int | None = None,
    gpu_batch_size: int | None = None,
    embedding_preprocess_workers: int | None = None,
    thumbnail_workers: int | None = None,
    thumbnail_prefetch_rows: int | None = None,
    vram_headroom_mb: int | None = None,
) -> PerformanceProfile:
    if profile.name in {SMALL_MACHINE_PROFILE, CUSTOM_PROFILE}:
        return profile
    values: dict[str, int] = {}
    if cpu_batch_size is not None:
        values["cpu_batch_size"] = max(1, min(512, int(cpu_batch_size)))
    if gpu_batch_size is not None:
        values["gpu_batch_size"] = max(1, min(1024, int(gpu_batch_size)))
    if embedding_preprocess_workers is not None:
        values["embedding_preprocess_workers"] = max(1, min(128, int(embedding_preprocess_workers)))
    if thumbnail_workers is not None:
        values["thumbnail_workers"] = max(1, min(64, int(thumbnail_workers)))
    if thumbnail_prefetch_rows is not None:
        values["thumbnail_prefetch_rows"] = max(0, min(128, int(thumbnail_prefetch_rows)))
    if vram_headroom_mb is not None:
        values["vram_headroom_mb"] = max(256, min(65536, int(vram_headroom_mb)))
    return replace(profile, **values) if values else profile


def _windows_memory() -> tuple[int, int]:
    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    stat = MEMORYSTATUSEX()
    stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):  # type: ignore[attr-defined]
        return 0, 0
    return int(stat.ullTotalPhys), int(stat.ullAvailPhys)


def _posix_memory() -> tuple[int, int]:
    try:
        page_size = int(os.sysconf("SC_PAGE_SIZE"))
        total_pages = int(os.sysconf("SC_PHYS_PAGES"))
        avail_pages = int(os.sysconf("SC_AVPHYS_PAGES"))
        return page_size * total_pages, page_size * avail_pages
    except Exception:
        return 0, 0
