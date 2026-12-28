"""Lightweight live hardware telemetry for the GUI (no subprocesses).

Reads AMD GPU utilization/temperature/power/clock from Linux sysfs, VRAM from
the active PyTorch HIP/CUDA runtime (with sysfs fallback), CPU load/temperature
from procfs/hwmon and RAM from procfs.  Missing sensors are reported as None so
the GUI can hide them cleanly on other hardware or in containers.
"""
from __future__ import annotations

from pathlib import Path
import time
from typing import Any
import shutil

DRM_ROOT = Path("/sys/class/drm")
HWMON_ROOT = Path("/sys/class/hwmon")
PROC_STAT = Path("/proc/stat")
PROC_MEMINFO = Path("/proc/meminfo")
PROC_SWAPS = Path("/proc/swaps")


def _read_text(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8", errors="replace").strip()
    except Exception:
        return None


def _read_int(path: Path) -> int | None:
    text = _read_text(path)
    if text is None:
        return None
    try:
        return int(float(text))
    except ValueError:
        return None


def _read_float(path: Path) -> float | None:
    text = _read_text(path)
    if text is None:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def _find_gpu_device(drm_root: Path = DRM_ROOT) -> Path | None:
    candidates = [p for p in sorted(drm_root.glob("card*/device")) if (p / "gpu_busy_percent").is_file()]
    if not candidates:
        return None
    for p in candidates:
        if (_read_text(p / "vendor") or "").lower() == "0x1002":
            return p
    return candidates[0]


def _find_gpu_hwmon(device: Path | None) -> Path | None:
    if device is None:
        return None
    for h in sorted((device / "hwmon").glob("hwmon*")):
        if (h / "temp1_input").is_file() or (h / "power1_average").is_file():
            return h
    return None


def _find_cpu_hwmon(root: Path = HWMON_ROOT) -> Path | None:
    for h in sorted(root.glob("hwmon*")):
        name = (_read_text(h / "name") or "").lower()
        if name in {"k10temp", "coretemp", "zenpower", "cpu_thermal"} and (h / "temp1_input").is_file():
            return h
    return None


def _read_cpu_times(path: Path = PROC_STAT) -> tuple[float, float] | None:
    text = _read_text(path)
    if not text:
        return None
    first = text.splitlines()[0].split()
    if len(first) < 5 or first[0] != "cpu":
        return None
    try:
        values = [float(v) for v in first[1:9]]
    except ValueError:
        return None
    idle = values[3] + (values[4] if len(values) > 4 else 0.0)
    total = sum(values[:8])
    return idle, total


def _read_memory(path: Path = PROC_MEMINFO) -> tuple[float | None, float | None]:
    text = _read_text(path)
    if not text:
        return None, None
    vals: dict[str, int] = {}
    for line in text.splitlines():
        if ":" not in line:
            continue
        key, rest = line.split(":", 1)
        parts = rest.strip().split()
        if not parts:
            continue
        try:
            vals[key.strip()] = int(parts[0])
        except ValueError:
            continue
    total_kb = vals.get("MemTotal")
    avail_kb = vals.get("MemAvailable")
    if avail_kb is None and "MemFree" in vals:
        avail_kb = vals["MemFree"] + vals.get("Buffers", 0) + vals.get("Cached", 0)
    if not total_kb or avail_kb is None:
        return None, None
    total_gb = total_kb * 1024.0 / 1e9
    used_gb = max(0.0, (total_kb - avail_kb) * 1024.0 / 1e9)
    return used_gb, total_gb


def _read_disk_usage(path: Path) -> tuple[float | None, float | None]:
    """Return (used, total) in GB for the filesystem containing *path*."""
    try:
        usage = shutil.disk_usage(str(path))
        total_gb = usage.total / 1e9
        used_gb = max(0.0, (usage.total - usage.free) / 1e9)
        return used_gb, total_gb
    except Exception:
        return None, None


def _read_swap(path: Path = PROC_SWAPS) -> tuple[float | None, float | None]:
    """Return (used, total) in GB from /proc/swaps."""
    text = _read_text(path)
    if not text:
        return None, None
    total_kb = None
    used_kb = None
    for line in text.splitlines():
        parts = line.split()
        if len(parts) >= 4 and parts[0] not in {"Filename"}:
            try:
                size = int(parts[2])
                used = int(parts[3])
            except (ValueError, IndexError):
                continue
            total_kb = (total_kb or 0) + size
            used_kb = (used_kb or 0) + used
    if not total_kb:
        return None, None
    return max(0.0, used_kb * 1024.0 / 1e9), total_kb * 1024.0 / 1e9


class HardwareMonitor:
    """Stateful sampler for GPU / CPU / RAM / disk / swap telemetry."""

    def __init__(
        self,
        *,
        drm_root: Path = DRM_ROOT,
        hwmon_root: Path = HWMON_ROOT,
        proc_stat: Path = PROC_STAT,
        proc_meminfo: Path = PROC_MEMINFO,
        disk_path: Path = Path("/"),
        swap_path: Path = PROC_SWAPS,
        use_torch: bool = True,
    ) -> None:
        self.drm_root = Path(drm_root)
        self.hwmon_root = Path(hwmon_root)
        self.proc_stat = Path(proc_stat)
        self.proc_meminfo = Path(proc_meminfo)
        self.disk_path = Path(disk_path)
        self.swap_path = Path(swap_path)
        self.use_torch = use_torch
        self.gpu_device = _find_gpu_device(self.drm_root)
        self.gpu_hwmon = _find_gpu_hwmon(self.gpu_device)
        self.cpu_hwmon = _find_cpu_hwmon(self.hwmon_root)
        self._prev_cpu = _read_cpu_times(self.proc_stat)
        self._last_sample_ts = time.monotonic()

    def _vram_from_torch(self) -> tuple[float | None, float | None]:
        if not self.use_torch:
            return None, None
        try:
            import torch

            if not torch.cuda.is_available():
                return None, None
            free, total = torch.cuda.mem_get_info()
            if total <= 0:
                return None, None
            return max(0.0, (total - free) / 1e9), total / 1e9
        except Exception:
            return None, None

    def _vram_from_sysfs(self) -> tuple[float | None, float | None]:
        if self.gpu_device is None:
            return None, None
        gtt_total = _read_int(self.gpu_device / "mem_info_gtt_total")
        gtt_used = _read_int(self.gpu_device / "mem_info_gtt_used")
        if gtt_total and gtt_total > 0 and gtt_used is not None:
            return gtt_used / 1e9, gtt_total / 1e9
        vram_total = _read_int(self.gpu_device / "mem_info_vram_total")
        vram_used = _read_int(self.gpu_device / "mem_info_vram_used")
        if vram_total and vram_total > 0 and vram_used is not None:
            return vram_used / 1e9, vram_total / 1e9
        return None, None

    def _cpu_percent(self) -> float | None:
        now = _read_cpu_times(self.proc_stat)
        if now is None:
            return None
        idle, total = now
        prev = self._prev_cpu
        self._prev_cpu = now
        if prev is None:
            d_total, d_idle = total, idle
        else:
            d_total, d_idle = total - prev[1], idle - prev[0]
        if d_total <= 0:
            if total <= 0:
                return None
            d_total, d_idle = total, idle
        return max(0.0, min(100.0, (1.0 - d_idle / d_total) * 100.0))

    def sample(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "gpu_busy_percent": None,
            "vram_used_gb": None,
            "vram_total_gb": None,
            "gpu_temp_c": None,
            "gpu_power_w": None,
            "gpu_clock_mhz": None,
            "cpu_percent": None,
            "cpu_temp_c": None,
            "ram_used_gb": None,
            "ram_total_gb": None,
            "disk_used_gb": None,
            "disk_total_gb": None,
            "swap_used_gb": None,
            "swap_total_gb": None,
        }
        if self.gpu_device is not None:
            out["gpu_busy_percent"] = _read_float(self.gpu_device / "gpu_busy_percent")
        if self.gpu_hwmon is not None:
            temp = _read_float(self.gpu_hwmon / "temp1_input")
            if temp is not None and temp > 0:
                out["gpu_temp_c"] = temp / 1000.0
            power = _read_float(self.gpu_hwmon / "power1_average")
            if power is None or power <= 0:
                power = _read_float(self.gpu_hwmon / "power1_input")
            if power is not None and power > 0:
                out["gpu_power_w"] = power / 1e6
            freq = _read_float(self.gpu_hwmon / "freq1_input")
            if freq is not None and freq > 0:
                out["gpu_clock_mhz"] = freq / 1e6

        vram_used, vram_total = self._vram_from_torch()
        if vram_total is None:
            vram_used, vram_total = self._vram_from_sysfs()
        out["vram_used_gb"] = vram_used
        out["vram_total_gb"] = vram_total

        out["cpu_percent"] = self._cpu_percent()
        if self.cpu_hwmon is not None:
            cpu_temp = _read_float(self.cpu_hwmon / "temp1_input")
            if cpu_temp is not None and cpu_temp > 0:
                out["cpu_temp_c"] = cpu_temp / 1000.0
        ram_used, ram_total = _read_memory(self.proc_meminfo)
        out["ram_used_gb"] = ram_used
        out["ram_total_gb"] = ram_total
        disk_used, disk_total = _read_disk_usage(self.disk_path)
        out["disk_used_gb"] = disk_used
        out["disk_total_gb"] = disk_total
        swap_used, swap_total = _read_swap(self.swap_path)
        out["swap_used_gb"] = swap_used
        out["swap_total_gb"] = swap_total
        self._last_sample_ts = time.monotonic()
        return out


def format_gpu_telemetry(sample: dict[str, Any]) -> str:
    parts: list[str] = []
    busy = sample.get("gpu_busy_percent")
    if busy is not None:
        parts.append(f"GPU {float(busy):.0f}%")
    used, total = sample.get("vram_used_gb"), sample.get("vram_total_gb")
    if used is not None and total is not None:
        parts.append(f"VRAM {float(used):.1f}/{float(total):.1f} GB")
    temp = sample.get("gpu_temp_c")
    if temp is not None:
        parts.append(f"{float(temp):.0f}°C")
    power = sample.get("gpu_power_w")
    if power is not None:
        parts.append(f"{float(power):.0f} W")
    return " · ".join(parts)


def format_system_telemetry(sample: dict[str, Any]) -> str:
    parts: list[str] = []
    cpu = sample.get("cpu_percent")
    if cpu is not None:
        parts.append(f"CPU {float(cpu):.0f}%")
    cpu_temp = sample.get("cpu_temp_c")
    if cpu_temp is not None:
        parts.append(f"{float(cpu_temp):.0f}°C")
    used, total = sample.get("ram_used_gb"), sample.get("ram_total_gb")
    if used is not None and total is not None:
        parts.append(f"RAM {float(used):.1f}/{float(total):.1f} GB")
    disk_used, disk_total = sample.get("disk_used_gb"), sample.get("disk_total_gb")
    if disk_used is not None and disk_total is not None:
        parts.append(f"Disk {float(disk_used):.1f}/{float(disk_total):.1f} GB")
    swap_used, swap_total = sample.get("swap_used_gb"), sample.get("swap_total_gb")
    if swap_used is not None and swap_total is not None:
        parts.append(f"Swap {float(swap_used):.1f}/{float(swap_total):.1f} GB")
    return " · ".join(parts)


def telemetry_warn(sample: dict[str, Any]) -> bool:
    gpu_temp = sample.get("gpu_temp_c")
    cpu_temp = sample.get("cpu_temp_c")
    used, total = sample.get("vram_used_gb"), sample.get("vram_total_gb")
    if gpu_temp is not None and float(gpu_temp) >= 85.0:
        return True
    if cpu_temp is not None and float(cpu_temp) >= 90.0:
        return True
    if used is not None and total and float(total) > 0 and float(used) / float(total) >= 0.92:
        return True
    return False
