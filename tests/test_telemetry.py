"""Live hardware telemetry (sysfs/procfs) tests."""
from __future__ import annotations

import pytest

from core.telemetry import (
    HardwareMonitor,
    format_gpu_telemetry,
    format_system_telemetry,
    telemetry_warn,
)


def _write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(str(text), encoding="utf-8")


def test_hardware_monitor_reads_gpu_cpu_ram_and_formats(tmp_path):
    drm = tmp_path / "drm"
    gpu = drm / "card0" / "device"
    _write(gpu / "vendor", "0x1002\n")
    _write(gpu / "gpu_busy_percent", "37\n")
    _write(gpu / "mem_info_gtt_total", "8000000000\n")
    _write(gpu / "mem_info_gtt_used", "2000000000\n")
    gpu_hw = gpu / "hwmon" / "hwmon0"
    _write(gpu_hw / "name", "amdgpu\n")
    _write(gpu_hw / "temp1_input", "61000\n")
    _write(gpu_hw / "power1_average", "42000000\n")
    _write(gpu_hw / "freq1_input", "1800000000\n")
    _write(gpu_hw / "freq1_label", "sclk\n")

    hwmon = tmp_path / "hwmon"
    _write(hwmon / "hwmon0" / "name", "amdgpu\n")
    _write(hwmon / "hwmon0" / "temp1_input", "61000\n")
    _write(hwmon / "hwmon1" / "name", "k10temp\n")
    _write(hwmon / "hwmon1" / "temp1_input", "55000\n")

    proc_stat = tmp_path / "stat"
    _write(proc_stat, "cpu  100 0 100 800 0 0 0 0 0 0\ncpu0 1 2 3 4\n")
    meminfo = tmp_path / "meminfo"
    _write(meminfo, "MemTotal: 16000000 kB\nMemAvailable: 10000000 kB\n")
    swap = tmp_path / "swaps"
    _write(swap, "Filename\tType\tSize\tUsed\tPriority\n/dev/sda1\tpartition\t1000000\t200000\t-2\n")

    mon = HardwareMonitor(
        drm_root=drm, hwmon_root=hwmon, proc_stat=proc_stat,
        proc_meminfo=meminfo, disk_path=tmp_path, swap_path=swap,
        use_torch=False,
    )
    s = mon.sample()
    assert s["gpu_busy_percent"] == 37.0
    assert s["vram_used_gb"] == 2.0 and s["vram_total_gb"] == 8.0
    assert s["gpu_temp_c"] == 61.0
    assert s["gpu_power_w"] == 42.0
    assert s["gpu_clock_mhz"] == 1800.0
    assert s["cpu_temp_c"] == 55.0
    assert s["cpu_percent"] == pytest.approx(20.0)  # first sample: idle 800 / total 1000
    assert s["ram_total_gb"] == pytest.approx(16.384)
    assert s["ram_used_gb"] == pytest.approx(6.144)
    assert s["disk_total_gb"] is not None and s["disk_total_gb"] > 0
    assert s["disk_used_gb"] is not None and s["disk_used_gb"] >= 0
    assert s["swap_total_gb"] == pytest.approx(1.024)
    assert s["swap_used_gb"] == pytest.approx(0.2048)

    # Second sample computes the delta -> all non-idle time = 100%.
    _write(proc_stat, "cpu  300 0 300 800 0 0 0 0 0 0\ncpu0 1 2 3 4\n")
    s2 = mon.sample()
    assert s2["cpu_percent"] == 100.0
    assert format_gpu_telemetry(s2) == "GPU 37% · VRAM 2.0/8.0 GB · 61°C · 42 W"
    assert "Disk " in format_system_telemetry(s2)
    assert "Swap " in format_system_telemetry(s2)
    assert format_system_telemetry(s2).endswith("Swap 0.2/1.0 GB")
    assert telemetry_warn(s2) is False

    # High GPU / CPU temperature or VRAM pressure flags warning styling.
    _write(gpu_hw / "temp1_input", "86000\n")
    assert telemetry_warn(mon.sample()) is True
    _write(gpu_hw / "temp1_input", "61000\n")
    _write(hwmon / "hwmon1" / "temp1_input", "91000\n")
    assert telemetry_warn(mon.sample()) is True
    _write(hwmon / "hwmon1" / "temp1_input", "55000\n")
    _write(gpu / "mem_info_gtt_used", "7600000000\n")
    assert telemetry_warn(mon.sample()) is True


def test_hardware_monitor_missing_sensors_is_graceful(tmp_path):
    mon = HardwareMonitor(
        drm_root=tmp_path / "no_drm", hwmon_root=tmp_path / "no_hwmon",
        proc_stat=tmp_path / "no_stat", proc_meminfo=tmp_path / "no_meminfo",
        disk_path=tmp_path / "no_disk", swap_path=tmp_path / "no_swaps",
        use_torch=False,
    )
    s = mon.sample()
    assert all(v is None for v in s.values())
    assert format_gpu_telemetry(s) == ""
    assert format_system_telemetry(s) == ""
    assert telemetry_warn(s) is False
