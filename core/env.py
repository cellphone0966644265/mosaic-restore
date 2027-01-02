"""ROCm / gfx1103 environment guards, capability verification and device helpers.

The project is designed for the shared system-wide environment installed by
the project-root ``setup-ai-amd-debian13.sh`` (or another matching
``setup-ai-*.sh``): ROCm 10.2 at /opt/rocm and the shared PyTorch ROCm venv at
/opt/ai/venv.  This module never installs or modifies system state; it only
inspects and configures process-local env vars.
"""
from __future__ import annotations

import importlib
import os
import platform
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from typing import Any


def configure_rocm_env() -> dict[str, str]:
    """Set process-local ROCm/HIP env vars before torch is imported.

    Stability-first defaults for AMD gfx1103 (ROCm 10.2 / PyTorch 2.15):
    * MIOPEN_LOG_LEVEL=3 hides harmless missing-kernel warnings.
    * MIOPEN_FIND_MODE=2 (FAST) avoids expensive/unstable exhaustive tuning.
    * MIOPEN_DEBUG_DISABLE_FIND_DB=0 keeps FindDb enabled (default) but we do
      not force risky tuning modes.
    * HSA_OVERRIDE_GFX_VERSION is intentionally NOT set: native gfx1103 wheels.
    * PYTORCH_HIP_ALLOC_CONF is intentionally NOT forced: expandable_segments
      can hang H2D model transfer on this build.
    """
    defaults = {
        "MIOPEN_LOG_LEVEL": "3",
        "MIOPEN_FIND_MODE": "2",
        # Avoid noisy/unstable conv algorithm searches on small iGPU.
        "MIOPEN_CONV_PRECISE_ROCM_TUNING": "0",
    }
    applied: dict[str, str] = {}
    for key, value in defaults.items():
        if key not in os.environ:
            os.environ[key] = value
        applied[key] = os.environ[key]
    return applied


configure_rocm_env()


def _run(cmd: list[str], timeout: float = 30.0) -> str | None:
    if shutil.which(cmd[0]) is None:
        return None
    try:
        out = subprocess.run(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=timeout
        )
        return out.stdout.strip()
    except Exception:
        return None


def _versions() -> dict[str, Any]:
    info: dict[str, Any] = {
        "python": sys.version.split()[0],
        "executable": sys.executable,
        "platform": platform.platform(),
    }
    try:
        import torch

        info["torch"] = torch.__version__
        info["hip"] = getattr(torch.version, "hip", None)
        info["cuda_runtime"] = getattr(torch.version, "cuda", None)
        info["cuda_available"] = bool(torch.cuda.is_available())
        if info["cuda_available"]:
            info["device_name"] = torch.cuda.get_device_name(0)
            props = torch.cuda.get_device_properties(0)
            info["device_arch"] = getattr(props, "gcnArchName", None) or getattr(props, "arch", None)
            info["vram_total_bytes"] = int(getattr(props, "total_memory", 0))
    except Exception as exc:  # pragma: no cover - diagnostics path
        info["torch_error"] = f"{type(exc).__name__}: {exc}"
    return info


def _tooling() -> dict[str, Any]:
    tools: dict[str, Any] = {}
    tools["ffmpeg"] = _run(["ffmpeg", "-version"]).splitlines()[0] if _run(["ffmpeg", "-version"]) else None
    tools["ffprobe"] = shutil.which("ffprobe")
    tools["rocminfo"] = shutil.which("rocminfo")
    tools["amd_smi"] = shutil.which("amd-smi")
    rocminfo = _run(["rocminfo"])
    if rocminfo:
        gfx = [line.split(":", 1)[1].strip() for line in rocminfo.splitlines() if line.strip().startswith("Name:") and "gfx" in line]
        tools["rocminfo_gfx"] = gfx[:4]
    amd = _run(["amd-smi", "version"], timeout=20.0)
    if amd:
        tools["amd_smi_version"] = amd.splitlines()[-1] if amd.splitlines() else amd
    tools["xvfb_run"] = shutil.which("xvfb-run")
    return tools


def _modules() -> dict[str, Any]:
    result: dict[str, Any] = {}
    for name in ("numpy", "PIL", "av", "yaml", "safetensors", "pytest", "tkinter", "torchvision"):
        try:
            mod = importlib.import_module(name)
            result[name] = getattr(mod, "__version__", "OK")
        except Exception as exc:
            result[name] = f"MISSING ({type(exc).__name__})"
    return result


@dataclass
class EnvReport:
    versions: dict[str, Any]
    tooling: dict[str, Any]
    modules: dict[str, Any]
    adapters: list[str]
    rocm_env: dict[str, str]
    issues: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.issues

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "versions": self.versions,
            "tooling": self.tooling,
            "modules": self.modules,
            "adapters": self.adapters,
            "rocm_env": self.rocm_env,
            "issues": self.issues,
            "warnings": self.warnings,
        }


def verify_environment() -> EnvReport:
    """Inspect the runtime and return structured diagnostics."""
    from adapters import list_adapters

    versions = _versions()
    tooling = _tooling()
    modules = _modules()
    env = {k: os.environ.get(k, "") for k in ("PYTORCH_HIP_ALLOC_CONF", "HSA_OVERRIDE_GFX_VERSION", "MIOPEN_LOG_LEVEL", "HIP_VISIBLE_DEVICES", "ROCM_PATH") if os.environ.get(k)}
    issues: list[str] = []
    warnings: list[str] = []

    if "torch_error" in versions:
        issues.append(f"PyTorch import failed: {versions['torch_error']}")
    else:
        if not versions.get("hip") and not versions.get("cuda_available"):
            issues.append("PyTorch has no HIP/CUDA runtime (re-run the matching setup-ai-*.sh for this hardware)")
        if not versions.get("cuda_available"):
            # Allow CPU-only diagnostics but flag it clearly.
            issues.append(
                "torch.cuda.is_available() is False (GPU not visible; on AMD check render,video groups + relogin, "
                "on Colab check Runtime > T4 GPU and re-run the matching setup-ai-*.sh)"
            )
        arch = str(versions.get("device_arch") or "")
        if versions.get("cuda_available") and versions.get("hip"):
            # gfx1103-specific wheel check only applies to the ROCm build.
            if "gfx1103" not in arch and "gfx110" not in arch:
                warnings.append(f"Device arch {arch!r} is not gfx1103/gfx110x; native gfx1103 wheels may not match")
    gfx = tooling.get("rocminfo_gfx") or []
    if tooling.get("rocminfo") and not any("gfx1103" in g for g in gfx):
        warnings.append(f"rocminfo did not report gfx1103 (reported {gfx})")
    if not tooling.get("ffmpeg") or not tooling.get("ffprobe"):
        issues.append("ffmpeg/ffprobe is required for streaming video decode/encode")
    for name, ver in modules.items():
        if isinstance(ver, str) and ver.startswith("MISSING"):
            if name in ("numpy", "PIL", "yaml", "safetensors"):
                issues.append(f"Required Python package missing: {name} ({ver})")
            elif name in ("tkinter", "av", "pytest"):
                warnings.append(f"Optional package missing: {name} ({ver})")
    if platform.system().lower() != "linux":
        warnings.append("ROCm gfx1103 support targets Linux")
    return EnvReport(
        versions=versions,
        tooling=tooling,
        modules=modules,
        adapters=list_adapters(),
        rocm_env=env,
        issues=issues,
        warnings=warnings,
    )


def select_device(preference: str | None = None) -> str:
    """Select CUDA (ROCm HIP) if available, otherwise CPU."""
    import torch

    pref = (preference or "auto").lower()
    if pref in ("cpu",):
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def is_oom(exc: BaseException) -> bool:
    msg = str(exc).lower()
    if "out of memory" in msg or "hip out of memory" in msg or "cuda out of memory" in msg:
        return True
    try:
        import torch

        if isinstance(exc, torch.cuda.OutOfMemoryError):
            return True
    except Exception:
        pass
    return False


def is_rocm_runtime_error(exc: BaseException) -> bool:
    """Runtime failures that are often recoverable only by fallback/retry.

    Includes MIOpen find/launch failures and HIP launch failures on ROCm.
    """
    msg = str(exc).lower()
    needles = (
        "hiperrorlaunchfailure",
        "hip error",
        "unspecified launch failure",
        "miopen",
        "no suitable algorithm",
        "evaluateinvokers",
        "device-side assert",
        "invalid device function",
    )
    return any(n in msg for n in needles)


def empty_cache() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def device_summary() -> dict[str, Any]:
    import torch

    info: dict[str, Any] = {"torch": torch.__version__, "hip": getattr(torch.version, "hip", None)}
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        free, total = torch.cuda.mem_get_info()
        info.update(
            {
                "available": True,
                "name": torch.cuda.get_device_name(0),
                "arch": getattr(props, "gcnArchName", None),
                "vram_free_gb": round(free / 1e9, 2),
                "vram_total_gb": round(total / 1e9, 2),
            }
        )
    else:
        info["available"] = False
    return info
