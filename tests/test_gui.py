"""GUI / launcher / packaging regression tests."""
from __future__ import annotations

import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
SETUP_DIR = ROOT


def _desktop_entries(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.lstrip().startswith("#") or line.startswith("["):
            continue
        if "=" in line:
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def test_gui_never_spawns_terminal_or_external_log_opener() -> None:
    src = (ROOT / "mosaic_gui.py").read_text(encoding="utf-8")
    assert "xdg-open" not in src
    assert "import subprocess" not in src
    assert "from subprocess" not in src
    assert "class LogViewer" in src
    assert 'className="MosaicRestore"' in src
    assert "--self-test" in src
    # Train tab takes a video input and auto-extracts frames for training.
    assert "train_video_var" in src
    assert "extract_video_to_dataset" in src
    assert "Input video" in src
    assert "Extract FPS / Max" in src
    # Distinct GUI controls for synthetic mosaic region count and inference ROI cap.
    assert "Mosaic regions" in src
    assert "train_min_regions_var" in src and "train_max_regions_var" in src
    assert '"generator.min_regions": min_regions' in src
    assert '"generator.max_regions": max_regions' in src
    assert "infer_regions_var" in src
    assert '"max_regions": max_regions' in src
    # Train logging must go to the user-writable GUI log dir, never into the
    # root-owned installed app directory (artifacts/logs).
    assert '"train.log_file": str(self.log_dir / "train.log")' in src


def test_gui_extract_fps_defaults_to_source_and_parses() -> None:
    import mosaic_gui

    assert mosaic_gui.parse_extract_fps("") is None
    assert mosaic_gui.parse_extract_fps("source") is None
    assert mosaic_gui.parse_extract_fps("gốc") is None
    assert mosaic_gui.parse_extract_fps("8") == 8.0
    assert mosaic_gui.parse_extract_fps("59.94") == pytest.approx(59.94)
    for bad in ("0", "-2", "nan", "abc"):
        with pytest.raises(ValueError):
            mosaic_gui.parse_extract_fps(bad)
    src = (ROOT / "mosaic_gui.py").read_text(encoding="utf-8")
    assert 'self.train_extract_fps_var = tk.StringVar(value="source")' in src
    assert "extract_fps=extract_fps," in src
    assert "extract_fps or 8.0" not in src


def test_gui_steps_parse() -> None:
    import mosaic_gui

    assert mosaic_gui.parse_steps_per_epoch("") == 0
    assert mosaic_gui.parse_steps_per_epoch("all") == 0
    assert mosaic_gui.parse_steps_per_epoch("0") == 0
    assert mosaic_gui.parse_steps_per_epoch("auto") == 0
    assert mosaic_gui.parse_steps_per_epoch("2") == 2
    assert mosaic_gui.parse_steps_per_epoch("3") == 3
    with pytest.raises(ValueError):
        mosaic_gui.parse_steps_per_epoch("abc")


def test_desktop_launcher_is_terminal_free_and_valid() -> None:
    path = ROOT / "assets" / "mosaic-restore.desktop"
    entries = _desktop_entries(path)
    assert entries["Type"] == "Application"
    assert entries["Terminal"] == "false"
    # Tk canonicalizes className="MosaicRestore" to WM_CLASS res_class
    # "Mosaicrestore"; StartupWMClass must match it for the GNOME dock icon.
    assert entries["StartupWMClass"] == "Mosaicrestore"
    assert entries["Exec"] == "/usr/local/bin/mosaic-restore"
    assert entries["TryExec"] == "/usr/local/bin/mosaic-restore"
    assert entries["Path"] == "/opt/mosaic-restore"
    assert entries["Icon"] == "io.github.mosaicrestore.MosaicRestore"
    if shutil.which("desktop-file-validate"):
        res = subprocess.run(["desktop-file-validate", str(path)], capture_output=True, text=True)
        assert res.returncode == 0, res.stdout + res.stderr
        assert res.stderr.strip() == ""


def test_appstream_metainfo_matches_desktop_id_and_icon() -> None:
    app_id = "io.github.mosaicrestore.MosaicRestore"
    meta = ROOT / "assets" / f"{app_id}.metainfo.xml"
    assert meta.is_file()
    text = meta.read_text(encoding="utf-8")
    # AppStream desktop component id must match the installed .desktop basename.
    assert f"<id>{app_id}.desktop</id>" in text
    assert "<pkgname>mosaic-restore</pkgname>" in text
    assert f"<launchable type=\"desktop-id\">{app_id}.desktop</launchable>" in text
    assert "<name>Mosaic Restore</name>" in text
    assert "<summary>" in text and "<description>" in text
    assert "<developer" in text and "<releases>" in text
    desktop = _desktop_entries(ROOT / "assets" / "mosaic-restore.desktop")
    assert desktop["Icon"] == app_id
    if shutil.which("appstreamcli"):
        res = subprocess.run(
            ["appstreamcli", "validate", "--no-net", str(meta)],
            capture_output=True, text=True, timeout=60,
        )
        combined = res.stdout + res.stderr
        # No validation errors; an optional homepage warning is acceptable for
        # a locally installed project.
        assert "\nE:" not in combined and not combined.startswith("E:"), combined
        assert "Validation failed: errors" not in combined, combined


def test_requirements_are_hardware_independent() -> None:
    lines = [
        ln.strip() for ln in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.lstrip().startswith("#")
    ]
    names = {re.split(r"[<>=!~\[ ]", ln, maxsplit=1)[0].lower() for ln in lines}
    assert {"numpy", "pillow", "opencv-python-headless", "av", "safetensors", "pyyaml", "tqdm", "pytest"} <= names
    # Hardware-specific runtime must come from setup-ai-*.sh, never from requirements.txt.
    assert "torch" not in names
    assert "torchvision" not in names


def test_install_helper_installs_app_requirements_and_launchers() -> None:
    helper = ROOT / "scripts" / "install_app.sh"
    res = subprocess.run(["bash", "-n", str(helper)], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    text = helper.read_text(encoding="utf-8")
    for needle in (
        "requirements.txt", "pip install", "mosaic-restore", "mosaic-restore-cli",
        "Terminal=false", "StartupWMClass=Mosaicrestore", "--desktop-users", "--venv", "--dest",
        "io.github.mosaicrestore.MosaicRestore", "metainfo.xml", "/usr/share/applications",
        "/usr/share/metainfo", "/usr/share/icons/hicolor", "gtk-update-icon-cache",
        "update-desktop-database", "appstreamcli refresh-cache",
        "/usr/share/swcatalog/xml", "origin=\\\"$PKG_NAME\\\"", "dpkg-deb", "dpkg -i",
        "gnome-software --quit", "gnome-software/appstream",
        "artifacts/logs", "artifacts/smoke/datasets", "artifacts/smoke/checkpoints",
        "make_runtime_writable", "chown -R \"$user:$group\" \"$runtime\"",
        "OLD_INSTALL", "cp -a \"$old_art/$rel/.\"",
        "RUNTIME_ONLY=1", "--runtime-only", "--with-dev-files", "copy_runtime_tree",
        "$APP_SRC/requirements.txt", "META_TMP",
    ):
        assert needle in text, needle
    # Runtime-only staging must not carry dev/setup files into the install prefix.
    assert "setup scripts, tests, reports, scripts dev, README, requirements" in text
    # Retired installer-only metadata stays in a temp dir; sample map is pruned.
    assert 'DESKTOP_FILE="$META_TMP/$DESKTOP_ID"' in text
    assert "sample_*" in text


@pytest.mark.parametrize("name", ["setup-ai-amd-debian13.sh", "setup-ai-gpu-t4-google-colab.sh"])
def test_environment_setup_scripts_call_app_installer(name: str) -> None:
    # Hardware setup scripts live in the project root so a downloaded project only
    # needs running the matching script (env + requirements.txt + app + launchers).
    script = SETUP_DIR / name
    assert script.is_file(), f"setup script must be shipped in project root: {script}"
    assert os.access(script, os.X_OK), f"setup script must be executable: {script}"
    syntax = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True)
    assert syntax.returncode == 0, syntax.stderr
    text = script.read_text(encoding="utf-8")
    assert "install_app.sh" in text
    assert "requirements.txt" in text
    assert "--dest" in text and "--venv" in text
    assert "--runtime-only" in text
    assert "rm -rf" in text
    assert "/home/nam/Documents" not in text
    if "colab" in name:
        assert "--no-desktop" in text
    else:
        assert "--desktop-users" in text
        # The setup script itself installs all GUI/GNOME integration dependencies.
        for dep in (
            "appstream", "desktop-file-utils", "gtk-update-icon-cache",
            "libglib2.0-bin", "hicolor-icon-theme", "gnome-software",
        ):
            assert dep in text, dep


def test_readme_and_requirements_reference_in_project_setup_scripts() -> None:
    for rel in ("README.md", "requirements.txt", "core/env.py", "scripts/setup-ai-template.sh"):
        text = (ROOT / rel).read_text(encoding="utf-8")
        assert "/home/nam/Documents/setup-ai-" not in text, rel
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "setup-ai-amd-debian13.sh" in readme
    assert "setup-ai-gpu-t4-google-colab.sh" in readme


@pytest.mark.skipif(shutil.which("xvfb-run") is None, reason="xvfb-run is required for headless GUI test")
def test_gui_self_test_and_snapshots_headless(tmp_path: Path) -> None:
    env = os.environ.copy()
    env.pop("DISPLAY", None)
    cmd = [
        "xvfb-run", "-a", "-s", "-screen 0 1366x768x24",
        sys.executable, str(ROOT / "mosaic_gui.py"),
        "--self-test-snapshots", str(tmp_path),
    ]
    res = subprocess.run(cmd, cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=300)
    assert res.returncode == 0, (res.stdout + res.stderr)[-3000:]
    assert "GUI_SELF_TEST_OK" in res.stdout
    assert "GUI_SNAPSHOTS_OK" in res.stdout
    from PIL import Image

    for name in ("infer", "train", "inspect"):
        snap = tmp_path / f"{name}.png"
        assert snap.is_file(), name
        with Image.open(snap) as im:
            assert 1100 <= im.width <= 1366
            assert 600 <= im.height <= 768


@pytest.mark.skipif(shutil.which("xvfb-run") is None, reason="xvfb-run is required for headless GUI test")
def test_gui_hidpi_effective_font_scale_keeps_header_unclipped() -> None:
    """Reproduce Xft.dpi=192 + Tk 96dpi mismatch: fonts render 2x while geometry
    must scale to match, and header/status pill must grow with the real font
    metrics instead of using fixed pixel heights."""
    env = os.environ.copy()
    env.pop("DISPLAY", None)
    script = r'''
import time
import tkinter as tk
import tkinter.font as tkfont
import mosaic_gui as g

orig_font = g.font
def big_font(size, weight="normal", family=g.UI_FONT):
    return orig_font(size * 2, weight, family)
g.font = big_font
for name in list(vars(g)):
    if name.startswith("F_") and isinstance(getattr(g, name), tuple):
        family, size, weight = getattr(g, name)
        setattr(g, name, (family, size * 2, weight))

OrigFont = tkfont.Font
class BigFont(OrigFont):
    def __init__(self, *a, **k):
        if "size" in k and isinstance(k["size"], int):
            k["size"] *= 2
        elif len(a) >= 3 and isinstance(a[2], int):
            a = (a[0], a[1], a[2] * 2) + a[3:]
        super().__init__(*a, **k)
tkfont.Font = BigFont

root = tk.Tk(className="MosaicRestore")
app = g.MosaicRestoreGUI(root)
for _ in range(5):
    root.update_idletasks()
    root.update()
    time.sleep(0.02)

assert g.UI_SCALE == 2.0, g.UI_SCALE
assert root.winfo_width() <= root.winfo_screenwidth()
assert root.winfo_height() <= root.winfo_screenheight()
pill = app.status_pill
bbox = pill.bbox("all")
assert bbox is not None
assert bbox[1] >= 0 and bbox[3] <= pill.winfo_height(), (bbox, pill.winfo_height())
assert pill.winfo_height() >= pill._font.metrics("linespace")
header = pill.master
assert header.winfo_height() >= g.S(36) + 2 * g.S(8), (header.winfo_height(), g.S(36))
# Text inside the pill must fit horizontally as well.
assert bbox[2] <= pill.winfo_width()
root.destroy()
print("HIDPI_OK")
'''
    cmd = [
        "xvfb-run", "-a", "-s", "-screen 0 3072x1920x24",
        sys.executable, "-c", script,
    ]
    res = subprocess.run(cmd, cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=180)
    assert res.returncode == 0, (res.stdout + res.stderr)[-3000:]
    assert "HIDPI_OK" in res.stdout
