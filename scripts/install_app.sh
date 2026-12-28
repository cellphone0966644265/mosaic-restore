#!/usr/bin/env bash
# Mosaic Restore — hardware-independent application installer.
#
# Called by each hardware setup script after it has installed the GPU runtime
# (ROCm/CUDA/...) and PyTorch into the shared venv.  This helper:
#   1. copies ONLY runtime files from APP_SRC to the install prefix (default
#      /opt/mosaic-restore): GUI/CLI, core/, adapters/, configs/, icon.png and
#      the minimal smoke runtime artifacts.  Setup scripts, tests, reports,
#      dev scripts, README.md and requirements.txt stay in the source tree
#      and are NOT installed; --with-dev-files copies the full tree (debug).
#   2. installs hardware-independent Python packages from requirements.txt,
#   3. writes launcher wrappers (mosaic-restore, mosaic-restore-cli),
#   4. with --desktop-users installs the app icon (hicolor 16..256), AppStream
#      metainfo + swcatalog entry, system desktop entry, a small local Debian
#      package (so GNOME Software / PackageKit resolves full app details), and
#      a Terminal=false desktop launcher for every local user.  Caches and
#      running GNOME Software metadata are refreshed automatically.
#      --no-desktop skips this (e.g. Colab).
#
# Usage:
#   sudo bash scripts/install_app.sh [--src DIR] [--dest DIR] [--venv DIR]
#                                    [--bin-dir DIR] [--desktop-users | --no-desktop]
#                                    [--skip-requirements] [--runtime-only | --with-dev-files]
set -euo pipefail
umask 022

# Run as root (re-exec through sudo when invoked by a normal user).
if [ "$(id -u)" -ne 0 ]; then
    if command -v sudo >/dev/null 2>&1; then
        exec sudo -E bash "$0" "$@"
    fi
    echo "LỖI: cần quyền root (chạy bằng sudo hoặc trong setup-ai-*.sh)." >&2
    exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
APP_SRC="${MOSAIC_RESTORE_SRC:-$(cd "$SCRIPT_DIR/.." && pwd)}"
APP_DEST="${MOSAIC_RESTORE_DEST:-/opt/mosaic-restore}"
VENV="${MOSAIC_RESTORE_VENV:-/opt/ai/venv}"
BIN_DIR="${MOSAIC_RESTORE_BIN_DIR:-/usr/local/bin}"
DESKTOP_USERS=0
SKIP_REQ=0
RUNTIME_ONLY=1
APP_ID="io.github.mosaicrestore.MosaicRestore"
DESKTOP_ID="${APP_ID}.desktop"
METAINFO_ID="${APP_ID}.metainfo.xml"
ICON_NAME="$APP_ID"
PKG_NAME="mosaic-restore"
APP_VERSION="${MOSAIC_RESTORE_VERSION:-1.0.0}"

usage() {
    sed -n '2,25p' "$0" | sed 's/^# \{0,1\}//'
}

while [ $# -gt 0 ]; do
    case "$1" in
        --src) APP_SRC="$2"; shift 2 ;;
        --dest) APP_DEST="$2"; shift 2 ;;
        --venv) VENV="$2"; shift 2 ;;
        --bin-dir) BIN_DIR="$2"; shift 2 ;;
        --desktop-users) DESKTOP_USERS=1; shift ;;
        --no-desktop) DESKTOP_USERS=0; shift ;;
        --skip-requirements) SKIP_REQ=1; shift ;;
        --runtime-only) RUNTIME_ONLY=1; shift ;;
        --with-dev-files) RUNTIME_ONLY=0; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "LỖI: tham số không hợp lệ: $1" >&2; usage >&2; exit 2 ;;
    esac
done

if [ ! -d "$APP_SRC" ]; then
    echo "LỖI: không tìm thấy thư mục mã nguồn: $APP_SRC" >&2
    exit 1
fi
APP_SRC="$(cd "$APP_SRC" && pwd)"
for f in mosaic_gui.py mosaic_cli.py requirements.txt assets/icon.png \
         "assets/$METAINFO_ID" scripts/install_app.sh; do
    if [ ! -f "$APP_SRC/$f" ]; then
        echo "LỖI: mã nguồn Mosaic Restore thiếu file: $APP_SRC/$f" >&2
        exit 1
    fi
done
if [ ! -x "$VENV/bin/python" ]; then
    echo "LỖI: không thấy Python venv tại $VENV/bin/python (hãy chạy setup môi trường phần cứng trước)." >&2
    exit 1
fi

# ---------------------------------------------------------------------------
# 1. Copy the application into the install prefix.
# ---------------------------------------------------------------------------
copy_runtime_tree() {
    local src="$1" dst="$2" d ck
    install -d -m 0755 \
        "$dst/core" "$dst/adapters" "$dst/configs" "$dst/assets" \
        "$dst/artifacts/smoke/checkpoints" "$dst/artifacts/smoke/dataset" \
        "$dst/artifacts/smoke/preview"
    cp "$src/mosaic_gui.py" "$src/mosaic_cli.py" "$dst/"
    cp "$src"/core/*.py "$dst/core/"
    cp "$src"/adapters/*.py "$dst/adapters/"
    cp "$src"/configs/*.yaml "$dst/configs/"
    cp "$src/assets/icon.png" "$dst/assets/"
    if [ -f "$src/artifacts/smoke/input_test.mp4" ]; then
        cp "$src/artifacts/smoke/input_test.mp4" "$dst/artifacts/smoke/"
    fi
    for ck in best.pt last.pt; do
        if [ -f "$src/artifacts/smoke/checkpoints/$ck" ]; then
            cp "$src/artifacts/smoke/checkpoints/$ck" "$dst/artifacts/smoke/checkpoints/"
        fi
    done
    if [ -f "$src/artifacts/smoke/dataset/dataset.json" ]; then
        cp "$src/artifacts/smoke/dataset/dataset.json" "$dst/artifacts/smoke/dataset/"
        for d in "$src"/artifacts/smoke/dataset/sample_*; do
            [ -d "$d" ] && cp -a "$d" "$dst/artifacts/smoke/dataset/"
        done
    fi
    if [ -f "$src/artifacts/smoke/preview/final_panels.png" ]; then
        cp "$src/artifacts/smoke/preview/final_panels.png" "$dst/artifacts/smoke/preview/"
    fi
}

mkdir -p "$(dirname "$APP_DEST")"
SRC_REAL="$(readlink -f "$APP_SRC")"
DEST_REAL="$(readlink -f "$APP_DEST" 2>/dev/null || true)"

if [ "$SRC_REAL" = "$DEST_REAL" ]; then
    echo "==> Mã nguồn trùng vị trí cài đặt ($APP_DEST) — bỏ qua bước copy."
else
    if [ -e "$APP_DEST" ] && [ -n "$(ls -A "$APP_DEST" 2>/dev/null || true)" ] && [ ! -f "$APP_DEST/.mosaic-restore-install" ]; then
        echo "LỖI: $APP_DEST đã tồn tại và không phải bản cài Mosaic Restore. Dùng --dest khác hoặc xoá thủ công." >&2
        exit 1
    fi
    STAGE="$(mktemp -d "$(dirname "$APP_DEST")/.mosaic-restore-stage.XXXXXX")"
    trap 'rm -rf "$STAGE"' EXIT
    echo "==> Copy Mosaic Restore: $APP_SRC → $APP_DEST"
    if [ "$RUNTIME_ONLY" -eq 1 ]; then
        echo "    (runtime-only: bỏ qua setup scripts, tests, reports, scripts dev, README, requirements)"
        copy_runtime_tree "$APP_SRC" "$STAGE"
    else
        tar -C "$APP_SRC" \
            --exclude='./.git' \
            --exclude='__pycache__' \
            --exclude='.pytest_cache' \
            --exclude='*.pyc' \
            --exclude='./artifacts/logs' \
            -cf - . | tar -C "$STAGE" -xf -
    fi
    touch "$STAGE/.mosaic-restore-install"
    chmod 0755 "$STAGE"
    # Keep runtime data (datasets/checkpoints/logs) across reinstalls: move the
    # old install aside first, then overlay its artifacts/ onto the new copy.
    OLD_INSTALL=""
    if [ -e "$APP_DEST" ]; then
        OLD_INSTALL="$(mktemp -d "$(dirname "$APP_DEST")/.mosaic-restore-old.XXXXXX")"
        mv "$APP_DEST" "$OLD_INSTALL/app"
    fi
    mv "$STAGE" "$APP_DEST"
    trap - EXIT
    if [ -n "$OLD_INSTALL" ]; then
        old_art="$OLD_INSTALL/app/artifacts"
        if [ -d "$old_art" ]; then
            # Preserve only runtime/user data; obsolete sample/dev files from
            # older installs are dropped, and runtime-only stays clean.
            for rel in logs smoke/datasets smoke/checkpoints; do
                if [ -d "$old_art/$rel" ]; then
                    mkdir -p "$APP_DEST/artifacts/$rel"
                    cp -a "$old_art/$rel/." "$APP_DEST/artifacts/$rel/"
                fi
            done
            if [ -d "$old_art/smoke/preview" ]; then
                mkdir -p "$APP_DEST/artifacts/smoke/preview"
                for f in "$old_art/smoke/preview"/*; do
                    [ -e "$f" ] || continue
                    base="$(basename "$f")"
                    case "$base" in
                        synthetic_*|final_mask.png|final_patch.png|final_seam_diff.png) continue ;;
                    esac
                    cp -a "$f" "$APP_DEST/artifacts/smoke/preview/$base"
                done
            fi
            if [ -d "$old_art/smoke" ]; then
                for f in "$old_art/smoke"/*; do
                    [ -f "$f" ] || continue
                    base="$(basename "$f")"
                    case "$base" in
                        output_restored.mp4|synthetic_masks.json) continue ;;
                    esac
                    cp -a "$f" "$APP_DEST/artifacts/smoke/$base"
                done
            fi
        fi
        rm -rf "$OLD_INSTALL"
    fi
fi
APP_DEST="$(cd "$APP_DEST" && pwd)"
touch "$APP_DEST/.mosaic-restore-install"
chown -R root:root "$APP_DEST"
chmod -R a+rX "$APP_DEST"
find "$APP_DEST" -type d -name '__pycache__' -prune -exec rm -rf {} + 2>/dev/null || true
# Runtime data lives under the install prefix (all default paths consistent
# under /opt/mosaic-restore).  App code stays root-owned read-only; runtime
# data dirs are writable so default checkpoints/logs stay in system path.
mkdir -p "$APP_DEST/artifacts/logs" \
         "$APP_DEST/artifacts/smoke/datasets" \
         "$APP_DEST/artifacts/smoke/checkpoints" \
         "$APP_DEST/artifacts/smoke/ram_datasets"
chmod 0777 "$APP_DEST/artifacts" "$APP_DEST/artifacts/logs" \
            "$APP_DEST/artifacts/smoke" "$APP_DEST/artifacts/smoke/datasets" \
            "$APP_DEST/artifacts/smoke/checkpoints" "$APP_DEST/artifacts/smoke/ram_datasets"

# ---------------------------------------------------------------------------
# 2. Hardware-independent Python requirements.
# ---------------------------------------------------------------------------
if [ "$SKIP_REQ" -eq 0 ]; then
    echo "==> Cài requirements.txt (thư viện phụ trợ không phụ thuộc phần cứng)..."
    "$VENV/bin/python" -m pip install --disable-pip-version-check --root-user-action=ignore \
        -r "$APP_SRC/requirements.txt"
else
    echo "==> Bỏ qua requirements.txt (--skip-requirements)."
fi

# ---------------------------------------------------------------------------
# 3. Command-line wrappers.
# ---------------------------------------------------------------------------
mkdir -p "$BIN_DIR"
GUI_WRAPPER="$BIN_DIR/mosaic-restore"
CLI_WRAPPER="$BIN_DIR/mosaic-restore-cli"
cat > "$GUI_WRAPPER" <<EOF
#!/usr/bin/env bash
# Mosaic Restore GUI launcher (installed by scripts/install_app.sh)
exec "$VENV/bin/python" "$APP_DEST/mosaic_gui.py" "\$@"
EOF
cat > "$CLI_WRAPPER" <<EOF
#!/usr/bin/env bash
# Mosaic Restore CLI launcher (installed by scripts/install_app.sh)
exec "$VENV/bin/python" "$APP_DEST/mosaic_cli.py" "\$@"
EOF
chmod 0755 "$GUI_WRAPPER" "$CLI_WRAPPER"
echo "==> Wrappers: $GUI_WRAPPER, $CLI_WRAPPER"

# ---------------------------------------------------------------------------
# 4. Desktop entry (Terminal=false → never opens a terminal window).
#    StartupWMClass matches Tk's canonicalized WM_CLASS ("Mosaicrestore"):
#    Tk lowercases every character except the first letter of the class.
# ---------------------------------------------------------------------------
# Installer metadata is used only during installation; keep it in a temp dir
# so the installed app contains runtime files only.
META_TMP="$(mktemp -d "${TMPDIR:-/tmp}/mosaic-restore-meta.XXXXXX")"
trap 'rm -rf "$META_TMP"' EXIT
DESKTOP_FILE="$META_TMP/$DESKTOP_ID"
cat > "$DESKTOP_FILE" <<EOF
[Desktop Entry]
Version=1.0
Type=Application
Name=Mosaic Restore
GenericName=Spherical Video Restoration Studio
Comment=Spherical-first mosaic restoration for VR180/360 equirectangular video
Exec=$GUI_WRAPPER
TryExec=$GUI_WRAPPER
Icon=$ICON_NAME
Path=$APP_DEST
Terminal=false
StartupNotify=true
StartupWMClass=Mosaicrestore
Categories=AudioVideo;Video;
Keywords=mosaic;restore;restoration;video;spherical;vr180;360;rocm;cuda;
EOF
chmod 0644 "$DESKTOP_FILE"
if command -v desktop-file-validate >/dev/null 2>&1; then
    desktop-file-validate "$DESKTOP_FILE" || echo "CẢNH BÁO: desktop-file-validate phát hiện lỗi trong $DESKTOP_FILE" >&2
fi

refresh_metadata_caches() {
    if command -v gtk-update-icon-cache >/dev/null 2>&1; then
        gtk-update-icon-cache -q -t -f /usr/share/icons/hicolor >/dev/null 2>&1 || true
    fi
    if command -v update-desktop-database >/dev/null 2>&1; then
        update-desktop-database -q /usr/share/applications >/dev/null 2>&1 || true
    fi
    if command -v appstreamcli >/dev/null 2>&1; then
        if command -v timeout >/dev/null 2>&1; then
            timeout 90 appstreamcli refresh-cache --force >/dev/null 2>&1 || true
        else
            appstreamcli refresh-cache --force >/dev/null 2>&1 || true
        fi
    fi
}

install_local_deb_package() {
    local swcat="$1"
    if ! command -v dpkg-deb >/dev/null 2>&1 || ! command -v dpkg >/dev/null 2>&1; then
        echo "    CẢNH BÁO: thiếu dpkg-deb/dpkg — bỏ qua gói local (GNOME Software details cần gói này)." >&2
        return 0
    fi
    local stage deb installed_size f sz src
    stage="$(mktemp -d "${TMPDIR:-/tmp}/mosaic-restore-pkg.XXXXXX")"
    deb="${stage}.deb"
    for f in "$GUI_WRAPPER" "$CLI_WRAPPER" \
             "/usr/share/applications/$DESKTOP_ID" \
             "/usr/share/metainfo/$METAINFO_ID" "$swcat" \
             "/usr/share/pixmaps/$ICON_NAME.png"; do
        install -Dm0644 "$f" "$stage$f"
    done
    chmod 0755 "$stage$GUI_WRAPPER" "$stage$CLI_WRAPPER"
    for sz in 16 24 32 48 64 128 256; do
        src="/usr/share/icons/hicolor/${sz}x${sz}/apps/$ICON_NAME.png"
        [ -f "$src" ] && install -Dm0644 "$src" "$stage$src"
    done
    mkdir -p "$stage/DEBIAN" "$stage/usr/share/doc/$PKG_NAME"
    cat > "$stage/usr/share/doc/$PKG_NAME/copyright" <<EOF
Format: https://www.debian.org/doc/packaging-manuals/copyright-format/1.0/
Upstream-Name: $PKG_NAME
Copyright: 2026 Mosaic Restore
License: MIT
EOF
    installed_size="$(du -sk "$stage/usr" | cut -f1)"
    cat > "$stage/DEBIAN/control" <<EOF
Package: $PKG_NAME
Version: $APP_VERSION
Section: video
Priority: optional
Architecture: all
Maintainer: Mosaic Restore <noreply@localhost>
Installed-Size: $installed_size
Description: Spherical-first mosaic restoration studio
 Spherical-first restoration studio for VR180/360 equirectangular video.
EOF
    if ! dpkg-deb --build "$stage" "$deb" >/dev/null 2>&1; then
        echo "    CẢNH BÁO: không tạo được gói local $PKG_NAME — vẫn tiếp tục cài trực tiếp." >&2
        rm -rf "$stage" "$deb"
        return 0
    fi
    if dpkg -i "$deb" >/dev/null 2>&1; then
        echo "    - package: $PKG_NAME ($APP_VERSION, local) — PackageKit/GNOME Software details"
    else
        echo "    CẢNH BÁO: dpkg -i $PKG_NAME thất bại; GNOME Software có thể không hiện chi tiết." >&2
        dpkg -i "$deb" >/dev/null 2>&1 || true
    fi
    rm -rf "$stage" "$deb"
}

install_system_desktop_integration() {
    echo "==> Cài icon, desktop entry, AppStream metainfo và gói local cho GNOME..."
    install -d -m 0755 /usr/share/applications /usr/share/metainfo /usr/share/swcatalog/xml
    install -m 0644 "$DESKTOP_FILE" "/usr/share/applications/$DESKTOP_ID"
    install -m 0644 "$APP_SRC/assets/$METAINFO_ID" "/usr/share/metainfo/$METAINFO_ID"

    # GNOME Software resolves app details through PackageKit using the
    # component's package name.  A swcatalog XML with an explicit origin
    # matching the package name makes the unique-id
    # system/package/mosaic-restore/io.github.mosaicrestore.MosaicRestore.desktop
    # resolvable, while the local Debian package below gives PackageKit a real
    # installed package to adopt (without it details fail with
    # "Unable to Show App Details").
    local swcat="/usr/share/swcatalog/xml/$APP_ID.xml"
    {
        echo '<?xml version="1.0" encoding="utf-8"?>'
        echo "<components version=\"1.0\" origin=\"$PKG_NAME\">"
        sed '/^<?xml/d' "$APP_SRC/assets/$METAINFO_ID"
        echo "</components>"
    } > "$swcat"
    chmod 0644 "$swcat"

    local icon_src="$APP_DEST/assets/icon.png"
    if "$VENV/bin/python" - "$icon_src" "$ICON_NAME" <<'PY'
import sys
from pathlib import Path
from PIL import Image

src, name = sys.argv[1], sys.argv[2]
im = Image.open(src).convert("RGBA")
root = Path("/usr/share/icons/hicolor")
for size in (16, 24, 32, 48, 64, 128, 256):
    d = root / f"{size}x{size}" / "apps"
    d.mkdir(parents=True, exist_ok=True)
    im.resize((size, size), Image.LANCZOS).save(d / f"{name}.png")
PY
    then
        :
    else
        echo "    CẢNH BÁO: không resize được icon bằng Pillow, dùng fallback copy..." >&2
        for spec in "16:icon-32.png" "32:icon-32.png" "64:icon-64.png" "128:icon.png" "256:icon.png"; do
            sz="${spec%%:*}"; srcf="${spec#*:}"
            [ -f "$APP_SRC/assets/$srcf" ] || srcf="icon.png"
            install -Dm0644 "$APP_SRC/assets/$srcf" "/usr/share/icons/hicolor/${sz}x${sz}/apps/$ICON_NAME.png"
        done
    fi
    install -Dm0644 "$APP_DEST/assets/icon.png" "/usr/share/pixmaps/$ICON_NAME.png"

    install_local_deb_package "$swcat"
    refresh_metadata_caches

    # Validate what GNOME Shell / GNOME Software / desktop context menus read.
    if command -v desktop-file-validate >/dev/null 2>&1; then
        if ! desktop-file-validate "/usr/share/applications/$DESKTOP_ID" >/dev/null 2>&1; then
            echo "    CẢNH BÁO: desktop-file-validate báo lỗi cho $DESKTOP_ID." >&2
        fi
    fi
    if command -v appstreamcli >/dev/null 2>&1; then
        if ! appstreamcli get "$DESKTOP_ID" >/dev/null 2>&1; then
            echo "    CẢNH BÁO: appstreamcli chưa thấy $DESKTOP_ID trong cache; thử 'appstreamcli refresh-cache --force'." >&2
        fi
    fi
    if command -v dpkg-query >/dev/null 2>&1; then
        if [ "$(dpkg-query -W -f='${Status}' "$PKG_NAME" 2>/dev/null || true)" != "install ok installed" ]; then
            echo "    CẢNH BÁO: gói local $PKG_NAME chưa được cài (GNOME Software details cần gói này)." >&2
        fi
    fi
    echo "    - desktop: /usr/share/applications/$DESKTOP_ID"
    echo "    - metainfo: /usr/share/metainfo/$METAINFO_ID"
    echo "    - swcatalog: $swcat"
    echo "    - icon: /usr/share/icons/hicolor/{16..256}/apps/$ICON_NAME.png"
}

make_runtime_writable() {
    local user="$1" group="$2" runtime="$APP_DEST/artifacts"
    [ -d "$runtime" ] || return 0
    # Only runtime data is writable; code/configs stay root:root read-only.
    chown -R "$user:$group" "$runtime"
    chmod -R u+rwX,g+rwX,o+rwX "$runtime"
}

install_desktop_for_user() {
    local user="$1" home group apps desktop
    home="$(getent passwd "$user" | cut -d: -f6 || true)"
    [ -n "$home" ] && [ -d "$home" ] || return 0
    group="$(id -gn "$user")"
    make_runtime_writable "$user" "$group"
    apps="$home/.local/share/applications"
    desktop="$home/Desktop"
    mkdir -p "$apps" "$desktop"
    # Remove the old local filename so GNOME Shell/Software sees one app ID.
    rm -f "$apps/mosaic-restore.desktop" "$desktop/$DESKTOP_ID"
    install -m 0755 -o "$user" -g "$group" "$DESKTOP_FILE" "$apps/$DESKTOP_ID"
    install -m 0755 -o "$user" -g "$group" "$DESKTOP_FILE" "$desktop/mosaic-restore.desktop"
    chown "$user:$group" "$apps" "$desktop"
    if command -v update-desktop-database >/dev/null 2>&1; then
        runuser -u "$user" -- env HOME="$home" update-desktop-database -q "$apps" >/dev/null 2>&1 || true
    fi
    # Drop stale per-user GNOME Software AppStream caches and ask the running
    # background service to quit so the next open reloads our fresh metadata.
    if [ -d "$home/.cache/gnome-software/appstream" ]; then
        rm -rf "$home/.cache/gnome-software/appstream" 2>/dev/null || true
    fi
    local uid runtime
    uid="$(id -u "$user")"
    runtime="/run/user/$uid"
    if [ -S "$runtime/bus" ] && command -v runuser >/dev/null 2>&1; then
        if command -v gnome-software >/dev/null 2>&1; then
            runuser -u "$user" -- env HOME="$home" XDG_RUNTIME_DIR="$runtime" \
                DBUS_SESSION_BUS_ADDRESS="unix:path=$runtime/bus" \
                gnome-software --quit >/dev/null 2>&1 || true
        fi
    fi
    if command -v runuser >/dev/null 2>&1 && command -v gio >/dev/null 2>&1; then
        local target
        for target in "$desktop/mosaic-restore.desktop" "$apps/$DESKTOP_ID"; do
            if command -v dbus-run-session >/dev/null 2>&1; then
                runuser -u "$user" -- env HOME="$home" dbus-run-session -- \
                    gio set "$target" metadata::trusted true >/dev/null 2>&1 || true
            else
                runuser -u "$user" -- env HOME="$home" \
                    gio set "$target" metadata::trusted true >/dev/null 2>&1 || true
            fi
        done
    fi
    echo "    - desktop launcher cho $user: $desktop/mosaic-restore.desktop (+ $apps/$DESKTOP_ID)"
}

if [ "$DESKTOP_USERS" -eq 1 ]; then
    install_system_desktop_integration
    echo "==> Cài desktop launcher (Terminal=false) cho người dùng cục bộ..."
    while IFS=: read -r uname _ uid _ _ home shell; do
        [ "$uid" -ge 1000 ] && [ "$uid" -lt 60000 ] || continue
        case "$shell" in *nologin*|*false) continue ;; esac
        [ -d "$home" ] || continue
        install_desktop_for_user "$uname"
    done < <(getent passwd)
else
    echo "==> Bỏ qua desktop integration (không có --desktop-users)."
fi

# ---------------------------------------------------------------------------
# 5. Summary
# ---------------------------------------------------------------------------
echo
echo "==> CÀI APP XONG."
echo "    App      : $APP_DEST"
echo "    GUI      : $GUI_WRAPPER"
echo "    CLI      : $CLI_WRAPPER"
echo "    Req      : $APP_SRC/requirements.txt"
echo "    Data     : $APP_DEST/artifacts (logs/datasets/checkpoints)"
if [ "$DESKTOP_USERS" -eq 1 ]; then
    echo "    App ID   : $APP_ID"
fi
echo "    Ví dụ CLI: $CLI_WRAPPER verify-env"
