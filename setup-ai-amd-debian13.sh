#!/usr/bin/env bash
# Cài môi trường AI + app Mosaic Restore cho AMD ROCm / Debian 13 (gfx1103).
#   - ROCm 10.2 + PyTorch ROCm: dùng chung toàn hệ thống (/opt/rocm, /opt/ai/venv)
#   - requirements.txt (thư viện không phụ thuộc phần cứng)
#   - App Mosaic Restore cài vào /opt/mosaic-restore + wrapper + desktop launcher
#
# Chạy ngay trong thư mục dự án vừa tải về:
#   cd mosaic-restore
#   sudo bash setup-ai-amd-debian13.sh
# (hoặc: bash setup-ai-amd-debian13.sh — script tự gọi sudo khi cần)

set -euo pipefail
umask 022

# ---------- 1. Kiểm tra môi trường ----------
if [ "$(dpkg --print-architecture)" != "amd64" ]; then
    echo "LỖI: script chỉ dành cho Debian 13 amd64." >&2
    exit 1
fi
if ! grep -q '^VERSION_CODENAME=trixie' /etc/os-release; then
    echo "LỖI: script chỉ dành cho Debian 13 (trixie)." >&2
    exit 1
fi

# Lệnh root: nếu đang là root thì không cần sudo, ngược lại dùng sudo
if [ "$(id -u)" -eq 0 ]; then
    SUDO=""
else
    SUDO="sudo"
fi

# Thư mục dùng chung cho mọi user
AI_DIR="/opt/ai"
VENV="$AI_DIR/venv"

echo "==> Môi trường AI dùng chung: $VENV"
echo "==> ROCm hệ thống: /opt/rocm"

# ---------- 2. Thêm repo AMD (ROCm cho Debian 13) ----------
if ! command -v curl >/dev/null 2>&1; then
    echo "==> Cài curl..."
    $SUDO apt-get update
    $SUDO apt-get install -y ca-certificates curl
fi

echo "==> Thêm khoá GPG và repo AMD..."
$SUDO install -d -m 0755 /etc/apt/keyrings
$SUDO curl -fsSL https://stable.repo.amd.com/rocm/gpg/packages.gpg \
    -o /etc/apt/keyrings/rocm.asc
echo 'deb [arch=amd64 signed-by=/etc/apt/keyrings/rocm.asc] https://stable.repo.amd.com/rocm/core/packages/debian13 stable main' \
    | $SUDO tee /etc/apt/sources.list.d/rocm.list >/dev/null

# ---------- 3. Cài ROCm + công cụ hệ thống cần cho app (dùng chung mọi user) ----------
echo "==> Cập nhật apt và cài ROCm gfx1103 + ffmpeg + python3-tk + xvfb + tích hợp GNOME..."
$SUDO apt-get update
# GUI integration dependencies are installed here so setup-ai-amd-debian13.sh is
# self-sufficient: desktop entry validation/indexing, icon cache, AppStream
# metadata validation/cache, gio metadata trust and GNOME Software details.
$SUDO apt-get install -y amdrocm10.2-gfx1103 python3-venv ffmpeg python3-tk xvfb xauth \
    appstream desktop-file-utils gtk-update-icon-cache libglib2.0-bin hicolor-icon-theme gnome-software

# ---------- 4. Cho TẤT CẢ user thường quyền dùng GPU ----------
echo "==> Thêm tất cả user thường vào nhóm render, video..."
$SUDO getent group render >/dev/null || $SUDO groupadd render
$SUDO getent group video  >/dev/null || $SUDO groupadd video
while IFS= read -r u; do
    [ -z "$u" ] && continue
    $SUDO usermod -aG render,video "$u"
    echo "    - $u"
done < <(getent passwd | awk -F: '$3 >= 1000 && $3 < 60000 && $7 !~ /(nologin|false)$/ {print $1}')
echo "==> User mới tạo sau này: nhớ thêm vào 2 nhóm trên (hoặc cấu hình /etc/adduser.conf)."

# ---------- 5. Tạo venv DÙNG CHUNG và cài PyTorch ROCm ----------
if [ ! -x "$VENV/bin/python" ]; then
    echo "==> Tạo Python venv dùng chung tại $VENV..."
    $SUDO mkdir -p "$AI_DIR"
    $SUDO python3 -m venv "$VENV"
fi

echo "==> Cài PyTorch ROCm (pip tự kéo device gfx1103 + triton + ROCm SDK)..."
$SUDO "$VENV/bin/python" -m pip install --disable-pip-version-check --upgrade pip wheel
$SUDO "$VENV/bin/python" -m pip install --disable-pip-version-check \
    'torch[device-gfx1103]==2.15.0+rocm10.2.0' \
    'torchvision[device-gfx1103]==0.29.2+rocm10.2.0' \
    --index-url https://stable.repo.amd.com/rocm/pytorch/whl-next \
    --extra-index-url https://stable.repo.amd.com/rocm/core/whl-next \
    --extra-index-url https://pypi.org/simple

# ---------- 6. Cài app Mosaic Restore + requirements.txt (không phụ thuộc phần cứng) ----------
# Script nằm ở gốc dự án; scripts/install_app.sh chỉ copy file vận hành (GUI/CLI,
# core/, adapters/, configs/, icon, smoke artifacts tối thiểu) vào /opt/mosaic-restore,
# chạy pip install -r requirements.txt và tạo wrapper/desktop launcher. Setup scripts,
# tests, reports, scripts dev, README.md, requirements.txt KHÔNG được cài vào /opt.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
APP_SRC="${MOSAIC_RESTORE_SRC:-}"
if [ -z "$APP_SRC" ]; then
    for cand in "$SCRIPT_DIR" "$SCRIPT_DIR/mosaic-restore" "$SCRIPT_DIR/.."; do
        if [ -f "$cand/requirements.txt" ] && [ -f "$cand/mosaic_gui.py" ] && [ -f "$cand/scripts/install_app.sh" ]; then
            APP_SRC="$cand"
            break
        fi
    done
fi
if [ -z "$APP_SRC" ] || [ ! -f "$APP_SRC/scripts/install_app.sh" ]; then
    echo "LỖI: không tìm thấy mã nguồn Mosaic Restore (cần requirements.txt, mosaic_gui.py, scripts/install_app.sh)." >&2
    echo "     Hãy chạy script này ngay trong thư mục dự án mosaic-restore, hoặc đặt MOSAIC_RESTORE_SRC=/duong/dan/mosaic-restore." >&2
    exit 1
fi

echo "==> Cài Mosaic Restore từ $APP_SRC vào /opt/mosaic-restore..."
$SUDO env MOSAIC_RESTORE_SRC="$APP_SRC" bash "$APP_SRC/scripts/install_app.sh" \
    --dest /opt/mosaic-restore \
    --venv "$VENV" \
    --bin-dir /usr/local/bin \
    --runtime-only \
    --desktop-users

# Bản cài chỉ chứa file vận hành; dọn các file dev/setup nếu còn từ bản cũ.
$SUDO rm -rf /opt/mosaic-restore/tests /opt/mosaic-restore/reports \
    /opt/mosaic-restore/scripts /opt/mosaic-restore/README.md \
    /opt/mosaic-restore/requirements.txt \
    /opt/mosaic-restore/setup-ai-amd-debian13.sh \
    /opt/mosaic-restore/setup-ai-gpu-t4-google-colab.sh

# Mọi user đều đọc/chạy được; chỉ root được cài thêm gói vào venv dùng chung
$SUDO chown -R root:root "$AI_DIR"
$SUDO chmod -R a+rX "$AI_DIR"

# ---------- 7. Hoàn tất ----------
echo
echo "==> CÀI ĐẶT XONG (DÙNG CHUNG CHO MỌI USER)."
echo "==> Hãy ĐĂNG XUẤT và ĐĂNG NHẬP LẠI (để dùng được nhóm render/video)."
echo "==> Mọi user chạy Python/PyTorch bằng: $VENV/bin/python"
echo "==> App Mosaic Restore đã cài tại /opt/mosaic-restore:"
echo "    - GUI (không mở terminal): biểu tượng 'Mosaic Restore' trên Desktop / menu ứng dụng, hoặc lệnh: mosaic-restore"
echo "    - CLI: mosaic-restore-cli verify-env"
echo "    - Thư viện phụ trợ: $APP_SRC/requirements.txt (đã cài vào $VENV)"
echo "==> Tích hợp desktop/GNOME đã được installer kiểm tra tự động:"
echo "    - desktop entry: /usr/share/applications/io.github.mosaicrestore.MosaicRestore.desktop"
echo "    - AppStream metainfo: /usr/share/metainfo/io.github.mosaicrestore.MosaicRestore.metainfo.xml"
echo "    - icon theme: /usr/share/icons/hicolor/{16..256}/apps/io.github.mosaicrestore.MosaicRestore.png"
echo "    - gói local + catalog: dpkg-query -W mosaic-restore / /usr/share/swcatalog/xml/io.github.mosaicrestore.MosaicRestore.xml"
echo "    - GNOME Software đã được refresh cache; mở App Details từ menu ứng dụng sẽ thấy mô tả + icon."
echo "==> Kiểm tra:"
echo "    rocminfo | grep -m1 gfx"
echo "    amd-smi"
echo "    $VENV/bin/python -c \"import torch; print(torch.__version__, torch.version.hip, torch.cuda.is_available(), torch.cuda.get_device_name(0))\""
echo "    mosaic-restore-cli verify-env"
echo "==> Cài thêm thư viện dùng chung (cần root): sudo $VENV/bin/pip install <ten-goi>"
