#!/usr/bin/env bash
# Mosaic Restore — template setup script cho phần cứng MỚI.
#
# Cách mở rộng sang GPU/accelerator khác (ví dụ NVIDIA L4, RTX, TPU, ...):
#   1. Copy file này ra GỐC dự án thành setup-ai-<phan-cung>.sh
#      (cùng cấp với requirements.txt / mosaic_gui.py / mosaic_cli.py).
#   2. Chỉ sửa phần [HARDWARE] bên dưới: driver/runtime + torch/torchvision build.
#   3. Giữ nguyên phần [APP]: gọi scripts/install_app.sh để cài app + requirements.txt
#      + wrapper/desktop launcher vào vị trí dùng chung.
#
# Khi người dùng tải dự án về: chỉ cần chạy đúng file setup-ai-<phan-cung>.sh
# tương ứng với máy của họ (script tự cài môi trường + requirements.txt + app).
#
# Phần KHÔNG phụ thuộc phần cứng (numpy, pillow, opencv-python-headless, av,
# safetensors, PyYAML, tqdm, pytest) luôn nằm trong requirements.txt và được
# scripts/install_app.sh cài tự động.
set -euo pipefail
umask 022

# ---------- [APP] Đường dẫn dùng chung ----------
AI_DIR="/opt/ai"
VENV="$AI_DIR/venv"
APP_DEST="/opt/mosaic-restore"

if [ "$(id -u)" -eq 0 ]; then SUDO=""; else SUDO="sudo"; fi
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# ---------- [HARDWARE] 1. Kiểm tra phần cứng ----------
# TODO: kiểm tra driver/GPU tương ứng, ví dụ:
#   command -v nvidia-smi >/dev/null || { echo "LỖI: thiếu driver NVIDIA" >&2; exit 1; }

# ---------- [HARDWARE] 2. Cài system packages cần cho runtime + app ----------
# $SUDO apt-get update
# $SUDO apt-get install -y <driver/runtime packages> ffmpeg python3-tk

# ---------- [HARDWARE] 3. Tạo venv dùng chung + cài PyTorch cho phần cứng này ----------
if [ ! -x "$VENV/bin/python" ]; then
    $SUDO mkdir -p "$AI_DIR"
    $SUDO python3 -m venv "$VENV"
fi
# TODO: thay bằng lệnh cài torch/torchvision đúng build của phần cứng, ví dụ:
# $SUDO "$VENV/bin/python" -m pip install --upgrade pip wheel
# $SUDO "$VENV/bin/python" -m pip install torch torchvision --index-url <wheel-index>

# ---------- [APP] 4. Cài Mosaic Restore + requirements.txt + launcher ----------
APP_SRC="${MOSAIC_RESTORE_SRC:-}"
if [ -z "$APP_SRC" ]; then
    for cand in "$SCRIPT_DIR" "$SCRIPT_DIR/.." "$SCRIPT_DIR/mosaic-restore"; do
        if [ -f "$cand/requirements.txt" ] && [ -f "$cand/mosaic_gui.py" ] && [ -f "$cand/scripts/install_app.sh" ]; then
            APP_SRC="$cand"
            break
        fi
    done
fi
if [ -z "$APP_SRC" ] || [ ! -f "$APP_SRC/requirements.txt" ] || [ ! -f "$APP_SRC/scripts/install_app.sh" ]; then
    echo "LỖI: không tìm thấy mã nguồn Mosaic Restore (đặt file này ở gốc dự án hoặc đặt MOSAIC_RESTORE_SRC=...)." >&2
    exit 1
fi
$SUDO env MOSAIC_RESTORE_SRC="$APP_SRC" bash "$APP_SRC/scripts/install_app.sh" \
    --dest "$APP_DEST" --venv "$VENV" --bin-dir /usr/local/bin \
    --runtime-only --desktop-users
# Bản cài chỉ chứa file vận hành; dọn file dev/setup nếu còn từ bản cũ.
$SUDO rm -rf "$APP_DEST/tests" "$APP_DEST/reports" "$APP_DEST/scripts" \
    "$APP_DEST/README.md" "$APP_DEST/requirements.txt" \
    "$APP_DEST/setup-ai-amd-debian13.sh" "$APP_DEST/setup-ai-gpu-t4-google-colab.sh"

# ---------- [HARDWARE] 5. Kiểm tra ----------
"$VENV/bin/python" - <<'PY'
import torch
print("torch:", torch.__version__, "cuda available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("device:", torch.cuda.get_device_name(0))
PY
# "$VENV/bin/python" "$APP_DEST/mosaic_cli.py" verify-env
