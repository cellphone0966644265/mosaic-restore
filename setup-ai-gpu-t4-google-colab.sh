#!/usr/bin/env bash
# Setup môi trường AI + app Mosaic Restore cho Google Colab GPU Tesla T4.
#   - PyTorch CUDA 12.6: dùng chung toàn hệ thống (/opt/ai/venv)
#   - requirements.txt (thư viện không phụ thuộc phần cứng)
#   - App Mosaic Restore cài vào /content/mosaic-restore + wrapper lệnh
# Tương đương setup-ai-amd-debian13.sh trên Debian 13 (khác phần GPU: CUDA thay vì ROCm).
#
# CÁCH DÙNG TRÊN COLAB:
#   1. Upload cả thư mục dự án mosaic-restore vào /content (hoặc git clone)
#   2. Chạy trong cell Colab:   !bash /content/mosaic-restore/setup-ai-gpu-t4-google-colab.sh
#   3. Mọi user/tiến trình dùng:  !/opt/ai/venv/bin/python /content/mosaic-restore/mosaic_cli.py verify-env
#   (Mỗi lần Colab reset runtime thì chạy lại script này.)

set -euo pipefail
umask 022

# ---------- 1. Kiểm tra GPU T4 ----------
if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "LỖI: không thấy GPU NVIDIA. Trong Colab chọn Runtime > Change runtime type > T4 GPU." >&2
    exit 1
fi

GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n1)"
echo "==> GPU: $GPU_NAME"
if [[ "$GPU_NAME" != *T4* ]]; then
    echo "CẢNH BÁO: GPU không phải Tesla T4, vẫn tiếp tục cài (có thể chạy được nếu là GPU NVIDIA khác)."
fi

# ---------- 2. Thư mục AI / venv dùng chung toàn hệ thống ----------
AI_DIR="/opt/ai"
VENV="$AI_DIR/venv"
echo "==> Môi trường AI dùng chung: $VENV"
echo "==> Python: $(python3 --version)"

mkdir -p "$AI_DIR"

# Tạo symlink /content/ai -> /opt/ai để dễ dùng đường dẫn trên Colab
if [ -d /content ] && [ ! -e /content/ai ]; then
    ln -s "$AI_DIR" /content/ai
fi

# ---------- 3. Tạo Python venv ----------
if [ -x "$VENV/bin/python" ] && ! "$VENV/bin/python" -m pip --version >/dev/null 2>&1; then
    echo "==> Venv hỏng/thiếu pip, tạo lại..."
    rm -rf "$VENV"
fi
if [ ! -x "$VENV/bin/python" ]; then
    echo "==> Tạo venv tại $VENV..."
    if ! python3 -m venv "$VENV" 2>/dev/null; then
        echo "==> Thiếu module venv, thử tạo venv không kèm pip..."
        python3 -m venv --without-pip "$VENV" 2>/dev/null || {
            echo "==> Cài python3-venv bằng apt..."
            apt-get update
            apt-get install -y python3-venv || true
            python3 -m venv --without-pip "$VENV" 2>/dev/null || python3 -m venv "$VENV"
        }
    fi
fi
# Đảm bảo pip có trong venv (Colab có thể có python version mismatch với gói venv của apt)
if ! "$VENV/bin/python" -m pip --version >/dev/null 2>&1; then
    echo "==> Cài pip vào venv..."
    curl -sS https://bootstrap.pypa.io/get-pip.py -o /tmp/get-pip.py
    "$VENV/bin/python" /tmp/get-pip.py --upgrade
    rm -f /tmp/get-pip.py
fi

# ---------- 3b. Công cụ hệ thống cần cho app (ffmpeg, tkinter) ----------
if ! command -v ffmpeg >/dev/null 2>&1 || ! "$VENV/bin/python" -c "import tkinter" >/dev/null 2>&1; then
    echo "==> Cài ffmpeg / python3-tk..."
    apt-get update
    apt-get install -y ffmpeg python3-tk
fi

# ---------- 4. Cài PyTorch CUDA (T4 = kiến trúc sm_75, dùng CUDA 12.6) ----------
# Bỏ qua nếu đã cài đúng bản (chạy lại script trong cùng runtime sẽ nhanh).
if "$VENV/bin/python" -c "import torch, torchvision; assert torch.__version__ == '2.14.1+cu126'" >/dev/null 2>&1; then
    echo "==> PyTorch CUDA 12.6 đã có, bỏ qua cài đặt."
else
    echo "==> Cài PyTorch CUDA 12.6 (tự kéo các gói phụ thuộc)..."
    "$VENV/bin/python" -m pip install --upgrade pip wheel
    "$VENV/bin/python" -m pip install \
        'torch==2.14.1+cu126' \
        'torchvision==0.29.1+cu126' \
        --index-url https://download.pytorch.org/whl/cu126 \
        --extra-index-url https://pypi.org/simple
fi

# ---------- 5. Cài app Mosaic Restore + requirements.txt (không phụ thuộc phần cứng) ----------
# Script nằm ở gốc dự án; scripts/install_app.sh chỉ copy file vận hành (GUI/CLI,
# core/, adapters/, configs/, icon, smoke artifacts tối thiểu) vào /content/mosaic-restore,
# chạy pip install -r requirements.txt và tạo wrapper lệnh. Setup scripts, tests, reports,
# scripts dev, README.md, requirements.txt KHÔNG được cài vào /content/mosaic-restore.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
APP_SRC="${MOSAIC_RESTORE_SRC:-}"
if [ -z "$APP_SRC" ]; then
    for cand in "$SCRIPT_DIR" "$SCRIPT_DIR/mosaic-restore" "$SCRIPT_DIR/.." "/content/mosaic-restore" "/opt/mosaic-restore"; do
        if [ -f "$cand/requirements.txt" ] && [ -f "$cand/mosaic_gui.py" ] && [ -f "$cand/scripts/install_app.sh" ]; then
            APP_SRC="$cand"
            break
        fi
    done
fi
if [ -z "$APP_SRC" ] || [ ! -f "$APP_SRC/scripts/install_app.sh" ]; then
    echo "LỖI: không tìm thấy mã nguồn Mosaic Restore (cần requirements.txt, mosaic_gui.py, scripts/install_app.sh)." >&2
    echo "     Hãy upload cả thư mục mosaic-restore vào /content, hoặc đặt MOSAIC_RESTORE_SRC=/duong/dan/mosaic-restore." >&2
    exit 1
fi
if [ -d /content ] && [ -w /content ]; then
    APP_DEST="/content/mosaic-restore"
else
    APP_DEST="/opt/mosaic-restore"
fi

echo "==> Cài Mosaic Restore từ $APP_SRC vào $APP_DEST..."
MOSAIC_RESTORE_SRC="$APP_SRC" bash "$APP_SRC/scripts/install_app.sh" \
    --dest "$APP_DEST" \
    --venv "$VENV" \
    --bin-dir /usr/local/bin \
    --runtime-only \
    --no-desktop

# Bản cài chỉ chứa file vận hành; dọn các file dev/setup nếu còn từ bản cũ.
rm -rf "$APP_DEST/tests" "$APP_DEST/reports" "$APP_DEST/scripts" \
    "$APP_DEST/README.md" "$APP_DEST/requirements.txt" \
    "$APP_DEST/setup-ai-amd-debian13.sh" \
    "$APP_DEST/setup-ai-gpu-t4-google-colab.sh"

# Mọi user/tiến trình đều đọc/chạy được
chown -R root:root "$AI_DIR"
chmod -R a+rX "$AI_DIR"

# ---------- 6. Kiểm tra ----------
echo "==> Kiểm tra PyTorch + GPU..."
"$VENV/bin/python" - <<'PY'
import torch
print("torch     :", torch.__version__)
print("CUDA build:", torch.version.cuda)
print("CUDA sẵn sàng:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU       :", torch.cuda.get_device_name(0))
    print("Compute   :", torch.cuda.get_device_capability(0))
PY

# ---------- 7. Hoàn tất ----------
echo
echo "==> SETUP MÔI TRƯỜNG + APP XONG (DÙNG CHUNG: $VENV)."
echo "==> Mọi user/tiến trình chạy Python/PyTorch bằng: $VENV/bin/python"
echo "==> App Mosaic Restore đã cài tại: $APP_DEST"
echo "    - CLI: mosaic-restore-cli verify-env"
echo "    - Hoặc: !/opt/ai/venv/bin/python $APP_DEST/mosaic_cli.py verify-env"
echo "    - GUI (nếu runtime có màn hình ảo/X): mosaic-restore"
echo "    - Thư viện phụ trợ: $APP_SRC/requirements.txt (đã cài vào $VENV)"
echo "==> Cài thêm thư viện dùng chung (cần root): /opt/ai/venv/bin/pip install <ten-goi>"
echo "==> Lưu ý: /opt/ai và /content trên Colab là bộ nhớ tạm của runtime; nếu cần giữ lâu, mount Google Drive."
echo "==> Nếu thiếu VRAM (T4 có 16 GB): đặt PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"
