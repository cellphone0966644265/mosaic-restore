# Báo cáo nghiệm thu — Mosaic Restore (Spherical-First, ROCm 10.2 gfx1103)

- **Dự án:** `/home/nam/Documents/mosaic-restore`
- **Runtime:** `/opt/ai/venv/bin/python` (Python 3.13.5, torch `2.15.0+rocm10.2.0`, torchvision `0.29.2+rocm10.2.0`, HIP `7.17.26434`), ROCm `10.2.0`, GPU `AMD Radeon 780M Graphics [gfx1103]`, VRAM `7.97 GB`.
- **Công cụ hệ thống:** ffmpeg `7.1.6` (Debian 13), python3-tk, xvfb; thư viện venv bổ sung: pytest, safetensors, av, opencv-python-headless, pyyaml, tqdm.
- **Không tạo venv mới**, không sửa `/opt/rocm` hay `/opt/ai/venv` ngoài cài gói phụ trợ.

## Kết quả theo vòng

| Vòng | Nội dung | Kết quả |
|---|---|---|
| 1 | Scaffold + adapters (`180-sbs-eqr`, `360-mono-eqr`, registry), spherical core, synthetic generator, dataset, model, losses, metrics, trainer, pipeline, CLI, GUI, tests | Hoàn tất; phát hiện & sửa lỗi shape temporal/FFT/up-conv/patch mask |
| 2 | `verify-env` + `probe` | `verify-env`: **OK**, gfx1103, ffmpeg/rocminfo/amd-smi; loại `PYTORCH_HIP_ALLOC_CONF=expandable_segments` trên gfx1103 |
| 3 | Smoke data + video test | dataset (2 sample × 6 frame), synthetic masks JSON, video metadata mặc định |
| 4 | pytest (70 tests) | **70 passed** (~21s): projection/stereo/mask/ROI, temporal, checkpoint/resume, OOM auto-reduce, CLI dry-run + render |
| 5 | Train smoke + resume | epoch 1 (2 step), resume epoch 2 (1 step), checkpoint last/best + history |
| 6 | Infer CLI thật + bench + GUI headless | 24/24 frame, 6 chunk, preview 4 panel; bench 512×256 |
| 7 | Thiết kế lại GUI + sửa lỗi mở terminal | slate UI, segmented nav, card accent, Progress/StatChip, LogViewer trong app, Terminal=false |
| 8 | Đóng gói runtime | setup scripts/tests/reports/README/requirements không cài vào /opt/mosaic-restore; desktop launcher + icon + GNOME Software |
| 9 | Sửa lỗi cắt header/icon/status pill trên HiDPI | UI_SCALE theo font metrics, layout không scroll 1366×768 / 1920×1080 |
| 10 | Điều tra Conv3d trên gfx1103 + benchmark temporal mixing | 50 combo; explicit taps nhanh hơn depthwise Conv3d |
| 11 | Đầu vào Train là video — tự giải frame | tự giải frame → dataset PNG, validate metadata adapter, cache fingerprint/reuse |
| 12 | Sửa GNOME Software/menu chuột phải/icon bằng setup script | desktop + metainfo + catalog |
| 13 | Sửa lỗi PermissionError artifacts/logs | GUI override log path, Trainer fallback ~MosaicRestore/logs |
| 14 | Sửa OOM RAM/VRAM khi train video 4K/8K | chunk streaming không nạp toàn bộ sample vào RAM |
| 15 | Thống nhất đường dẫn mặc định khi cài | Frame cache/Checkpoint dir/log về /opt/mosaic-restore, fallback ~MosaicRestore |
| 16 | Bản cài chỉ chứa file vận hành (runtime-only) | Dev/tests/reports/setup/README/requirements không được cài vào /opt/mosaic-restore |
| 17 | Sửa lỗi chuyển mode fast_restorer → hq_inpaint khi Resume = auto | checkpoint preflight non-mutating, backup mismatch/corrupt |
| 18 | Theo dõi phần cộng trực tiếp | HardwareMonitor sysfs/procfs + torch.cuda + disk/swap; banner DeviceBanner |
| 19 | Thêm cấu hình số vùng mosaic (min_regions/max_regions) | hỗ trợ 10–20 vùng mosaic + test |
| 20 | Đổi mặc định trích frame sang FPS gốc + sửa bug góc near/far | extract_fps=None → giữ FPS gốc, lấy tất cả frame; sửa near/far radians |
| 21 | Default steps_per_epoch = all train chunks | GUI STEP=all, config 0, trainer resolve_steps_per_epoch |

- **Adapter mặc định:** `180-sbs-eqr` (SBS, equirectangular, FOV 180°×180°, không wrap lon, 2 mắt). Adapter mở rộng: `360-mono-eqr` (wrap lon).
- **Mask/ROI/blend:** 100% quyết định bằng tọa độ cầu; test xác nhận không có pixel mask/alpha ngoài `valid = in_domain(d)`, polygon không phủ điểm đối cực, ROI cầu merge đúng qua seam 360°.
- **Model:** `UnifiedChunkModel` 1 checkpoint gồm mask head (2 kênh foreground/boundary), temporal gated restorer dùng explicit prev/current/next taps + gate 1×1, FFT detail refiner, `PatchRestorer`; chọn `fast_restorer` hoặc `hq_inpaint` qua config. Conv3d depthwise/grouped đã kiểm chứng forward/backward fp32/bf16 chạy được trên gfx1103 (50/50 combo pass) nhưng benchmark interleaved cho thấy không nhanh hơn explicit taps nên không đổi default.
- **Loss:** Charbonnier + Edge + Perceptual/HF spectral + Temporal + Mask (BCE fg/boundary + Dice), có seam weight trên cầu.
- **Checkpoint:** `model_config`, `model`, `optimizer`, `scaler`, `epoch`, `step`, `metrics`, `config`, `history`, `adapter`, phiên bản torch/HIP, hỗ trợ resume.
- **OOM:** infer tự tách chunk và giảm tile; train tự giảm nửa chunk + tích lũy gradient; bench tự fallback fp32/giảm chunk. Có test mô phỏng OOM infer (`chunk 4->2+2`).
- **Preview:** `Mask | Spherical Patch | Restored | Seam Diff` lưu tại `artifacts/smoke/preview/final_*.png`; GUI hiển thị 4 panel bo góc, mask được tint xanh, ưu tiên `restored_full`.
- **GUI/launcher + GNOME integration:** App ID `io.github.mosaicrestore.MosaicRestore`; desktop entry `assets/mosaic-restore.desktop` (`Exec=/usr/local/bin/mosaic-restore`, `Icon=io.github.mosaicrestore.MosaicRestore`, `Path=/opt/mosaic-restore`, `Terminal=false`, `StartupWMClass=Mosaicrestore`, `Categories=AudioVideo;Video;`), `desktop-file-validate` sạch. Installer `--desktop-users` cài system `/usr/share/applications/io.github.mosaicrestore.MosaicRestore.desktop`, `/usr/share/metainfo/io.github.mosaicrestore.MosaicRestore.metainfo.xml`, catalog `/usr/share/swcatalog/xml/io.github.mosaicrestore.MosaicRestore.xml`, gói Debian local `mosaic-restore` (`dpkg-deb` + `dpkg -i`, giúp PackageKit/GNOME Software resolve chi tiết), icon hicolor 16/24/32/48/64/128/256 px + `/usr/share/pixmaps`, refresh `gtk-update-icon-cache` / `update-desktop-database` / `appstreamcli refresh-cache --force`, xóa cache AppStream user cũ và gọi `gnome-software --quit`; đồng thời cài `~/.local/share/applications/io.github.mosaicrestore.MosaicRestore.desktop` và `~/Desktop/mosaic-restore.desktop` cho user `nam` (owner `nam:nam`, executable, `metadata::trusted=true`), xóa file cũ `mosaic-restore.desktop` trong `~/.local/share/applications` để không trùng app ID. Đã kiểm tra `gtk-launch` dưới Xvfb: cửa sổ có `WM_CLASS = ("mosaicRestore", "Mosaicrestore")`, icon lookup trả `/usr/share/icons/hicolor/64x64/apps/io.github.mosaicrestore.MosaicRestore.png`; `appstreamcli get/dump` thấy đầy đủ tên/mô tả/icon; GNOME Software cô lập dưới Xvfb mở đúng trang chi tiết (log `add system/package/mosaic-restore/io.github.mosaicrestore.MosaicRestore.desktop/*` + refine, screenshot hiển thị mô tả + icon), không còn lỗi “Unable to Show App Details”. Colab dùng `--no-desktop` nên không cài desktop integration.
- **Đầu vào Train = video:** GUI Train nhận **Input video** + **Frame cache** + **Extract FPS / Max** và tự giải video thành frame PNG + `dataset.json` bằng `core/video_dataset.py` trước khi train (báo progress/FPS/ETA giai đoạn extract, tự tái sử dụng cache nếu cùng video/thiết lập); CLI có `prepare-dataset <video>` và `train --video ... --dataset-dir ...`; vẫn tương thích dataset frame PNG dựng sẵn khi để trống video. Đã chạy thật CLI `prepare-dataset`/`train --video` và GUI Train dưới Xvfb (tạo dataset + `last.pt`), test round-trip/reuse/reject sai format/chặn ghi đè thư mục lạ/hủy giữa chừng.
- **Đóng gói môi trường:** `requirements.txt` (không chứa torch/torchvision) + `scripts/install_app.sh` + 2 setup script ngay trong gốc dự án (`setup-ai-amd-debian13.sh`, `setup-ai-gpu-t4-google-colab.sh`); setup AMD cài thêm gói tích hợp GUI (`appstream`, `desktop-file-utils`, `gtk-update-icon-cache`, `libglib2.0-bin`, `hicolor-icon-theme`, `gnome-software`); app đã cài tại `/opt/mosaic-restore` (~18 MB gồm smoke artifacts), wrapper `/usr/local/bin/mosaic-restore` và `/usr/local/bin/mosaic-restore-cli`. Chạy thử wrapper bản cài dưới user `nam` (HOME tạm) với Xvfb: `GUI_SELF_TEST_OK`; với `--desktop-users`, thư mục `artifacts/` trong prefix thuộc user nên mọi đường dẫn mặc định (dataset/checkpoint/log/output) đều nằm trong `/opt/mosaic-restore`; nếu prefix không ghi được thì fallback log ra `~/MosaicRestore/logs/gui.log`. Colab T4 dùng `--no-desktop`; Debian/AMD và template dùng `--desktop-users`.
- **HiDPI:** `_detect_ui_scale()` đo `linespace` thực của `Noto Sans` so với baseline 96 dpi, scale geometry bằng `S()`/`SP()`; header/nav không còn chiều cao pixel cố định, status pill tự tính theo font metrics; cửa sổ trên màn hình 3072×1920 là 2800×1640, vừa màn hình; test hồi quy giả lập font 2× pass (`UI_SCALE=2.0`, bbox pill nằm trong canvas, header cao đủ icon + padding).
- **Quick start khi tải dự án về:** Debian 13/AMD ROCm chạy `sudo bash setup-ai-amd-debian13.sh`; Google Colab T4 upload/clone thư mục vào `/content/mosaic-restore` rồi chạy `!bash /content/mosaic-restore/setup-ai-gpu-t4-google-colab.sh`. Mỗi file tự cài môi trường GPU + PyTorch, `pip install -r requirements.txt`, app + wrapper; bản GUI cài thêm icon/desktop/AppStream để GNOME dock/menu/Software nhận app. Nếu app đang mở, đóng rồi mở lại từ menu/Desktop để nạp icon/metadata mới (có thể `Ctrl+Super+F2` → `r` hoặc đăng xuất/đăng nhập nếu GNOME Shell cache cũ).

## Lệnh chạy

```bash
cd /home/nam/Documents/mosaic-restore
PY=/opt/ai/venv/bin/python

$PY mosaic_cli.py verify-env
$PY mosaic_cli.py prepare-dataset artifacts/smoke/input_test.mp4 --output /tmp/ds --fps 4 --max-frames 4
$PY mosaic_cli.py train --config configs/train.yaml --video artifacts/smoke/input_test.mp4 --dataset-dir /tmp/ds --extract-fps 4 --max-frames 4
$PY mosaic_cli.py train --config configs/train.yaml
$PY mosaic_cli.py train --config configs/train.yaml --resume auto --epochs 2

$PY mosaic_cli.py infer artifacts/smoke/input_test.mp4 --dry-run --config configs/infer.yaml
$PY mosaic_cli.py infer artifacts/smoke/input_test.mp4 artifacts/smoke/output_restored.mp4 \
  --config configs/infer.yaml --chunk-size 4 --tile-size 32 --mask-threshold 0.1 \
  --save-preview artifacts/smoke/preview/final

# GUI: click icon "Mosaic Restore" trên Desktop/menu, hoặc:
mosaic-restore
$PY mosaic_gui.py
xvfb-run -a -s "-screen 0 1366x768x24" $PY mosaic_gui.py --self-test
xvfb-run -a -s "-screen 0 1366x768x24" $PY mosaic_gui.py --self-test-snapshots /tmp/mosaic_snaps
$PY -m pytest -q tests

# CLI bản cài:
mosaic-restore-cli verify-env

# Cài app thủ công (không đụng GPU environment):
cd /duong/dan/mosaic-restore
sudo bash scripts/install_app.sh --src "$PWD" \
  --dest /opt/mosaic-restore --venv /opt/ai/venv --bin-dir /usr/local/bin --desktop-users
```

## Tồn đọng / lưu ý

- Checkpoint smoke được train 3 bước để chứng minh toàn bộ vòng train/checkpoint/resume/infer; **chưa đủ chất lượng phục hồi thực tế**. Cần train dài hơn trên dataset VR180 SBS uncensored thật (cấu hình trong `configs/train.yaml`).
- `mask_f1` thấp ở smoke là do model mới train 3 bước (mask head chưa hội tụ), không phải lỗi pipeline; test loss/metrics hoạt động bình thường.
- Đã kiểm tra GUI khởi tạo/render/self-test/snapshot và infer thật qua GUI dưới Xvfb; chưa thao tác GUI bằng chuột thật trên desktop X11/Wayland (icon Desktop đã được set executable + trusted metadata, có thể cần bấm "Allow Launching" một lần nếu GNOME desktop icons yêu cầu).
- Setup Colab T4 (`setup-ai-gpu-t4-google-colab.sh`) mới được kiểm tra cú pháp `bash -n`, luồng gọi installer và cài app trên môi trường hiện tại; chưa chạy lại toàn bộ CUDA setup trên Colab thật (không có GPU NVIDIA tại máy này). Setup AMD cũng chưa chạy lại toàn bộ để tránh cài lại ROCm; phần cài app của installer đã chạy thật thành công.
- Màu `color_space`/`color_range` được giữ; nếu nguồn có `color_primaries`/`color_transfer` hợp lệ thì pipeline cũng truyền sang encoder, nhưng clip smoke hiện chỉ ghi nhận `bt709` cho color_space.
- Cảnh báo MIOpen CK grouped-conv trên gfx1103 bị ẩn bằng `MIOPEN_LOG_LEVEL=3`; không ảnh hưởng kết quả. Conv3d/grouped kernels đã test đều chạy được; không cần workaround tránh Conv3d, nhưng explicit taps vẫn được chọn vì nhanh hơn/đơn giản hơn trên gfx1103.
- AppStream metainfo không có `url type="homepage"` (dự án local chưa có trang chủ) nên `appstreamcli validate --no-net` chỉ báo cảnh báo `url-homepage-missing` (và 1 gợi ý lowercase ID); không có lỗi, metadata vẫn được GNOME Software/AppStream nhận (`appstreamcli get` hoạt động, trang chi tiết GS hiển thị đúng). Nếu có URL công khai, thêm `<url type="homepage">…</url>` để hết cảnh báo.
- Gói local `mosaic-restore` do installer tạo nằm trong dpkg (cùng file với bản cài `/opt/mosaic-restore`); cài lại bằng installer sẽ tự build lại gói/catalog và refresh cache. Khi gỡ gói bằng `dpkg -r mosaic-restore`, các file desktop/metainfo/icon/wrapper do gói sở hữu cũng bị gỡ — cài lại bằng installer để khôi phục.
