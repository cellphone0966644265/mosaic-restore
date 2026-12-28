# Mosaic Restore — Spherical-First Train & Infer (ROCm gfx1103)

Dự án phục hồi vùng mosaic cho video **VR180 SBS Equirectangular** (mặc định `180° + SBS + EQR`). Khi tải dự án về, **chỉ cần chạy đúng file setup theo phần cứng** — các file này nằm ngay trong dự án:

- **AMD ROCm / Debian 13 (gfx1103):** [`setup-ai-amd-debian13.sh`](setup-ai-amd-debian13.sh)
- **NVIDIA Tesla T4 / Google Colab:** [`setup-ai-gpu-t4-google-colab.sh`](setup-ai-gpu-t4-google-colab.sh)

Mỗi file setup tự động cài **cả 3 phần**: môi trường GPU + PyTorch (`/opt/ai/venv`) → toàn bộ thư viện không phụ thuộc phần cứng trong [`requirements.txt`](requirements.txt) → app Mosaic Restore (vào `/opt/mosaic-restore`, hoặc `/content/mosaic-restore` trên Colab) kèm wrapper lệnh. Trên môi trường có GUI (Debian/AMD, template), installer còn cài **icon hicolor, desktop entry, AppStream metainfo + catalog, gói local và launcher không mở terminal**, tự refresh cache và khởi động lại metadata GNOME Software để app hiện đúng icon trong dock/taskbar, menu chuột phải/Desktop và trang chi tiết đầy đủ trong GNOME Software; Colab dùng `--no-desktop` nên bỏ qua phần này.

```bash
# Debian 13 + AMD ROCm (gfx1103)
cd mosaic-restore
sudo bash setup-ai-amd-debian13.sh

# Google Colab + NVIDIA Tesla T4 (upload/git clone cả thư mục mosaic-restore vào /content)
!bash /content/mosaic-restore/setup-ai-gpu-t4-google-colab.sh
```

Môi trường tham chiếu trên máy AMD hiện tại:

- ROCm `10.2.0` tại `/opt/rocm`, GPU native `gfx1103` (Radeon 780M).
- Python/PyTorch dùng chung: `/opt/ai/venv/bin/python` (`torch 2.15.0+rocm10.2.0`, `torchvision 0.29.2+rocm10.2.0`). **Không** tạo venv mới.
- Gói phụ trợ **không phụ thuộc phần cứng** nằm trong [`requirements.txt`](requirements.txt) (`numpy`, `pillow`, `opencv-python-headless`, `av`, `safetensors`, `PyYAML`, `tqdm`, `pytest`) và đã cài vào `/opt/ai/venv`; hệ thống: `ffmpeg 7.1`, `python3-tk`, `xvfb` (GUI headless test).

## Môi trường & cài đặt theo phần cứng

Triết lý: **phần dùng chung đi vào `requirements.txt`, phần phụ thuộc phần cứng đi vào `setup-ai-*.sh` ở gốc dự án**.

| Thành phần | Nơi quản lý | Nội dung |
|---|---|---|
| Thư viện Python dùng được trên mọi phần cứng | `requirements.txt` | `numpy`, `pillow`, `opencv-python-headless`, `av`, `safetensors`, `PyYAML`, `tqdm`, `pytest` — **không chứa** `torch`/`torchvision` |
| Môi trường AMD ROCm / Debian 13 (gfx1103) | `setup-ai-amd-debian13.sh` (gốc dự án) | ROCm `10.2`, venv `/opt/ai/venv`, `torch 2.15.0+rocm10.2.0`, `torchvision 0.29.2+rocm10.2.0`, `ffmpeg`, `python3-tk`, `xvfb`, các gói tích hợp GUI (`appstream`, `desktop-file-utils`, `gtk-update-icon-cache`, `libglib2.0-bin`, `hicolor-icon-theme`, `gnome-software`), rồi gọi `scripts/install_app.sh` để cài app + `requirements.txt` + icon/AppStream/launcher |
| Môi trường NVIDIA T4 / Google Colab | `setup-ai-gpu-t4-google-colab.sh` (gốc dự án) | CUDA `12.6`, venv `/opt/ai/venv`, `torch 2.14.1+cu126`, `torchvision 0.29.1+cu126`, `ffmpeg`, `python3-tk`, rồi gọi `scripts/install_app.sh` để cài app + `requirements.txt` + launcher |
| Cài app dùng chung | `scripts/install_app.sh` | **Chỉ copy file vận hành** vào `/opt/mosaic-restore` (hoặc `/content/mosaic-restore` trên Colab): `mosaic_gui.py`, `mosaic_cli.py`, `core/`, `adapters/`, `configs/`, `assets/icon.png`, smoke runtime tối thiểu (`input_test.mp4`, `checkpoints/{best,last}.pt`, `dataset/{dataset.json,sample_*}`, `preview/final_panels.png`). **Không cài** `setup-ai-*.sh`, `tests/`, `reports/`, `scripts/`, `README.md`, `requirements.txt` — installer đọc `requirements.txt` từ source để `pip install`, rồi tạo wrapper `mosaic-restore` / `mosaic-restore-cli`; `--runtime-only` là mặc định (`--with-dev-files` chỉ dùng khi debug). Dữ liệu chạy (`artifacts/logs`, `artifacts/smoke/{datasets,checkpoints}`, preview/output user) nằm **trong `/opt/mosaic-restore`**, được giữ lại khi cài lại; với `--desktop-users`: chỉ thư mục `artifacts` được giao quyền ghi cho user (code/config vẫn root-only read-only), cài icon hicolor 16–256px, `/usr/share/applications/io.github.mosaicrestore.MosaicRestore.desktop`, `/usr/share/metainfo/io.github.mosaicrestore.MosaicRestore.metainfo.xml`, catalog `/usr/share/swcatalog/xml/io.github.mosaicrestore.MosaicRestore.xml`, gói Debian local `mosaic-restore` (để PackageKit/GNOME Software resolve chi tiết), refresh icon/desktop/AppStream cache, xóa cache AppStream user cũ và đóng GNOME Software nền, rồi cài launcher `Terminal=false` cho từng user. `--no-desktop` (Colab) bỏ qua desktop integration. Hai setup script `setup-ai-amd-debian13.sh` / `setup-ai-gpu-t4-google-colab.sh` gọi installer với `--runtime-only` và tự dọn các file dev/setup nếu còn từ bản cũ |

- **Desktop + icon + thông tin ứng dụng**: App ID `io.github.mosaicrestore.MosaicRestore`. Installer cài system desktop entry `/usr/share/applications/io.github.mosaicrestore.MosaicRestore.desktop`, icon theme `/usr/share/icons/hicolor/{16,24,32,48,64,128,256}x.../apps/io.github.mosaicrestore.MosaicRestore.png` (+ `/usr/share/pixmaps`), metadata AppStream `/usr/share/metainfo/io.github.mosaicrestore.MosaicRestore.metainfo.xml`, catalog đóng gói `<components origin="mosaic-restore">` tại `/usr/share/swcatalog/xml/io.github.mosaicrestore.MosaicRestore.xml`, và gói Debian local `mosaic-restore` (cùng file, cài bằng `dpkg -i`) để PackageKit nhận `system/package/mosaic-restore/...` và GNOME Software mở được trang chi tiết có mô tả + icon thay vì báo lỗi. Sau đó installer chạy `gtk-update-icon-cache`, `update-desktop-database`, `appstreamcli refresh-cache --force`, tự kiểm tra `desktop-file-validate`, `appstreamcli get`, `dpkg-query`, xóa `~/.cache/gnome-software/appstream` cũ và gọi `gnome-software --quit` để lần mở sau nạp metadata mới. `StartupWMClass=Mosaicrestore` khớp đúng `WM_CLASS` mà Tk tạo từ `tk.Tk(className="MosaicRestore")` (Tk chuẩn hoá class thành chữ hoa đầu + còn lại chữ thường), tránh icon generic trên dock.
- **Launcher user**: cài `~/.local/share/applications/io.github.mosaicrestore.MosaicRestore.desktop` (xóa file cũ `mosaic-restore.desktop` tránh trùng) và `~/Desktop/mosaic-restore.desktop` (owner user, executable, `metadata::trusted=true` khi có session bus), `Exec=/usr/local/bin/mosaic-restore`, `Icon=io.github.mosaicrestore.MosaicRestore`, `Terminal=false` → mở app **không kèm cửa sổ terminal**, icon hiển thị đúng trên Desktop/menu/dock.
- **Wrapper**: `/usr/local/bin/mosaic-restore` (GUI) và `/usr/local/bin/mosaic-restore-cli` (CLI) đều trỏ tới `/opt/ai/venv/bin/python` + app đã cài.
- **Thêm phần cứng mới**: copy `scripts/setup-ai-template.sh` ra gốc dự án thành `setup-ai-<phan-cung>.sh`, chỉ sửa phần `[HARDWARE]` (driver/runtime + lệnh cài `torch`/`torchvision`), giữ nguyên phần `[APP]` gọi `scripts/install_app.sh`; sau đó chạy script mới. Không cần sửa code app hay `requirements.txt`.
- Cài app thủ công (không đụng môi trường GPU):
  ```bash
  cd /duong/dan/mosaic-restore
  sudo bash scripts/install_app.sh --src "$PWD" \
    --dest /opt/mosaic-restore --venv /opt/ai/venv --bin-dir /usr/local/bin \
    --runtime-only --desktop-users
  ```
  Sau khi cài, `/opt/mosaic-restore` chỉ gồm code/config/icon/smoke tối thiểu + dữ liệu chạy; muốn xem nhanh cây file: `find /opt/mosaic-restore -maxdepth 3 -type f | sort`.

## Nguyên tắc Spherical-First

- Adapter tách mắt Trái/Phải và ánh xạ từng pixel thành vector hướng đơn vị `d ∈ S²` (kinh độ `θ`, vĩ độ `φ`).
- **Mọi** bước phát hiện/sinh mask, mở rộng margin, làm mềm biên, ROI/tangent patch, phục hồi, feather, color-match và seam blending đều tính bằng góc cầu/geodesic trên `S²`; pixel ngoài miền cầu hợp lệ luôn bị loại (`valid = in_domain(d)`), không bao giờ vẽ mask 2-D ngoài cầu.
- Chỉ `decode` (ffmpeg → raw RGB) và `encode` (raw RGB → ffmpeg) chạm tới file video.
- Registry adapter mở rộng: hiện có `180-sbs-eqr` (mặc định) và `360-mono-eqr` (wrap kinh độ, test seam). Có thể đăng ký thêm `fisheye190`/`mkx200`, `tb`, `2d-video` qua `adapters.register_adapter(...)`.

## Cấu trúc

```
mosaic-restore/
├── setup-ai-amd-debian13.sh          # Setup 1 lệnh: ROCm/PyTorch + requirements.txt + app runtime-only (Debian 13/gfx1103) — chỉ ở source, không cài vào /opt
├── setup-ai-gpu-t4-google-colab.sh   # Setup 1 lệnh: CUDA T4/PyTorch + requirements.txt + app runtime-only (Colab) — chỉ ở source, không cài vào /opt
├── mosaic_cli.py              # CLI: verify-env | probe | bench | prepare-dataset | train | infer
├── mosaic_gui.py              # GUI Tkinter studio: không scroll, log viewer trong app, không mở terminal
├── requirements.txt           # Thư viện Python KHÔNG phụ thuộc phần cứng (không có torch)
├── assets/
│   ├── icon.png / icon-64.png / icon-32.png
│   ├── io.github.mosaicrestore.MosaicRestore.metainfo.xml # AppStream metadata cho GNOME Software
│   └── mosaic-restore.desktop # Desktop Entry mẫu (Terminal=false, StartupWMClass=Mosaicrestore)
├── adapters/
│   ├── base.py                # interface + validate metadata + directions S²
│   ├── eqr180_sbs.py          # mặc định 180° SBS Equirectangular
│   ├── eqr360_mono.py         # adapter mở rộng 360° mono
│   └── registry.py            # đăng ký plugin adapter
├── core/
│   ├── env.py                 # env guard ROCm (MIOPEN_LOG_LEVEL=3), verify, OOM helper
│   ├── spherical.py           # góc cầu, region cap/ellipse/polygon, tangent patch, mask sphere
│   ├── synthetic.py           # sinh mosaic cầu ngẫu nhiên nhiều vùng gần/xa + track mượt
│   ├── dataset.py             # validate dataset.json, reject sai chuẩn, chunk loader
│   ├── video_dataset.py       # tự giải video sạch thành frame PNG + dataset.json (cache/reuse/cancel)
│   ├── model.py               # UnifiedChunkModel: temporal gate, partial/gated conv, FFT refiner, mask head, PatchRestorer
│   ├── losses.py              # Charbonnier/L1 + Edge + Perceptual/HF + Temporal + Mask BCE/Dice
│   ├── metrics.py             # PSNR, SSIM, edge sharpness, mask F1, seam error
│   ├── trainer.py             # train tự động, checkpoint/resume, validate, OOM halving
│   └── pipeline.py            # ffmpeg streaming decode/encode, ROI cầu, composite, OOM auto-reduce, bench
├── configs/{train.yaml,infer.yaml}
├── scripts/
│   ├── generate_smoke_data.py
│   ├── make_icon.py           # Sinh assets/icon*.png
│   ├── install_app.sh         # Cài app + requirements + wrapper + icon/AppStream/desktop launcher
│   └── setup-ai-template.sh   # Mẫu viết setup-ai-<phần cứng>.sh ở gốc dự án
├── tests/                     # 57 pytest tests (chỉ ở source, không cài vào /opt)
├── artifacts/smoke/           # source: dataset mini, video test, checkpoints, preview, output; bản cài chỉ nhận smoke runtime tối thiểu
├── artifacts/logs/            # log train/infer/bench/gui (bản cài tạo thư mục rỗng, log cũ giữ khi cài lại)
└── reports/FINAL_REPORT.md    # chỉ ở source, không cài vào /opt
```

**Bản cài `/opt/mosaic-restore` chỉ chứa file cần để vận hành:** `mosaic_gui.py`, `mosaic_cli.py`, `core/*.py`, `adapters/*.py`, `configs/{train,infer}.yaml`, `assets/icon.png`, `artifacts/smoke/{input_test.mp4,checkpoints/best.pt,last.pt,dataset/dataset.json,dataset/sample_*,preview/final_panels.png}`, `artifacts/logs/`, `artifacts/smoke/datasets/`, `artifacts/smoke/checkpoints/` + user output/preview. Các file build/setup/dev (`setup-ai-amd-debian13.sh`, `setup-ai-gpu-t4-google-colab.sh`, `tests/`, `reports/`, `scripts/`, `README.md`, `requirements.txt`, desktop/metainfo tạm của installer) **không có** trong `/opt/mosaic-restore`; desktop entry/metainfo/icon system vẫn nằm đúng chỗ `/usr/share/...` để GNOME/menu hoạt động.

## Unified Multi-Task Chunk Model

Một checkpoint duy nhất (`best.pt`/`last.pt`) chứa:

1. **Mask head**: phát hiện nhiều vùng mosaic (foreground + boundary) trên chunk `T` frame.
2. **Full-eye restorer**: temporal gated mixing dùng explicit previous/current/next frame taps + gate 1×1 (state_dict `temporal_w`/`gate` tương thích checkpoint cũ); partial/gated conv, FFT detail refiner; hỗ trợ `mode: fast_restorer` (mặc định, nhẹ) hoặc `hq_inpaint` qua config. **Conv3d đã điều tra trên ROCm 10.2 / PyTorch 2.15 native gfx1103:** 50/50 combo (kernel `3×1×1`, `3×3×3`, `1×1×3`, `2×1×1`, `3×3×1`; groups `1,2,4,8,24`; fp32 + bf16 autocast) forward/backward chạy tốt, **không thiếu kernel**; tuy nhiên benchmark interleaved trên full model cho thấy depthwise temporal Conv3d chậm hơn nhẹ (~1% bf16, ~4–5% fp32) do chi phí permute/pad `[B,C,T,H,W]`, nên bản mặc định giữ explicit taps (nhanh hơn/đơn giản hơn).
3. **PatchRestorer**: phục hồi tangent patch ROI trên cầu, reproject ngược bằng `patch_uv` + `grid_sample`, feather góc cầu, color-match thống kê trong ROI, seam blend về gốc.

Mỗi bước train tự sinh mask cầu: `0` (theo `zero_prob`) hoặc `min_regions..max_regions` vùng ngẫu nhiên **cho từng mắt** (cap/ellipse/polygon), nhiều kiểu artifact (pixelate theo block góc, directional blur cầu, quantization, JPEG), track chuyển động mượt trong chunk, có cả vùng gần (lớn, tâm trong bán kính 45°) và xa (nhỏ, tâm cách tâm ảnh ≥ 55°). GUI có 2 ô **Mosaic regions MIN/MAX** (mặc định `1/20`; ví dụ đặt `10/20` cho frame nhiều vùng mosaic); CLI dùng `--min-regions/--max-regions`. Ô **Extract FPS / Max frames** chỉ là tốc độ trích frame và số frame trích tối đa, không liên quan số vùng mosaic: mặc định **`source`** = giữ nguyên FPS gốc và giải đủ mọi frame của video; nhập số như `8` khi muốn lấy ít frame hơn cho nhanh/nhẹ đĩa. Ở inference, **Thr / Regions** (`max_regions`, mặc định `20`; CLI `--max-regions`) giới hạn số ROI cầu được tinh chỉnh bằng patch restorer mỗi frame — tăng lên ~20 nếu frame có nhiều vùng.

## Dataset train — đầu vào là video, app tự giải thành frame

**Đầu vào train là video sạch (clean/uncensored), không phải video mosaic.** Trong GUI Train, chỉ cần chọn **Input video** (và thư mục **Frame cache**); app tự dùng ffmpeg giải video thành các frame PNG + `dataset.json` đúng chuẩn adapter đã chọn (mặc định `180° + SBS + Equirectangular`), kiểm tra lại dataset, rồi mới bắt đầu train. Mask/artifact mosaic được sinh tự động lúc train trên không gian cầu từ frame sạch.

- **Extract FPS / Max frames**: `FPS` mặc định là `source` — dùng đúng FPS gốc của video và giải **toàn bộ frame** (không lọc bớt); nhập `8` (hoặc FPS thấp hơn) khi thiếu thời gian/đĩa. `MAX` là giới hạn số frame trích tối đa (để trống = lấy hết). Frame giữ nguyên độ phân giải gốc của video. Đây **không phải** `max_regions`; số vùng mosaic nằm ở ô **Mosaic regions MIN/MAX**. Muốn tái sử dụng cache 200 frame đã giải ở 8 fps (video 25.038 s): đặt `FPS = 8` và để trống `MAX` — app sẽ nhận đúng fingerprint và dùng lại 200 frame đó để train; đổi `FPS` sang `source` sẽ giải lại đủ ~1500 frame.
- **Lazy on-demand extraction (lookahead = 3 chunk)**: khi train/infer nhận video, chỉ gói đầu các chunk 1–3 (theo `data.chunk_size`, mặc định 4; CLI `--chunk-size`). `dataset.json` liệt kè toàn bộ frame của video, nhưng chỉ extract frame đầu (đủ chunk 1–3) lên disk; các chunk sau được extract on-demand từ video khi dataset load chunk đó (frame còn thiếu được giải bằng `extract_video_frame_range`). Sau chunk `k`, chunk tiếp theo cần giải là `k + 3`. GUI dùng `data.chunk_size`; CLI dùng `--chunk-size` (prepare-dataset/train).
- **Cache & reuse**: frame nằm trong `Frame cache` (bản cài có desktop integration: mặc định `/opt/mosaic-restore/artifacts/smoke/datasets/<tên-video>`, cùng gốc `/opt/mosaic-restore` với config/video/checkpoint; nếu thư mục cài không ghi được thì fallback `~/MosaicRestore/datasets/<tên-video>`); nếu đúng cùng video (kích thước, mtime, adapter, fps, max frames, độ phân giải) thì lần train sau **tái sử dụng ngay** không giải lại. Đổi video/thiết lập hoặc bật re-extract sẽ giải lại. Thư mục không phải dataset của app sẽ không bị ghi đè.
- **Kiểm tra metadata video**: nếu video khai báo `format`/`stereo`/`projection` không khớp adapter đang chọn, app từ chối ngay (`DatasetFormatError`/`VideoFormatError`), không tự đoán chuẩn.
- **CLI**: `prepare-dataset input.mp4 --output <dir> [--fps N] [--max-frames N] [--no-reuse]` để giải sẵn frame (bỏ `--fps` để dùng FPS gốc, lấy tất cả frame), hoặc `train --video input.mp4 --dataset-dir <dir> [--extract-fps N] [--max-frames N] [--reextract]` để giải và train trong một lệnh (bỏ `--extract-fps` để dùng FPS gốc). Tiến độ giải frame in ra stderr; kết quả JSON có `video_extraction` và `dataset_root`.
- **Tương thích ngược**: vẫn có thể dùng dataset frame PNG + `dataset.json` dựng sẵn như trước bằng cách bỏ trống **Input video** (GUI tự dùng `data.root`/`Frame cache` hiện có) hoặc `--data-root`/`data.root` với CLI. Nếu chọn video, frame cache tạm thời được dùng làm `data.root` cho lần train đó.
- **RAM/VRAM khi train video 4K/8K**: app **không nạp cả sample vào RAM** — mỗi chunk chỉ đọc đúng `T` frame PNG cần thiết rồi giải nén float32; frame rộng hơn `data.max_width` được thu nhỏ cho lúc train (mặc định `768`, `hq_inpaint` tự giới hạn `640`; đặt `0`/`null` để giữ nguyên độ phân giải gốc). Ví dụ video 4320×2160 train ở `768×384` (log ghi `train_res=768x384 (source 4320x2160, max_width=768)`), tránh cả OOM RAM lẫn OOM VRAM 8 GB; inference vẫn chạy trên video gốc. Đổi bằng `data.max_width` trong YAML hoặc `--train-max-width` ở CLI.

Thư mục dataset (GUI **Frame cache** hoặc `--data-root` / `data.root`) cần `dataset.json`:

```json
{
  "format": "180-sbs-eqr",
  "stereo": "sbs",
  "projection": "equirectangular",
  "fov_lon_deg": 180.0,
  "fov_lat_deg": 180.0,
  "width": 3840,
  "height": 1920,
  "fps": 30,
  "samples": [
    {"id": "clip_001", "frames": ["clip_001/frame_000.png", "clip_001/frame_001.png"]}
  ]
}
```

Cấu trúc thư mục:

```
dataset-root/
├── dataset.json
└── clip_001/
    ├── frame_000.png
    ├── frame_001.png
    └── ...
```

- Frame là ảnh RGB/RGBA **SBS Equirectangular**: `width` là tổng chiều rộng 2 mắt cạnh nhau, `height` là chiều cao; ví dụ `3840×1920` = 2 mắt `1920×1920` cho VR180 180°×180°.
- Frame **clean/uncensored** SBS Equirectangular; mask mosaic được sinh tự động lúc train trên không gian cầu (không cần ảnh mosaic sẵn).
- Sai `format`/`stereo`/`projection`/FOV/kích thước → `DatasetFormatError` (từ chối, không tự đoán chuẩn).
- Frame có thể đặt tên tùy ý, chỉ cần đường dẫn tương đối đúng.
- Sample ngắn hơn `chunk_size` được pad lặp frame cuối; sample dài hơn được cắt chunk với stride `chunk_size // 2`; validation lấy chunk cuối, train dùng các chunk còn lại.
- **Vị trí mặc định:**
  - Bản source `/home/nam/Documents/mosaic-restore`: `artifacts/smoke/dataset` (smoke 2 sample × 6 frame `256×128`, 8 fps — chỉ để test).
  - CLI với `configs/train.yaml`: `data.root: artifacts/smoke/dataset` (tương đối theo thư mục chạy); đổi bằng `--data-root /duong/dan/dataset`, hoặc dùng `--video input.mp4 --dataset-dir /duong/dan/frame-cache`.
  - GUI bản cài `/opt/mosaic-restore` (cài bằng `scripts/install_app.sh --desktop-users`): **mọi đường dẫn mặc định đều nằm trong `/opt/mosaic-restore`** — Config YAML `/opt/mosaic-restore/configs/train.yaml`, Input video mẫu `/opt/mosaic-restore/artifacts/smoke/input_test.mp4`, **Frame cache** `/opt/mosaic-restore/artifacts/smoke/datasets/<tên-video>`, **Checkpoint dir** `/opt/mosaic-restore/artifacts/smoke/checkpoints`, log `/opt/mosaic-restore/artifacts/logs/{gui,train}.log`, output/preview `/opt/mosaic-restore/artifacts/smoke/`. Code/config vẫn thuộc `root` chỉ đọc; installer chỉ chown thư mục `artifacts/` cho user desktop để app ghi được. Nếu cài không có `--desktop-users` hoặc `artifacts/` không ghi được (ví dụ Colab), GUI tự fallback dữ liệu ghi vào `~/MosaicRestore`.
- Để train thật: chọn video sạch VR180 SBS Equirectangular ở **Input video**, đặt **Frame cache** riêng (ví dụ `/opt/mosaic-restore/artifacts/smoke/datasets/clip1`), đặt **Checkpoint dir** riêng (ví dụ `/opt/mosaic-restore/artifacts/smoke/checkpoints-real`) để không ghi đè checkpoint smoke, rồi bấm **Start Training**. App báo tiến độ “Extracting frames…” kèm FPS/ETA trước khi chuyển sang các bước train.
- **Đổi mode khi Resume = `auto`:** checkpoint `fast_restorer` và `hq_inpaint` có kiến trúc khác nhau nên không thể resume chéo. Nếu `Resume = auto` gặp `last.pt` khác kiến trúc (hoặc hỏng), Trainer **không crash** mà ghi log `resume skipped (auto): checkpoint architecture mismatch…`, chuyển `last.pt`/`best.pt`/`history.json` cũ vào thư mục `backup_<thời-gian>/` trong Checkpoint dir rồi **train mới** đúng mode đang chọn. Nếu bạn chỉ định resume một file cụ thể (không phải `auto`) mà sai kiến trúc, app báo lỗi ngắn gọn `checkpoint architecture mismatch…` để bạn chọn lại checkpoint/mode. Khuyến nghị mỗi mode dùng Checkpoint dir riêng.

## Lệnh CLI

```bash
PY=/opt/ai/venv/bin/python
cd /home/nam/Documents/mosaic-restore   # hoặc thư mục dự án bạn đã tải về

$PY mosaic_cli.py verify-env
$PY mosaic_cli.py probe artifacts/smoke/input_test.mp4 --format 180-sbs-eqr --strict-format
$PY mosaic_cli.py bench --width 512 --height 256 --chunk-size 4 --precision auto

# Giải video sạch thành frame PNG + dataset.json (tái sử dụng cache nếu cùng video/thiết lập)
$PY mosaic_cli.py prepare-dataset input.mp4 --output /opt/mosaic-restore/artifacts/smoke/datasets/clip1 \
  --format 180-sbs-eqr --fps 8 --max-frames 600 --json

# Train từ video (tự giải frame rồi train)
$PY mosaic_cli.py train --config configs/train.yaml \
  --video input.mp4 --dataset-dir /opt/mosaic-restore/artifacts/smoke/datasets/clip1 \
  --extract-fps 8 --max-frames 600

# Train từ dataset frame đã có (mặc định đọc configs/train.yaml)
$PY mosaic_cli.py train --config configs/train.yaml

# Train tiếp từ checkpoint
$PY mosaic_cli.py train --config configs/train.yaml --resume auto --epochs 2

# Infer thử không ghi file
$PY mosaic_cli.py infer input.mp4 --dry-run --config configs/infer.yaml

# Infer thật (streaming theo chunk, giữ audio/metadata/color space)
$PY mosaic_cli.py infer input.mp4 output.mp4 \
  --config configs/infer.yaml \
  --format 180-sbs-eqr --checkpoint artifacts/smoke/checkpoints/best.pt \
  --chunk-size 4 --tile-size 128 --precision auto --mask-threshold 0.5 \
  --save-preview artifacts/smoke/preview/run
```

Ghi đè nhanh config: `--chunk-size`, `--tile-size`, `--precision auto|bf16|fp16|fp32`, `--width/--height/--fps`, `--codec`, `--crf`, `--mask-threshold`, `--margin-deg`, `--feather-deg`, `--no-color-match`, `--strict-format`, `--device`; riêng train còn `--train-max-width` (giới hạn chiều rộng frame train).

- `--precision auto` dùng bf16 trên ROCm; nếu lỗi runtime sẽ fallback fp32 (bench) / xử lý OOM.
- OOM khi infer: tự tách đôi temporal chunk rồi giảm `tile_size` (tối thiểu 8); khi train: tự giảm nửa chunk và tích lũy gradient. Không crash im lặng.
- Video vào/ra được pipe qua ffmpeg theo chunk, không nạp toàn bộ video 6K/8K vào RAM.

## GUI

```bash
# Cách chuẩn (không mở terminal): click icon "Mosaic Restore" trên Desktop / menu ứng dụng
# hoặc từ terminal:
mosaic-restore
/opt/ai/venv/bin/python mosaic_gui.py

# Kiểm tra headless (CI/SSH):
xvfb-run -a -s "-screen 0 1366x768x24" /opt/ai/venv/bin/python mosaic_gui.py --self-test
# Self-test + chụp snapshot 3 tab để kiểm tra giao diện:
xvfb-run -a -s "-screen 0 1366x768x24" /opt/ai/venv/bin/python mosaic_gui.py --self-test-snapshots /tmp/mosaic_snaps
```

- **Giao diện studio hiện đại**: nền slate tối, font `Noto Sans` / `Noto Sans Mono`, header có icon + status pill GPU/VRAM, thanh điều hướng segmented (**Infer / Train / Projection Inspector**), card có accent bar, ô nhập bo góc, progress bar bo tròn, stat chips, metric tiles; layout grid cố định, **không scroll**, vừa 1366×768 (cửa sổ 1326×688) và 1920×1080 (1400×820).
- **Theo dõi phần cứng trực tiếp**: banner thiết bị ở cả tab **Infer** và **Train** (và status pill góc phải) tự cập nhật ~1 giây/lần khi app chạy (0.5 giây khi đang infer/train): **GPU %**, **VRAM đã dùng/tổng (GB)**, **nhiệt độ GPU (°C)**, **công suất GPU (W)**, **CPU %**, **nhiệt độ CPU (°C)**, **RAM đã dùng/tổng (GB)**, **Disk đã dùng/tổng (GB)** và **Swap đã dùng/tổng (GB)**. Dữ liệu đọc từ Linux sysfs/procfs (`/sys/class/drm/card*/device`, hwmon `amdgpu`/`k10temp`, `/proc/stat`, `/proc/meminfo`, `/proc/swaps`) + `shutil.disk_usage` cho disk, không gọi subprocess; cảm biến nào không có sẽ tự ẩn. Khi nhiệt độ GPU ≥ 85°C, CPU ≥ 90°C hoặc VRAM ≥ 92% thì chỉ số chuyển màu cảnh báo.
- **HiDPI / Xft.dpi**: GUI tự đo font metrics thực tế để suy ra hệ số `UI_SCALE`, scale toàn bộ padding/canvas/icon/kích thước cửa sổ; header, status pill, nút và preview co giãn theo nội dung nên không bị che/cắt chữ trên màn hình 3072×1920 với `Xft.dpi=192` (có thể ép hệ số bằng `MOSAIC_GUI_SCALE=2` nếu cần).
- **Không bao giờ mở terminal**: desktop entry có `Terminal=false`, `StartupWMClass=Mosaicrestore` (khớp `WM_CLASS` Tk tạo từ `tk.Tk(className="MosaicRestore")`), `Icon=io.github.mosaicrestore.MosaicRestore`; nút **Open Full Log** mở cửa sổ **LogViewer Toplevel ngay trong app** (auto-refresh 0.7 s, Copy Path, Close) — không dùng `xdg-open`/`subprocess`/editor ngoài.
- **Infer**: input/output, format preset, checkpoint, precision, W/H/FPS, chunk/tile, **Thr / Regions** (mask threshold + `max_regions` ROI cầu), codec/CRF, strict format, save preview PNG, ROCm device + VRAM, progress + 4 chips (Frames/Speed/ETA/Chunks), log 2 dòng + Open Full Log, preview 4 panel bo góc **Mask (tint xanh) | Spherical Patch | Restored (full eye) | Seam Diff**, Dry Run / Start Restore / Cancel.
- **Train**: config YAML, **Input video** (tự giải frame bằng ffmpeg), **Frame cache**, **Extract FPS / Max frames**, checkpoint dir, segmented mode (`fast_restorer` / `hq_inpaint`), epochs/steps (ô **STEP** mặc định `all` = mỗi epoch đi qua toàn bộ `train_chunks` còn lại; đặt số nhỏ như `2` khi thiếu thời gian), chunk/batch, **Mosaic regions MIN/MAX**, LR/precision, resume (`auto` = `last.pt`), ROCm device, 5 metric tiles (Epoch/Step, Train Loss, Val PSNR, Val SSIM, Mask F1), progress + chips (hiển thị riêng giai đoạn giải frame với FPS/ETA, tái sử dụng cache nếu cùng nguồn), log 2 dòng, card 3 stage spherical. Vẫn tương thích dataset frame PNG dựng sẵn nếu để trống Input video. Log file train của GUI ghi vào `/opt/mosaic-restore/artifacts/logs/train.log` khi app cài đủ quyền ghi (`--desktop-users`), hoặc tự fallback sang `~/MosaicRestore/logs/train.log` nếu thư mục cài chỉ đọc; Trainer cũng fallback tương tự nếu đường dẫn log trong config không ghi được.
- **Projection Inspector**: chọn adapter, nhiệt đồ **seam weight** trên miền cầu, lưới kinh/vĩ 30° (đường vàng lon 0° / lat 0°), click trong cầu để xem `d=(x,y,z)`, θ/φ, pixel mắt, valid domain, margin tới biên cầu và seam weight; marker + nhãn tọa độ.

## Kiểm thử & smoke

```bash
/opt/ai/venv/bin/python -m pytest -q tests
/opt/ai/venv/bin/python scripts/generate_smoke_data.py --out artifacts/smoke --height 128 --samples 2 --frames 6 --fps 8
```

## Lưu ý gfx1103

- **Không** đặt `PYTORCH_HIP_ALLOC_CONF=expandable_segments:True`: trên build ROCm 10.2 + PyTorch 2.15 gfx1103 hiện tại, biến này làm treo `model.to("cuda")`.
- `MIOPEN_LOG_LEVEL=3` được đặt trong tiến trình để ẩn cảnh báo thiếu CK grouped-conv (không ảnh hưởng tính đúng).
- GPU dùng chung RAM (~7.97 GB); model nên giữ ≤ 6–6.5 GB, đóng ứng dụng nặng khi train/infer video lớn.
- Checkpoint smoke hiện tại chỉ train 3 bước để kiểm chứng pipeline, **chưa phải model chất lượng sản xuất**; cần train dài hơn trên dataset thật để đạt chất lượng phục hồi.

## Mở rộng adapter

```python
from adapters import SphericalAdapter, AdapterSpec, register_adapter

class MyAdapter(SphericalAdapter):
    spec = AdapterSpec(name="my-format", stereo="mono", projection="equirectangular",
                       lon_fov_deg=360.0, lat_fov_deg=180.0, wrap_lon=True)
    # cài đặt split_eyes / combine_eyes (và directions nếu projection khác equirectangular)

register_adapter("my-format", MyAdapter)
```

Sau đó dùng `--format my-format` cho CLI/GUI; toàn bộ pipeline cầu, mask, ROI và blending tự động áp dụng theo adapter mới.
