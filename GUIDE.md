# Mosaic Restore — Hướng dẫn tham số & chỉ số (Train/Infer)

Tài liệu này giải thích **từng tham số/chỉ số trong app** và tác động khi tăng/giảm:
- tốc độ
- gánh nặng phần cứng (CPU/RAM/VRAM)
- chất lượng xử lý (infer)
- chất lượng học (train)

> Mặc định an toàn cho máy AMD gfx1103 (iGPU, RAM dùng chung): `precision=fp32`, `max_width=512`, `batch=1`, `chunk=4`, `lookahead=2`.

---

## 1. Tham số Train (GUI/CLI)

### 1.1 Input video / Dataset
- **Input video**: video VR sạch (không mosaic), dùng làm nguồn học. App sẽ tự tạo mosaic giả (synthetic) để học khôi phục.
- **SOURCE_TYPE = clean**: dùng video sạch + mosaic giả → train cả mask + restore (khuyến nghị).
- **SOURCE_TYPE = censored**: dùng video đã có mosaic để train mask (mask-only/pseudo-label). Không phù hợp để học khôi phục full nếu không có ground truth sạch.
- **MASK_ONLY**:
  - Bật: chỉ tối ưu loss mask (phát hiện vùng mosaic). Nhanh nhẹ hơn một chút, không cải thiện phần khôi phục.
  - Tắt: train cả mask + restore.
  - Tác động: bật giúp tập trung học detector; tắt mới cải thiện chất lượng khử mosaic.

### 1.2 Epochs / Steps per epoch
- **Epochs**: số vòng lặp qua lịch train.
  - Tăng: học lâu hơn, có thể tốt hơn nhưng dễ quá khớp (overfit) nếu dữ liệu ít.
  - Giảm: nhanh nhưng có thể chưa đủ.
- **Steps per epoch** (`all` hoặc số):
  - `all` (0): đi hết các chunk trong dataset mỗi epoch.
  - Số cụ thể: giới hạn bước/epoch.
  - Tăng: nhiều cập nhật hơn, nặng thời gian hơn.
  - Giảm: nhanh, nhưng học ít.

### 1.3 Chunk / Batch
- **Chunk (CH, `chunk_size`)**: số frame liên tiếp trong một mẫu train (ngữ cảnh thời gian).
  - Tăng: model thấy chuyển động dài hơn (tốt cho temporal), nhưng tốn VRAM/RAM và chậm hơn mỗi step.
  - Giảm: nhẹ hơn, nhưng kém ngữ cảnh chuyển động.
  - Đây **không phải nút tăng tốc** chính.
- **Batch (B, `batch_size`)**: số chunk xử lý cùng lúc trong 1 step.
  - Tăng: tận dụng GPU tốt hơn → thường nhanh hơn về throughput; nhưng tốn VRAM nhiều hơn. Có thể đổi nhẹ động lực học (gradient mượt hơn).
  - Giảm: an toàn VRAM, nhưng GPU có thể bị nhàn rỗi.

### 1.4 Max width (W) / Lookahead (K)
- **Max width (`max_width`)**: bề ngang tối đa frame khi train (frame lớn sẽ được thu nhỏ theo tỉ lệ).
  - Tăng: giữ chi tiết hơn → chất lượng tiềm năng tốt hơn, nhưng VRAM/RAM/tính toán tăng rất nhanh (gần theo bình phương độ phân giải). Dễ OOM/treo GPU.
  - Giảm: nhanh/nhẹ hơn, an toàn hơn; quá nhỏ sẽ mất chi tiết.
  - Không đổi độ phân giải video gốc; chỉ đổi kích thước train nội bộ.
- **Lookahead (K, `lookahead_chunks`)**: số chunk đệm trước trong RAM (cửa sổ trượt).
  - Tăng: đỡ phải decode lại, có thể mượt hơn; nhưng tốn RAM.
  - Giảm: tiết kiệm RAM (quan trọng khi video 4K/8K), có thể chậm hơn chút do decode lại.
  - Không phải tham số chất lượng model.

### 1.5 Mosaic regions (MIN/MAX)
- **MIN/MAX regions**: số vùng mosaic giả (synthetic) tối thiểu/tối đa khi tạo dữ liệu train.
  - Tăng MAX: model học xử lý nhiều vùng hơn (phù hợp clip có nhiều mosaic).
  - Giảm MAX: dễ học hơn nhưng gặp clip nhiều vùng có thể bỏ sót.
  - Nên đặt MAX gần mức thực tế (vd 20). Train chỉ với 10 vùng thì gặp 20 vùng thường kém ổn.

### 1.6 LR / Precision
- **LR (learning rate)**: tốc độ cập nhật trọng số.
  - Tăng quá: học nhanh nhưng dễ dao động/hỏng.
  - Giảm quá: ổn định nhưng học chậm.
- **Precision**:
  - `fp32`: chậm/nặng hơn, **ổn định và chính xác số học hơn** (mặc định khuyến nghị, đặc biệt gfx1103).
  - `fp16`: nhanh/nhẹ hơn trên GPU hỗ trợ tốt (T4), có thể có sai khác số rất nhỏ.
  - `bf16`: có thể nhanh trên GPU phù hợp, nhưng gfx1103 có thể không ổn định.

### 1.7 Resume
- **Resume** (`auto` / đường dẫn `.pt` / trống): tiếp tục train từ checkpoint.
  - `auto`: dùng `last.pt` trong checkpoint dir.
  - Dùng cùng kiến trúc model để tương thích. Đổi kiến trúc (mode/base/patch) sẽ không load được.

### 1.8 Checkpoint dir / Output
- Checkpoint lưu: `best.pt`, `last.pt`, `history.json`.
  - `best.pt`: tốt nhất theo validation.
  - `last.pt`: mới nhất để resume.
  - `history.json`: lịch sử metric.

---

## 2. Tham số Infer (GUI/CLI)

### 2.1 Input/Output/Checkpoint
- **Input**: video cần khử mosaic (VR SBS equirectangular).
- **Output**: video kết quả.
- **Checkpoint**: chọn `best.pt` (thường tốt nhất) hoặc `last.pt`.

### 2.2 Format
- `180-sbs-eqr`: VR 180° side-by-side equirectangular (mặc định).
- `360-mono-eqr`: 360° mono equirectangular.
Phải chọn đúng format video.

### 2.3 Chunk / Tile
- **Chunk**: số frame xử lý mỗi lần.
  - Tăng: throughput tốt hơn, tận dụng GPU hơn; tốn VRAM hơn.
  - Giảm: an toàn VRAM.
- **Tile**: kích thước ô chia nhỏ khi xử lý vùng lớn.
  - Tăng: ít ô hơn → có thể nhanh hơn; tốn VRAM hơn.
  - Giảm: nhẹ VRAM hơn nhưng chậm hơn.

### 2.4 Mask thr / Max regions
- **Mask threshold**: ngưỡng nhận vùng mosaic.
  - Tăng: chặt hơn, ít dương tính giả; có thể bỏ sót mosaic mờ.
  - Giảm: bắt nhạy hơn; có thể bắt nhầm vùng không phải mosaic.
- **Max regions**: số vùng mosaic tối đa xử lý mỗi frame/mắt.
  - Tăng: xử lý được clip nhiều vùng hơn; tốn thêm chút xử lý.
  - Giảm: nhanh hơn chút nhưng có thể bỏ sót vùng.

### 2.5 Width/Height/FPS
- **W/H**: độ phân giải output.
  - Đặt thấp hơn input: nhanh/nhẹ hơn nhưng output nhỏ hơn (mất độ phân giải).
  - Để trống: giữ theo input.
- **FPS**: để trống giữ theo input.

### 2.6 Codec/CRF/Precision
- **Codec**: `libx264` (CPU, tương thích), `h264_nvenc/hevc_nvenc` (GPU NVIDIA).
- **CRF**: chất lượng nén.
  - Thấp hơn (vd 16): chất lượng cao hơn, file lớn hơn.
  - Cao hơn (vd 23): file nhỏ hơn, chất lượng thấp hơn.
- **Precision**: như phần train (`fp32` ổn định nhất).

---

## 3. Chỉ số trong log / tiến trình

### 3.1 Train
- **epoch/epochs**: epoch hiện tại / tổng.
- **step/global_step**: bước hiện tại / tổng (và tổng tích lũy).
- **loss (total)**: tổng loss; càng thấp nói chung càng khớp dữ liệu train, nhưng cần xem val.
- **charb/charbonnier**: lỗi tái tạo ảnh (L1/Charbonnier). Thấp hơn = khôi phục gần target hơn.
- **mask**: lỗi mask (BCE/dice/boundary tổng hợp). Thấp hơn = phát hiện vùng mosaic tốt hơn.
- **lr**: learning rate hiện tại.
- **t=...ms**: thời gian 1 step. Cao = chậm/nặng.
- **chunk=...**: chunk size thực dùng (có thể giảm khi OOM).
- **ETA**: thời gian còn lại ước tính.

### 3.2 Validation / chất lượng
- **psnr**: chất lượng tái tạo (cao hơn tốt hơn). Chỉ so sánh tương đối trên cùng thiết lập.
- **ssim**: độ tương đồng cấu trúc (cao hơn tốt hơn).
- **mask_f1**: chất lượng phát hiện mask (cao hơn tốt hơn).
- **edge_sharpness**: độ sắc nét biên.
- **seam_error**: lỗi đường nối/seam (thấp hơn tốt hơn, quan trọng với VR equirectangular).

### 3.3 Infer
- **frames / total**: số frame đã xử lý / tổng.
- **fps**: tốc độ xử lý frame/giây.
- **ETA**: thời gian còn lại.
- **regions/frame counts**: số vùng mosaic phát hiện mỗi frame (khi có). Giúp kiểm tra detector.
- **OOM reductions**: hệ thống tự giảm tile/chunk khi thiếu VRAM.

---

## 4. Chọn cấu hình nhanh

### 4.1 An toàn (máy yếu / gfx1103 / 16GB RAM)
- Train: `fp32`, `max_width=512`, `chunk=4`, `batch=1`, `lookahead=1-2`
- Infer: `fp32`, `chunk=1-2`, `tile=64`, giữ W/H gốc nếu đủ VRAM

### 4.2 Nhanh hơn (T4 16GB / GPU đủ VRAM)
- Train: `fp16`, `batch=2-4` (giữ `max_width` để giữ chất lượng)
- Infer: `fp16`, `chunk=2-4`, `tile=128-256`
- Nếu OOM: giảm `batch/chunk/tile` trước.

### 4.3 Chất lượng tốt hơn
- Dữ liệu đa dạng (nhiều clip), `max_regions` đúng thực tế.
- Train đủ lâu nhưng theo dõi `val psnr/ssim/mask_f1`.
- Giữ `max_width` đủ lớn cho VRAM cho phép.
- Không đánh giá chỉ bằng loss train; xem cả preview/output thật.

---

## 5. Câu hỏi thường gặp

- **Train nhiều có chắc tốt?** Không chắc. Cần xem val metric và preview. Quá nhiều trên ít dữ liệu có thể overfit.
- **1 clip nhiều lần hay nhiều clip?** Nhiều clip đa dạng tốt hơn.
- **Đổi `max_regions` có cần checkpoint mới?** Không.
- **Đổi `mode/base_channels/patch_channels` có cần checkpoint mới?** Có (khác kiến trúc).
- **Checkpoint train fp16 có infer fp32 được không?** Được.
