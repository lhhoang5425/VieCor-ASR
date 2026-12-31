# AGENTS.md — Hướng dẫn & Định hướng Dự án VieCor-ASR

Tài liệu này là kim chỉ nam cho mọi AI Agent / LLM khi làm việc với repository **VieCor-ASR**. Vui lòng đọc kỹ để đi đúng kiến trúc, tiêu chuẩn kỹ thuật và lộ trình đã chốt, tránh tạo hướng phát triển khác gây nhiễu hoặc phá vỡ cấu trúc dự án.

---

## 1. Định vị & Phạm vi Dự án
- **Tên dự án:** `VieCor-ASR` (Vietnamese Correction for ASR)
- **Bài toán cốt lõi:** Hậu xử lý sửa lỗi nhận dạng giọng nói tiếng Việt (**ASR Post-Correction**) và chuẩn hóa phụ đề video (`.srt`) — khôi phục dấu thanh, sửa lỗi từ đồng âm (`d/gi/r`, `l/n`, `ch/tr`, `s/x`, hỏi/ngã), khôi phục viết hoa và dấu câu trong khi **bảo toàn 100% mốc thời gian (timestamps)**.
- **Định hướng:** Dự án AI/NLP thực chiến, có thể mở rộng từ chuẩn hóa phụ đề `.srt` sang các bài toán xử lý văn bản đầu ra ASR khác (biên bản họp, tổng đài, ghi chú giọng nói).

---

## 2. Kiến trúc & Tech Stack Hiện tại
- **Core Model:** Sequence-to-Sequence Transformer — `BARTpho` (kế thừa và fine-tune từ `bmd1905/vietnamese-correction-v2`).
- **Baselines đối chứng:**
  1. `Identity` (giữ nguyên đầu ra ASR).
  2. `Rule-based & SymSpell Dictionary`.
- **Serving & Utils:** `FastAPI` (`api/`), xử lý `.srt` (`src/srt_utils/`), đánh giá đa chiều (`src/evaluation/`: `WER`, `CER`, `BLEU`, `Exact Match`, `Edit-F1`, `ROUGE-L`).
- **Cấu trúc thư mục chuẩn (không tự ý xáo trộn):**
  - `api/`: FastAPI server (`/api/v1/correct-text`, `/correct-batch`, `/correct-srt-string`, `/correct-srt-file`, và mở rộng `/transcribe-and-correct` ở GD2).
  - `src/config/`: Cấu hình tập trung (`profiles.py` định nghĩa 3 gói phần cứng `small` / `base` / `large` + `auto_detect_profile()`).
  - `src/asr/`: *(Tùy chọn cho Mode Audio-to-SRT)* Wrapper gọi `faster-whisper` / `PhoWhisper` theo profile.
  - `src/data_processing/`: Sinh nhiễu (`noise_generator.py` với hồ sơ `whisper_like`, `asr_hard`), xây dựng corpus (`corpus_builder.py`), loader (`dataset_loader.py`), script tái lập Gold Test.
  - `src/models/`: Huấn luyện (`train_seq2seq.py`) và suy luận (`inference.py` hỗ trợ PyTorch FP16 và ONNX/CTranslate2 INT8).
  - `src/evaluation/`: Benchmark và so sánh giữa các lần chạy (`run_benchmark.py`, `compare_runs.py`).
  - `src/srt_utils/`: Parser và Re-composer cho `.srt`.
  - `requirements.txt` (lõi `VieCor-ASR` nhẹ, không ép cài Whisper) và `requirements-asr.txt` (tùy chọn `faster-whisper` cho Mode Audio-to-SRT).
  - `data/gold_test/`: Bộ kiểm thử chuẩn đa chiều (`gd1_basic`, `gd2_real_asr`, `control`).
  - `notebooks/`: Notebook huấn luyện trên Colab (Lần 1 → Lần 5).
  - `reports/`: Báo cáo kết quả benchmark.
  - `tests/`: Unit tests (`pytest`).
  - `local_docs/`: Thư mục **chỉ lưu ở local** (đã gitignore) chứa báo cáo, slide, đề cương và ghi chú nội bộ.

---

## 3. Lộ trình Phát triển Đã Chốt

### Quy ước phase cập nhật

- Phase 1 tương ứng GD1, chuẩn hóa câu đơn và cải thiện khôi phục dấu, viết hoa, dấu câu, chính tả. Làm trên main, kiểm tra control và bản test thực tế trước khi kết luận chất lượng.
- Phase 2 tương ứng GD2, dữ liệu ASR thật, context SRT và Audio-to-SRT. Nhánh development/phase2-real-asr dành cho phát triển tiếp.
- Phase 3 là VisionMate kết hợp giọng nói và thị giác máy tính. Làm tại worktree VisionMateAI trên nhánh project/visionmate-ai. Hai phase nội bộ trong tài liệu VisionMate là các mốc con của Phase 3.
- Giữ đường dẫn gd1_basic/gd2_real_asr hiện có để các benchmark cũ tái lập được. Checkpoint phải được ghi rõ tên và tác vụ khi đo hoặc demo.

### Giai đoạn 1 (GD1 — Đã hoàn thiện nền tảng)
- Huấn luyện và tinh chỉnh Seq2Seq (`BARTpho`) trên câu đơn (bộ dữ liệu 100k câu chuẩn hóa, 0% data leakage, có 10% mẫu sạch đối chứng).
- Đánh giá trên bộ Gold Test đa chiều (857 mẫu) và hoàn thiện FastAPI + SRT pipeline cơ bản.

### Giai đoạn 2 (GD2 — Trọng tâm mở rộng tiếp theo)
1. **Dữ liệu "tật thật" của Whisper (Real ASR Error Pairs):**
   - Chạy Whisper qua các bộ dataset giọng nói tiếng Việt có transcript chuẩn (`VIVOS`, `Common Voice Vietnamese`, `VietBud500`) để thu thập cặp `(Whisper Output, Ground Truth)` và fine-tune tiếp.
2. **Context-aware SRT Correction:**
   - Giải quyết bài toán phụ đề bị ngắt câu nửa chừng giữa các block timestamps bằng cách gom cửa sổ ngữ cảnh (sliding window 2–3 block liền kề) khi sửa, sau đó ánh xạ lại chính xác từng mốc thời gian gốc.
3. **2 Chế độ sử dụng & 3 Gói cấu hình phần cứng (Hardware Profiles):**
   - **2 Modes:** `Audio-to-SRT` (End-to-End: Audio/Video → Whisper → VieCor-ASR → Clean SRT) và `SRT-Only` (Standalone Corrector cho dev/user khác).
   - **3 Profiles (`src/config/profiles.py`):**
     - `small` (CPU / máy yếu): `whisper-small (int8)` + `VieCor-ASR-INT8` (ONNX / CTranslate2).
     - `base` (GPU phổ thông 4–8GB VRAM — mặc định khuyên dùng): `whisper-large-v3-turbo (int8_float16)` + `VieCor-ASR-FP16`.
     - `large` (GPU mạnh 12GB+ / Server): `whisper-large-v3` (hoặc `PhoWhisper-large`) + `VieCor-ASR-FP16 + Context-aware SRT` (+ tùy chọn LLM Pro Mode / benchmark so sánh WER/CER vs. độ trễ/chi phí).

---

## 4. Quy tắc Bất di Bất dịch (Guardrails cho AI Agent)
Khi chỉnh sửa code, dữ liệu hoặc đề xuất giải pháp, **BẮT BUỘC** tuân thủ:
1. **Bảo toàn Timestamps `.srt`:** Không bao giờ làm thay đổi, lệch hoặc mất mốc thời gian của file phụ đề gốc.
2. **Chống Data Leakage:** Không chia tập `train`/`val` theo vị trí dòng đơn thuần; phải khử trùng lặp và chia theo hash nội dung.
3. **Chống Over-Correction:** Luôn duy trì tỷ lệ mẫu sạch đối chứng (`clean -> clean`, ~10%) trong dữ liệu train và luôn kiểm tra trên tập `control` khi benchmark.
4. **Không tự ý đổi Stack / Cấu trúc:** Không thay thế `FastAPI`/`PyTorch`/`BARTpho` sang framework khác hoặc tái cấu trúc thư mục khi chưa được người dùng yêu cầu rõ ràng.
5. **Không đẩy tài liệu nội bộ lên Git:** Mọi báo cáo môn học, slide, ghi chú handoff chỉ đặt trong `local_docs/`.
6. **Không thêm `Co-authored-by` của bot/AI** vào git commit message.
7. **Kiểm chứng trước khi kết luận:** Sau khi sửa code trong `src/` hoặc `api/`, chạy `python -m pytest tests/` để đảm bảo không vỡ chức năng cũ.

---

## 5. Tài liệu & Repo Open-Source Tham khảo Chuẩn
- `bmd1905/vietnamese-correction`: Model nền BARTpho-syllable cho sửa lỗi tiếng Việt.
- `nrl-ai/nom-vn`: Tham khảo thiết kế benchmark đánh giá OOD (Out-of-Distribution).
- `VinAIResearch/BARTpho` & `vietai/ViT5`: Nền tảng Seq2Seq tiếng Việt.
- `bkai-research/bkai-gipformer-rs` (`bkai-foundation-models/bkai-gipformer-rs`): ASR tiếng Việt siêu nhẹ (~68M, Zipformer + Rust/ONNX) — tham khảo làm tùy chọn STT siêu nhanh trên CPU cho gói `small` (lưu ý license phi thương mại `CC BY-NC 4.0`) và tư duy tối ưu inference bằng ONNX/Rust.
- `Hyporadise` / `teamtee/LLM-ASR-Error-Correction`: Tham khảo hướng N-best hypotheses & LLM ASR Post-Correction (cho nhánh nghiên cứu/so sánh).

## 6. Tiến độ chung và bàn giao giữa các Agent

- Trước khi làm việc, đọc STATUS.md, kế hoạch local_docs/KE_HOACH_MAIN_VIECOR_ASR.md và bằng chứng được dẫn tới. Kiểm tra branch/worktree và git status thực tế.
- Sau mỗi đợt hoàn thành, khi bị chặn hoặc trước khi bàn giao, cập nhật STATUS với thời điểm, phase/branch, việc đã làm, việc còn dở, kết quả kiểm chứng, bước tiếp theo và đường dẫn run/log. Phân biệt kết quả lịch sử, kết quả mới và phần chưa xác minh.
- Giữ STATUS ngắn khoảng 20–30 dòng; lưu chi tiết trong nhật ký theo phase. Đọc lại file trước khi ghi để giữ cập nhật của Agent khác; không xóa tiến độ ngoài nhiệm vụ.
- Nếu thiếu STATUS hoặc bằng chứng, tìm vị trí thực tế và ghi rõ phần thiếu; không suy đoán kết quả. Cập nhật liên kết khi di chuyển tài liệu.
- STATUS.md nằm ở root cạnh AGENTS.md, dùng chung cho cả ba phase và có thể theo dõi bằng Git; chỉ ghi tiến độ tóm tắt không chứa thông tin nhạy cảm. Báo cáo và bằng chứng nội bộ vẫn ở local_docs, không đưa lên Git. Agent cùng workspace cần đọc lại file; khác máy/worktree cần đồng bộ tài liệu local riêng theo chỉ dẫn người dùng.
- STATUS không thay thế AGENTS.md hoặc chỉ dẫn mới nhất của người dùng. Không tự commit/push hoặc đồng bộ ra dịch vụ ngoài chỉ vì cập nhật trạng thái.
- Lưu Markdown bằng UTF-8 và đọc lại sau khi ghi để kiểm tra tiếng Việt; tránh pipeline shell làm mất dấu thành ký tự hỏi.
