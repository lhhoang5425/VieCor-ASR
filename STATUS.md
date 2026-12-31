# Trạng thái chung VieCor-ASR

Cập nhật: 31/12/2026 (Asia/Bangkok). Người cập nhật: Codex.

## Phạm vi hiện tại
- Phase 1 trên main; kiểm tra branch/worktree và git status trước khi sửa.
- Phase 2: development/phase2-real-asr; Phase 3: project/visionmate-ai, worktree VisionMateAI.
- Chưa chốt nghiệm thu P1; không tự thêm LLM hoặc chuyển phase.

## Kết quả lịch sử đã đối chiếu với artifact hiện có
- Checkpoint: checkpoints/viecor_lan4; giải mã ràng buộc và thống kê cụm từ.
- Thiếu dấu thanh: 17/30 → 24/30 (8 cải thiện, 1 hồi quy); [run chẩn đoán](local_docs/phase1/benchmarks/live_runs/20261230T091200Z_encoder_strip_and_abbr/).
- Run 20261230T142600Z_confirm_300_final: Lần 4 +lex WER 2,59%, EM 205/300; bmd +lex WER 12,03%, EM 188/300.
- Bộ 300 là regression đã quan sát; đầu ra giống bản trước encoder stripping 300/300, không phải holdout độc lập.
- Log ghi pytest 80 passed và validation HTTP 3/3; chưa chạy lại trong lần cập nhật STATUS này.
- Bằng chứng: [run 300 câu](local_docs/phase1/benchmarks/experiments/20261230T142600Z_confirm_300_final/), [metrics](local_docs/phase1/benchmarks/experiments/20261230T142600Z_confirm_300_final/metrics_summary.json).
- Nhật ký: [LICH_SU_CAI_TIEN_P1.md](local_docs/phase1/reports/LICH_SU_CAI_TIEN_P1.md).
- Báo cáo: [HTML](local_docs/phase1/reports/BAO_CAO_TONG_KET_PHASE1_VIECOR_ASR.html), [PDF](local_docs/phase1/reports/BAO_CAO_TONG_KET_PHASE1_VIECOR_ASR.pdf).

## Còn dở và bước tiếp theo
- P1 còn sai dấu/ngữ nghĩa, văn nói và sửa thừa câu sạch; chưa có kết quả BARTpho gốc.
- Manifest bmd vẫn đặt revision 40 ký tự trong weights_sha256; cần sửa metadata, giữ truy vết lịch sử.
- Kiểm tra ô tốc độ PDF từng dùng số lịch sử 518→618 ms thay vì run mới khoảng 549→648 ms.
- Đọc bằng chứng và cập nhật của Agent khác trước khi xác nhận lỗi còn tồn tại.
- Kế hoạch: [tổng](local_docs/KE_HOACH_MAIN_VIECOR_ASR.md), [P1](local_docs/phase1/reports/KE_HOACH_CAI_TIEN_P1.md). Tài liệu cũ còn đường dẫn trước di chuyển; ưu tiên liên kết hiện tại trong STATUS.
- Workspace có thay đổi chưa commit và tài liệu người dùng; không ghi đè hoặc stage toàn bộ.
- Mỗi Agent cập nhật khi hoàn thành, bị chặn hoặc bàn giao, kèm thời điểm và bằng chứng.
- STATUS ở root dùng chung cho P1, P2 và P3; khi chuyển phase tiếp tục cập nhật file này. Bằng chứng nội bộ trong local_docs không được Git đồng bộ.
