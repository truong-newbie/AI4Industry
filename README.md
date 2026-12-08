# AI4Industry

Hệ thống hỏi–đáp **RAG + LLM ≤ 7.00B** chạy **100% offline** cho cuộc thi **AI4Industry Challenge 2026** trên giáo trình *Mạng truyền thông công nghiệp* (Hoàng Minh Sơn, 2006).

## Cấu trúc thư mục

- `Buoc_E_chunks_hoan_chinh/` — Bộ dữ liệu tri thức đã số hóa & kiểm định (`579` chunks, `210` parents, `index_hinh_bang_muc.json`).
- `ai4i_agent/` — Mã nguồn hệ thống Hybrid RAG + công cụ tính `python_calc` + đánh giá + đóng gói Docker offline (chi tiết xem [ai4i_agent/README.md](ai4i_agent/README.md)).
