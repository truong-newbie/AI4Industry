# AI4Industry 2026 Offline RAG + <=7B Agent

Hướng dẫn build và chạy container hoàn toàn offline (`--network none`).

## 1. Chuẩn bị dữ liệu & trọng số trước khi build Docker

```powershell
# 1. Stage 3 file JSONL/JSON từ ../Buoc_E_chunks_hoan_chinh vào ai4i_agent/data/
python ai4i_agent/scripts/stage_docker_data.py

# 2. Tải trọng số đã pin commit SHA (kiểm tra tổng tham số <= 7.00B)
python ai4i_agent/scripts/download_models.py

# 3. Dựng sẵn chỉ mục BM25 + FAISS
python ai4i_agent/index/build_index.py --config ai4i_agent/config.yaml
```

## 2. Build Docker image

```powershell
docker build -t ai4i-agent:2026 ./ai4i_agent
```

## 3. Chạy kiểm tra 100% offline (`--network none`)

- **Chế độ mặc định (API + Web UI cổng 8080, profile `16gb_safe`):**
```powershell
docker run -d --gpus all --network none -p 8080:8080 -e MODEL_PROFILE=16gb_safe ai4i-agent:2026
```
- **Chế độ batch CLI (mount bộ câu hỏi bên ngoài vào container):**
```powershell
docker run --rm --gpus all --network none `
  -v "${PWD}\ai4i_agent\eval:/mnt/eval:ro" `
  -v "${PWD}\out:/out" `
  -e MODEL_PROFILE=16gb_safe `
  ai4i-agent:2026 `
  python3 run_inference.py --mode cli --input /mnt/eval/smoke_20.jsonl --output /out/smoke_out.jsonl
```
- **Nếu máy thi đấu BTC có GPU >= 24GB VRAM:** chỉ cần đổi `-e MODEL_PROFILE=24gb_high` (dùng chung bộ weights đã đóng gói).
