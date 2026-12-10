"""Integration tests for Dual I/O FastAPI/UI (zero CDN), CLI batch, and Docker data staging."""

from __future__ import annotations

import json
import shutil
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from fastapi.testclient import TestClient

from index.build_index import build_indexes
from run_inference import create_app, run_cli_batch
from scripts.stage_docker_data import REQUIRED_FILES, stage_data


def _local_workdir() -> Path:
    p = Path("ai4i_agent") / ".pytest_cache" / f"run_{uuid.uuid4().hex[:8]}"
    p.mkdir(parents=True, exist_ok=True)
    return p


def _start_mock_vllm():
    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            schema_props = (
                body.get("response_format", {}).get("json_schema", {}).get("schema")
                or body.get("guided_json", {})
            ).get("properties", {})
            if "python_code" in schema_props:
                content = json.dumps({
                    "reasoning": "CSMA/CA l*v < 1e8 => csma_ca_max_len(1e6)",
                    "formula": "l < 1e8 / v",
                    "unit_note": "m",
                    "python_code": "result = csma_ca_max_len(1_000_000)",
                })
            elif "judgements" in schema_props:
                content = json.dumps({
                    "reasoning": "Option check",
                    "judgements": {"a": {"is_true": True, "evidence": "ok"}},
                    "confidence": "high",
                    "answer": ["a"],
                })
            else:
                content = json.dumps({
                    "reasoning": "10BASE-T dùng hình sao và cáp xoắn cặp",
                    "chunk_id": "c0532",
                    "evidence": "10BASE-T",
                    "confidence": "high",
                    "answer": ["a"],
                })
            raw = json.dumps({"choices": [{"message": {"content": content}}]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, format, *args):
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    return server


def test_fastapi_single_process_api_and_zero_cdn_ui():
    build_indexes(lexical_only=True)
    server = _start_mock_vllm()
    port = server.server_address[1]
    tmp_path = _local_workdir()
    try:
        # Write temp config pointing to mock vLLM
        base_cfg = Path("ai4i_agent/config.yaml").read_text(encoding="utf-8")
        tmp_cfg = tmp_path / "config.yaml"
        patched = base_cfg.replace("http://127.0.0.1:8000/v1", f"http://127.0.0.1:{port}/v1")
        # Anchor relative paths to real ai4i_agent root
        real_root = Path("ai4i_agent").resolve()
        patched = (
            patched.replace("../Buoc_E_chunks_hoan_chinh", str((real_root.parent / "Buoc_E_chunks_hoan_chinh").as_posix()))
            .replace('"cards"', f'"{(real_root / "cards").as_posix()}"')
            .replace('"index"', f'"{(real_root / "index").as_posix()}"')
            .replace('"models"', f'"{(real_root / "models").as_posix()}"')
        )
        tmp_cfg.write_text(patched, encoding="utf-8")

        app = create_app(config_path=str(tmp_cfg), load_neural=False)
        with TestClient(app) as client:
            h = client.get("/health")
            assert h.status_code == 200
            assert h.json()["chunks_loaded"] == 579

            ui = client.get("/")
            assert ui.status_code == 200
            assert "http://" not in ui.text and "https://" not in ui.text
            assert 'data-type="multi"' in ui.text and 'data-type="tf"' in ui.text

            ans = client.post(
                "/answer",
                json={"question": "Chuẩn nào dùng cáp xoắn cặp?\na) 10BASE-T\nb) 10BASE2\nc) 10BASE5\nd) Token Ring"},
            )
            assert ans.status_code == 200
            data = ans.json()
            assert data["answer"] == ["a"]
            assert len(data["citations"]) >= 1

            # Explicit question_type override via POST /answer
            ans_multi = client.post(
                "/answer",
                json={
                    "question": "Các chuẩn dùng RS-485?\na) PROFIBUS\nb) Modbus\nc) AS-i\nd) CAN",
                    "question_type": "multi",
                },
            )
            assert ans_multi.status_code == 200
            assert ans_multi.json()["question_type"] == "multi"

            # Oversized question rejected cleanly with 422/400 and no stack trace
            bad = client.post("/answer", json={"question": "x" * 5000})
            assert bad.status_code in (400, 422)
    finally:
        server.shutdown()
        server.server_close()
        shutil.rmtree(tmp_path, ignore_errors=True)


def test_cli_batch_mode_and_docker_data_staging():
    server = _start_mock_vllm()
    port = server.server_address[1]
    tmp_path = _local_workdir()
    try:
        base_cfg = Path("ai4i_agent/config.yaml").read_text(encoding="utf-8")
        real_root = Path("ai4i_agent").resolve()
        tmp_cfg = tmp_path / "config.yaml"
        patched = (
            base_cfg.replace("http://127.0.0.1:8000/v1", f"http://127.0.0.1:{port}/v1")
            .replace("../Buoc_E_chunks_hoan_chinh", str((real_root.parent / "Buoc_E_chunks_hoan_chinh").as_posix()))
            .replace('"cards"', f'"{(real_root / "cards").as_posix()}"')
            .replace('"index"', f'"{(real_root / "index").as_posix()}"')
            .replace('"models"', f'"{(real_root / "models").as_posix()}"')
        )
        tmp_cfg.write_text(patched, encoding="utf-8")

        sample_in = tmp_path / "in.jsonl"
        sample_in.write_text(
            "\n".join(Path("ai4i_agent/eval/smoke_20.jsonl").read_text(encoding="utf-8").splitlines()[:2]) + "\n",
            encoding="utf-8",
        )
        sample_out = tmp_path / "out.jsonl"
        n = run_cli_batch(sample_in, sample_out, config_path=str(tmp_cfg), load_neural=False)
        assert n == 2
        out_rows = [json.loads(l) for l in sample_out.read_text(encoding="utf-8").splitlines() if l.strip()]
        assert len(out_rows) == 2
        assert out_rows[1]["is_calc"] is True
        assert "csma_ca_max_len" in out_rows[1]["python_trace"]

        staged = stage_data(dst_dir=tmp_path / "staged_data")
        for fname in REQUIRED_FILES:
            assert (staged / fname).exists()
    finally:
        server.shutdown()
        server.server_close()
        shutil.rmtree(tmp_path, ignore_errors=True)
