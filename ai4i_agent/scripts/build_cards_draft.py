"""Extract Knowledge Cards (tables.json, glossary.json, and formula drafts) from Buoc_E_chunks_hoan_chinh."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from agent.schemas import load_config


def _parse_glossary_chunks(chunks: list[dict]) -> dict[str, dict]:
    """Parse bulleted glossary lines from c0601/c0602 and normalize known textbook spellings."""
    entries: dict[str, dict] = {}
    glossary_chunks = [c for c in chunks if c.get("part") == "glossary"]
    for c in glossary_chunks:
        for line in c["text"].splitlines():
            m = re.match(r"^\s*-\s+(.+?),\s*([\d,\s]+)\s*$", line)
            if not m:
                continue
            raw_term = m.group(1).strip()
            pages = [p.strip() for p in m.group(2).split(",") if p.strip()]
            # Extract "ACRONYM (Full Name)"
            paren = re.match(r"^([A-Za-z0-9/+\-]+)\s*\((.+)\)$", raw_term)
            if paren:
                abbr, full = paren.group(1).strip(), paren.group(2).strip()
                entries[abbr] = {
                    "abbr": abbr,
                    "full_name": full,
                    "pages": pages,
                    "aliases": [],
                }
                if "Manufactoring" in full:
                    fixed = full.replace("Manufactoring", "Manufacturing")
                    entries[abbr]["aliases"].append(fixed)
            else:
                entries[raw_term] = {
                    "abbr": raw_term,
                    "full_name": raw_term,
                    "pages": pages,
                    "aliases": [],
                }
    # Add common textbook abbreviations appearing across Chapters 1-5
    extra_terms = {
        "FDL": ("Fieldbus Data Link (tầng liên kết dữ liệu PROFIBUS)", ["149"]),
        "FMS": ("Fieldbus Message Specification (PROFIBUS-FMS)", ["149"]),
        "DP": ("Decentralized Periphery (PROFIBUS-DP)", ["149"]),
        "PA": ("Process Automation (PROFIBUS-PA)", ["149"]),
        "LAS": ("Link Active Scheduler (Foundation Fieldbus)", ["227"]),
        "VCR": ("Virtual Communication Relationship (Foundation Fieldbus)", ["227"]),
        "VFD": ("Virtual Field Device (PROFIBUS-FMS)", ["145"]),
        "DDLM": ("Direct Data Link Mapper (PROFIBUS-DP)", ["152"]),
        "SAP": ("Service Access Point", ["41"]),
        "LSAP": ("Link Service Access Point", ["149"]),
        "CSMA/CD": ("Carrier Sense Multiple Access with Collision Detection", ["63"]),
        "CSMA/CA": ("Carrier Sense Multiple Access with Collision Avoidance", ["65"]),
        "CRC": ("Cyclic Redundancy Check", ["73"]),
        "NRZ": ("Non-Return to Zero", ["91"]),
        "RZ": ("Return to Zero", ["91"]),
        "APM": ("Alternating Pulse Modulation (AS-i)", ["209"]),
        "BEB": ("Binary Exponential Backoff (Ethernet)", ["230"]),
    }
    for abbr, (full, pages) in extra_terms.items():
        if abbr not in entries:
            entries[abbr] = {"abbr": abbr, "full_name": full, "pages": pages, "aliases": []}
    return entries


def _build_tables_json(chunks: list[dict], idx: dict) -> list[dict]:
    """Collect all 24 type=='table' chunks plus any chunk referenced in index['bang']."""
    by_id = {c["id"]: c for c in chunks}
    bang_reverse: dict[str, str] = {}
    for table_no, meta in idx.get("bang", {}).items():
        bang_reverse[meta["chunk_id"]] = table_no

    table_chunks = [c for c in chunks if c.get("type") == "table"]
    seen = {c["id"] for c in table_chunks}
    for cid in bang_reverse:
        if cid not in seen and cid in by_id:
            table_chunks.append(by_id[cid])
            seen.add(cid)

    records = []
    for c in sorted(table_chunks, key=lambda x: x["seq"]):
        records.append({
            "chunk_id": c["id"],
            "table_ids": c.get("table_ids", []),
            "bang_key": bang_reverse.get(c["id"], ""),
            "section": c.get("breadcrumb", ""),
            "page_print": c.get("page_print", []),
            "page_pdf": c.get("page_pdf", []),
            "citation": c.get("citation", ""),
            "context_note": c.get("context_note", ""),
            "verify_note": c.get("verify_note", ""),
            "text": c["text"],
        })
    return records


def _build_formulas_md(chunks: list[dict], idx: dict) -> str:
    """Compile compact python_calc cheat sheet + 15 cong_thuc + 10 bai_giai_mau chunks."""
    by_id = {c["id"]: c for c in chunks}
    lines = [
        "# Knowledge Card: Công thức & Bài giải mẫu (Giáo trình Mạng truyền thông công nghiệp)",
        "",
        "> Nguồn kiểm chứng trực tiếp từ `Buoc_E_chunks_hoan_chinh` (15 chunk `cong_thuc` + 10 chunk `bai_giai_mau`).",
        "",
        "## 0. Bảng tra nhanh công thức & hàm python_calc",
        "",
        "| Chủ đề | Công thức / Quy ước | Hàm `python_calc` | Trang sách |",
        "|---|---|---|---|",
        "| Thời gian bit & tốc độ bit | `T_B = 1/v ; v = f·n` | `t_bit(v_bps)` | 18 (`c0040`) |",
        "| Thời gian lan truyền | `T_S = l/(k·c) ≈ l/200_000_000` (`k=0,67`) | `t_prop(length_m, k=0.67)` | 19 (`c0041`) |",
        "| Điều kiện CSMA/CD | `l·v < 10^8·n` (`n` = chiều dài khung bit) | `csma_cd_max_len(v_bps, n_bits)` | 64, 228 (`c0136`) |",
        "| Điều kiện CSMA/CA | `l·v < 10^8` (`T_B > 2T_S`) | `csma_ca_max_len(v_bps)` | 65 (`c0140`) |",
        "| Thời gian trung bình giữa lỗi | `T_MTBF = n/(v·R)` | `mtbf_seconds(n_bits, v_bps, ber)` | 68 (`c0146`) |",
        "| Hiệu suất truyền dữ liệu | `E = m·(1-p)^n / n` | `efficiency_e(m_data_bits, n_total_bits, ber)` | 69 (`c0149`) |",
        "| Parity 1 chiều & 2 chiều | Chẵn/lẻ; parity 2D có `d_H = 4` | `parity(bits, mode)` / `parity_2d(rows)` / `hamming_distance(a, b)` | 70–72 (`c0155`, `c0162`) |",
        "| CRC (đa thức nhị phân) | Thêm `deg(G)` bit `0` vào `I`, chia XOR cho `G` | `crc_remainder(data, poly, pad=False)` / `crc_verify(rx, poly)` | 73–74 (`c0169`) |",
        "| Nhồi bit (Bit Stuffing) | Sau `n=5` bit `1` liên tiếp chèn `0` | `bit_stuff(bits, n=5)` / `bit_destuff(bits, n=5)` | 75 (`c0172`) |",
        "| Điện áp chế độ chung RS-485 | `V_CM = (V_A + V_B)/2` | `(v_a + v_b) / 2` | 84–85 (`c0197`) |",
        "| Khẩu độ số sợi quang | `sin(phi) = sqrt(n1^2 - n2^2)` | `fiber_na(n1, n2)` | 108 (`c0264`) |",
        "| Nyquist & Shannon | `2·H·log2(X)` và `H·log2(1 + S/N)` | `nyquist_rate(bw_hz, X)` / `shannon_capacity(bw_hz, snr)` | 102–103 (`c0245`) |",
        "| Chu kỳ bus AS-i | `so_buc_dien * 25 bit * 6 us` (31 slave -> 33 bức điện -> 4,95 ms) | `asi_cycle_ms(num_telegrams)` | 210 (`c0499`) |",
        "| Hiệu suất Ethernet & BEB | `1/(1 + 2·e·v·l/(c·n))` ; `p(i) = p(i-1)/2^(i-1)` | `ethernet_efficiency(l, v, n)` / `beb_collision_prob(i)` | 230 (`c0543`) |",
        "",
        "## 1. Bảng tra chi tiết 15 nhóm công thức trong giáo trình",
        "",
    ]
    for cid, meta in idx.get("cong_thuc", {}).items():
        c = by_id.get(cid, {})
        lines.append(f"### `{cid}` — {c.get('breadcrumb', '')} (tr. in {', '.join(meta.get('trang_in', []))})")
        lines.append(f"- **Mô tả:** {meta.get('mo_ta', '')}")
        lines.append(f"- **Số công thức khối:** {meta.get('so_cong_thuc', 0)}")
        lines.append("")
        lines.append(c.get("text", "").strip())
        lines.append("")

    lines.extend(["## 2. 10 Bài giải mẫu chuẩn hóa (trích nguyên văn giáo trình)", ""])
    for cid, meta in idx.get("bai_giai_mau", {}).items():
        c = by_id.get(cid, {})
        lines.append(f"### `{cid}` (tr. in {', '.join(meta.get('trang_in', []))})")
        lines.append(f"- **Tóm tắt:** {meta.get('mo_ta', '')}")
        lines.append("")
        lines.append(c.get("text", "").strip())
        lines.append("")

    return "\n".join(lines).strip() + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Knowledge Cards from Buoc_E_chunks_hoan_chinh.")
    parser.add_argument("--config", default=None, help="Path to config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    data_dir = Path(cfg["paths"]["data_dir"])
    cards_dir = Path(cfg["paths"]["cards_dir"])
    cards_dir.mkdir(parents=True, exist_ok=True)

    chunks = [json.loads(l) for l in (data_dir / "chunks.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    idx = json.loads((data_dir / "index_hinh_bang_muc.json").read_text(encoding="utf-8"))

    tables = _build_tables_json(chunks, idx)
    glossary = _parse_glossary_chunks(chunks)
    formulas_md = _build_formulas_md(chunks, idx)

    (cards_dir / "tables.json").write_text(json.dumps(tables, ensure_ascii=False, indent=2), encoding="utf-8")
    (cards_dir / "glossary.json").write_text(json.dumps(glossary, ensure_ascii=False, indent=2), encoding="utf-8")
    (cards_dir / "formulas.md").write_text(formulas_md, encoding="utf-8")

    print(f"Generated cards in {cards_dir}:")
    print(f"  tables.json: {len(tables)} records")
    print(f"  glossary.json: {len(glossary)} entries")
    print(f"  formulas.md: {len(formulas_md)} chars")


if __name__ == "__main__":
    main()
