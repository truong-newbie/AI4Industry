"""Bước E: làm giàu metadata + liên kết chéo cho chunk. KHÔNG đổi trường `text`."""
import json, re, os, collections

IN = "/home/claude/out/stepB"
OUT = "/home/claude/out/stepE"
os.makedirs(OUT, exist_ok=True)
C = [json.loads(x) for x in open(f"{IN}/chunks.jsonl", encoding='utf-8')]
P = [json.loads(x) for x in open(f"{IN}/parents.jsonl", encoding='utf-8')]
BOOK = "Hoàng Minh Sơn, Mạng truyền thông công nghiệp"

# ---------- mô tả công thức (chỉ để embed; viết tay, bám theo nội dung chunk) ----------
FORMULA_NOTE = {
    "c0040": "Công thức tính thời gian bit T_B: bằng nghịch đảo của tốc độ truyền v (hay tần số f).",
    "c0041": "Công thức tính thời gian lan truyền tín hiệu T_S từ chiều dài đường truyền l, hệ số vận tốc k và tốc độ ánh sáng c.",
    "c0043": "Công thức tính hệ số vận tốc k theo hằng số điện môi, và giá trị thời gian lan truyền T_S (giây) bằng chiều dài (mét) chia 200.000.000.",
    "c0136": "Điều kiện ràng buộc của CSMA/CD: thời gian gửi bức điện phải lớn hơn hai lần thời gian lan truyền, dẫn tới quan hệ giữa chiều dài cáp l, tốc độ truyền v và chiều dài bức điện n (l·v < 100.000.000·n).",
    "c0140": "Điều kiện ràng buộc của CSMA/CA: thời gian bit phải lớn hơn hai lần thời gian lan truyền, dẫn tới l·v < 100.000.000.",
    "c0146": "Công thức tính thời gian trung bình giữa hai lần lỗi T_MTBF từ chiều dài bức điện n, tốc độ truyền v và tỉ lệ lỗi còn lại R.",
    "c0149": "Công thức tính hiệu suất truyền dữ liệu E từ số bit dữ liệu m, chiều dài bức điện n và xác suất lỗi bit p.",
    "c0197": "Công thức tính điện áp chế độ chung V_CM của truyền dẫn chênh lệch, gồm điện áp lệch V_OS, nhiễu V_NOISE và chênh lệch điện thế đất V_GPD.",
    "c0245": "Hai công thức tốc độ bit tối đa của kênh truyền theo độ rộng băng thông H: kênh không nhiễu (2H·log2 X) và kênh có nhiễu (H·log2(1+S/N)).",
    "c0262": "Điều kiện về góc α để ánh sáng phản xạ tại mặt tiếp xúc giữa hai vật liệu có hệ số khúc xạ n1 và n2 (cáp quang).",
    "c0264": "Công thức góc lệch φ của tia sáng so với chiều dọc cáp quang theo hệ số khúc xạ n1 và n2: sin φ = căn(n1² − n2²).",
    "c0402": "Đa thức phát G bậc 15 dùng để tính mã CRC của khung dữ liệu CAN.",
    "c0499": "Tính thời gian chu kỳ bus AS-i: số bức điện × 25 bit × 6 µs/bit, ba trường hợp 33, 34 và 43 bức điện, cho 4,95 ms, 5,1 ms và 6,45 ms.",
    "c0540": "Ràng buộc CSMA/CD áp dụng cho Ethernet giữa tốc độ truyền v, chiều dài bức điện n và khoảng cách truyền l: l·v < 100.000.000·n.",
    "c0541": "Đa thức phát G(x) bậc 32 dùng để tính mã CRC 32 bit của khung MAC Ethernet.",
    "c0543": "Công thức hiệu suất đường truyền tối ưu của mạng Ethernet theo các tham số trong đoạn văn: 1/(1 + 2evl/cn).",
}
# ---------- mô tả bài giải mẫu / ví dụ (chỉ để embed) ----------
EXAMPLE_NOTE = {
    "c0151": "Bài giải mẫu 1 (ví dụ số): tính hiệu suất truyền dữ liệu E bằng E = m(1−p)^n/n với bộ số liệu m, n, p cho trong bảng (khung 11 bit, 8 bit dữ liệu, p = 10^-3).",
    "c0152": "Bài giải mẫu 2 (ví dụ số): tính hiệu suất truyền dữ liệu E bằng E = m(1−p)^n/n với bộ số liệu m, n, p cho trong bảng.",
    "c0153": "Bài giải mẫu 3 (ví dụ số): tính hiệu suất truyền dữ liệu E bằng E = m(1−p)^n/n với bộ số liệu m, n, p cho trong bảng.",
    "c0155": "Ví dụ minh hoạ phương pháp bit chẵn lẻ (parity chẵn): cách thêm bit p vào thông tin nguồn.",
    "c0168": "Ví dụ tính CRC: đa thức G = x^3+x+1 (dãy bit 1011), thông tin nguồn 110101, thêm 3 bit 0, chia nhị phân để lấy phần dư.",
    "c0172": "Ví dụ nhồi bit với n = 5 (như ở CAN-Bus).",
    "c0499": "Bài tính mẫu về thời gian chu kỳ bus AS-i với 33, 34 và 43 bức điện.",
}

# ---------- 1. thông tin chương, số mục, trích dẫn, chunk liền kề ----------
for i, c in enumerate(C):
    sp = c['section_path']
    m = re.match(r'Chương (\d+)', sp[0]) if sp else None
    c['chapter'] = int(m.group(1)) if m else 0
    c['chapter_title'] = sp[0] if sp else ""
    c['part'] = 'body' if m else ('glossary' if sp and sp[0].startswith('Danh mục thuật ngữ') else 'front')
    nums = [re.match(r'(\d+(?:\.\d+)+)\s', x).group(1) for x in sp if re.match(r'\d+(?:\.\d+)+\s', x)]
    c['section_number'] = nums[-1] if nums else ""
    a, z = c['page_print']
    pa, pz = c['page_pdf']
    pr = (f"tr. {a}" if a == z else f"tr. {a}–{z}") if a != '?' and z != '?' else (f"PDF {pa}" if pa == pz else f"PDF {pa}–{pz}")
    c['citation'] = f"{BOOK}, {pr}" + (f" (PDF {pa}" + (f"–{pz}" if pa != pz else "") + ")" if '?' not in (a, z) else "")
for i, c in enumerate(C):
    same = lambda j: 0 <= j < len(C) and (C[j]['chapter'], C[j]['part']) == (c['chapter'], c['part'])
    c['prev_id'] = C[i - 1]['id'] if same(i - 1) else None
    c['next_id'] = C[i + 1]['id'] if same(i + 1) else None

# ---------- 2. bảng tra: hình / bảng / mục -> chunk ----------
FIG, TAB, SEC = {}, {}, {}
for c in C:
    if c['type'] == 'figure':
        m = re.search(r'Hình\s+(\d+(?:\.\d+)*[a-z]?)', c.get('figure_id', ''))
        if m: FIG.setdefault(m.group(1), c['id'])
    tids = re.findall(r'(?:^|\n)\*Bảng\s+(\d+\.\d+[a-z]?)', c['text'])
    if tids:
        c['table_ids'] = tids
        for t in tids: TAB.setdefault(t, c['id'])
    for m in re.finditer(r'(?:^|\n)#{1,4} (\d+(?:\.\d+)*)\s', c['text']):
        SEC.setdefault(m.group(1), c['id'])
CH = {c['id']: c for c in C}


def resolve(kind, ref):
    mp = {'figure': FIG, 'table': TAB, 'section': SEC}[kind]
    if ref in mp: return mp[ref], 'exact'
    base = re.sub(r'[a-z]$', '', ref)
    if base != ref and base in mp: return mp[base], 'base'
    return None, None


PAT = [('figure', r'[Hh]ình\s+(\d+\.\d+[a-z]?)'), ('table', r'[Bb]ảng\s+(\d+\.\d+[a-z]?)'), ('section', r'[Mm]ục\s+(\d+(?:\.\d+)+)')]
LABEL = {'figure': 'Hình', 'table': 'Bảng', 'section': 'mục'}
unres_all = []
for c in C:
    body = c['text']
    if c['type'] == 'figure':
        pass
    links, unres, seen = [], [], set()
    for kind, pat in PAT:
        for ref in sorted(set(re.findall(pat, body))):
            tgt, how = resolve(kind, ref)
            if tgt == c['id']: continue                       # tự tham chiếu chính mình
            if tgt is None:
                unres.append(f"{LABEL[kind]} {ref}"); unres_all.append((c['id'], f"{LABEL[kind]} {ref}"))
                continue
            if (kind, tgt) in seen: continue
            seen.add((kind, tgt))
            lk = dict(type=kind, ref=f"{LABEL[kind]} {ref}", chunk_id=tgt, match=how)
            if CH[tgt]['chapter'] != c['chapter']:
                lk['cross_chapter'] = True
                lk['note'] = f"Tham chiếu từ chương {c['chapter']} sang chương {CH[tgt]['chapter']} (đích: {CH[tgt]['breadcrumb'][-60:]}); cần xem lại, có thể là lỗi in của sách"
                lk['target_heading'] = CH[tgt]['breadcrumb']
            links.append(lk)
    c['links'] = links
    c['refs_unresolved'] = unres
    c['refs_resolved'] = sorted({l['chunk_id'] for l in links})
    c['refs'] = {k: sorted(set(re.findall(p, body))) for k, p in (('figures', PAT[0][1]), ('tables', PAT[1][1]), ('sections', PAT[2][1]))}
rev = collections.defaultdict(set)
for c in C:
    for l in c['links']: rev[l['chunk_id']].add(c['id'])
for c in C:
    c['referenced_by'] = sorted(rev.get(c['id'], []))

# ---------- 3. công thức, bài giải mẫu, embed_text ----------
for c in C:
    nform = c['text'].count('$$') // 2
    c['has_formula'] = nform > 0
    c['formula_count'] = nform
    base = c['embed_text']
    notes = []
    if c['id'] in FORMULA_NOTE:
        c['formula_note'] = FORMULA_NOTE[c['id']]; notes.append("[Công thức] " + FORMULA_NOTE[c['id']])
    if c['id'] in EXAMPLE_NOTE:
        c['has_worked_example'] = True
        c['example_note'] = EXAMPLE_NOTE[c['id']]; notes.append("[Bài giải mẫu] " + EXAMPLE_NOTE[c['id']])
    else:
        c['has_worked_example'] = False
    c['embed_text'] = base + ("\n" + "\n".join(notes) if notes else "")

# ---------- 4. chunk cha ----------
cid = {c['id']: c for c in C}
for p in P:
    ch = [cid[x] for x in p['child_ids']]
    p['chapter'] = ch[0]['chapter']; p['chapter_title'] = ch[0]['chapter_title']; p['part'] = ch[0]['part']
    p['child_count'] = len(ch)
    p['figure_ids'] = [c['figure_id'] for c in ch if c['type'] == 'figure']
    p['table_ids'] = [t for c in ch for t in c.get('table_ids', [])]
    p['has_formula'] = any(c['has_formula'] for c in ch)
    p['has_worked_example'] = any(c['has_worked_example'] for c in ch)
    a, z = p['page_print']
    pa, pz = p['page_pdf']
    p['citation'] = f"{BOOK}, " + (f"tr. {a}" if a == z else f"tr. {a}–{z}") if '?' not in (a, z) else f"{BOOK}, PDF {pa}–{pz}"

# ---------- 5. ghi ra ----------
with open(f"{OUT}/chunks.jsonl", "w", encoding='utf-8') as f:
    for c in C: f.write(json.dumps(c, ensure_ascii=False) + "\n")
with open(f"{OUT}/parents.jsonl", "w", encoding='utf-8') as f:
    for p in P: f.write(json.dumps(p, ensure_ascii=False) + "\n")
index = dict(
    hinh={k: dict(chunk_id=v, trang_in=cid[v]['page_print'], section=cid[v]['breadcrumb'], parent_id=cid[v]['parent_id'], duoc_nhac_boi=cid[v]['referenced_by']) for k, v in sorted(FIG.items(), key=lambda kv: [float(x) if x.isdigit() else 0 for x in re.findall(r'\d+', kv[0])])},
    bang={k: dict(chunk_id=v, trang_in=cid[v]['page_print'], section=cid[v]['breadcrumb'], parent_id=cid[v]['parent_id'], duoc_nhac_boi=cid[v]['referenced_by']) for k, v in sorted(TAB.items())},
    muc={k: dict(chunk_id=v, trang_in=cid[v]['page_print']) for k, v in SEC.items()},
    cong_thuc={k: dict(chunk_id=k, trang_in=cid[k]['page_print'], so_cong_thuc=cid[k]['formula_count'], mo_ta=v) for k, v in FORMULA_NOTE.items()},
    bai_giai_mau={k: dict(chunk_id=k, trang_in=cid[k]['page_print'], mo_ta=v) for k, v in EXAMPLE_NOTE.items()},
)
json.dump(index, open(f"{OUT}/index_hinh_bang_muc.json", "w", encoding='utf-8'), ensure_ascii=False, indent=1)
cross = [(c['id'], l['ref'], l['chunk_id']) for c in C for l in c['links'] if l.get('cross_chapter')]
with open(f"{OUT}/lien_ket_can_xem.md", "w", encoding='utf-8') as f:
    f.write("# Liên kết chéo cần xem\n\n## Tham chiếu không nối được\n")
    f.write("\n".join(f"- {a}: {b}" for a, b in unres_all) or "- (không có)")
    f.write("\n\n## Tham chiếu sang CHƯƠNG KHÁC (có thể là cách viết của sách, hoặc lỗi in)\n")
    f.write("\n".join(f"- {a} (chương {cid[a]['chapter']}) nhắc {b} -> {c} (chương {cid[c]['chapter']}), tr. {cid[a]['page_print'][0]}" for a, b, c in cross) or "- (không có)")
    f.write("\n")
print("chunks", len(C), "| hình", len(FIG), "bảng", len(TAB), "mục", len(SEC))
print("links:", sum(len(c['links']) for c in C), "| chưa nối:", len(unres_all), "| sang chương khác:", len(cross))
print("chunk có links:", sum(1 for c in C if c['links']), "| được nhắc tới (referenced_by):", sum(1 for c in C if c['referenced_by']))
print("công thức có mô tả:", len(FORMULA_NOTE), "| bài mẫu có mô tả:", len(EXAMPLE_NOTE))
