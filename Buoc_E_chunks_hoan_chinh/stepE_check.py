import json, re, collections
B = "/home/claude/out/stepB"; E = "/home/claude/out/stepE"
C0 = [json.loads(x) for x in open(f"{B}/chunks.jsonl", encoding='utf-8')]
C = [json.loads(x) for x in open(f"{E}/chunks.jsonl", encoding='utf-8')]
P = [json.loads(x) for x in open(f"{E}/parents.jsonl", encoding='utf-8')]
P0 = [json.loads(x) for x in open(f"{B}/parents.jsonl", encoding='utf-8')]
IDX = json.load(open(f"{E}/index_hinh_bang_muc.json", encoding='utf-8'))
cid = {c['id']: c for c in C}
res = []


def ok(name, cond, detail=""):
    res.append(cond); print(("ĐẠT  " if cond else "LỖI  ") + name + (f"  [{detail}]" if detail != "" else ""))


print("=== 1. Không làm hỏng dữ liệu bước C/D ===")
ok("1a. Cùng số chunk, cùng id, cùng thứ tự", [c['id'] for c in C] == [c['id'] for c in C0])
ok("1b. Trường `text` của mọi chunk KHÔNG đổi (nguyên văn như bước C)", all(a['text'] == b['text'] for a, b in zip(C, C0)))
for k in ('page_print', 'page_pdf', 'parent_id', 'block_ids', 'section_path', 'type', 'words', 'flags'):
    ok(f"1c. Trường `{k}` không đổi", all(a[k] == b[k] for a, b in zip(C, C0)))
ok("1d. Chunk cha: danh sách con không đổi", [(p['id'], p['child_ids']) for p in P] == [(p['id'], p['child_ids']) for p in P0])
ok("1e. embed_text chỉ được NỐI THÊM ghi chú ở cuối, phần cũ giữ nguyên", all(a['embed_text'].startswith(b['embed_text']) for a, b in zip(C, C0)))
ok("1f. Ghi chú nằm trong embed_text, không lọt vào text", not any('[Công thức]' in c['text'] or '[Bài giải mẫu]' in c['text'] for c in C))

print("\n=== 2. Liên kết chéo ===")
bad = []
for c in C:
    for l in c['links']:
        t = cid.get(l['chunk_id'])
        if not t: bad.append((c['id'], 'đích không tồn tại')); continue
        ref = l['ref'].split(' ', 1)[1]
        if l['type'] == 'figure' and not (t['type'] == 'figure' and re.search(r'Hình\s+' + re.escape(re.sub(r'[a-z]$', '', ref) if l['match'] == 'base' else ref) + r'\b', t['figure_id'])):
            bad.append((c['id'], l['ref'], '->', t['id'], t.get('figure_id')))
        if l['type'] == 'table' and not re.search(r'\*Bảng\s+' + re.escape(re.sub(r'[a-z]$', '', ref) if l['match'] == 'base' else ref) + r'\b', t['text']):
            bad.append((c['id'], l['ref'], '->', t['id']))
        if l['type'] == 'section' and not re.search(r'(?:^|\n)#{1,4} ' + re.escape(ref) + r'\s', t['text']):
            bad.append((c['id'], l['ref'], '->', t['id']))
        if not re.search(re.escape(l['ref'].split(' ')[0]) + r'\s+' + re.escape(ref), c['text'], re.I): bad.append((c['id'], l['ref'], 'không có trong text'))
ok("2a. Mọi liên kết trỏ đúng loại chunk (hình->chunk hình, bảng->chunk có bảng đó, mục->chunk chứa tiêu đề mục) và chữ tham chiếu có thật trong text", not bad, bad[:5])
fw = {(c['id'], l['chunk_id']) for c in C for l in c['links']}
bk = {(r, c['id']) for c in C for r in c['referenced_by']}
ok("2b. Liên kết hai chiều khớp nhau (links <-> referenced_by)", fw == bk, f"{len(fw)} cặp")
ok("2c. Không có liên kết tới chính mình", all(l['chunk_id'] != c['id'] for c in C for l in c['links']))
# tham chiếu thô trong text mà chưa thành link và chưa liệt kê chưa nối
miss = []
for c in C:
    for kind, pat in (('Hình', r'[Hh]ình\s+(\d+\.\d+[a-z]?)'), ('Bảng', r'[Bb]ảng\s+(\d+\.\d+[a-z]?)'), ('mục', r'[Mm]ục\s+(\d+(?:\.\d+)+)')):
        for ref in set(re.findall(pat, c['text'])):
            b0 = re.sub(r'[a-z]$', '', ref)
            has = any(re.sub(r'[a-z]$', '', l['ref'].lower()) == f"{kind.lower()} {b0}" for l in c['links']) or f"{kind} {ref}" in c['refs_unresolved']
            base = re.sub(r'[a-z]$', '', ref)
            selfref = (kind == 'Hình' and c['type'] == 'figure' and (ref in c.get('figure_id', '') or base in c.get('figure_id', ''))) or (kind == 'Bảng' and (ref in c.get('table_ids', []) or base in c.get('table_ids', [])))
            if not has and not selfref: miss.append((c['id'], kind, ref))
ok("2d. Mọi tham chiếu Hình/Bảng/mục trong text đều được xử lý (nối hoặc ghi 'chưa nối')", not miss, miss[:5])
ok("2e. Số tham chiếu chưa nối", True, sum(len(c['refs_unresolved']) for c in C))
cross = [(c['id'], l['ref'], l['chunk_id']) for c in C for l in c['links'] if l.get('cross_chapter')]
print("   tham chiếu sang chương khác:", cross)
print("   mục 4.3 trong sách là:", cid[IDX['muc']['4.3']['chunk_id']]['breadcrumb'][-40:])
for a, r, t in cross:
    k = cid[a]['text'].lower().find(r.lower()); print("   ngữ cảnh:", cid[a]['text'][max(0, k - 110):k + 90].replace("\n", " "))

print("\n=== 3. Chunk liền kề và trích dẫn ===")
okc = True; badn = []
for c in C:
    if c['next_id'] and cid[c['next_id']]['prev_id'] != c['id']: badn.append(c['id'])
    if c['prev_id'] and cid[c['prev_id']]['next_id'] != c['id']: badn.append(c['id'])
    if c['next_id'] and (cid[c['next_id']]['chapter'], cid[c['next_id']]['part']) != (c['chapter'], c['part']): badn.append(c['id'])
ok("3a. prev/next khớp hai chiều và không vượt qua ranh giới chương", not badn, badn[:5])
chains = collections.Counter()
for c in C:
    if c['prev_id'] is None: chains[(c['chapter'], c['part'])] += 1
ok("3b. Mỗi chương (và phần đầu sách, phần thuật ngữ) có đúng một chunk đầu, tức một chuỗi liền mạch", all(v == 1 for v in chains.values()) and len(chains) == 7, {f"{a}/{b}": v for (a, b), v in chains.items()})
ok("3c. Mọi chunk có chapter, chapter_title, citation", all(c.get('chapter') is not None and c['chapter_title'] and c['citation'].startswith('Hoàng Minh Sơn') for c in C))
ok("3d. Chương lấy đúng từ section_path (chương 0 = phần đầu sách)", all((c['chapter'] == int(re.match(r'Chương (\d+)', c['section_path'][0]).group(1))) if re.match(r'Chương (\d+)', c['section_path'][0]) else c['chapter'] == 0 for c in C))
sn = [c for c in C if c['section_number']]
ok("3e. section_number lấy đúng số mục cuối trong đường dẫn", all(c['section_path'] and any(x.startswith(c['section_number'] + ' ') for x in c['section_path']) for c in sn), f"{len(sn)} chunk có số mục")
print("   ví dụ citation:", C[300]['citation'], "|", C[3]['citation'])

print("\n=== 4. Công thức & bài giải mẫu ===")
fm = [c for c in C if '$$' in c['text']]
ok("4a. Mọi chunk có công thức khối đều có mô tả công thức", all('formula_note' in c for c in fm), f"{len(fm)} chunk")
ok("4b. Tổng số công thức khối trong các chunk có mô tả = 25", sum(c['formula_count'] for c in C if 'formula_note' in c) == 25, sum(c['formula_count'] for c in C if 'formula_note' in c))
ok("4c. Không gán mô tả công thức cho chunk không có công thức", all('$$' in c['text'] for c in C if 'formula_note' in c))
ex = [c for c in C if c['has_worked_example']]
ok("4d. Bài giải mẫu được gắn nhãn", len(ex) == len(IDX['bai_giai_mau']), [c['id'] for c in ex])
ok("4e. Mọi chunk bài giải mẫu thật sự chứa nhãn ví dụ/công thức/phép tính", all(re.search(r'Ví dụ|\$\$|bit', c['text']) for c in ex))

print("\n=== 5. Bảng tra và chunk cha ===")
nf = sum(1 for c in C if c['type'] == 'figure')
ok("5a. Bảng tra hình = số chunk hình, id duy nhất", len(IDX['hinh']) == nf == len({c['figure_id'] for c in C if c['type'] == 'figure'}), f"{len(IDX['hinh'])} hình")
ok("5b. Mỗi hình trong bảng tra trỏ đúng chunk (figure_id khớp)", all(cid[v['chunk_id']]['figure_id'] == f"Hình {k}" or cid[v['chunk_id']]['figure_id'].startswith(f"Hình {k}") for k, v in IDX['hinh'].items()))
ok("5c. Bảng tra bảng: 23 bảng có tiêu đề 'Bảng x.y'", len(IDX['bang']) == 23, len(IDX['bang']))
ok("5d. Bảng tra mục: mỗi số mục trỏ chunk chứa tiêu đề đó", all(re.search(r'(?:^|\n)#{1,4} ' + re.escape(k) + r'\s', cid[v['chunk_id']]['text']) for k, v in IDX['muc'].items()), f"{len(IDX['muc'])} mục")
ok("5e. Chunk cha: figure_ids cộng lại = số hình", sum(len(p['figure_ids']) for p in P) == nf)
ok("5f. Chunk cha có chapter và citation", all(p.get('chapter') is not None and p.get('citation') for p in P))
ok("5g. Chunk con trong cùng chunk cha cùng một chương và cùng một phần", all(len({(cid[x]['chapter'], cid[x]['part']) for x in p['child_ids']}) == 1 for p in P))
print(f"\nTỔNG: {sum(res)}/{len(res)} đạt")
