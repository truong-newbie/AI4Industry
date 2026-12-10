"""Self-contained zero-CDN FastAPI APIRouter for rapid 90s match-day verification UI."""

from __future__ import annotations

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse

router = APIRouter()

_UI_HTML = """<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>AI4Industry 2026 – Trợ lý Đối kháng ≤90s</title>
<style>
  :root{--bg:#f4f6f9;--card:#fff;--ink:#18202c;--muted:#5c6678;--line:#dce1ea;--blue:#1d4ed8;--green:#15803d;--amber:#b45309;--red:#b91c1c}
  *{box-sizing:border-box}
  body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.55 system-ui,-apple-system,Segoe UI,Roboto,Arial,sans-serif}
  .wrap{max-width:980px;margin:0 auto;padding:20px}
  h1{font-size:20px;margin:0 0 12px}
  .card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:16px;margin-bottom:14px}
  textarea{width:100%;min-height:130px;padding:12px;border:1px solid var(--line);border-radius:8px;font:14.5px/1.5 inherit;resize:vertical}
  .row{display:flex;gap:10px;align-items:center;margin-top:10px;flex-wrap:wrap}
  button{background:var(--blue);color:#fff;border:none;border-radius:8px;padding:10px 18px;font-weight:600;cursor:pointer;font-size:14.5px}
  button:disabled{opacity:.6;cursor:wait}
  .ans-box{display:flex;align-items:center;gap:16px;flex-wrap:wrap}
  .ans-pill{background:#dbeafe;color:var(--blue);font-size:26px;font-weight:800;padding:8px 20px;border-radius:10px;letter-spacing:.5px}
  .badge{font-size:12.5px;font-weight:600;padding:4px 10px;border-radius:999px;background:#eef2f7}
  .type-bar{display:flex;gap:6px;flex-wrap:wrap;margin-top:10px;align-items:center}
  .pill-btn{background:#eef2f7;color:var(--ink);border:1px solid var(--line);border-radius:999px;padding:5px 12px;font-size:13px;font-weight:600;cursor:pointer}
  .pill-btn.active{background:var(--blue);color:#fff;border-color:var(--blue)}
  .warn{border-left:4px solid var(--amber);background:#fef3c7;padding:10px 12px;border-radius:6px;margin:10px 0}
  pre{background:#111827;color:#e5e7eb;padding:10px 12px;border-radius:8px;overflow:auto;font-size:12.5px;margin:6px 0}
  .cit{border-top:1px dashed var(--line);padding:8px 0;font-size:13.5px}
  .cit:first-child{border-top:none}
  .muted{color:var(--muted);font-size:13px}
</style>
</head>
<body>
<div class="wrap">
  <h1>AI4Industry Challenge 2026 — Giao diện Tra cứu & Đối kháng (&le; 90s/câu)</h1>
  <div class="card">
    <label for="q" class="muted">Dán câu hỏi + các phương án (hệ thống tự nhận diện ghi chú hoặc chọn nhanh loại bên dưới):</label>
    <textarea id="q" placeholder="Ví dụ:&#10;Chuẩn mạng nào sử dụng cấu trúc hình sao và cáp xoắn cặp?&#10;a) 10BASE-T&#10;b) 10BASE2&#10;c) 10BASE5&#10;d) Token Ring"></textarea>
    <div class="type-bar" id="typeBar">
      <span class="muted">Loại câu:</span>
      <button type="button" class="pill-btn active" data-type="auto" onclick="setType('auto', this)">Tự nhận diện</button>
      <button type="button" class="pill-btn" data-type="single" onclick="setType('single', this)">Trắc nghiệm (1 đáp án)</button>
      <button type="button" class="pill-btn" data-type="multi" onclick="setType('multi', this)">Nhiều đáp án</button>
      <button type="button" class="pill-btn" data-type="tf" onclick="setType('tf', this)">Đúng / Sai</button>
      <button type="button" class="pill-btn" data-type="single_negated" onclick="setType('single_negated', this)">Tìm câu SAI</button>
    </div>
    <div class="row">
      <button id="btn" onclick="solve()">Giải đáp ngay (Ctrl+Enter)</button>
      <span id="timer" class="muted">Sẵn sàng</span>
    </div>
  </div>
  <div id="out" class="card" style="display:none">
    <div class="ans-box">
      <div class="ans-pill" id="ans">-</div>
      <div>
        <div><span class="badge" id="qtype"></span> <span class="badge" id="conf"></span> <span class="badge" id="lat"></span></div>
        <div class="muted" id="flags" style="margin-top:6px"></div>
      </div>
    </div>
    <div id="typoBox" class="warn" style="display:none"></div>
    <div style="margin-top:12px"><b>Lập luận &amp; Căn cứ:</b><div id="reason"></div></div>
    <div id="pyWrap" style="margin-top:10px;display:none"><b>Phép tính Python:</b><pre id="pyTrace"></pre></div>
    <div style="margin-top:10px"><b>Trích dẫn giáo trình:</b><div id="cits"></div></div>
  </div>
</div>
<script>
const qEl = document.getElementById('q');
let selectedType = 'auto';
function setType(t, el){
  selectedType = t;
  document.querySelectorAll('.pill-btn').forEach(b => b.classList.remove('active'));
  if(el) el.classList.add('active');
}
qEl.addEventListener('keydown', e => { if (e.ctrlKey && e.key === 'Enter') solve(); });
async function solve(){
  const btn = document.getElementById('btn');
  const timer = document.getElementById('timer');
  const text = qEl.value.trim();
  if(!text) return;
  btn.disabled = true;
  const t0 = performance.now();
  const iv = setInterval(()=>{ timer.textContent = 'Đang xử lý: ' + ((performance.now()-t0)/1000).toFixed(1) + 's / 90s'; }, 100);
  try {
    const r = await fetch('/answer', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({question: text, question_type: selectedType})
    });
    const d = await r.json();
    if(!r.ok) throw new Error(d.detail || 'Lỗi hệ thống');
    document.getElementById('out').style.display = 'block';
    document.getElementById('ans').textContent = (d.answer || []).join(', ').toUpperCase();
    document.getElementById('qtype').textContent = 'Loại: ' + d.question_type + (d.is_calc ? ' + tính toán' : '');
    document.getElementById('conf').textContent = 'Tin cậy: ' + d.confidence;
    document.getElementById('lat').textContent = 'Thời gian: ' + d.latency_s + 's';
    document.getElementById('flags').textContent = d.used_fallback ? 'Đã dùng đáp án dự phòng (watchdog)' : 'Hoàn thành chuẩn';
    const tb = document.getElementById('typoBox');
    if(d.book_typo_notes && d.book_typo_notes.length){
      tb.style.display = 'block';
      tb.textContent = 'Cảnh báo sách in nhầm ([Ghi chú]) — Hệ thống ưu tiên nguyên văn sách; nếu đề hỏi theo chuẩn thực tế hãy đối chiếu: ' + d.book_typo_notes.join(' | ');
    } else { tb.style.display = 'none'; }
    document.getElementById('reason').textContent = (d.reasoning || '') + (d.evidence ? ' | Dẫn chứng: "' + d.evidence + '"' : '');
    const pw = document.getElementById('pyWrap');
    if(d.python_trace){ pw.style.display='block'; document.getElementById('pyTrace').textContent = d.python_trace; }
    else { pw.style.display='none'; }
    const citsEl = document.getElementById('cits');
    citsEl.innerHTML = '';
    (d.citations || []).slice(0,5).forEach(c => {
      const div = document.createElement('div');
      div.className = 'cit';
      div.textContent = '[' + c.chunk_id + '] ' + c.citation + ' — ' + c.section;
      citsEl.appendChild(div);
    });
  } catch (err) {
    alert(err.message);
  } finally {
    clearInterval(iv);
    btn.disabled = false;
    timer.textContent = 'Xong trong ' + ((performance.now()-t0)/1000).toFixed(2) + 's';
  }
}
</script>
</body>
</html>
"""


@router.get("/", response_class=HTMLResponse)
async def index_page() -> HTMLResponse:
    return HTMLResponse(content=_UI_HTML)
