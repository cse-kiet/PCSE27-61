/**
 * batch.js — Batch CSV analysis page for MindScan AI
 */

let batchResults = [];

document.addEventListener('DOMContentLoaded', () => {
  const batchFile  = document.getElementById('batchFile');
  const browseBtn  = document.getElementById('browseBtn');
  const dropZone   = document.getElementById('dropZone');
  const analyzeBtn = document.getElementById('batchAnalyzeBtn');

  // Browse button
  browseBtn.addEventListener('click', () => batchFile.click());
  dropZone.addEventListener('click',  () => batchFile.click());

  batchFile.addEventListener('change', () => {
    if (batchFile.files[0]) setFile(batchFile.files[0]);
  });

  // Drag & drop
  dropZone.addEventListener('dragover', e => {
    e.preventDefault();
    dropZone.classList.add('drag-over');
  });
  dropZone.addEventListener('dragleave', () => dropZone.classList.remove('drag-over'));
  dropZone.addEventListener('drop', e => {
    e.preventDefault();
    dropZone.classList.remove('drag-over');
    const f = e.dataTransfer.files[0];
    if (f?.name.endsWith('.csv')) {
      // Assign file to input (workaround)
      const dt = new DataTransfer();
      dt.items.add(f);
      batchFile.files = dt.files;
      setFile(f);
    } else if (f) {
      showBatchAlert('danger', 'Please drop a CSV file.');
    }
  });

  analyzeBtn.addEventListener('click', runBatch);
  document.getElementById('downloadBtn').addEventListener('click', downloadCSV);
});

function setFile(file) {
  document.getElementById('fileName').textContent = `${file.name}  (${formatBytes(file.size)})`;
  document.getElementById('fileInfo').classList.remove('d-none');
  document.getElementById('batchAnalyzeBtn').disabled = false;
}

async function runBatch() {
  const batchFile  = document.getElementById('batchFile');
  const analyzeBtn = document.getElementById('batchAnalyzeBtn');
  const loader     = document.getElementById('batchLoader');
  const statusEl   = document.getElementById('batchStatus');
  const batchAlert = document.getElementById('batchAlert');

  if (!batchFile.files[0]) return;

  analyzeBtn.disabled = true;
  loader.classList.remove('d-none');
  batchAlert.classList.add('d-none');
  document.getElementById('batchSummary').classList.add('d-none');
  document.getElementById('batchResultTable').classList.add('d-none');
  document.getElementById('downloadBtn').classList.add('d-none');
  document.getElementById('batchEmpty').classList.add('d-none');

  statusEl.textContent = `Processing ${batchFile.files[0].name}…`;

  const fd = new FormData();
  fd.append('file', batchFile.files[0]);

  try {
    const res  = await fetch('/batch/predict', { method: 'POST', body: fd });
    const data = await res.json();

    if (res.ok && data.success) {
      batchResults = data.results;
      renderResults(data.results, data.summary);
    } else {
      showBatchAlert('danger', data.message || 'Batch analysis failed.');
      document.getElementById('batchEmpty').classList.remove('d-none');
    }
  } catch {
    showBatchAlert('danger', 'Network error. Is the server running?');
    document.getElementById('batchEmpty').classList.remove('d-none');
  } finally {
    analyzeBtn.disabled = false;
    loader.classList.add('d-none');
  }
}

function renderResults(results, summary) {
  // Summary cards
  document.getElementById('batchTotal').textContent     = summary.total;
  document.getElementById('batchDepressed').textContent = summary.depressed;
  document.getElementById('batchPct').textContent       = summary.depressed_pct;
  document.getElementById('batchSummary').classList.remove('d-none');

  // Table
  const body = document.getElementById('batchBody');
  body.innerHTML = '';
  results.forEach((r, i) => {
    const isDepressed = r.prediction === 'Depressed';
    const tr = document.createElement('tr');
    tr.innerHTML = `
      <td style="color:var(--text-muted); font-size:12px; font-weight:600;">${i + 1}</td>
      <td style="font-size:12px; max-width:220px; line-height:1.4; color:var(--text-muted);"
          title="${escHtml(r.text)}">${escHtml(r.text)}</td>
      <td>
        <span class="prediction-pill ${isDepressed ? 'depressed' : 'not-depressed'}">
          ${isDepressed ? '🔴' : '🟢'} ${r.prediction}
        </span>
      </td>
      <td style="font-size:12px; font-weight:700; color:${r.color};">${r.severity}</td>
      <td style="font-size:12px; font-weight:700;">${r.confidence}%</td>
    `;
    body.appendChild(tr);
  });

  document.getElementById('batchResultTable').classList.remove('d-none');
  document.getElementById('downloadBtn').classList.remove('d-none');
}

function downloadCSV() {
  if (!batchResults.length) return;
  const header = 'Text,Prediction,Severity,Confidence %\n';
  const rows   = batchResults
    .map(r => `"${r.text.replace(/"/g, '""')}","${r.prediction}","${r.severity}","${r.confidence}"`)
    .join('\n');
  const blob = new Blob([header + rows], { type: 'text/csv;charset=utf-8;' });
  const url  = URL.createObjectURL(blob);
  const a    = Object.assign(document.createElement('a'), { href: url, download: 'mindscan_batch_results.csv' });
  a.click();
  URL.revokeObjectURL(url);
}

function showBatchAlert(type, msg) {
  const el = document.getElementById('batchAlert');
  const icons = { success: 'fa-check-circle', danger: 'fa-times-circle', warning: 'fa-exclamation-triangle' };
  el.className = `alert-custom alert-${type}`;
  el.innerHTML = `<i class="fas ${icons[type] || 'fa-info-circle'}"></i><span>${msg}</span>`;
  el.classList.remove('d-none');
}

function formatBytes(bytes) {
  if (bytes < 1024) return bytes + ' B';
  if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + ' KB';
  return (bytes / (1024 * 1024)).toFixed(1) + ' MB';
}

function escHtml(str) {
  return String(str)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}
