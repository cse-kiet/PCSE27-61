/**
 * history.js — Prediction history page for MindScan AI
 */

let allPredictions = [];

document.addEventListener('DOMContentLoaded', () => {
  loadHistory();
  document.getElementById('refreshBtn').addEventListener('click', loadHistory);
  document.getElementById('clearBtn').addEventListener('click', clearAll);
  document.getElementById('searchInput').addEventListener('input', filterAndRender);
  document.getElementById('filterPrediction').addEventListener('change', filterAndRender);
  document.getElementById('filterSeverity').addEventListener('change', filterAndRender);
});

async function loadHistory() {
  document.getElementById('historyLoader').classList.remove('d-none');
  document.getElementById('historyTableWrap').classList.add('d-none');
  document.getElementById('historyEmpty').classList.add('d-none');
  document.getElementById('historyFooter').classList.add('d-none');

  try {
    const res  = await fetch('/history/data');
    const data = await res.json();
    if (!data.success) throw new Error(data.message);
    allPredictions = data.predictions;
    document.getElementById('historyLoader').classList.add('d-none');
    filterAndRender();
  } catch {
    document.getElementById('historyLoader').classList.add('d-none');
    document.getElementById('historyEmpty').classList.remove('d-none');
  }
}

function filterAndRender() {
  const search   = document.getElementById('searchInput').value.toLowerCase();
  const predFilt = document.getElementById('filterPrediction').value;
  const sevFilt  = document.getElementById('filterSeverity').value;

  const filtered = allPredictions.filter(p =>
    (!search   || p.text_snippet.toLowerCase().includes(search)) &&
    (!predFilt || p.prediction === predFilt) &&
    (!sevFilt  || p.severity === sevFilt)
  );

  renderHistory(filtered);
}

function renderHistory(predictions) {
  if (predictions.length === 0) {
    document.getElementById('historyTableWrap').classList.add('d-none');
    document.getElementById('historyEmpty').classList.remove('d-none');
    document.getElementById('historyFooter').classList.add('d-none');
    document.getElementById('totalCount').textContent = '0';
    return;
  }

  const body = document.getElementById('historyBody');
  body.innerHTML = '';

  predictions.forEach(p => {
    const isDepressed = p.prediction === 'Depressed';
    const conf        = (p.confidence * 100).toFixed(1);
    const [date, time] = (p.timestamp || '').split(' ');

    const tr = document.createElement('tr');
    tr.innerHTML = `
      <td style="color:var(--text-muted); font-size:12px; font-weight:600;">${p.id}</td>
      <td style="max-width:260px; font-size:12px; line-height:1.5; color:var(--text-muted);"
          title="${escHtml(p.text_snippet)}">${escHtml(p.text_snippet)}</td>
      <td>
        <span class="prediction-pill ${isDepressed ? 'depressed' : 'not-depressed'}">
          ${isDepressed ? '🔴' : '🟢'} ${p.prediction}
        </span>
      <td style="font-size:12px; white-space:nowrap;">
        ${getSeverityBadge(p.severity)}
      </td>
      <td>
        <div style="display:flex; align-items:center; gap:8px;">
          <div style="width:55px; height:4px; background:rgba(255,255,255,.05);
                       border-radius:2px; overflow:hidden;">
            <div style="height:100%; width:${conf}%;
                         background:${isDepressed ? '#ef4444' : '#10b981'};
                         border-radius:2px;"></div>
          </div>
          <span style="font-size:12px; font-weight:700;">${conf}%</span>
        </div>
      </td>
      <td style="font-size:13px;">${p.has_image ? '🖼️' : '—'}</td>
      <td style="font-size:11px; color:var(--text-muted); white-space:nowrap;">
        ${date || '—'}<br>
        <span style="opacity:.7;">${time ? time.substring(0,5) : ''}</span>
      </td>
      <td>
        <button class="btn-danger-custom"
                style="padding:4px 9px; font-size:11px;"
                onclick="deleteEntry(${p.id})">
          <i class="fas fa-trash"></i>
        </button>
      </td>
    `;
    body.appendChild(tr);
  });

  document.getElementById('historyTableWrap').classList.remove('d-none');
  document.getElementById('historyEmpty').classList.add('d-none');
  document.getElementById('historyFooter').classList.remove('d-none');
  document.getElementById('historyCount').textContent = predictions.length;
  document.getElementById('totalCount').textContent   = predictions.length;
}

async function deleteEntry(id) {
  if (!confirm('Delete this prediction record?')) return;
  try {
    const res = await fetch(`/history/delete/${id}`, { method: 'DELETE' });
    if ((await res.json()).success) {
      allPredictions = allPredictions.filter(p => p.id !== id);
      filterAndRender();
    }
  } catch { /* silent */ }
}

async function clearAll() {
  if (!confirm('Clear ALL prediction history? This cannot be undone.')) return;
  try {
    const res = await fetch('/history/clear', { method: 'DELETE' });
    if ((await res.json()).success) {
      allPredictions = [];
      filterAndRender();
    }
  } catch { /* silent */ }
}

function escHtml(str) {
  return String(str)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

function getSeverityBadge(severity) {
  if (!severity || severity === '—') return `<span style="color:#94a3b8;">—</span>`;
  const sev = severity.toLowerCase();
  if (sev.includes('severe')) {
    return `<span class="severity-pill-badge severe"><i class="fas fa-circle-exclamation"></i> Severe Risk</span>`;
  }
  if (sev.includes('high')) {
    return `<span class="severity-pill-badge high"><i class="fas fa-triangle-exclamation"></i> High Risk</span>`;
  }
  if (sev.includes('moderate')) {
    return `<span class="severity-pill-badge moderate"><i class="fas fa-circle-dot"></i> Moderate Risk</span>`;
  }
  if (sev.includes('low')) {
    return `<span class="severity-pill-badge low"><i class="fas fa-circle-check"></i> Low Risk</span>`;
  }
  return `<span class="severity-pill-badge minimal"><i class="fas fa-shield-halved"></i> Minimal Risk</span>`;
}
