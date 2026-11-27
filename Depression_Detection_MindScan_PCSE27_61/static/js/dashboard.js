/**
 * dashboard.js — Analytics dashboard page for MindScan AI
 */

document.addEventListener('DOMContentLoaded', async () => {

  Chart.defaults.color      = '#8b949e';
  Chart.defaults.font.family = 'Inter';

  const GRID = { color: 'rgba(255,255,255,0.05)', drawBorder: false };
  const TICK = { color: '#8b949e', font: { family: 'Inter', size: 11 } };
  const TIP  = {
    backgroundColor: '#1c2033',
    borderColor: 'rgba(255,255,255,0.08)',
    borderWidth: 1,
    titleColor: '#e6edf3',
    bodyColor: '#8b949e',
    padding: 10,
  };

  try {
    const res  = await fetch('/dashboard/data');
    const data = await res.json();
    if (!data.success) throw new Error(data.message);

    const stats = data.stats;

    // Stat cards
    document.getElementById('statTotal').textContent        = stats.total;
    document.getElementById('statDepressed').textContent    = stats.depressed;
    document.getElementById('statNotDepressed').textContent = stats.not_depressed;
    document.getElementById('statPct').textContent          = stats.depressed_pct + '%';

    if (stats.total === 0) {
      // Show empty states
      ['emptyPie','emptyTrend','emptySev'].forEach(id =>
        document.getElementById(id)?.classList.remove('d-none'));
      document.getElementById('emptySystem')?.classList.remove('d-none');
      document.getElementById('systemInfo')?.classList.add('d-none');
      return;
    }

    // System info
    document.getElementById('sysAvgConf').textContent = stats.avg_confidence + '%';
    document.getElementById('sysRate').textContent    = stats.depressed_pct + '%';

    // Model info from comparison data
    if (stats.model_info) {
      const mi = stats.model_info;
      document.getElementById('sysModel').textContent   = mi.best_model || '—';
      const ds = mi.dataset;
      document.getElementById('sysSamples').textContent = ds ? ds.total.toLocaleString() : '—';

      // Mini comparison table
      if (mi.comparison) {
        const tbody = document.getElementById('miniComparisonBody');
        const best  = mi.best_model;
        for (const [name, m] of Object.entries(mi.comparison)) {
          if (m.error) continue;
          const tr  = document.createElement('tr');
          if (name === best) tr.className = 'best-model-row';
          tr.innerHTML = `
            <td>${name === best ? '🏆 ' : ''}${name}</td>
            <td style="font-weight:700;">${(m.f1       * 100).toFixed(1)}%</td>
            <td>${(m.accuracy * 100).toFixed(1)}%</td>
          `;
          tbody.appendChild(tr);
        }
        document.getElementById('miniComparisonWrap').classList.remove('d-none');
      }
    }

    // ── Pie: Depressed vs Not Depressed ──────────────────────────────────────
    new Chart(document.getElementById('pieChart').getContext('2d'), {
      type: 'doughnut',
      data: {
        labels: ['Depressed', 'Not Depressed'],
        datasets: [{
          data: [stats.depressed, stats.not_depressed],
          backgroundColor: ['rgba(239,68,68,0.85)', 'rgba(16,185,129,0.85)'],
          borderColor:     ['#ef4444', '#10b981'],
          borderWidth: 2,
          hoverOffset: 6,
        }]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        cutout: '65%',
        plugins: {
          legend: {
            position: 'bottom',
            labels: { color: '#8b949e', padding: 18, font: { size: 12 } }
          },
          tooltip: {
            ...TIP,
            callbacks: {
              label: ctx => ` ${ctx.label}: ${ctx.raw} (${((ctx.raw/stats.total)*100).toFixed(1)}%)`
            }
          }
        }
      }
    });

    // ── Line: Trend ───────────────────────────────────────────────────────────
    const trendLabels = stats.trend.map(t => t.date);
    if (trendLabels.length > 0) {
      new Chart(document.getElementById('trendChart').getContext('2d'), {
        type: 'line',
        data: {
          labels: trendLabels,
          datasets: [
            {
              label: 'Total Analysed',
              data: stats.trend.map(t => t.total),
              borderColor: '#7c3aed',
              backgroundColor: 'rgba(124,58,237,0.1)',
              fill: true,
              tension: 0.4,
              pointRadius: 4,
              pointHoverRadius: 6,
              borderWidth: 2,
            },
            {
              label: 'Depressed',
              data: stats.trend.map(t => t.depressed),
              borderColor: '#ef4444',
              backgroundColor: 'rgba(239,68,68,0.08)',
              fill: true,
              tension: 0.4,
              pointRadius: 4,
              pointHoverRadius: 6,
              borderWidth: 2,
            }
          ]
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          scales: {
            x: { grid: GRID, ticks: TICK },
            y: { grid: GRID, ticks: { ...TICK, precision: 0 }, beginAtZero: true }
          },
          plugins: {
            legend: {
              position: 'top',
              labels: { color: '#8b949e', padding: 16, font: { size: 11 } }
            },
            tooltip: TIP,
          }
        }
      });
    } else {
      document.getElementById('emptyTrend')?.classList.remove('d-none');
      document.getElementById('trendChart').style.display = 'none';
    }

    // ── Bar: Severity distribution ────────────────────────────────────────────
    const sevOrder  = ['Minimal Risk', 'Low Risk', 'Moderate Risk', 'High Risk', 'Severe Risk'];
    const sevColors = ['#10b981', '#f59e0b', '#f97316', '#ef4444', '#9f1239'];
    const sevData   = sevOrder.map(s => stats.severity_dist[s] || 0);
    const sevLabels = ['Minimal', 'Low', 'Moderate', 'High', 'Severe'];

    new Chart(document.getElementById('severityChart').getContext('2d'), {
      type: 'bar',
      data: {
        labels: sevLabels,
        datasets: [{
          label: 'Count',
          data: sevData,
          backgroundColor: sevColors.map(c => c + 'cc'),
          borderColor: sevColors,
          borderWidth: 1,
          borderRadius: 7,
          borderSkipped: false,
        }]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        scales: {
          x: { grid: { display: false }, ticks: TICK },
          y: { grid: GRID, ticks: { ...TICK, precision: 0 }, beginAtZero: true }
        },
        plugins: {
          legend: { display: false },
          tooltip: TIP,
        }
      }
    });

  } catch (err) {
    console.error('Dashboard error:', err);
  }
});
