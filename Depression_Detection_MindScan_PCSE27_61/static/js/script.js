// script.js
// Handles all the frontend logic for the main analysis page:
// dataset upload, text model training (with polling), image model training,
// and running predictions with result rendering.

document.addEventListener('DOMContentLoaded', () => {

  // grab all the elements we need upfront
  const uploadBtn      = document.getElementById('uploadBtn');
  const datasetFile    = document.getElementById('datasetFile');
  const uploadAlert    = document.getElementById('uploadAlert');
  const trainBtn       = document.getElementById('trainBtn');
  const trainLoader    = document.getElementById('trainLoader');
  const trainAlert     = document.getElementById('trainAlert');
  const trainStatusMsg = document.getElementById('trainStatusMsg');
  const predictForm    = document.getElementById('predictForm');
  const predictBtn     = document.getElementById('predictBtn');
  const predictLoader  = document.getElementById('predictLoader');
  const predictAlert   = document.getElementById('predictAlert');
  const resultSection  = document.getElementById('resultSection');

  let uploadedFilePath = null;
  let gaugeChart       = null;
  let imgPollInterval  = null;

  // image training refs
  const imgTrainBtn    = document.getElementById('imgTrainBtn');
  const imgTrainLoader = document.getElementById('imgTrainLoader');
  const imgTrainAlert  = document.getElementById('imgTrainAlert');
  const imgTrainMsg    = document.getElementById('imgTrainMsg');
  const imgResultCard  = document.getElementById('imgResultCard');
  const imgModelBadge  = document.getElementById('imgModelBadge');


  // helper to show a styled alert inside a given element
  function showAlert(el, type, msg) {
    const icons = {
      success: 'fa-check-circle',
      danger:  'fa-times-circle',
      warning: 'fa-exclamation-triangle',
      info:    'fa-info-circle'
    };
    el.className = `alert-custom alert-${type}`;
    el.innerHTML = `<i class="fas ${icons[type] || 'fa-info-circle'}"></i><span>${msg}</span>`;
    el.classList.remove('d-none');
  }

  function hideAlert(el) {
    el.classList.add('d-none');
  }


  // ---
  // Step 1: Upload dataset CSV
  // We upload first and get back a server filepath, then pass that to /train
  // ---
  uploadBtn.addEventListener('click', async () => {
    const file = datasetFile.files[0];
    if (!file) return showAlert(uploadAlert, 'warning', 'Please select a CSV file first.');
    if (!file.name.endsWith('.csv')) return showAlert(uploadAlert, 'danger', 'Only CSV files are supported.');

    uploadBtn.disabled = true;
    uploadBtn.innerHTML = '<span class="spinner-border spinner-border-sm me-2"></span>Uploading…';
    hideAlert(uploadAlert);

    const fd = new FormData();
    fd.append('file', file);

    try {
      const res  = await fetch('/upload', { method: 'POST', body: fd });
      const data = await res.json();

      if (res.ok && data.success) {
        showAlert(uploadAlert, 'success', data.message);
        uploadedFilePath  = data.filepath;
        trainBtn.disabled = false;  // unlock the train button
      } else {
        showAlert(uploadAlert, 'danger', data.message || 'Upload failed.');
      }
    } catch {
      showAlert(uploadAlert, 'danger', 'Network error. Could not upload file.');
    } finally {
      uploadBtn.disabled = false;
      uploadBtn.innerHTML = '<i class="fas fa-cloud-upload-alt"></i> Upload Dataset';
    }
  });


  // ---
  // Step 2: Train the text model
  // Training runs on the server in a background thread, so we poll /train/status
  // every 2.5 seconds to check if it's done.
  // ---
  trainBtn.addEventListener('click', async () => {
    if (!uploadedFilePath) return showAlert(trainAlert, 'warning', 'Please upload a dataset first.');

    hideAlert(trainAlert);
    trainBtn.disabled = true;
    trainBtn.innerHTML = '<span class="spinner-border spinner-border-sm me-2"></span>Starting…';
    trainLoader.classList.remove('d-none');

    try {
      const res  = await fetch('/train', {
        method:  'POST',
        headers: { 'Content-Type': 'application/json' },
        body:    JSON.stringify({ filepath: uploadedFilePath }),
      });
      const data = await res.json();
      if (!data.success) {
        showAlert(trainAlert, 'danger', data.message || 'Failed to start training.');
        resetTrainBtn();
        return;
      }
    } catch {
      showAlert(trainAlert, 'danger', 'Network error. Could not start training.');
      resetTrainBtn();
      return;
    }

    // poll until done or error
    const poll = setInterval(async () => {
      try {
        const res  = await fetch('/train/status');
        const data = await res.json();

        if (data.message) trainStatusMsg.textContent = data.message;

        if (data.status === 'done') {
          clearInterval(poll);
          resetTrainBtn();
          showTrainResult(data.message, data.comparison);
        } else if (data.status === 'error') {
          clearInterval(poll);
          resetTrainBtn();
          showAlert(trainAlert, 'danger', data.message || 'Training failed.');
        }
      } catch {
        clearInterval(poll);
        resetTrainBtn();
        showAlert(trainAlert, 'danger', 'Lost connection during training.');
      }
    }, 2500);
  });

  function resetTrainBtn() {
    trainBtn.disabled = false;
    trainBtn.innerHTML = '<i class="fas fa-play"></i> Start Training';
    trainLoader.classList.add('d-none');
  }

  function showTrainResult(msg, comparison) {
    // parse metrics out of the success message string
    const extract = key => {
      const m = msg.match(new RegExp(key + ':\\s*([\\d.]+%)'));
      return m ? m[1] : '—';
    };

    document.getElementById('metricAccuracy').textContent  = extract('Accuracy');
    document.getElementById('metricPrecision').textContent = extract('Precision');
    document.getElementById('metricRecall').textContent    = extract('Recall');
    document.getElementById('metricF1').textContent        = extract('F1');

    const dsMatch = msg.match(/Dataset:\s*([\d,]+)\s*samples\s*\(([^)]+)\)/);
    if (dsMatch) {
      document.getElementById('metricDataset').textContent =
        `📊 ${dsMatch[1]} samples · ${dsMatch[2]}`;
    }

    const bmMatch = msg.match(/Best model:\s*([^.]+)\./);
    if (bmMatch) {
      document.getElementById('metricBestModel').textContent =
        `🏆 Best: ${bmMatch[1].trim()}`;
    }

    document.getElementById('trainResultCard').classList.remove('d-none');

    // fill in the comparison table if we have data for all 4 models
    if (comparison?.comparison) {
      const body = document.getElementById('comparisonBody');
      body.innerHTML = '';
      const best = comparison.best_model;

      for (const [name, m] of Object.entries(comparison.comparison)) {
        if (m.error) continue;
        const tr = document.createElement('tr');
        if (name === best) tr.className = 'best-model-row';
        tr.innerHTML = `
          <td>${name === best ? '🏆 ' : ''}${name}</td>
          <td>${(m.accuracy  * 100).toFixed(1)}%</td>
          <td>${(m.precision * 100).toFixed(1)}%</td>
          <td>${(m.recall    * 100).toFixed(1)}%</td>
          <td style="font-weight:700;">${(m.f1 * 100).toFixed(1)}%</td>
        `;
        body.appendChild(tr);
      }
      document.getElementById('comparisonSection').classList.remove('d-none');
    }
  }


  // ---
  // Step 3: Run prediction on a post
  // Sends text + optional image to /predict, then renders the result.
  // ---
  predictForm.addEventListener('submit', async e => {
    e.preventDefault();
    hideAlert(predictAlert);
    resultSection.classList.add('d-none');

    const text      = document.getElementById('postText').value.trim();
    const imageFile = document.getElementById('postImage').files[0];

    if (!text && !imageFile)
      return showAlert(predictAlert, 'warning', 'Please enter text or upload an image.');

    predictBtn.disabled = true;
    predictBtn.innerHTML = '<span class="spinner-border spinner-border-sm me-2"></span>Analysing…';
    predictLoader.classList.remove('d-none');

    const fd = new FormData();
    fd.append('text', text);
    if (imageFile) fd.append('image', imageFile);

    try {
      const res  = await fetch('/predict', { method: 'POST', body: fd });
      const data = await res.json();

      if (res.ok && data.success) {
        renderResult(data);
      } else {
        showAlert(predictAlert, 'danger',
          data.message || 'Prediction failed. Is the model trained?');
      }
    } catch {
      showAlert(predictAlert, 'danger', 'Network error. Is the server running?');
    } finally {
      predictBtn.disabled = false;
      predictBtn.innerHTML = '<i class="fas fa-brain"></i> Run Depression Analysis';
      predictLoader.classList.add('d-none');
    }
  });


  // takes the API response and fills in all the result widgets
  function renderResult(data) {
    const { prediction, confidence, severity, emotions, text_score, image_score } = data;
    const pct         = (confidence * 100).toFixed(1);
    const isDepressed = prediction === 'Depressed';

    // main label
    const labelEl = document.getElementById('predictionLabel');
    labelEl.textContent = prediction;
    labelEl.style.color = isDepressed ? 'var(--red)' : 'var(--green)';

    // severity chip
    const badge = document.getElementById('severityBadge');
    badge.innerHTML         = `${severity.icon} ${severity.label}`;
    badge.style.color       = severity.color;
    badge.style.borderColor = severity.color;
    badge.style.background  = severity.color + '1a';

    // animate the confidence bar (small delay so CSS transition triggers)
    setTimeout(() => {
      const bar = document.getElementById('confidenceBar');
      bar.style.width      = `${pct}%`;
      bar.style.background = isDepressed
        ? 'linear-gradient(90deg,#ef4444,#9f1239)'
        : 'linear-gradient(90deg,#10b981,#059669)';
    }, 80);
    document.getElementById('confidencePct').textContent = `${pct}%`;

    buildGauge(parseFloat(pct), severity.color);

    // text/image sub-scores
    const detailsEl = document.getElementById('scoreDetails');
    detailsEl.innerHTML = '';
    if (text_score  !== null && text_score  !== undefined)
      detailsEl.innerHTML += scoreBox('🧠 Text Score',  text_score,  'var(--accent)');
    if (image_score !== null && image_score !== undefined)
      detailsEl.innerHTML += scoreBox('🖼️ Image Score', image_score, 'var(--cyan)');

    buildEmotions(emotions || {});

    document.getElementById('adviceText').textContent = severity.advice;

    // only show the helpline resources for moderate risk and above
    const showResources = parseFloat(confidence) >= 0.40;
    document.getElementById('resourcesSection').classList.toggle('d-none', !showResources);

    // MoodFeed content recommendation based on severity
    buildMoodFeed(severity.label);

    resultSection.classList.remove('d-none');
    resultSection.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
  }


  // ---
  // MoodFeed recommendation panel
  // Maps severity label to a content group and renders sample posts + content mix.
  // This runs client-side — no extra API call needed.
  // ---

  const MOODFEED_DATA = {
    'Severe Risk': {
      group: 'Crisis Support', color: '#ef4444', icon: 'fa-heart-pulse',
      tagline: 'Showing calm, grounding content to help stabilise your mind.',
      hotline: 'iCall India: 9152987821',
      mix: [
        { icon: 'fa-wind',  color: '#06b6d4', label: 'Breathing Exercises',   pct: 30 },
        { icon: 'fa-tree',  color: '#22c55e', label: 'Nature & Calm Scenes',  pct: 25 },
        { icon: 'fa-phone', color: '#ef4444', label: 'Crisis Resources',      pct: 20 },
        { icon: 'fa-music', color: '#a855f7', label: 'Gentle Music',          pct: 15 },
        { icon: 'fa-star',  color: '#f59e0b', label: 'Positive Affirmations', pct: 10 },
      ],
      posts: [
        { emoji: '🌬️', tag: 'Breathing',   text: 'Box Breathing: Inhale 4s → Hold 4s → Exhale 4s → Hold 4s. Repeat 4 times. Your nervous system will thank you.' },
        { emoji: '💛', tag: 'Affirmation', text: '"You don\'t have to have it all figured out to move forward. One breath. One step. That\'s enough."' },
        { emoji: '🌊', tag: 'Nature',      text: 'Let the ocean wash your worries away. You are stronger than the storm.' },
        { emoji: '🎵', tag: 'Music',       text: '"Weightless" by Marconi Union — scientifically proven to reduce anxiety by 65%. Just breathe.' },
      ],
    },
    'High Risk': {
      group: 'Mood Boost', color: '#f97316', icon: 'fa-sun',
      tagline: 'Showing uplifting, feel-good content to gently shift your mood.',
      hotline: 'Vandrevala Foundation: 1860-2662-345',
      mix: [
        { icon: 'fa-paw',          color: '#f97316', label: 'Cute Animals / Pets',  pct: 30 },
        { icon: 'fa-quote-right',  color: '#6366f1', label: 'Motivational Quotes',  pct: 25 },
        { icon: 'fa-face-laugh',   color: '#eab308', label: 'Comedy & Memes',       pct: 20 },
        { icon: 'fa-newspaper',    color: '#22c55e', label: 'Feel-Good Stories',    pct: 15 },
        { icon: 'fa-mountain-sun', color: '#06b6d4', label: 'Nature & Sunsets',     pct: 10 },
      ],
      posts: [
        { emoji: '🐶', tag: 'Animals', text: 'Golden retriever puppy sees snow for the first time. This 14-second video will fix your entire day.' },
        { emoji: '✨', tag: 'Quote',   text: '"Even the darkest night will end and the sun will rise." — Victor Hugo. You\'ve survived 100% of your bad days.' },
        { emoji: '😂', tag: 'Comedy', text: 'When you finally clean your room and feel like a completely different person. Nothing else changed but it feels amazing.' },
        { emoji: '🌟', tag: 'Story',  text: 'A 92-year-old published her first novel after 40 years of rejection letters. It hit the bestseller list in 3 weeks.' },
      ],
    },
    'Moderate Risk': {
      group: 'Uplift Feed', color: '#eab308', icon: 'fa-arrow-trend-up',
      tagline: 'Showing creative, fun and inspiring content to lift your energy.',
      hotline: null,
      mix: [
        { icon: 'fa-plane',      color: '#06b6d4', label: 'Travel & Adventure',  pct: 25 },
        { icon: 'fa-face-laugh', color: '#eab308', label: 'Comedy & Fun',        pct: 25 },
        { icon: 'fa-music',      color: '#a855f7', label: 'Music & Creativity',  pct: 20 },
        { icon: 'fa-hammer',     color: '#f97316', label: 'Hobbies & DIY',       pct: 15 },
        { icon: 'fa-fire',       color: '#ef4444', label: 'Motivational',        pct: 15 },
      ],
      posts: [
        { emoji: '✈️', tag: 'Travel', text: 'The Maldives on a budget: 7 hidden islands you can actually afford. Sometimes a change of scene changes everything.' },
        { emoji: '😄', tag: 'Humor',  text: 'POV: You said "I\'ll just check one notification" and it\'s now 3am and you know everything about a stranger\'s 2019 wedding.' },
        { emoji: '🎸', tag: 'Music',  text: 'This underground indie track has 300 plays and deserves 300 million. Your new favorite song that nobody knows yet.' },
        { emoji: '🔥', tag: 'Growth', text: 'Your comfort zone is comfortable because nothing grows there. One scary action per day. That\'s all it takes.' },
      ],
    },
    'Low Risk': {
      group: 'Balanced Feed', color: '#22c55e', icon: 'fa-scale-balanced',
      tagline: 'Mostly regular content with a positive tilt — keeping the good vibes going.',
      hotline: null,
      mix: [
        { icon: 'fa-globe',     color: '#6366f1', label: 'General Interest', pct: 40 },
        { icon: 'fa-newspaper', color: '#22c55e', label: 'Positive News',    pct: 25 },
        { icon: 'fa-tv',        color: '#06b6d4', label: 'Entertainment',    pct: 20 },
        { icon: 'fa-leaf',      color: '#a855f7', label: 'Wellness Tips',    pct: 15 },
      ],
      posts: [
        { emoji: '🌍', tag: 'Good News', text: 'Scientists restored 30,000 acres of coral reef. Coral coverage up 28% in 3 years. The planet is healing.' },
        { emoji: '💻', tag: 'Tech',      text: 'Indian startup built an AI that translates sign language to text in real-time with 96% accuracy — built by a deaf engineer.' },
        { emoji: '🥗', tag: 'Wellness', text: 'The 5-min morning routine that sticks: water → 10 pushups → one thing you\'re grateful for. Build from there.' },
      ],
    },
    'Minimal Risk': {
      group: 'Positive Continue', color: '#8b5cf6', icon: 'fa-face-smile-beam',
      tagline: 'You\'re doing great — your feed continues with what you enjoy most.',
      hotline: null,
      mix: [
        { icon: 'fa-heart', color: '#6366f1', label: 'Your Interests', pct: 50 },
        { icon: 'fa-fire',  color: '#f97316', label: 'Trending & Fun', pct: 30 },
        { icon: 'fa-users', color: '#22c55e', label: 'Social Content', pct: 20 },
      ],
      posts: [
        { emoji: '🎯', tag: 'For You',     text: 'The secret to building habits that actually stick — the 2-minute rule explained. Because you\'re clearly on the right track.' },
        { emoji: '🔥', tag: 'Trending',    text: 'This 22-year-old taught himself 4 languages in 8 months, landed a ₹40L package, and documented everything. Thread →' },
        { emoji: '⭐', tag: 'Recommended', text: 'People who liked what you liked also loved this: 12-minute documentary on how Japan\'s bullet trains are never late.' },
      ],
    },
  };

  function buildMoodFeed(severityLabel) {
    const el = document.getElementById('moodFeedSection');
    if (!el) return;

    const cfg = MOODFEED_DATA[severityLabel] || MOODFEED_DATA['Moderate Risk'];
    const c   = cfg.color;

    // build the animated content mix bars
    const barsHtml = cfg.mix.map(m => `
      <div style="display:flex; align-items:center; gap:10px; margin-bottom:8px;">
        <i class="fas ${m.icon}" style="color:${m.color}; width:14px; font-size:12px; flex-shrink:0;"></i>
        <div style="flex:1; height:6px; background:rgba(255,255,255,.06); border-radius:99px; overflow:hidden;">
          <div class="mf-bar" data-w="${m.pct}" style="height:100%; border-radius:99px; background:${m.color}; width:0; transition:width 1s ease;"></div>
        </div>
        <span style="font-size:11px; color:var(--text-muted); min-width:130px;">${m.label}</span>
        <span style="font-size:11px; font-weight:800; color:${m.color}; min-width:30px; text-align:right;">${m.pct}%</span>
      </div>`).join('');

    // sample post cards — staggered animation delay
    const postsHtml = cfg.posts.map((p, i) => `
      <div style="background:rgba(255,255,255,.03); border:1px solid rgba(255,255,255,.07);
                  border-radius:12px; padding:13px 16px; animation:fadeUp .4s ease ${i * 80}ms both;">
        <div style="display:flex; align-items:center; gap:8px; margin-bottom:8px;">
          <span style="font-size:18px;">${p.emoji}</span>
          <span style="font-size:9px; font-weight:800; padding:2px 8px; border-radius:99px;
                       background:${c}18; color:${c}; border:1px solid ${c}33;
                       text-transform:uppercase; letter-spacing:.05em;">${p.tag}</span>
        </div>
        <p style="font-size:12.5px; color:rgba(255,255,255,.82); line-height:1.7; margin:0;">${p.text}</p>
      </div>`).join('');

    const hotlineHtml = cfg.hotline ? `
      <div style="background:rgba(239,68,68,.08); border:1px solid rgba(239,68,68,.2);
                  border-radius:10px; padding:10px 14px; font-size:12px; color:#fda4af; margin-top:14px;">
        <i class="fas fa-phone me-2"></i><strong>Crisis Line:</strong> ${cfg.hotline}
      </div>` : '';

    el.innerHTML = `
      <div style="background:linear-gradient(135deg, ${c}10, ${c}06);
                  border:1px solid ${c}28; border-radius:16px; padding:22px; position:relative; overflow:hidden;">

        <div style="position:absolute; top:-30px; right:-30px; width:120px; height:120px;
                    background:radial-gradient(circle, ${c}20, transparent 70%); pointer-events:none;"></div>

        <div style="display:flex; align-items:center; gap:12px; margin-bottom:18px;">
          <div style="width:44px; height:44px; border-radius:12px; background:${c}1a; border:1px solid ${c}33;
                      display:flex; align-items:center; justify-content:center; font-size:18px; color:${c}; flex-shrink:0;">
            <i class="fas ${cfg.icon}"></i>
          </div>
          <div>
            <div style="font-size:15px; font-weight:800; color:${c};">${cfg.group}</div>
            <div style="font-size:11.5px; color:var(--text-muted); margin-top:2px;">${cfg.tagline}</div>
          </div>
          <span style="margin-left:auto; font-size:9px; font-weight:800; padding:3px 10px;
                       border-radius:99px; background:${c}18; color:${c}; border:1px solid ${c}33;
                       text-transform:uppercase; letter-spacing:.06em; white-space:nowrap;">
            MoodFeed™
          </span>
        </div>

        <div class="row g-3">
          <div class="col-md-5">
            <div style="font-size:10px; font-weight:700; color:var(--text-muted); text-transform:uppercase;
                        letter-spacing:.08em; margin-bottom:12px;">
              <i class="fas fa-sliders me-1"></i> Content Mix for You
            </div>
            ${barsHtml}
          </div>
          <div class="col-md-7">
            <div style="font-size:10px; font-weight:700; color:var(--text-muted); text-transform:uppercase;
                        letter-spacing:.08em; margin-bottom:12px;">
              <i class="fas fa-mobile-screen me-1"></i> Sample Posts You'd See
            </div>
            <div style="display:flex; flex-direction:column; gap:8px;">
              ${postsHtml}
            </div>
          </div>
        </div>

        ${hotlineHtml}
      </div>`;

    el.classList.remove('d-none');

    // trigger the bar animations after the DOM updates
    requestAnimationFrame(() => requestAnimationFrame(() => {
      el.querySelectorAll('.mf-bar').forEach(b => { b.style.width = b.dataset.w + '%'; });
    }));
  }


  function scoreBox(label, score, color) {
    return `
      <div class="col-md-6">
        <div class="metric-box">
          <div style="font-size:22px; font-weight:900; color:${color};">
            ${(score * 100).toFixed(1)}%
          </div>
          <div class="metric-label">${label}</div>
        </div>
      </div>`;
  }

  // semi-circular gauge using Chart.js doughnut
  function buildGauge(pct, color) {
    if (gaugeChart) gaugeChart.destroy();
    const ctx = document.getElementById('gaugeChart').getContext('2d');
    gaugeChart = new Chart(ctx, {
      type: 'doughnut',
      data: {
        datasets: [{
          data: [pct, 100 - pct],
          backgroundColor: [color, 'rgba(255,255,255,0.05)'],
          borderWidth: 0,
          circumference: 270,
          rotation: -135,
        }]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        cutout: '78%',
        plugins: {
          legend:  { display: false },
          tooltip: { enabled: false },
        },
        animation: { duration: 900, easing: 'easeOutQuart' },
      },
    });
    const gaugeVal     = document.getElementById('gaugeValue');
    gaugeVal.textContent = `${pct}%`;
    gaugeVal.style.color = color;
  }

  // colour coding for each emotion type
  const EMOTION_COLORS = {
    Sadness:      '#ec4899',
    Anxiety:      '#f97316',
    Hopelessness: '#ef4444',
    Loneliness:   '#8b5cf6',
    Anger:        '#dc2626',
    Numbness:     '#6b7280',
  };

  function buildEmotions(emotions) {
    // if the page has defined a custom chip-style renderer (index.html does), use that
    if (typeof window._renderEmotions === 'function') {
      const normalised = {};
      for (const [k, v] of Object.entries(emotions)) {
        normalised[k.toLowerCase()] = (typeof v === 'number' && v > 1) ? v / 100 : v;
      }
      window._renderEmotions(normalised);
      return;
    }

    // fallback: simple horizontal bars
    const el = document.getElementById('emotionBars');
    el.innerHTML = '';
    for (const [name, score] of Object.entries(emotions)) {
      const color = EMOTION_COLORS[name] || '#8b5cf6';
      el.innerHTML += `
        <div class="emotion-row">
          <div class="emotion-label">${name}</div>
          <div class="emotion-bar-track">
            <div class="emotion-bar-fill"
                 data-width="${score}"
                 style="width:0%; background:linear-gradient(90deg,${color}88,${color});"></div>
          </div>
          <div class="emotion-pct">${score}%</div>
        </div>`;
    }
    requestAnimationFrame(() => requestAnimationFrame(() => {
      el.querySelectorAll('.emotion-bar-fill').forEach(b => { b.style.width = b.dataset.width + '%'; });
    }));
  }


  // ---
  // Image model section
  // On page load we check if a model already exists and update the dataset counts.
  // When training runs we poll the status endpoint every 3 seconds.
  // ---

  async function loadImageModelStatus() {
    try {
      const res  = await fetch('/image/train/status');
      const data = await res.json();

      // update the image count display
      const di = data.dataset_info || {};
      const depEl = document.getElementById('imgDepCount');
      const nrmEl = document.getElementById('imgNrmCount');
      const totEl = document.getElementById('imgTotalCount');
      if (depEl) depEl.textContent = di.depressed ?? '?';
      if (nrmEl) nrmEl.textContent = di.normal    ?? '?';
      if (totEl) totEl.textContent = di.total     ?? '?';

      // show the "model active" badge if one is already trained
      if (data.model_exists && imgModelBadge) {
        imgModelBadge.classList.remove('d-none');
        const nm = document.getElementById('imgModelName');
        if (nm) nm.textContent = data.best_model || 'Gradient Boosting';
      }

      // if training was already done in a previous session, show the results
      if (data.status === 'done' && imgResultCard) {
        showImgResult(data);
      }
    } catch {
      // silently ignore — not critical on page load
    }
  }
  loadImageModelStatus();


  imgTrainBtn?.addEventListener('click', async () => {
    if (imgTrainAlert)  imgTrainAlert.classList.add('d-none');
    if (imgResultCard)  imgResultCard.classList.add('d-none');
    imgTrainBtn.disabled = true;
    imgTrainBtn.innerHTML = '<span class="spinner-border spinner-border-sm me-2"></span>Starting…';
    if (imgTrainLoader) imgTrainLoader.classList.remove('d-none');

    try {
      const res  = await fetch('/image/train', { method: 'POST' });
      const data = await res.json();
      if (!data.success) {
        showImgAlert('danger', data.message || 'Failed to start image training.');
        resetImgBtn();
        return;
      }
    } catch {
      showImgAlert('danger', 'Network error. Is the server running?');
      resetImgBtn();
      return;
    }

    // poll every 3 seconds for training progress
    clearInterval(imgPollInterval);
    imgPollInterval = setInterval(async () => {
      try {
        const res  = await fetch('/image/train/status');
        const data = await res.json();

        if (imgTrainMsg && data.message) {
          // just show the last line of output — don't dump the whole thing
          const lines = data.message.trim().split('\n');
          imgTrainMsg.textContent = lines[lines.length - 1].slice(0, 80) || 'Training…';
        }

        if (data.status === 'done') {
          clearInterval(imgPollInterval);
          resetImgBtn();
          showImgResult(data);
          showImgAlert('success', 'Visual AI model trained successfully! Image analysis is now active.');
          if (imgModelBadge) {
            imgModelBadge.classList.remove('d-none');
            const nm = document.getElementById('imgModelName');
            if (nm) nm.textContent = data.best_model || 'Gradient Boosting';
          }
        } else if (data.status === 'error') {
          clearInterval(imgPollInterval);
          resetImgBtn();
          showImgAlert('danger', 'Image training failed: ' + (data.message || '').slice(-200));
        }
      } catch {
        clearInterval(imgPollInterval);
        resetImgBtn();
        showImgAlert('danger', 'Lost connection during image training.');
      }
    }, 3000);
  });

  function resetImgBtn() {
    if (!imgTrainBtn) return;
    imgTrainBtn.disabled = false;
    imgTrainBtn.innerHTML = '<i class="fas fa-camera"></i> Train Visual AI Model';
    if (imgTrainLoader) imgTrainLoader.classList.add('d-none');
  }

  function showImgResult(data) {
    if (!imgResultCard) return;
    const accEl = document.getElementById('imgMetricAcc');
    const f1El  = document.getElementById('imgMetricF1');
    const mdEl  = document.getElementById('imgMetricModel');
    if (accEl) accEl.textContent = data.accuracy != null ? (data.accuracy * 100).toFixed(1) + '%' : 'N/A';
    if (f1El)  f1El.textContent  = data.f1       != null ? (data.f1       * 100).toFixed(1) + '%' : 'N/A';
    if (mdEl)  mdEl.textContent  = data.best_model ? 'Best model: ' + data.best_model : '';
    imgResultCard.classList.remove('d-none');
  }

  function showImgAlert(type, msg) {
    if (!imgTrainAlert) return;
    showAlert(imgTrainAlert, type, msg);
  }

});
