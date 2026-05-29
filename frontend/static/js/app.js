/* IM-CoT Sentinel — app.js */
'use strict';

// ── State ──────────────────────────────────────────────────────────────────────
let lastResult   = null;
let selectedDemo = 0;
let currentMode  = 'text';

// ── Init ───────────────────────────────────────────────────────────────────────
document.addEventListener('DOMContentLoaded', () => {
  setupNav();
  setupModes();
  setupDemoCards();
  setupDropZone();
  setupButtons();
  checkStatus();
  loadTagLegend();
});

// ── Navigation ─────────────────────────────────────────────────────────────────
function setupNav() {
  document.querySelectorAll('.nav-item').forEach(item => {
    item.addEventListener('click', e => {
      e.preventDefault();
      const tab = item.dataset.tab;
      document.querySelectorAll('.nav-item').forEach(n => n.classList.remove('active'));
      document.querySelectorAll('.tab-content').forEach(t => t.classList.remove('active'));
      item.classList.add('active');
      document.getElementById(`tab-${tab}`).classList.add('active');
    });
  });
}

// ── Mode selector ──────────────────────────────────────────────────────────────
function setupModes() {
  document.querySelectorAll('.mode-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      currentMode = btn.dataset.mode;
      document.querySelectorAll('.mode-btn').forEach(b => b.classList.remove('active'));
      document.querySelectorAll('.input-panel').forEach(p => p.classList.remove('active'));
      btn.classList.add('active');
      document.getElementById(`mode-${currentMode}`).classList.add('active');
    });
  });
}

// ── Demo cards ─────────────────────────────────────────────────────────────────
function setupDemoCards() {
  document.querySelectorAll('.demo-card').forEach(card => {
    card.addEventListener('click', () => {
      document.querySelectorAll('.demo-card').forEach(c => c.classList.remove('selected'));
      card.classList.add('selected');
      selectedDemo = parseInt(card.dataset.idx);
    });
  });
}

// ── Drop zone ──────────────────────────────────────────────────────────────────
function setupDropZone() {
  const zone  = document.getElementById('dropZone');
  const input = document.getElementById('fileInput');
  const info  = document.getElementById('fileInfo');
  const name  = document.getElementById('fileName');

  zone.addEventListener('dragover', e => { e.preventDefault(); zone.classList.add('drag-over'); });
  zone.addEventListener('dragleave', () => zone.classList.remove('drag-over'));
  zone.addEventListener('drop', e => {
    e.preventDefault();
    zone.classList.remove('drag-over');
    if (e.dataTransfer.files[0]) showFile(e.dataTransfer.files[0]);
  });
  input.addEventListener('change', () => { if (input.files[0]) showFile(input.files[0]); });

  function showFile(file) {
    name.textContent = file.name;
    info.classList.remove('hidden');
    info._file = file;
  }
}

// ── Buttons ────────────────────────────────────────────────────────────────────
function setupButtons() {
  document.getElementById('btnAnalyzeText').addEventListener('click', analyzeText);
  document.getElementById('btnAnalyzeVideo').addEventListener('click', analyzeVideo);
  document.getElementById('btnAnalyzeDemo').addEventListener('click', analyzeDemo);
  document.getElementById('btnExport').addEventListener('click', exportJSON);
  document.getElementById('btnNewAnalysis').addEventListener('click', newAnalysis);
  document.getElementById('toggleTranscript').addEventListener('click', () => {
    const box = document.getElementById('transcriptBox');
    const btn = document.getElementById('toggleTranscript');
    box.classList.toggle('hidden');
    btn.textContent = box.classList.contains('hidden') ? 'Show' : 'Hide';
  });
}

// ── API calls ──────────────────────────────────────────────────────────────────
async function analyzeText() {
  const text = document.getElementById('textInput').value.trim();
  if (!text) { alert('Please enter some text first.'); return; }
  showProgress(['Segmenting transcript','Running emotion & sentiment tagger','Detecting cognitive distortions','Annotating dialogue structure','Encoding behavioral descriptors','Running NLP inference']);
  try {
    const res  = await fetch('/api/analyze/text', {
      method:  'POST',
      headers: {'Content-Type': 'application/json'},
      body:    JSON.stringify({ text })
    });
    const data = await res.json();
    if (!data.success) throw new Error(data.error || 'Analysis failed');
    displayResults(data);
  } catch (err) { hideProgress(); alert('Error: ' + err.message); }
}

async function analyzeVideo() {
  const info = document.getElementById('fileInfo');
  const file = info._file;
  if (!file) { alert('Please select a file first.'); return; }
  showProgress(['Extracting audio track','Running OpenFace visual analysis','Running OpenSMILE acoustic extraction','Transcribing with Whisper','Running enhanced semantic bridge','Running NLP-centric inference']);
  try {
    const form = new FormData();
    form.append('file', file);
    const res  = await fetch('/api/analyze/video', { method: 'POST', body: form });
    const data = await res.json();
    if (!data.success) throw new Error(data.error || 'Analysis failed');
    displayResults(data);
  } catch (err) { hideProgress(); alert('Error: ' + err.message); }
}

async function analyzeDemo() {
  showProgress(['Loading demo session','Running emotion & sentiment tagger','Detecting cognitive distortions','Encoding behavioral descriptors','Running chain-of-thought inference','Evaluating against ground truth']);
  try {
    const res  = await fetch('/api/analyze/demo', {
      method:  'POST',
      headers: {'Content-Type': 'application/json'},
      body:    JSON.stringify({ session_idx: selectedDemo })
    });
    const data = await res.json();
    if (!data.success) throw new Error(data.error || 'Demo failed');
    displayResults(data, true);
  } catch (err) { hideProgress(); alert('Error: ' + err.message); }
}

// ── Progress UI ────────────────────────────────────────────────────────────────
let progressTimer = null;
function showProgress(steps) {
  const panel = document.getElementById('progressPanel');
  const bar   = document.getElementById('progressBar');
  const stepsDiv = document.getElementById('progressSteps');
  panel.classList.remove('hidden');

  stepsDiv.innerHTML = steps.map((s, i) =>
    `<div class="progress-step"><div class="step-dot" id="pd${i}"></div>${s}</div>`
  ).join('');

  let pct = 0;
  let idx = 0;
  const interval = 800;

  clearInterval(progressTimer);
  progressTimer = setInterval(() => {
    if (idx < steps.length) {
      if (idx > 0) document.getElementById(`pd${idx-1}`)?.classList.replace('active','done');
      document.getElementById(`pd${idx}`)?.classList.add('active');
      pct = Math.round(((idx + 1) / steps.length) * 92);
      bar.style.width = pct + '%';
      idx++;
    }
  }, interval);
}

function hideProgress() {
  clearInterval(progressTimer);
  const panel = document.getElementById('progressPanel');
  const bar   = document.getElementById('progressBar');
  bar.style.width = '100%';
  setTimeout(() => { panel.classList.add('hidden'); bar.style.width = '0'; }, 400);
}

// ── Results display ────────────────────────────────────────────────────────────
function displayResults(data, isDemo = false) {
  hideProgress();
  lastResult = data;
  const pred = data.prediction;

  // Switch to results tab
  document.querySelectorAll('.nav-item').forEach(n => n.classList.remove('active'));
  document.querySelectorAll('.tab-content').forEach(t => t.classList.remove('active'));
  document.querySelector('[data-tab="results"]').classList.add('active');
  document.getElementById('tab-results').classList.add('active');

  document.getElementById('resultsPlaceholder').classList.add('hidden');
  document.getElementById('resultsContent').classList.remove('hidden');

  // Subtitle
  document.getElementById('resultsSubtitle').textContent =
    `Analysis complete · ${data.input_mode} mode · ${pred.mode || 'demo'} inference`;

  // Diagnosis banner
  const diag = pred.diagnosis;
  const dv = document.getElementById('diagnosisValue');
  dv.textContent = diag;
  dv.className = 'diagnosis-value ' + (diag === 'Depressed' ? 'depressed' : 'non-depressed');
  document.getElementById('phqScore').textContent = pred.phq8_score;
  document.getElementById('phqSeverity').textContent = (pred.severity || '').replace('_', ' ');
  document.getElementById('confValue').textContent = Math.round((pred.confidence || 0) * 100) + '%';

  // PHQ-8 bar
  const pct = Math.min((pred.phq8_score / 24) * 100, 100);
  document.getElementById('phqBarFill').style.width = pct + '%';

  // Rationale
  document.getElementById('rationaleText').textContent = pred.rationale || 'No rationale generated.';

  // Tag chart
  renderTagChart(data.tag_summary || []);

  // Augmented transcript
  const tb = document.getElementById('transcriptBox');
  tb.textContent = data.augmented_transcript || '';
  tb.classList.add('hidden');
  document.getElementById('toggleTranscript').textContent = 'Show';

  // Segments
  renderSegments(data.segment_records || []);

  // Ground truth (demo only)
  const gtCard = document.getElementById('groundTruthCard');
  if (isDemo && data.ground_truth_phq8 !== undefined) {
    gtCard.classList.remove('hidden');
    renderGroundTruth(data, pred);
  } else {
    gtCard.classList.add('hidden');
  }
}

function renderTagChart(tags) {
  const container = document.getElementById('tagChart');
  container.innerHTML = '';
  tags.forEach(({ tag, count }) => {
    const cls = getTagClass(tag);
    const pill = document.createElement('div');
    pill.className = `tag-pill ${cls}`;
    pill.innerHTML = `${tag} <span class="tag-pill-count">${count}</span>`;
    container.appendChild(pill);
  });
}

function getTagClass(tag) {
  if (tag.startsWith('[Emo'))     return 'tag-emo';
  if (tag.startsWith('[Sent'))    return 'tag-sent';
  if (tag.startsWith('[Cog'))     return 'tag-cog';
  if (tag.startsWith('[Dial'))    return 'tag-dial';
  if (tag.startsWith('[Beh'))     return 'tag-beh';
  if (tag.startsWith('[Facial') || tag.startsWith('[Gaze') || tag.startsWith('[Head')) return 'tag-facial';
  if (tag.startsWith('[Voice') || tag.startsWith('[Speech')) return 'tag-voice';
  return 'tag-other';
}

function renderSegments(records) {
  const list = document.getElementById('segmentsList');
  list.innerHTML = '';
  if (!records.length) {
    list.innerHTML = '<p style="color:var(--text2);font-size:13px">No segment data available.</p>';
    return;
  }
  records.slice(0, 12).forEach((rec, i) => {
    const tags = rec.all_tags || [];
    const start = rec.start !== undefined ? rec.start.toFixed(1) : '—';
    const end   = rec.end   !== undefined ? rec.end.toFixed(1) : '—';
    const item  = document.createElement('div');
    item.className = 'segment-item';
    item.innerHTML = `
      <div class="segment-header">
        <span class="segment-time">${start}s – ${end}s</span>
        <span style="font-size:11px;color:var(--text3)">Segment ${i + 1}</span>
      </div>
      <div class="segment-tags-row">
        ${tags.map(t => `<span class="segment-tag ${getTagClass(t)}">${t}</span>`).join('')}
      </div>
      <div class="segment-text">${rec.text || ''}</div>`;
    list.appendChild(item);
  });
  if (records.length > 12) {
    const more = document.createElement('p');
    more.style.cssText = 'font-size:12px;color:var(--text3);margin-top:8px;text-align:center';
    more.textContent = `… and ${records.length - 12} more segments`;
    list.appendChild(more);
  }
}

function renderGroundTruth(data, pred) {
  const diagMatch = pred.diagnosis === data.ground_truth_diag;
  const phqDiff   = Math.abs(pred.phq8_score - data.ground_truth_phq8);
  const grid = document.getElementById('gtGrid');
  grid.innerHTML = `
    <div class="gt-item">
      <div class="gt-label">Ground Truth Diagnosis</div>
      <div class="gt-value ${diagMatch ? 'gt-match' : 'gt-mismatch'}">${data.ground_truth_diag} ${diagMatch ? '✓' : '✗'}</div>
    </div>
    <div class="gt-item">
      <div class="gt-label">Ground Truth PHQ-8</div>
      <div class="gt-value">${data.ground_truth_phq8} <span style="font-size:13px;color:var(--text2)">(predicted: ${pred.phq8_score}, Δ${phqDiff})</span></div>
    </div>
    <div class="gt-item" style="grid-column:1/-1">
      <div class="gt-label">Ground Truth Rationale</div>
      <div style="font-size:13px;color:var(--text2);line-height:1.6;margin-top:6px">${data.notes || ''}</div>
    </div>`;
}

// ── Export ─────────────────────────────────────────────────────────────────────
function exportJSON() {
  if (!lastResult) return;
  const blob = new Blob([JSON.stringify(lastResult, null, 2)], { type: 'application/json' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = 'imcot_result.json';
  a.click();
}

function newAnalysis() {
  document.querySelectorAll('.nav-item').forEach(n => n.classList.remove('active'));
  document.querySelectorAll('.tab-content').forEach(t => t.classList.remove('active'));
  document.querySelector('[data-tab="analyze"]').classList.add('active');
  document.getElementById('tab-analyze').classList.add('active');
  document.getElementById('resultsContent').classList.add('hidden');
  document.getElementById('resultsPlaceholder').classList.remove('hidden');
}

// ── Status check ───────────────────────────────────────────────────────────────
async function checkStatus() {
  const dot  = document.getElementById('statusDot');
  const text = document.getElementById('statusText');
  try {
    const res  = await fetch('/api/status');
    const data = await res.json();
    const mode = data.mode === 'llm' ? 'LLM mode' : 'Demo mode';
    dot.className  = 'status-dot ' + (data.status === 'ok' ? 'ok' : 'warn');
    text.textContent = mode;
  } catch {
    dot.className  = 'status-dot warn';
    text.textContent = 'Offline';
  }
}

// ── Tag legend ────────────────────────────────────────────────────────────────
async function loadTagLegend() {
  try {
    const res  = await fetch('/api/tag_legend');
    const data = await res.json();
    const grid = document.getElementById('tagLegendGrid');
    if (!grid) return;
    Object.entries(data).forEach(([key, val]) => {
      const card = document.createElement('div');
      card.className = 'tag-legend-card';
      card.innerHTML = `<div class="tlc-prefix">[${val.prefix}:…]</div><div class="tlc-desc">${val.desc}</div>`;
      grid.appendChild(card);
    });
  } catch { /* silent */ }
}
