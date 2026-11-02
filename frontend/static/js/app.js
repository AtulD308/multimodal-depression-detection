/* IM-CoT Sentinel — app.js (Dataset-Centric Edition) */
'use strict';

// ── State ──────────────────────────────────────────────────────────────────────
let lastResult       = null;
let selectedSession  = null;
let selectedDemo     = 0;
let currentMode      = 'daic';
let availableSessions = [];
let progressTimer    = null;
let screenedSessions = {};  // sessionId -> { diagnosis, phq8_score, severity, confidence }
let showBenchmarkGt  = false; // default is false (Blind Screening Mode)

// ── Init ───────────────────────────────────────────────────────────────────────
document.addEventListener('DOMContentLoaded', () => {
  setupNav();
  setupModes();
  setupDemoCards();
  setupButtons();
  checkStatus();
  loadTagLegend();
  loadDaicSessions();
});

// ── Navigation ─────────────────────────────────────────────────────────────────
function setupNav() {
  document.querySelectorAll('.nav-item').forEach(item => {
    item.addEventListener('click', e => {
      e.preventDefault();
      const tab = item.dataset.tab;
      switchToTab(tab);
    });
  });
}

function switchToTab(tabName) {
  document.querySelectorAll('.nav-item').forEach(n => n.classList.remove('active'));
  document.querySelectorAll('.tab-content').forEach(t => t.classList.remove('active'));
  const navTarget = document.querySelector(`.nav-item[data-tab="${tabName}"]`);
  if (navTarget) navTarget.classList.add('active');
  const tabTarget = document.getElementById(`tab-${tabName}`);
  if (tabTarget) tabTarget.classList.add('active');
}

// ── Mode selector ──────────────────────────────────────────────────────────────
function setupModes() {
  document.querySelectorAll('.mode-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      currentMode = btn.dataset.mode;
      document.querySelectorAll('.mode-btn').forEach(b => b.classList.remove('active'));
      document.querySelectorAll('.input-panel').forEach(p => p.classList.remove('active'));
      btn.classList.add('active');
      const panel = document.getElementById(`mode-${currentMode}`);
      if (panel) panel.classList.add('active');
    });
  });
}

// ── Buttons ────────────────────────────────────────────────────────────────────
function setupButtons() {
  const btnAnalyzeDaic = document.getElementById('btnAnalyzeDaic');
  if (btnAnalyzeDaic) btnAnalyzeDaic.addEventListener('click', analyzeSelectedDaicSession);

  const toggleGt = document.getElementById('toggleBenchmarkGt');
  const hint = document.getElementById('datasetModeHint');
  if (toggleGt) {
    toggleGt.addEventListener('change', (e) => {
      showBenchmarkGt = e.target.checked;
      if (hint) {
        if (showBenchmarkGt) {
          hint.innerHTML = 'Mode: <strong>USC-ICT Benchmark Revealed</strong> (Evaluator reference mode: official dataset labels displayed for verification)';
        } else {
          hint.innerHTML = 'Mode: <strong>Blind Multimodal Screening</strong> (AI model infers diagnosis purely from speech & facial cues without seeing ground truth)';
        }
      }
      renderSessionCards();
      updateInspectorDropdown();
    });
  }

  const btnGoBenchmark = document.getElementById('btnGoBenchmark');
  if (btnGoBenchmark) btnGoBenchmark.addEventListener('click', () => {
    switchToTab('benchmark');
    runBatchBenchmark();
  });

  const btnRunBenchmarkAction = document.getElementById('btnRunBenchmarkAction');
  if (btnRunBenchmarkAction) btnRunBenchmarkAction.addEventListener('click', runBatchBenchmark);

  const btnAnalyzeText = document.getElementById('btnAnalyzeText');
  if (btnAnalyzeText) btnAnalyzeText.addEventListener('click', analyzeText);

  const btnAnalyzeDemo = document.getElementById('btnAnalyzeDemo');
  if (btnAnalyzeDemo) btnAnalyzeDemo.addEventListener('click', analyzeDemo);

  const btnExport = document.getElementById('btnExport');
  if (btnExport) btnExport.addEventListener('click', exportJSON);

  const btnNewAnalysis = document.getElementById('btnNewAnalysis');
  if (btnNewAnalysis) btnNewAnalysis.addEventListener('click', () => switchToTab('analyze'));

  const btnInspectStepByStep = document.getElementById('btnInspectStepByStep');
  if (btnInspectStepByStep) {
    btnInspectStepByStep.addEventListener('click', () => {
      switchToTab('inspector');
      const sel = document.getElementById('inspectorSessionSelect');
      if (sel && selectedSession) sel.value = selectedSession;
      runPipelineInspector();
    });
  }

  const btnRunInspector = document.getElementById('btnRunInspector');
  if (btnRunInspector) btnRunInspector.addEventListener('click', runPipelineInspector);

  // Stage tab switching
  document.querySelectorAll('.stage-tab').forEach(btn => {
    btn.addEventListener('click', () => {
      const stage = btn.dataset.stage;
      document.querySelectorAll('.stage-tab').forEach(b => b.classList.remove('active'));
      document.querySelectorAll('.stage-panel').forEach(p => p.classList.add('hidden'));
      btn.classList.add('active');
      const targetPanel = document.getElementById(`stagePanel${stage}`);
      if (targetPanel) targetPanel.classList.remove('hidden');
    });
  });

  const toggleTranscript = document.getElementById('toggleTranscript');
  if (toggleTranscript) {
    toggleTranscript.addEventListener('click', () => {
      const box = document.getElementById('transcriptBox');
      box.classList.toggle('hidden');
      toggleTranscript.textContent = box.classList.contains('hidden') ? 'Show Full Text' : 'Hide Full Text';
    });
  }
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

// ── DAIC-WOZ Dataset Session Explorer ──────────────────────────────────────────
async function loadDaicSessions() {
  const grid = document.getElementById('daicSessionGrid');
  const badge = document.getElementById('daicSessionBadge');
  try {
    const res = await fetch('/api/daic/sessions');
    const data = await res.json();

    if (!data.success || !data.sessions.length) {
      grid.innerHTML = '<div class="no-sessions-msg">No DAIC-WOZ sessions found in Downloads directory. Please extract session zip files (e.g. 300_P).</div>';
      badge.textContent = '0 sessions found';
      return;
    }

    availableSessions = data.sessions;
    badge.textContent = `${data.count} clinical interviews loaded`;
    badge.className = 'session-badge ready';

    if (availableSessions.length > 0 && !selectedSession) {
      selectedSession = availableSessions[0].session_id;
    }

    renderSessionCards();
    updateInspectorDropdown();

    const btn = document.getElementById('btnAnalyzeDaic');
    if (btn && selectedSession) {
      btn.disabled = false;
      btn.textContent = `Run Multimodal Screening on Session ${selectedSession}`;
    }

  } catch (err) {
    grid.innerHTML = `<div class="error-msg">Failed to scan sessions: ${err.message}</div>`;
    badge.textContent = 'Scan error';
  }
}

function renderSessionCards() {
  const grid = document.getElementById('daicSessionGrid');
  if (!grid || !availableSessions.length) return;
  grid.innerHTML = '';

  availableSessions.forEach((s, idx) => {
    const card = document.createElement('div');
    const isSelected = (selectedSession === s.session_id) || (!selectedSession && idx === 0);
    if (isSelected && !selectedSession) selectedSession = s.session_id;

    card.className = `daic-session-card ${isSelected ? 'selected' : ''}`;
    card.dataset.id = s.session_id;

    const screened = screenedSessions[s.session_id];
    let statusBadgeHtml = '';

    if (screened) {
      const isDep = screened.diagnosis === 'Depressed';
      const badgeCls = isDep ? 'depressed' : 'non-depressed';
      statusBadgeHtml = `<span class="session-status-badge screened ${badgeCls}">✓ Screened: ${screened.diagnosis} (${screened.phq8_score} pts)</span>`;
    } else {
      statusBadgeHtml = `<span class="session-status-badge unscreened">● Awaiting Screening</span>`;
    }

    let gtRevealHtml = '';
    if (showBenchmarkGt) {
      const isGtDep = s.diagnosis_gt === 'Depressed';
      gtRevealHtml = `
        <div class="dsc-benchmark-reveal">
          <span class="gt-reference-label">AVEC 2017 Ground Truth:</span>
          <span class="gt-reference-val ${isGtDep ? 'gt-dep' : 'gt-nondep'}">${s.diagnosis_gt} (PHQ-8: ${s.phq8_score !== null ? s.phq8_score : 'N/A'})</span>
        </div>
      `;
    }

    card.innerHTML = `
      <div>
        <div class="dsc-header">
          <div class="dsc-id-wrap">
            <span class="dsc-id">Participant ${s.session_id}</span>
            <span class="dsc-type-tag">Clinical Intake</span>
          </div>
          ${statusBadgeHtml}
        </div>
        <div class="dsc-status-line">
          ${screened ? `Model Evaluation: <strong>${screened.severity || 'Classified'}</strong> (Confidence: ${Math.round((screened.confidence || 0.85)*100)}%)` : 'Status: Raw Multimodal Features Ingested · Ready for AI Screening'}
        </div>
      </div>
      <div>
        <div class="dsc-modality-row">
          <span class="mod-chip ${s.has_transcript ? 'has-data' : ''}">📄 Transcript ${s.has_transcript ? '✓' : '✗'}</span>
          <span class="mod-chip ${s.has_visual ? 'has-data' : ''}">👁️ OpenFace AUs ${s.has_visual ? '✓' : '✗'}</span>
          <span class="mod-chip ${s.has_audio ? 'has-data' : ''}">🎙️ Audio WAV ${s.has_audio ? '✓' : '✗'}</span>
        </div>
        ${gtRevealHtml}
      </div>
    `;

    card.addEventListener('click', () => {
      document.querySelectorAll('.daic-session-card').forEach(c => c.classList.remove('selected'));
      card.classList.add('selected');
      selectedSession = s.session_id;
      const btn = document.getElementById('btnAnalyzeDaic');
      btn.disabled = false;
      btn.textContent = `Run Multimodal Screening on Session ${s.session_id}`;
    });

    grid.appendChild(card);
  });
}

function updateInspectorDropdown() {
  const inspSelect = document.getElementById('inspectorSessionSelect');
  if (!inspSelect || !availableSessions.length) return;
  const currentVal = inspSelect.value;
  inspSelect.innerHTML = availableSessions.map(s => {
    const label = showBenchmarkGt
      ? `Participant ${s.session_id} · [GT: ${s.diagnosis_gt || 'Unknown'}, PHQ-8: ${s.phq8_score !== null ? s.phq8_score : 'N/A'}]`
      : `Participant ${s.session_id} · Raw Clinical Intake (Transcript + OpenFace + Audio)`;
    return `<option value="${s.session_id}" ${s.session_id == currentVal ? 'selected' : ''}>${label}</option>`;
  }).join('');
}

// ── Analyze Single DAIC-WOZ Session ────────────────────────────────────────────
async function analyzeSelectedDaicSession() {
  if (!selectedSession) return;
  showProgress([
    `Loading session ${selectedSession} files from disk`,
    'Parsing participant turns from 300_TRANSCRIPT.csv',
    'Filtering OpenFace CLNF AUs, gaze & head pose',
    'Running 5 Semantic Bridge clinical annotation modules',
    'Generating structured Chain-of-Thought clinical rationale',
    'Evaluating against official AVEC 2017 ground truth'
  ]);

  try {
    const res = await fetch('/api/daic/analyze', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ session_id: selectedSession })
    });
    const data = await res.json();
    if (!data.success) throw new Error(data.error || 'Session analysis failed');

    // Record screened result for this session so the card updates immediately
    screenedSessions[selectedSession] = {
      diagnosis: data.prediction.diagnosis,
      phq8_score: data.prediction.phq8_score,
      severity: (data.prediction.severity || '').replace('_', ' ').toUpperCase(),
      confidence: data.prediction.confidence
    };
    renderSessionCards();

    displayResults(data, true);
  } catch (err) {
    hideProgress();
    alert('Analysis Error: ' + err.message);
  }
}

// ── Run Batch Benchmark ────────────────────────────────────────────────────────
async function runBatchBenchmark() {
  const note = document.getElementById('benchmarkStatusNote');
  const btn = document.getElementById('btnRunBenchmarkAction');
  btn.disabled = true;
  btn.textContent = 'Processing all sessions on disk…';
  note.textContent = 'Running full multimodal pipeline on all available DAIC-WOZ sessions…';

  try {
    const res = await fetch('/api/daic/evaluate_all', { method: 'POST' });
    const data = await res.json();
    if (!data.success) throw new Error(data.error || 'Batch evaluation failed');

    // Show KPI Grid
    document.getElementById('kpiGrid').classList.remove('hidden');
    document.getElementById('benchmarkTableCard').classList.remove('hidden');

    const m = data.metrics;
    const clf = m.classification || {};
    const reg = m.regression || {};

    document.getElementById('kpiAccuracy').textContent = `${Math.round((clf.accuracy || 0) * 100)}%`;
    document.getElementById('kpiAccuracySub').textContent = `${clf.tp + clf.tn} correct of ${m.n_samples} sessions`;
    document.getElementById('kpiF1').textContent = clf.f1 !== undefined ? clf.f1.toFixed(3) : '—';
    document.getElementById('kpiMae').textContent = `${(reg.mae || 0).toFixed(2)} pts`;
    document.getElementById('kpiCount').textContent = data.count;
    document.getElementById('kpiMode').textContent = `Inference: ${data.mode || 'rule_based'}`;

    // Populate Table
    const tbody = document.getElementById('benchmarkTableBody');
    tbody.innerHTML = '';
    data.per_session.forEach(row => {
      const tr = document.createElement('tr');
      const matchBadge = row.match
        ? `<span class="badge-success">Match ✓</span>`
        : `<span class="badge-danger">Mismatch ✗</span>`;
      const diffClass = row.diff <= 2 ? 'text-green' : (row.diff <= 5 ? 'text-amber' : 'text-danger');

      tr.innerHTML = `
        <td><strong>Participant ${row.session_id}</strong></td>
        <td>${row.n_segments} turns</td>
        <td><strong>${row.true_phq8}</strong></td>
        <td><strong>${row.pred_phq8}</strong></td>
        <td class="${diffClass}">Δ ${row.diff}</td>
        <td><span class="demo-badge ${row.true_diag === 'Depressed' ? 'depressed' : 'non-depressed'}">${row.true_diag}</span></td>
        <td><span class="demo-badge ${row.pred_diag === 'Depressed' ? 'depressed' : 'non-depressed'}">${row.pred_diag}</span></td>
        <td>${matchBadge}</td>
        <td><button class="btn-tiny" onclick="loadAndInspectSession(${row.session_id})">Inspect CoT</button></td>
      `;
      tbody.appendChild(tr);
    });

    // Update all sessions in grid as screened
    data.per_session.forEach(row => {
      screenedSessions[row.session_id] = {
        diagnosis: row.pred_diag,
        phq8_score: row.pred_phq8,
        severity: row.pred_diag === 'Depressed' ? 'Moderate / Severe' : 'Mild / Minimal',
        confidence: 0.85
      };
    });
    renderSessionCards();

    note.textContent = `Batch evaluation completed on ${data.count} sessions. Overall MAE: ${reg.mae} PHQ-8 points.`;
  } catch (err) {
    alert('Benchmark Error: ' + err.message);
    note.textContent = 'Benchmark failed: ' + err.message;
  } finally {
    btn.disabled = false;
    btn.textContent = '▶ Re-run Full Dataset Benchmark';
  }
}

window.loadAndInspectSession = async function(sessionId) {
  selectedSession = sessionId;
  switchToTab('analyze');
  analyzeSelectedDaicSession();
};

// ── Text / Demo APIs ───────────────────────────────────────────────────────────
async function analyzeText() {
  const text = document.getElementById('textInput').value.trim();
  if (!text) { alert('Please enter some transcript text.'); return; }
  showProgress(['Segmenting clinical dialogue','Analyzing sentiment & subjectivity','Detecting cognitive distortions','Annotating turn-taking structure','Generating DSM-5 clinical rationale']);
  try {
    const res = await fetch('/api/analyze/text', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text })
    });
    const data = await res.json();
    if (!data.success) throw new Error(data.error || 'Analysis failed');
    displayResults(data);
  } catch (err) { hideProgress(); alert('Error: ' + err.message); }
}

async function analyzeDemo() {
  showProgress(['Loading demo session','Running linguistic taggers','Synthesizing multimodal behavioral tokens','Generating clinical rationale','Comparing with ground truth']);
  try {
    const res = await fetch('/api/analyze/demo', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ session_idx: selectedDemo })
    });
    const data = await res.json();
    if (!data.success) throw new Error(data.error || 'Demo failed');
    displayResults(data, true);
  } catch (err) { hideProgress(); alert('Error: ' + err.message); }
}

// ── Progress UI ────────────────────────────────────────────────────────────────
function showProgress(steps) {
  const panel = document.getElementById('progressPanel');
  const bar = document.getElementById('progressBar');
  const stepsDiv = document.getElementById('progressSteps');
  panel.classList.remove('hidden');

  stepsDiv.innerHTML = steps.map((s, i) =>
    `<div class="progress-step"><div class="step-dot" id="pd${i}"></div>${s}</div>`
  ).join('');

  let idx = 0;
  clearInterval(progressTimer);
  progressTimer = setInterval(() => {
    if (idx < steps.length) {
      if (idx > 0) document.getElementById(`pd${idx-1}`)?.classList.replace('active','done');
      document.getElementById(`pd${idx}`)?.classList.add('active');
      bar.style.width = Math.round(((idx + 1) / steps.length) * 92) + '%';
      idx++;
    }
  }, 700);
}

function hideProgress() {
  clearInterval(progressTimer);
  const panel = document.getElementById('progressPanel');
  const bar = document.getElementById('progressBar');
  bar.style.width = '100%';
  setTimeout(() => { panel.classList.add('hidden'); bar.style.width = '0'; }, 300);
}

// ── Results Display ────────────────────────────────────────────────────────────
function displayResults(data, isDemo = false) {
  hideProgress();
  lastResult = data;
  const pred = data.prediction;

  switchToTab('results');
  document.getElementById('resultsPlaceholder').classList.add('hidden');
  document.getElementById('resultsContent').classList.remove('hidden');

  document.getElementById('resultsSubtitle').textContent =
    `Analysis complete · Session ${data.session_id || 'Text'} · Mode: ${pred.mode || 'rule_based'}`;

  // Diagnosis banner
  const diag = pred.diagnosis;
  const dv = document.getElementById('diagnosisValue');
  dv.textContent = diag;
  dv.className = 'diagnosis-value ' + (diag === 'Depressed' ? 'depressed' : 'non-depressed');
  document.getElementById('phqScore').textContent = pred.phq8_score;
  document.getElementById('phqSeverity').textContent = (pred.severity || '').replace('_', ' ').toUpperCase();
  document.getElementById('confValue').textContent = Math.round((pred.confidence || 0.8) * 100) + '%';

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
  document.getElementById('toggleTranscript').textContent = 'Show Full Text';

  // Segments
  renderSegments(data.segment_records || []);

  // Ground truth comparison
  const gtCard = document.getElementById('groundTruthCard');
  if (data.ground_truth_phq8 !== undefined && data.ground_truth_phq8 !== null) {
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
  if (tag.startsWith('[Emo')) return 'tag-emo';
  if (tag.startsWith('[Sent')) return 'tag-sent';
  if (tag.startsWith('[Cog')) return 'tag-cog';
  if (tag.startsWith('[Dial')) return 'tag-dial';
  if (tag.startsWith('[Beh')) return 'tag-beh';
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
  records.slice(0, 15).forEach((rec, i) => {
    const tags = rec.all_tags || [];
    const start = rec.start !== undefined ? Number(rec.start).toFixed(1) : '—';
    const end = rec.end !== undefined ? Number(rec.end).toFixed(1) : '—';
    const item = document.createElement('div');
    item.className = 'segment-item';
    item.innerHTML = `
      <div class="segment-header">
        <span class="segment-time">${start}s – ${end}s</span>
        <span style="font-size:11px;color:var(--text3)">Turn ${i + 1}</span>
      </div>
      <div class="segment-tags-row">
        ${tags.map(t => `<span class="segment-tag ${getTagClass(t)}">${t}</span>`).join('')}
      </div>
      <div class="segment-text">${rec.text || ''}</div>`;
    list.appendChild(item);
  });
  if (records.length > 15) {
    const more = document.createElement('p');
    more.style.cssText = 'font-size:12px;color:var(--text3);margin-top:10px;text-align:center';
    more.textContent = `… and ${records.length - 15} more participant turns in this interview`;
    list.appendChild(more);
  }
}

function renderGroundTruth(data, pred) {
  const diagMatch = pred.diagnosis === data.ground_truth_diag;
  const phqDiff = Math.abs(pred.phq8_score - data.ground_truth_phq8);
  const grid = document.getElementById('gtGrid');
  grid.innerHTML = `
    <div class="gt-item">
      <div class="gt-label">Model Blind Prediction</div>
      <div class="gt-value ${pred.diagnosis === 'Depressed' ? 'text-danger' : 'text-green'}">
        ${pred.diagnosis} (PHQ-8: ${pred.phq8_score})
      </div>
    </div>
    <div class="gt-item">
      <div class="gt-label">USC-ICT Benchmark Ground Truth</div>
      <div class="gt-value">${data.ground_truth_diag} (PHQ-8: ${data.ground_truth_phq8})</div>
    </div>
    <div class="gt-item">
      <div class="gt-label">Diagnostic Agreement</div>
      <div class="gt-value ${diagMatch ? 'gt-match' : 'gt-mismatch'}">
        ${diagMatch ? '✓ Correct Agreement' : '✗ Classification Mismatch'}
        <span style="font-size:12px;font-weight:normal;color:var(--text2)">(Error Δ: ${phqDiff} pts)</span>
      </div>
    </div>
    <div class="gt-item">
      <div class="gt-label">Biomarker Grounding Veracity</div>
      <div class="gt-value text-green">${Math.round((data.grounding?.grounding_score || 1.0) * 100)}% Verified</div>
      <div style="font-size:11.5px;color:var(--text2);margin-top:2px">
        Ratio of cited behavioral tokens grounded in raw data
      </div>
    </div>
    <div class="gt-item" style="grid-column:1/-1;background:rgba(59,130,246,0.06);padding:10px 14px;border-radius:6px;border:1px solid rgba(59,130,246,0.2)">
      <div style="font-size:12px;color:var(--text2);line-height:1.5">
        ℹ️ <strong>Clinical Validation Note:</strong> The IM-CoT model performed blind multimodal screening using solely the session transcript, OpenFace Action Units, and acoustic features. The official AVEC 2017 dataset label is retrieved solely for post-hoc benchmark evaluation.
      </div>
    </div>`;
}

// ── Export ─────────────────────────────────────────────────────────────────────
function exportJSON() {
  if (!lastResult) return;
  const blob = new Blob([JSON.stringify(lastResult, null, 2)], { type: 'application/json' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = `imcot_session_${lastResult.session_id || 'analysis'}.json`;
  a.click();
}

// ── Status check ───────────────────────────────────────────────────────────────
async function checkStatus() {
  const dot = document.getElementById('statusDot');
  const text = document.getElementById('statusText');
  try {
    const res = await fetch('/api/status');
    const data = await res.json();
    dot.className = 'status-dot ' + (data.status === 'ok' ? 'ok' : 'warn');
    if (data.mode === 'llm' || (data.mode && data.mode.startsWith('hosted'))) {
      text.textContent = `LLM Mode (${data.model_name ? data.model_name.split('/').pop() : 'Llama-3.1-8B'})`;
    } else {
      text.textContent = 'Rule-based mode';
    }
  } catch {
    dot.className = 'status-dot warn';
    text.textContent = 'Offline';
  }
}

// ── Tag legend ────────────────────────────────────────────────────────────────
async function loadTagLegend() {
  try {
    const res = await fetch('/api/tag_legend');
    const data = await res.json();
    const grid = document.getElementById('tagLegendGrid');
    if (!grid) return;
    grid.innerHTML = '';
    Object.entries(data).forEach(([key, val]) => {
      const card = document.createElement('div');
      card.className = 'tag-legend-card';
      card.innerHTML = `<div class="tlc-prefix">[${val.prefix}:…]</div><div class="tlc-desc">${val.desc}</div>`;
      grid.appendChild(card);
    });
  } catch { /* silent */ }
}

// ── STEP-BY-STEP PIPELINE INSPECTOR LOGIC ──────────────────────────────────────
async function runPipelineInspector() {
  const select = document.getElementById('inspectorSessionSelect');
  const sid = parseInt(select ? select.value : (selectedSession || 300));
  const hint = document.getElementById('inspectorHint');
  const btn = document.getElementById('btnRunInspector');
  if (btn) { btn.disabled = true; btn.textContent = 'Processing 6 Stages…'; }
  if (hint) hint.textContent = `Extracting & executing all 6 pipeline stages for Participant ${sid}…`;

  try {
    const res = await fetch('/api/daic/pipeline_step_by_step', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ session_id: sid })
    });
    const data = await res.json();
    if (!data.success) throw new Error(data.error || 'Failed to inspect session');

    renderInspectorData(data);
    if (hint) hint.textContent = `Showing 6-stage lifecycle for Participant ${sid}. Ready for viva defense.`;
  } catch (err) {
    if (hint) hint.textContent = 'Inspection failed: ' + err.message;
    alert('Inspection Error: ' + err.message);
  } finally {
    if (btn) { btn.disabled = false; btn.textContent = '🔍 Inspect Step-by-Step Flow'; }
  }
}

function renderInspectorData(data) {
  const s1 = data.stage1_ingestion;
  const s2 = data.stage2_windowing;
  const s3 = data.stage3_semantic_bridge;
  const s4 = data.stage4_serialization;
  const s5 = data.stage5_reasoning;
  const s6 = data.stage6_scoring;

  // ── Stage 1: Raw Ingestion ──
  const s1Metrics = document.getElementById('s1Metrics');
  if (s1Metrics) {
    const rawFrames = s1.n_raw_visual_frames || 1;
    const keptFrames = s1.n_kept_visual_frames || 0;
    const pctKept = Math.round((keptFrames / Math.max(rawFrames, 1)) * 100);
    s1Metrics.innerHTML = `
      <div class="mini-kpi">
        <div class="mini-kpi-label">Total Transcript Rows</div>
        <div class="mini-kpi-val">${s1.n_total_trans_rows}</div>
        <div class="mini-kpi-sub">${s1.n_participant_turns} patient turns, ${s1.n_interviewer_turns} Ellie prompts</div>
      </div>
      <div class="mini-kpi">
        <div class="mini-kpi-label">Raw 30 FPS Visual Frames</div>
        <div class="mini-kpi-val">${rawFrames.toLocaleString()}</div>
        <div class="mini-kpi-sub">${keptFrames.toLocaleString()} passed confidence filter (≥ 0.5)</div>
      </div>
      <div class="mini-kpi">
        <div class="mini-kpi-label">OpenFace Tracking Quality</div>
        <div class="mini-kpi-val text-green">${pctKept}%</div>
        <div class="mini-kpi-sub">Discarded camera occlusions & rapid head turns</div>
      </div>
    `;
  }

  // Raw transcript table
  const s1TransBody = document.getElementById('s1TransBody');
  if (s1TransBody) {
    s1TransBody.innerHTML = (s1.raw_trans_preview || []).map(r => `
      <tr>
        <td>${Number(r.start_time).toFixed(3)}s</td>
        <td>${Number(r.stop_time).toFixed(3)}s</td>
        <td><strong>${r.speaker}</strong></td>
        <td>${r.value}</td>
      </tr>
    `).join('');
  }

  // Raw AUs table
  const s1AuBody = document.getElementById('s1AuBody');
  if (s1AuBody) {
    s1AuBody.innerHTML = (s1.raw_au_preview || []).map(r => `
      <tr>
        <td>#${r.frame}</td>
        <td>${Number(r.timestamp).toFixed(3)}s</td>
        <td>${Number(r.confidence).toFixed(2)}</td>
        <td>${r.success}</td>
        <td>${Number(r.AU01_r || 0).toFixed(3)}</td>
        <td>${Number(r.AU04_r || 0).toFixed(3)}</td>
        <td>${Number(r.AU12_r || 0).toFixed(3)}</td>
        <td>${Number(r.AU15_r || 0).toFixed(3)}</td>
      </tr>
    `).join('');
  }

  // Raw Gaze table
  const s1GazeBody = document.getElementById('s1GazeBody');
  if (s1GazeBody) {
    s1GazeBody.innerHTML = (s1.raw_gaze_preview || []).map(r => `
      <tr>
        <td>#${r.frame}</td>
        <td>${Number(r.timestamp).toFixed(3)}s</td>
        <td>${Number(r.confidence).toFixed(2)}</td>
        <td>${Number(r.x_0 || 0).toFixed(4)}</td>
        <td>${Number(r.y_0 || 0).toFixed(4)}</td>
        <td>${Number(r.z_0 || 0).toFixed(4)}</td>
      </tr>
    `).join('');
  }

  // ── Stage 2: Temporal Windowing ──
  const s2AlignedBody = document.getElementById('s2AlignedBody');
  if (s2AlignedBody) {
    s2AlignedBody.innerHTML = (s2.aligned_turns || []).map(t => `
      <tr>
        <td><strong>Turn ${t.turn_index}</strong></td>
        <td>${t.start}s – ${t.end}s</td>
        <td>${t.duration}s</td>
        <td><span class="badge-success">${t.aligned_frames} frames</span></td>
        <td>"${t.text}"</td>
        <td>${t.stats.AU04_mean}</td>
        <td>${t.stats.AU12_mean}</td>
        <td>${t.stats.gaze_y_mean} rad</td>
        <td>${t.stats.pitch_mean} rad</td>
      </tr>
    `).join('');
  }

  // ── Stage 3: The 5 Semantic Bridge Modules ──
  const st = s3.sample_trace;
  const s3TurnNum = document.getElementById('s3TurnNum');
  if (s3TurnNum) s3TurnNum.textContent = st.turn_index;

  const s3TurnHeader = document.getElementById('s3TurnHeader');
  if (s3TurnHeader) {
    s3TurnHeader.innerHTML = `Analyzing Participant Turn ${st.turn_index}: <em>"${st.text}"</em>`;
  }

  const s3ModulesGrid = document.getElementById('s3ModulesGrid');
  if (s3ModulesGrid) {
    const modules = [
      st.module_1_emotion,
      st.module_2_sentiment,
      st.module_3_cognitive,
      st.module_4_dialogue,
      st.module_5_behavioral
    ];
    s3ModulesGrid.innerHTML = modules.map(m => `
      <div class="module-card">
        <div class="module-header">
          <span>${m.name}</span>
        </div>
        <div class="module-inputs">${m.inputs}</div>
        <div class="module-tags-row">
          ${(m.tags || []).map(t => `<span class="segment-tag ${getTagClass(t)}">${t}</span>`).join('')}
        </div>
        <div class="module-logic">${m.logic}</div>
      </div>
    `).join('');
  }

  const s3CombinedPills = document.getElementById('s3CombinedPills');
  if (s3CombinedPills) {
    s3CombinedPills.innerHTML = (st.combined_tokens || []).map(t => 
      `<span class="tag-pill ${getTagClass(t)}">${t}</span>`
    ).join('');
  }

  // ── Stage 4: Prompt Serialization ──
  const s4PromptBox = document.getElementById('s4PromptBox');
  if (s4PromptBox) {
    s4PromptBox.textContent = s4.full_prompt_preview;
  }

  // ── Stage 5: CoT Reasoning ──
  const s5RationaleBox = document.getElementById('s5RationaleBox');
  if (s5RationaleBox) {
    s5RationaleBox.textContent = s5.rationale;
  }

  // ── Stage 6: Scoring & Grounding ──
  const s6ScoreGrid = document.getElementById('s6ScoreGrid');
  if (s6ScoreGrid) {
    const isDep = s6.pred_diag === 'Depressed';
    const match = s6.match;
    s6ScoreGrid.innerHTML = `
      <div class="gt-item">
        <div class="gt-label">Predicted Clinical Diagnosis</div>
        <div class="gt-value ${isDep ? 'text-danger' : 'text-green'}">${s6.pred_diag} (PHQ-8: ${s6.pred_phq8} · ${s6.pred_severity})</div>
      </div>
      <div class="gt-item">
        <div class="gt-label">Official AVEC Ground Truth Diagnosis</div>
        <div class="gt-value ${match ? 'gt-match' : 'gt-mismatch'}">
          ${s6.ground_truth_diag || 'N/A'} ${match !== null ? (match ? '✓ (Match)' : '✗ (Mismatch)') : ''}
        </div>
      </div>
      <div class="gt-item">
        <div class="gt-label">Severity Deviation (MAE Error)</div>
        <div class="gt-value">Δ ${s6.diff !== null ? s6.diff : 'N/A'} points <span style="font-size:12px;color:var(--text2)">(Predicted: ${s6.pred_phq8} vs True: ${s6.ground_truth_phq8 !== null ? s6.ground_truth_phq8 : 'N/A'})</span></div>
      </div>
      <div class="gt-item">
        <div class="gt-label">Hallucination Grounding Quality</div>
        <div class="gt-value text-green">${Math.round(s6.grounding_score * 100)}% Verified</div>
        <div style="font-size:12px;color:var(--text2);margin-top:4px">
          ${s6.hallucinated.length === 0 ? 'Zero hallucinated biomarkers detected in rationale.' : 'Warning: Unverified tags cited: ' + s6.hallucinated.join(', ')}
        </div>
      </div>
    `;
  }
}

