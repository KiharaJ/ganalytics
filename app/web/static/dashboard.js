// AVAP dashboard — control bar + big live feed + events/analytics sidebar.
const $ = (id) => document.getElementById(id);
const state = { running: {}, selectorSig: '', feedFor: null };

function selectedCam() {
  const v = $('active-cam').value;
  return v ? Number(v) : null;
}

// AVAP stores naive UTC timestamps; tag them as UTC so the browser shows local.
function fmtTime(ts) {
  if (!ts) return '';
  const s = /[zZ]|[+-]\d{2}:\d{2}$/.test(ts) ? ts : ts + 'Z';
  return new Date(s).toLocaleTimeString();
}

// ── Cameras + selector + control bar ───────────────────────────────────────
async function loadCameras() {
  let cams, runArr;
  try {
    [cams, runArr] = await Promise.all([
      AVAP.get('/api/cameras'),
      AVAP.get('/api/analysis/status').catch(() => []),
    ]);
  } catch (e) { $('camera-list').textContent = e.message; return; }

  state.running = {};
  runArr.forEach((s) => { state.running[s.camera_id] = s; });

  // Rebuild the selector only when the camera set changes (avoid clobbering choice).
  const sig = cams.map((c) => `${c.id}:${c.status}`).join('|');
  if (sig !== state.selectorSig) {
    const sel = $('active-cam');
    const cur = sel.value;
    sel.innerHTML = '<option value="">— select a camera —</option>' +
      cams.map((c) => `<option value="${c.id}">${c.name} (${c.status})</option>`).join('');
    if (cur && cams.some((c) => String(c.id) === cur)) sel.value = cur;
    else if (cams.length === 1) sel.value = String(cams[0].id);
    state.selectorSig = sig;
  }

  renderCameraList(cams);
  syncControls();
  updateFeed();
}

function renderCameraList(cams) {
  const list = $('camera-list');
  $('camera-count').textContent = cams.length;
  if (!cams.length) { list.innerHTML = '<span class="muted">No cameras yet — onboard one below.</span>'; return; }
  list.innerHTML = cams.map((c) => {
    const ok = c.status === 'online';
    const r = state.running[c.id];
    const dims = c.width ? `${c.width}×${c.height}@${c.fps || '?'}fps` : '';
    const ai = r && r.status === 'running'
      ? `<span class="status-online">analysing</span> <span class="muted">· ${r.frames_processed} frames · ${r.unique_tracks} tracks · ${r.processed_fps} fps</span>`
      : '<span class="muted">idle</span>';
    const role = c.role && c.role !== 'generic'
      ? `<span class="badge">${c.role.replace('_', ' ')}</span>` : '';
    return `<div class="cam-row">
      <div><strong>${c.name}</strong> <span class="${ok ? 'status-online' : 'status-bad'}">${c.status}</span> ${role}
        <br><span class="muted">${c.ip_address} ${c.location || ''} ${dims}</span><br>${ai}</div>
      <div style="text-align:right">
        <button class="secondary" data-pick="${c.id}">Select</button>
        <button class="secondary" data-edit="${c.id}">Edit</button></div>
    </div>`;
  }).join('');
  list.querySelectorAll('[data-pick]').forEach((b) =>
    b.addEventListener('click', () => { $('active-cam').value = b.dataset.pick; onSelect(); }));
  list.querySelectorAll('[data-edit]').forEach((b) =>
    b.addEventListener('click', () => editCamera(Number(b.dataset.edit))));
}

function syncControls() {
  const cam = selectedCam();
  const r = cam ? state.running[cam] : null;
  const running = !!(r && r.status === 'running');
  $('start-btn').disabled = !cam || running;
  $('stop-btn').disabled = !running;
  const st = $('run-status');
  if (!cam) st.textContent = 'No camera selected.';
  else if (running) st.innerHTML = `<span class="status-online">● analysing</span> — ${r.frames_processed} frames, ${r.unique_tracks} tracks, ${r.processed_fps} fps`;
  else st.textContent = 'Idle — click Start analysis.';
  $('feed-stats').textContent = running
    ? `model ${r.model} · ${r.frames_processed} frames processed · ${r.last_detection_count} in last frame`
    : '';
}

// ── Live feed (MJPEG) ───────────────────────────────────────────────────────
function updateFeed() {
  const cam = selectedCam();
  const r = cam ? state.running[cam] : null;
  const desired = (r && r.status === 'running') ? cam : null;
  if (desired === state.feedFor) return;       // avoid restarting the stream
  const img = $('live-feed');
  const ph = $('feed-placeholder');
  if (desired) {
    img.src = `/api/cameras/${desired}/preview.mjpg?token=${encodeURIComponent(AVAP.token())}`;
    img.classList.add('live');
    ph.classList.add('hidden');
    $('feed-cam').textContent = (document.querySelector(`#active-cam option[value="${desired}"]`) || {}).textContent || '';
  } else {
    img.src = '';
    img.classList.remove('live');
    ph.classList.remove('hidden');
    $('feed-cam').textContent = '';
  }
  state.feedFor = desired;
}

function onSelect() {
  syncControls();
  updateFeed();
  loadAnalytics();
  loadHeatmap();
  loadEvents();
  loadPlates();
  loadPresences();
}

// ── Start / stop ────────────────────────────────────────────────────────────
async function startAnalysis() {
  const cam = selectedCam();
  if (!cam) return;
  $('start-btn').disabled = true;
  try {
    await AVAP.post(`/api/cameras/${cam}/analysis/start`, {});
    setTimeout(loadCameras, 800);
  } catch (e) { alert('Start failed: ' + e.message); syncControls(); }
}

async function stopAnalysis() {
  const cam = selectedCam();
  if (!cam) return;
  try { await AVAP.post(`/api/cameras/${cam}/analysis/stop`, {}); setTimeout(loadCameras, 400); }
  catch (e) { alert('Stop failed: ' + e.message); }
}

// ── Live events ─────────────────────────────────────────────────────────────
async function loadEvents() {
  const el = $('event-list');
  const cam = selectedCam();
  const url = '/api/events?limit=25' + (cam ? `&camera_id=${cam}` : '');
  try {
    const events = await AVAP.get(url);
    if (!events.length) { el.innerHTML = '<span class="muted">No events yet.</span>'; return; }
    el.innerHTML = events.map((e) => {
      const t = fmtTime(e.occurred_at);
      const cls = e.severity === 'critical' ? 'status-bad' : e.severity === 'warning' ? '' : 'muted';
      // summary is self-contained (already includes the event type).
      return `<div class="cam-row"><div><strong class="${cls}">${e.summary || e.event_type}</strong></div>
        <div class="muted small" style="text-align:right">cam ${e.camera_id ?? '–'}<br>${t}</div></div>`;
    }).join('');
  } catch (_) { /* transient */ }
}

// ── Recognised plates ───────────────────────────────────────────────────────
async function loadPlates() {
  const el = $('plate-list');
  try {
    const raw = await AVAP.get('/api/license-plates?limit=50');
    // Dedupe by plate text (same plate is read on several frames); keep newest.
    const seen = new Set();
    const plates = raw.filter((p) => {
      const k = p.plate_text || '';
      if (seen.has(k)) return false; seen.add(k); return true;
    });
    $('plate-count').textContent = plates.length || '';
    if (!plates.length) { el.innerHTML = '<span class="muted">No plates read yet.</span>'; return; }
    el.innerHTML = plates.map((p) => {
      const conf = p.ocr_confidence != null ? `${Math.round(p.ocr_confidence * 100)}%` : '';
      const country = p.country ? ` · ${p.country}` : '';
      const ident = [p.color, p.make, p.model].filter(Boolean).join(' ');
      const identRow = ident ? `<br><span class="muted small">${ident}</span>` : '';
      return `<div class="cam-row"><div><strong>${p.plate_text || '—'}</strong>
        <span class="muted small">${country}</span>${identRow}</div>
        <div class="muted small" style="text-align:right">${conf}<br>${fmtTime(p.created_at)}</div></div>`;
    }).join('');
  } catch (_) { /* transient */ }
}

// ── Alerts ──────────────────────────────────────────────────────────────────
async function loadAlerts() {
  const el = $('alert-list');
  try {
    const alerts = await AVAP.get('/api/alerts?limit=30');
    const open = alerts.filter((a) => !a.acknowledged_at);
    $('alert-count').textContent = open.length ? `${open.length} open` : '';
    if (!alerts.length) { el.innerHTML = '<span class="muted">No alerts.</span>'; return; }
    el.innerHTML = alerts.map((a) => {
      const cls = a.severity === 'critical' ? 'status-bad' : a.severity === 'warning' ? '' : 'muted';
      const ack = a.acknowledged_at
        ? '<span class="muted small">ack&#10003;</span>'
        : `<button class="secondary" data-ack="${a.id}">Ack</button>`;
      return `<div class="cam-row"><div><strong class="${cls}">${a.rule_name || 'alert'}</strong>
        <br><span class="muted small">${a.message || ''} · ${fmtTime(a.created_at)}</span></div>
        <div>${ack}</div></div>`;
    }).join('');
    el.querySelectorAll('[data-ack]').forEach((b) =>
      b.addEventListener('click', async () => {
        try { await AVAP.post(`/api/alerts/${b.dataset.ack}/ack`, {}); loadAlerts(); }
        catch (e) { alert(e.message); }
      }));
  } catch (_) { /* transient */ }
}

// ── Alert rules ─────────────────────────────────────────────────────────────
async function loadRules() {
  const el = $('rule-list');
  try {
    const rs = await AVAP.get('/api/rules');
    $('rule-count').textContent = rs.length;
    if (!rs.length) { el.innerHTML = '<span class="muted">No rules yet — add one below.</span>'; return; }
    el.innerHTML = rs.map((r) => {
      const cond = r.min_count > 0 ? `≥${r.min_count} present`
        : r.min_dwell_seconds > 0 ? `dwell ≥${r.min_dwell_seconds}s` : 'on appearance';
      const filt = [r.object_type, r.label_contains].filter(Boolean).join('/') || 'any';
      return `<div class="cam-row"><div><strong>${r.name}</strong>
        <span class="muted small">${filt} · ${cond} · ${r.severity}${r.notify === 'webhook' ? ' · webhook' : ''}</span></div>
        <div><button class="secondary" data-delrule="${r.id}">Delete</button></div></div>`;
    }).join('');
    el.querySelectorAll('[data-delrule]').forEach((b) =>
      b.addEventListener('click', async () => {
        try {
          const res = await fetch(`/api/rules/${b.dataset.delrule}`, {
            method: 'DELETE', headers: { Authorization: 'Bearer ' + AVAP.token() } });
          if (!res.ok && res.status !== 204) throw new Error('delete failed');
          loadRules();
        } catch (e) { alert(e.message); }
      }));
  } catch (e) { el.textContent = e.message; }
}

document.getElementById('rule-form').addEventListener('submit', async (e) => {
  e.preventDefault();
  const val = (id) => document.getElementById(id).value.trim();
  const num = (id) => Number(document.getElementById(id).value) || 0;
  const body = {
    name: val('r-name'), object_type: val('r-type') || null,
    label_contains: val('r-label') || null,
    min_dwell_seconds: num('r-dwell'), min_count: num('r-count'),
    severity: val('r-sev'), webhook_url: val('r-webhook') || null,
    notify: val('r-webhook') ? 'webhook' : 'none',
  };
  try { await AVAP.post('/api/rules', body); e.target.reset(); loadRules(); }
  catch (ex) { alert('Add rule failed: ' + ex.message); }
});

// ── Presence & dwell ────────────────────────────────────────────────────────
function fmtDwell(s) {
  s = Math.round(s || 0);
  if (s < 60) return s + 's';
  const m = Math.floor(s / 60);
  return m + 'm ' + (s % 60) + 's';
}

async function loadPresences() {
  const cam = selectedCam();
  const el = $('presence-list');
  const sum = $('presence-summary');
  if (!cam) { el.innerHTML = '<span class="muted">Select a camera.</span>'; sum.innerHTML = ''; return; }
  try {
    const p = await AVAP.get(`/api/cameras/${cam}/presences`);
    $('presence-count').textContent = p.total_present || '';
    const counts = Object.entries(p.counts || {}).map(([k, v]) => `${k}: ${v}`).join(' · ');
    sum.innerHTML = `<strong>People present: ${p.people_present || 0}</strong>`
      + ` &nbsp;·&nbsp; <strong>Total passed: ${p.people_total || 0}</strong>`
      + (counts ? `<br><span class="muted">now — ${counts}</span>` : '');
    const hdr = $('header-people');
    if (hdr) {
      hdr.textContent = `👥 present ${p.people_present || 0} · passed ${p.people_total || 0}`;
      hdr.classList.remove('hidden');
    }
    if (!p.active || !p.active.length) { el.innerHTML = '<span class="muted">No active objects.</span>'; return; }
    el.innerHTML = p.active.map((a) => {
      const moved = a.moved ? '<span class="badge moved">moved</span>' : '';
      // For vehicles, show the structured classification as chips under the label.
      const chips = [];
      if (a.object_type === 'vehicle') {
        if (a.classification) chips.push(`<span class="badge">${a.classification}</span>`);
        const mm = [a.make, a.model].filter(Boolean).join(' ');
        if (mm) chips.push(`<span class="badge">${mm}${a.year_estimate ? ' ' + a.year_estimate : ''}</span>`);
        if (a.body_style) chips.push(`<span class="badge">${a.body_style}</span>`);
        if (a.has_trailer) chips.push('<span class="badge moved">trailer</span>');
      }
      const chipRow = chips.length ? `<br>${chips.join(' ')}` : '';
      return `<div class="cam-row"><div><strong>${a.label}</strong> ${moved}
        <span class="muted small">${a.object_type}</span>${chipRow}</div>
        <div style="text-align:right">dwell <strong>${fmtDwell(a.dwell_seconds)}</strong></div></div>`;
    }).join('');
  } catch (_) { /* transient */ }
}

// ── Analytics ───────────────────────────────────────────────────────────────
function kvLine(label, obj) {
  const parts = Object.entries(obj || {}).map(([k, v]) => `${k}: ${v}`);
  return parts.length ? `<div><strong>${label}:</strong> ${parts.join(' · ')}</div>` : '';
}

async function loadAnalytics() {
  const el = $('analytics-summary');
  const cam = selectedCam();
  const url = '/api/analytics/summary' + (cam ? `?camera_id=${cam}` : '');
  try {
    const s = await AVAP.get(url);
    const peak = s.peak_hour ? `${s.peak_hour.hour}:00 (${s.peak_hour.count})` : '—';
    const t = s.traffic || {};
    el.innerHTML = [
      `<div><strong>Detections:</strong> ${s.total_detections} · <strong>Tracks:</strong> ${s.unique_tracks} · <strong>Peak:</strong> ${peak}</div>`,
      kvLine('By type', s.by_object_type),
      `<div><strong>Traffic:</strong> in ${t.entering || 0} · out ${t.leaving || 0} · n/a ${t.undirected || 0}</div>`,
      kvLine('Colours', s.vehicle_colors),
      kvLine('Makes', s.vehicle_makes),
      kvLine('Top models', s.vehicle_models),
      kvLine('Classes', s.vehicle_classes),
      kvLine('Species', s.animal_species),
    ].filter(Boolean).join('');
  } catch (e) { el.textContent = e.message; }
}

async function loadHeatmap() {
  const cam = selectedCam();
  const canvas = $('heatmap');
  const ctx = canvas.getContext('2d');
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (!cam) { ctx.fillStyle = '#8b98a5'; ctx.font = '12px sans-serif'; ctx.fillText('select a camera', 10, 20); return; }
  try {
    const hm = await AVAP.get(`/api/analytics/heatmap?camera_id=${cam}&grid=16`);
    const cw = canvas.width / hm.grid, ch = canvas.height / hm.grid, max = hm.max || 1;
    for (let y = 0; y < hm.grid; y++) for (let x = 0; x < hm.grid; x++) {
      const v = hm.cells[y][x] / max;
      if (v <= 0) continue;
      ctx.fillStyle = `rgba(${Math.round(255 * v)},40,${Math.round(255 * (1 - v))},${0.25 + 0.75 * v})`;
      ctx.fillRect(x * cw, y * ch, cw + 1, ch + 1);
    }
    if (!hm.max) { ctx.fillStyle = '#8b98a5'; ctx.font = '12px sans-serif'; ctx.fillText('no detections in window', 10, 20); }
  } catch (e) { ctx.fillStyle = '#f85149'; ctx.font = '12px sans-serif'; ctx.fillText(e.message, 10, 20); }
}

// ── Clear history ───────────────────────────────────────────────────────────
async function clearHistory() {
  if (!confirm('Delete ALL detections, events and recognition data? Cameras are kept. This cannot be undone.')) return;
  try {
    const r = await AVAP.post('/api/admin/clear-history', {});
    alert(`Cleared ${r.total} records.`);
    state.feedFor = 'reset';  // force feed refresh
    await loadCameras();
    onSelect();
  } catch (e) { alert('Clear failed: ' + e.message); }
}

// ── Onboarding + search (forms) ─────────────────────────────────────────────
function collectForm() {
  const val = (id) => $(id).value.trim();
  const num = (id) => { const v = val(id); return v === '' ? null : Number(v); };
  return {
    name: val('c-name'), ip_address: val('c-ip'), port: num('c-port') || 554,
    onvif_port: num('c-onvif'), username: val('c-user') || null, password: val('c-pass') || null,
    rtsp_path: val('c-path') || null, location: val('c-loc') || null,
    direction: val('c-dir') || null, lane: val('c-lane') || null,
    role: val('c-role') || 'generic',
    barrier_controlled: document.getElementById('c-barrier').checked,
  };
}
function showProbe(r) { const o = $('probe-output'); o.classList.remove('hidden'); o.textContent = JSON.stringify(r, null, 2); }

$('test-btn').addEventListener('click', async () => {
  try { showProbe(await AVAP.post('/api/cameras/test-connection', collectForm())); }
  catch (e) { showProbe({ error: e.message }); }
});
$('camera-form').addEventListener('submit', async (e) => {
  e.preventDefault();
  try {
    const cam = await AVAP.post('/api/cameras', collectForm());
    showProbe({ created: cam.id, status: cam.status, note: 'Probing in background — it will appear as online shortly.' });
    e.target.reset();
    setTimeout(async () => { await loadCameras(); $('active-cam').value = String(cam.id); onSelect(); }, 1500);
  } catch (ex) { showProbe({ error: ex.message }); }
});

$('search-form').addEventListener('submit', async (e) => {
  e.preventDefault();
  const val = (id) => $(id).value.trim();
  const p = new URLSearchParams();
  if (val('s-q')) p.set('q', val('s-q'));
  if (val('s-type')) p.set('object_type', val('s-type'));
  if (val('s-color')) p.set('color', val('s-color'));
  if (val('s-plate')) p.set('plate', val('s-plate'));
  if (val('s-make')) p.set('make', val('s-make'));
  if (val('s-model')) p.set('model', val('s-model'));
  if (val('s-class')) p.set('classification', val('s-class'));
  const cam = selectedCam(); if (cam) p.set('camera_id', cam);
  const out = $('search-output'); out.classList.remove('hidden');
  try { out.textContent = JSON.stringify(await AVAP.get('/api/analytics/search?' + p.toString()), null, 2); }
  catch (ex) { out.textContent = ex.message; }
});

// ── Wire up + polling ───────────────────────────────────────────────────────
// ── Sidebar module router ─────────────────────────────────────────────────
function showView(name) {
  document.querySelectorAll('.side-nav a').forEach((a) =>
    a.classList.toggle('active', a.dataset.view === name));
  document.querySelectorAll('.view').forEach((v) =>
    v.classList.toggle('hidden', v.dataset.view !== name));
  if (name === 'reporting') loadPasses();
  if (name === 'monitoring') { loadAnalytics(); loadHeatmap(); loadPlates(); }
}
document.querySelectorAll('.side-nav a').forEach((a) =>
  a.addEventListener('click', () => showView(a.dataset.view)));

// ── Reporting: vehicle gate-pass log ──────────────────────────────────────
let _passes = [];
async function loadPasses() {
  const cam = selectedCam();
  const url = '/api/integration/vehicle-passes?limit=200' + (cam ? `&camera_id=${cam}` : '');
  const tb = $('passes-table');
  try {
    const data = await AVAP.get(url);
    _passes = data.passes || [];
    if (!_passes.length) { tb.innerHTML = '<tr><td colspan="11" class="muted">No passes yet.</td></tr>'; return; }
    const ptBadge = (t) => {
      const cls = (t === 'entry' || t === 'exit') ? 'badge' : 'badge moved';
      return `<span class="${cls}">${t || 'pass'}</span>`;
    };
    const makeModel = (p) => {
      const mm = [p.make, p.model].filter(Boolean).join(' ');
      if (!mm) return '—';
      return mm + (p.year_estimate ? ` <span class="muted small">${p.year_estimate}</span>` : '');
    };
    const speed = (p) => p.speed_kmh != null ? `${p.speed_kmh} km/h` : '—';
    const klass = (p) => p.classification ? `<span class="badge">${p.classification}</span>` : '—';
    tb.innerHTML = _passes.slice().reverse().map((p) => `<tr>
      <td>${fmtTime(p.exited_at)}</td><td>${ptBadge(p.pass_type)}</td>
      <td><strong>${p.plate_text || '—'}</strong></td>
      <td>${makeModel(p)}</td>
      <td>${p.color || '—'}</td><td>${p.body_style || p.vehicle_type || '—'}</td>
      <td>${klass(p)}</td>
      <td>${speed(p)}</td>
      <td>${p.dwell_seconds != null ? p.dwell_seconds + 's' : '—'}</td>
      <td>${p.camera_name || p.camera_id || '—'}</td><td>${p.direction || '—'}</td></tr>`).join('');
  } catch (e) { tb.innerHTML = `<tr><td colspan="11" class="status-bad">${e.message}</td></tr>`; }
}
$('export-passes').addEventListener('click', () => {
  if (!_passes.length) return alert('No passes to export.');
  const cols = ['exited_at', 'entered_at', 'plate_text', 'plate_country', 'make', 'model',
    'year_estimate', 'color', 'vehicle_type', 'body_style', 'classification', 'speed_kmh',
    'has_trailer', 'dwell_seconds', 'camera_name', 'location', 'direction'];
  const csv = [cols.join(',')].concat(_passes.map((p) =>
    cols.map((c) => `"${(p[c] ?? '').toString().replace(/"/g, '""')}"`).join(','))).join('\n');
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([csv], { type: 'text/csv' }));
  a.download = 'vehicle-passes.csv';
  a.click();
});

// ── Edit camera settings ──────────────────────────────────────────────────
function editCamera(id) {
  const c = (window.__cams || []).find((x) => x.id === id);
  if (!c) return;
  $('ce-id').value = id;
  $('ce-title').textContent = c.name;
  $('ce-name').value = c.name || '';
  $('ce-role').value = c.role || 'generic';
  $('ce-loc').value = c.location || '';
  $('ce-dir').value = c.direction || '';
  $('ce-lane').value = c.lane || '';
  $('ce-barrier').checked = !!c.barrier_controlled;
  $('ce-inbound').value = c.inbound_motion || '';
  $('ce-mpp').value = c.meters_per_pixel ?? '';
  $('ce-user').value = c.username || '';
  $('ce-pass').value = '';
  $('ce-path').value = c.rtsp_path || '';
  $('ce-onvif').value = c.onvif_port ?? '';
  $('ce-output').classList.add('hidden');
  const card = $('camera-edit-card');
  card.style.display = 'block';
  card.scrollIntoView({ behavior: 'smooth' });
}

$('ce-cancel').addEventListener('click', () => { $('camera-edit-card').style.display = 'none'; });

$('camera-edit-form').addEventListener('submit', async (e) => {
  e.preventDefault();
  const id = $('ce-id').value;
  const val = (i) => $(i).value.trim();
  const body = {
    name: val('ce-name'), role: val('ce-role'),
    location: val('ce-loc') || null, direction: val('ce-dir') || null,
    lane: val('ce-lane') || null, barrier_controlled: $('ce-barrier').checked,
    inbound_motion: val('ce-inbound') || null,
    meters_per_pixel: val('ce-mpp') ? Number(val('ce-mpp')) : null,
    username: val('ce-user') || null, rtsp_path: val('ce-path') || null,
    onvif_port: val('ce-onvif') ? Number(val('ce-onvif')) : null,
  };
  if (val('ce-pass')) body.password = val('ce-pass');   // only change if provided
  try {
    const res = await fetch(`/api/cameras/${id}`, {
      method: 'PATCH', headers: { 'Content-Type': 'application/json',
        Authorization: 'Bearer ' + AVAP.token() }, body: JSON.stringify(body) });
    if (!res.ok) throw new Error((await res.json().catch(() => ({}))).detail || 'update failed');
    const out = $('ce-output'); out.classList.remove('hidden'); out.textContent = 'Saved.';
    await loadCameras();
    setTimeout(() => { $('camera-edit-card').style.display = 'none'; }, 600);
  } catch (ex) { const o = $('ce-output'); o.classList.remove('hidden'); o.textContent = ex.message; }
});

$('ce-delete').addEventListener('click', async () => {
  const id = $('ce-id').value;
  if (!confirm('Delete this camera? Its history is kept but it is removed from the list.')) return;
  try {
    const res = await fetch(`/api/cameras/${id}`, {
      method: 'DELETE', headers: { Authorization: 'Bearer ' + AVAP.token() } });
    if (!res.ok && res.status !== 204) throw new Error('delete failed');
    $('camera-edit-card').style.display = 'none';
    loadCameras();
  } catch (ex) { alert(ex.message); }
});

$('active-cam').addEventListener('change', onSelect);
$('start-btn').addEventListener('click', startAnalysis);
$('stop-btn').addEventListener('click', stopAnalysis);
$('clear-history-btn').addEventListener('click', clearHistory);

// Fullscreen the live feed.
$('feed-fullscreen').addEventListener('click', () => {
  const el = $('feed-wrap');
  if (document.fullscreenElement) document.exitFullscreen();
  else if (el.requestFullscreen) el.requestFullscreen();
  else if (el.webkitRequestFullscreen) el.webkitRequestFullscreen();
});

// Detection-model profiles.
const MODEL_PROFILES = {
  fast: { model: 'yolo11n.pt', confidence: 0.35 },
  balanced: { model: 'yolo11s.pt', confidence: 0.30 },
  sensitive: { model: 'yolo11s.pt', confidence: 0.20 },
  accurate: { model: 'yolo11m.pt', confidence: 0.30 },  // fewer car/truck confusions
  precise: { model: 'yolo11l.pt', confidence: 0.30 },   // best class accuracy, slowest on CPU
  world: { model: 'yolov8s-worldv2.pt', confidence: 0.08 },  // low conf: open-vocab hits are weaker
};

async function applyModel(value) {
  const p = { ...MODEL_PROFILES[value] };
  if (!p.model) return;
  if (value === 'world') p.classes = $('world-classes').value;
  $('run-status').textContent = 'Switching model… (YOLO-World is slower to load)';
  try {
    await AVAP.post('/api/analysis/model', p);   // restarts running analyses
    setTimeout(loadCameras, 1500);
  } catch (ex) { alert('Model change failed: ' + ex.message); }
}

$('model-profile').addEventListener('change', (e) => {
  $('world-classes-wrap').style.display = e.target.value === 'world' ? '' : 'none';
  applyModel(e.target.value);
});
$('world-apply').addEventListener('click', () => {
  if ($('model-profile').value === 'world') applyModel('world');
});

async function syncModelProfile() {
  try {
    const c = await AVAP.get('/api/analysis/model');
    let v = 'balanced';
    const m = (c.model || '').toLowerCase();
    if (m.includes('world')) v = 'world';
    else if (m.includes('11l')) v = 'precise';
    else if (m.includes('11m')) v = 'accurate';
    else if (m.includes('11n')) v = 'fast';
    else if (c.confidence <= 0.22) v = 'sensitive';
    $('model-profile').value = v;
    if (v === 'world') {
      $('world-classes-wrap').style.display = '';
      if (c.classes) $('world-classes').value = c.classes;
    }
  } catch (_) { /* ignore */ }
}

(async () => {
  await loadCameras();
  syncModelProfile();
  onSelect();
  loadAlerts();
  loadRules();
})();
setInterval(loadCameras, 4000);   // refreshes controls + feed state
setInterval(loadEvents, 4000);
setInterval(loadPlates, 4000);
setInterval(loadPresences, 3000);
setInterval(loadAlerts, 5000);
setInterval(loadAnalytics, 8000);
setInterval(loadHeatmap, 8000);
