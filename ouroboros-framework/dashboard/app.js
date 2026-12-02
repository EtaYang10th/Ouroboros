// Task index lists every task; each task has its own snapshot file loaded into
// the main stage + inspector when its rail cell is selected.
//
// The task grid + replay snapshots are now PER-DATASET
// (../results/log/<dataset>/), so different datasets never share one grid. The
// active dataset is resolved once at startup from /api/dataset (which reads the
// server's OURO_DASHBOARD_DATASET / ouroboros_state.json). Until resolved we use
// the legacy global path so a fresh/older tree still renders. ouroboros_state.json
// stays GLOBAL (cross-dataset "last run" pointer), so LEGACY_STATE_URL is fixed.
let ACTIVE_DATASET = null;                                    // set by resolveActiveDataset()
let LOG_BASE = '../results/log';                              // -> ../results/log/<dataset> once resolved
let INDEX_URL = `${LOG_BASE}/ouroboros_index.json`;
let TASKS_DIR = `${LOG_BASE}/tasks/`;
const LEGACY_STATE_URL = '../results/log/ouroboros_state.json';  // global fallback for older runs
const POLL_INTERVAL = 1000;

// Resolve which dataset this dashboard instance is scoped to and point the
// index/tasks URLs at that dataset's per-dataset log dir. No-op (keeps legacy
// global paths) when the server can't name a dataset yet (fresh tree).
async function resolveActiveDataset() {
  try {
    const resp = await fetch('/api/dataset?t=' + Date.now());
    if (!resp.ok) return;
    const data = await resp.json();
    const ds = data && data.dataset ? String(data.dataset).trim() : '';
    if (ds) {
      ACTIVE_DATASET = ds;
      LOG_BASE = `../results/log/${encodeURIComponent(ds)}`;
      INDEX_URL = `${LOG_BASE}/ouroboros_index.json`;
      TASKS_DIR = `${LOG_BASE}/tasks/`;
    }
  } catch (e) {
    // Leave legacy global paths in place; pollState still falls back gracefully.
  }
}

// View state: dashboard opens on HOME (chat composer); submitting or selecting
// a task switches to TASK view; clicking the title returns home.
const mainStage = document.querySelector('.main-stage');
function goHome() {
  mainStage.classList.add('home');
  mainStage.classList.remove('replaying');
  const tcInput = document.getElementById('tc-input');
  if (tcInput) setTimeout(() => tcInput.focus(), 30);
}
function showTaskView() {
  mainStage.classList.remove('home');
}

let lastGoodState = null;
let lastTaskTimestamp = null;
let memoryFilter = 'all';
let activeInspector = 'memory';
let fetchErrors = 0;
// Suppressed base (seed) assets for the active dataset. Layered: core manifest
// + this dataset's patch manifest. Cached from /api/suppressed and shown as a
// banner in the Tool Registry inspector so the per-dataset suppression is
// visible (the user asked to monitor which assets each dataset retires).
let suppressedInfo = null;
async function fetchSuppressed() {
  try {
    const resp = await fetch('/api/suppressed?t=' + Date.now());
    if (!resp.ok) return;
    suppressedInfo = await resp.json();
  } catch (e) {
    // View-only; leave the last good value in place on a transient failure.
  }
}

// null => auto-follow the most recently updated task; set on cell click.
let selectedTaskId = null;
let userPinnedSelection = false;  // true once the user explicitly clicks a cell
let lastIndex = { tasks: [] };
// Once the per-dataset index has loaded, the legacy global-state fallback must
// never run again: it synthesizes a one-row index out of ouroboros_state.json
// (a cross-dataset "last run" pointer) and would replace the real grid.
let indexEverLoaded = false;
// Cached task-grid markup; the 1s poll only rewrites #history-content when the
// markup actually changes, to avoid flicker and scrollTop resets.
let lastGridSignature = null;

// ── Trajectory management (select + batch delete) ──
// manageMode: grid shows checkboxes and clicks toggle delete selection instead
// of opening a task. Keys join dataset + item_id so the pair stays unambiguous.
let manageMode = false;
let selectedForDelete = new Set();
function _delKeyParts(dataset, itemId) {
  // Join with a NUL so the two fields stay unambiguous. Never serialize this
  // combined key into an HTML attribute (NUL becomes U+FFFD on a DOM round-trip);
  // carry dataset/item_id as separate attrs and rebuild via this fn.
  return `${dataset || ''}\u0000${itemId || ''}`;
}

function _delKey(t) {
  // item_id is the trajectory file stem the backend deletes by; pair with dataset.
  return _delKeyParts(t.dataset, t.item_id);
}

// "Only write when changed" guard: skip innerHTML writes when nothing changed to
// avoid flicker, media reloads and scrollTop resets. Returns true iff DOM updated.
function commitHTML(el, html) {
  if (!el) return false;
  if (el._htmlSig === html) return false;
  const prevScroll = el.scrollTop;
  el.innerHTML = html;
  el.scrollTop = prevScroll;
  el._htmlSig = html;
  return true;
}

document.querySelectorAll('[data-inspector]').forEach(button => {
  button.addEventListener('click', () => {
    activeInspector = button.dataset.inspector;
    document.querySelectorAll('[data-inspector]').forEach(item => item.classList.remove('active'));
    button.classList.add('active');
    // Render from cache for responsiveness, then refresh from the live /api/
    // store (the polled snapshot is frozen and carries no live memory pool).
    renderInspector(window._lastState || {});
    const liveType = activeInspector === 'registry' ? 'tool'
      : (activeInspector === 'skills' ? 'skill' : 'memory');
    if (window.AssetMgmt && AssetMgmt.loadLiveAssets) AssetMgmt.loadLiveAssets(liveType);
  });
});

document.getElementById('history-content').addEventListener('click', event => {
  const cell = event.target.closest('[data-task-id]');
  if (!cell) return;
  // Manage mode: clicking a cell toggles delete selection instead of opening it.
  if (manageMode) {
    // Rebuild the delete-key from separate clean attributes (a single combined
    // attr would mangle the NUL byte to U+FFFD and never match the Set key).
    const ds = cell.dataset.delDataset || '';
    const item = cell.dataset.delItem || '';
    const key = _delKeyParts(ds, item);
    if (!item && !ds) return;
    if (selectedForDelete.has(key)) selectedForDelete.delete(key);
    else selectedForDelete.add(key);
    lastGridSignature = null;       // force re-render to reflect checkbox state
    renderTaskGrid(lastIndex);
    syncManageBar();
    return;
  }
  showTaskView();                // leave home -> show the trajectory panels
  selectedTaskId = cell.dataset.taskId;
  userPinnedSelection = true;
  renderTaskGrid(lastIndex);     // immediate highlight
  loadSelectedTask();            // pull that task's file into the main stage
});

// ── Trajectory management wiring ──
function syncManageBar() {
  const n = selectedForDelete.size;
  const del = document.getElementById('rail-delete');
  const cnt = document.getElementById('rail-manage-count');
  if (del) { del.disabled = n === 0; del.textContent = `Delete (${n})`; }
  if (cnt) cnt.textContent = `${n} selected`;
}

function setManageMode(on) {
  manageMode = on;
  selectedForDelete.clear();
  document.getElementById('rail-manage-btn').classList.toggle('active', on);
  document.getElementById('rail-manage-bar').hidden = !on;
  document.getElementById('history-content').classList.toggle('managing', on);
  lastGridSignature = null;
  renderTaskGrid(lastIndex);
  syncManageBar();
}

document.getElementById('rail-manage-btn').addEventListener('click', () => setManageMode(!manageMode));
document.getElementById('rail-select-all').addEventListener('click', () => {
  (lastIndex.tasks || []).forEach(t => selectedForDelete.add(_delKey(t)));
  lastGridSignature = null;
  renderTaskGrid(lastIndex);
  syncManageBar();
});
document.getElementById('rail-select-none').addEventListener('click', () => {
  selectedForDelete.clear();
  lastGridSignature = null;
  renderTaskGrid(lastIndex);
  syncManageBar();
});
document.getElementById('rail-delete').addEventListener('click', deleteSelectedTrajectories);

async function deleteSelectedTrajectories() {
  const keys = Array.from(selectedForDelete);
  if (!keys.length) return;
  // Map keys back to {dataset, item_id} refs from the current index.
  const byKey = new Map((lastIndex.tasks || []).map(t => [_delKey(t), t]));
  const items = [];
  let hasFinal = false;
  for (const k of keys) {
    const t = byKey.get(k);
    if (!t) continue;
    items.push({ dataset: t.dataset || '', item_id: t.item_id || '' });
    if (!t.is_attempt) hasFinal = true;
  }
  if (!items.length) return;
  const extra = hasFinal ? '\n\nSelected final trajectories will be deleted along with their failed-retry (attempt) snapshots.' : '';
  if (!confirm(`Delete ${items.length} trajectories?\nThis removes the corresponding trajectory files from disk; these tasks will re-run on the next --resume. This action cannot be undone.${extra}`)) return;
  try {
    const resp = await fetch('/api/trajectories', {
      method: 'DELETE',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ items, cascade_attempts: true }),
    });
    // Read text first: a 5xx may return a plain-text body (e.g. "Internal
    // Server Error"), and blindly calling resp.json() on that throws the opaque
    // "Unexpected token I in JSON" error. Parse defensively and fall back to the
    // raw text so the toast shows the real server message.
    const raw = await resp.text();
    let data = {};
    try { data = raw ? JSON.parse(raw) : {}; } catch { data = { detail: raw }; }
    if (!resp.ok) throw new Error(data.detail || raw || `HTTP ${resp.status}`);
    AssetMgmt.toast(`Deleted ${data.deleted_trajectories} trajectories`, 'success');
    setManageMode(false);
    // If the currently-open task was deleted, drop back to live view.
    userPinnedSelection = false;
    selectedTaskId = null;
    await pollState();             // immediate refresh from the rewritten index
  } catch (e) {
    AssetMgmt.toast(`Delete failed: ${e.message}`, 'error');
  }
}

// Click the title/brand to return HOME (the chat composer).
document.querySelector('.brand').addEventListener('click', goHome);

document.getElementById('replay-back-btn').addEventListener('click', () => {
  // "Back to live": drop the pin so resolveSelectedTask auto-follows the running
  // task. Stays in task view; use the title to go fully home.
  userPinnedSelection = false;
  selectedTaskId = null;
  showTaskView();
  mainStage.classList.remove('replaying');
  loadSelectedTask();
});


document.getElementById('inspector-content').addEventListener('click', event => {
  const chip = event.target.closest('[data-memory-filter]');
  if (!chip) return;
  memoryFilter = chip.dataset.memoryFilter;
  renderInspector(window._lastState || {});
});

async function pollState() {
  try {
    const resp = await fetch(INDEX_URL + '?t=' + Date.now());
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    const index = await resp.json();
    fetchErrors = 0;
    document.getElementById('connection').className = 'badge connected';
    document.getElementById('connection').textContent = 'LIVE';
    lastIndex = index && Array.isArray(index.tasks) ? index : { tasks: [] };
    indexEverLoaded = true;
    renderTaskGrid(lastIndex);
    await loadSelectedTask();
  } catch (e) {
    // Fallback: older runs / pre-task-file state wrote only ouroboros_state.json.
    // Only valid before the real index has ever loaded — see indexEverLoaded.
    const ok = indexEverLoaded ? false : await pollLegacyState();
    if (!ok) {
      fetchErrors++;
      if (fetchErrors > 3) {
        document.getElementById('connection').className = 'badge disconnected';
        document.getElementById('connection').textContent = 'OFFLINE';
      }
    }
  }
  // Keep the Memory Vault count live every tick via the cheap count-only
  // endpoint (the snapshot length is stale/capped under concurrent tasks).
  if (window.AssetMgmt && AssetMgmt.refreshMemoryCount) {
    AssetMgmt.refreshMemoryCount();
  }
  // Refresh the suppression manifest (cheap on-disk read) so the Tool Registry
  // banner reflects the active dataset's current core+patch suppression.
  fetchSuppressed();
}

// Pick which task to display: an explicit user pin, else the most recently
// updated task in the index (auto-follow the active one).
function resolveSelectedTask() {
  const tasks = (lastIndex.tasks || []).slice();
  if (!tasks.length) return null;
  if (userPinnedSelection && selectedTaskId) {
    const pinned = tasks.find(t => (t.is_attempt ? t.item_id : (t.task_id || t.item_id)) === selectedTaskId);
    // A pin that momentarily resolves to nothing (index mid-rewrite, row not
    // published yet) must NOT silently fall through to auto-follow — that reads
    // as the view jumping to a task the user never clicked. Keep the current
    // stage until the row reappears, or until the pin is dropped explicitly.
    return pinned || null;
  }
  // Most recently updated wins (running tasks update constantly).
  tasks.sort((a, b) => String(b.updated_at || '').localeCompare(String(a.updated_at || '')));
  return tasks[0];
}

async function loadSelectedTask() {
  const target = resolveSelectedTask();
  if (!target) return;
  const tid = target.task_id || target.item_id;
  if (!userPinnedSelection) selectedTaskId = tid;
  const file = target.task_file || `tasks/${target.item_id}.json`;
  const url = file.startsWith('tasks/') ? `${LOG_BASE}/${file}` : `${TASKS_DIR}${encodeURIComponent(target.item_id)}.json`;
  try {
    const resp = await fetch(url + '?t=' + Date.now());
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    const state = await resp.json();
    lastGoodState = state;
    window._lastState = state;
    // Mark replay (vs live) by whether the selected task is still running.
    const isDone = String(target.status || '').startsWith('done') || target.outcome;
    const stage = document.querySelector('.main-stage');
    if (userPinnedSelection && isDone) stage.classList.add('replaying');
    else stage.classList.remove('replaying');
    document.getElementById('replay-query').textContent = (state.current_task && state.current_task.query) || target.query || '';
    renderState(state);
  } catch (e) {
    // Selected task file not yet written; grid still rendered from index.
  }
}

async function pollLegacyState() {
  try {
    const resp = await fetch(LEGACY_STATE_URL + '?t=' + Date.now());
    if (!resp.ok) return false;
    const state = await resp.json();
    fetchErrors = 0;
    document.getElementById('connection').className = 'badge connected';
    document.getElementById('connection').textContent = 'LIVE';
    if (state.timestamp !== lastTaskTimestamp) {
      lastTaskTimestamp = state.timestamp;
      lastGoodState = state;
      window._lastState = state;
      // Synthesize a single-row index so the rail still shows the one task.
      lastIndex = { tasks: [{
        item_id: (state.current_task && state.current_task.context && state.current_task.context.item_id) ||
                 (state.current_task && state.current_task.task_id || '').slice(0, 8),
        task_id: state.current_task && state.current_task.task_id || '',
        query: state.current_task && state.current_task.query || '',
        status: state.status || 'idle',
        outcome: (state.reflection && state.reflection.outcome) || '',
        updated_at: state.timestamp || '',
      }] };
      renderTaskGrid(lastIndex);
      renderState(state);
    }
    return true;
  } catch (e) {
    return false;
  }
}

function renderState(state) {
  // Inspector + main stage both follow the selected task's snapshot.
  renderCounts(state);
  renderInspector(state);
  renderMainStage(state, document.querySelector('.main-stage').classList.contains('replaying'));
}

function renderMainStage(state, isReplay) {
  const status = state.status || 'idle';
  const statusEl = document.getElementById('agent-status');
  statusEl.textContent = status.toUpperCase();
  statusEl.className = 'badge ' + normalizeStatus(status);
  document.getElementById('timestamp').textContent = formatTime(state.timestamp);

  // Three-role actor (Worker / Judge / Manager) currently in charge.
  const role = state.role || 'Idle';
  const roleEl = document.getElementById('agent-role');
  roleEl.textContent = role.toUpperCase();
  roleEl.className = 'badge role ' + role.toLowerCase();

  // Highlight the active stage in the always-visible pipeline bar.
  const activeRole = role.toLowerCase();
  document.querySelectorAll('#role-pipeline .role-stage').forEach(stage => {
    stage.classList.toggle('active', stage.dataset.role === activeRole);
  });

  renderFreezeBar(state);
  renderCurrentTask(state);
  renderPlan(state);
  renderTimeline(state.live_trajectory || [], state.subtasks_meta || []);
  renderJudge(state);
  renderManager(state);
}

function renderFreezeBar(state) {
  // Clickable freeze switches for the three evolved-asset kinds. Toggling flips
  // the live settings singleton on the server (PATCH /api/freeze), so the NEXT
  // chat task picks it up with no restart. Freeze only blocks NEW-asset creation
  // — amend/scoring/retire/retrieval stay active.
  const el = document.getElementById('freeze-bar');
  if (!el) return;
  // Prefer the authoritative live value pulled from /api/freeze; fall back to
  // the snapshot's freeze_assets until that first fetch lands.
  const fa = window._freezeState || state.freeze_assets;
  if (!fa || typeof fa !== 'object' || !Object.keys(fa).length) {
    commitHTML(el, '');
    return;
  }
  const kinds = [['tools', 'Tools'], ['skills', 'Skills'], ['memory', 'Memory']];
  const html = kinds.map(([k, label]) => {
    const frozen = !!fa[k];
    const cls = frozen ? 'frozen' : 'live';
    const icon = frozen ? '🔒' : '🟢';
    const txt = frozen ? `${label} frozen` : `${label} live`;
    const title = frozen
      ? `Frozen: no new evolved ${label} created. Click to UNFREEZE (next task creates ${label} again).`
      : `${label} evolution on. Click to FREEZE (next task stops creating new ${label}).`;
    return `<button class="freeze-pill toggle ${cls}" type="button" data-freeze-kind="${k}" title="${title}"><span class="fp-dot"></span>${icon} ${escHtml(txt)}</button>`;
  }).join('');
  commitHTML(el, html);
}

// Fetch the live freeze state once on load (authoritative over the snapshot).
async function loadFreezeState() {
  try {
    const res = await fetch('/api/freeze');
    if (!res.ok) return;
    const data = await res.json();
    window._freezeState = data.freeze_assets || null;
    if (window._lastState) renderFreezeBar(window._lastState);
  } catch (e) { /* server not live; pills fall back to snapshot, non-clickable effect */ }
}

// Toggle a freeze switch (event-delegated so it survives re-renders).
async function toggleFreeze(kind) {
  const cur = (window._freezeState || (window._lastState && window._lastState.freeze_assets) || {})[kind];
  const next = !cur;
  try {
    const res = await fetch('/api/freeze', {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ kind, frozen: next }),
    });
    if (!res.ok) throw new Error('HTTP ' + res.status);
    window._freezeState = window._freezeState || {};
    window._freezeState[kind] = next;
    if (window._lastState) renderFreezeBar(window._lastState);
    if (window.AssetMgmt && AssetMgmt.toast) {
      AssetMgmt.toast(`${kind} ${next ? 'frozen' : 'live'} — effective next task`, 'ok');
    }
  } catch (e) {
    if (window.AssetMgmt && AssetMgmt.toast) AssetMgmt.toast(`Freeze toggle failed: ${e.message}`, 'error');
  }
}

document.getElementById('freeze-bar')?.addEventListener('click', (ev) => {
  const btn = ev.target.closest('[data-freeze-kind]');
  if (btn) toggleFreeze(btn.dataset.freezeKind);
});


function renderCounts(state) {
  const live = window._liveAssets || {};
  const memories = state.memories || [];
  const tools = state.tools || [];
  const skills = state.skills || [];
  // Prefer the authoritative /api/memories total (real Qdrant point count) over
  // the snapshot length, which is capped/stale under concurrent tasks.
  // Live snapshots no longer embed memory payloads at all (that export was a
  // full Qdrant scroll blocking the shared event loop), so `memories.length` is
  // 0 for them; stats.memories.total is the count they carry instead. Replayed
  // check_state snapshots still embed the pool, so the length remains the last
  // resort for those.
  const snapshotMemTotal = ((state.stats || {}).memories || {}).total;
  const memCount = (typeof live.memoriesTotal === 'number')
    ? live.memoriesTotal
    : (live.memories !== undefined ? live.memories.length
      : (typeof snapshotMemTotal === 'number' ? snapshotMemTotal : memories.length));
  document.getElementById('memory-count').textContent = memCount;
  document.getElementById('skills-count').textContent = skills.length;
  document.getElementById('registry-count').textContent = tools.length;
  // history-count-mini is owned by renderTaskGrid (task count), leave it alone.
}

// Render a {axis: [values]} tag map as axis-prefixed chips ("" when empty).
function renderTagChips(tags) {
  if (!tags || typeof tags !== 'object') return '';
  const parts = [];
  for (const axis of Object.keys(tags)) {
    const vals = tags[axis] || [];
    for (const v of vals) {
      if (v) parts.push(`<span class="tag-chip">${escHtml(axis)}: ${escHtml(v)}</span>`);
    }
  }
  return parts.join('');
}

function renderPlan(state) {
  const panel = document.getElementById('plan-panel');
  const el = document.getElementById('plan-content');
  const task = state.current_task || {};
  const plan = task.plan || [];
  const sops = state.plan_sops || [];
  const scene = state.scene || '';
  const keywords = state.keywords || [];

  if (!plan.length && !sops.length && !scene && !keywords.length) {
    // Planning window: a LIVE task whose plan/scene aren't recorded yet. Show a
    // progress placeholder so the user has feedback; replays/idle stay hidden.
    const status = String(state.status || '');
    if (status.startsWith('planning')) {
      panel.style.display = 'flex';
      document.getElementById('plan-count').textContent = 0;
      commitHTML(el,
        `<div class="plan-thinking">` +
        `<span class="dots"><span></span><span></span><span></span></span>` +
        `<span><span class="role-tag manager">MANAGER</span>Synthesizing the scene and planning subtasks…` +
        `<br><span style="opacity:0.7;">A few serial model calls are needed before the first step appears, please wait.</span></span>` +
        `</div>`);
      return;
    }
    panel.style.display = 'none';
    return;
  }
  panel.style.display = 'flex';
  document.getElementById('plan-count').textContent = plan.length;

  let html = '';
  // Manager's plan-stage scene + hybrid-recall keywords.
  if (scene) {
    html += `<div class="injected-label"><span class="role-tag manager">MANAGER</span>Judgement Scene (plan-stage framing)</div>`;
    html += `<div class="scene-box">${escHtml(scene)}</div>`;
  }
  if (keywords.length) {
    html += `<div class="injected-label">Hybrid-recall Keywords</div>`;
    html += `<div style="margin-bottom:10px;">${keywords.map(k => `<span class="kw-chip">${escHtml(k)}</span>`).join('')}</div>`;
  }
  const taskTags = state.task_tags || {};
  const taskTagChips = renderTagChips(taskTags);
  if (taskTagChips) {
    html += `<div class="injected-label">Task Tags (recall bias)</div>`;
    html += `<div style="margin-bottom:10px;">${taskTagChips}</div>`;
  }
  if (sops.length) {
    html += `<div class="injected-label">Retrieved SOPs (from prior procedural memory)</div>`;
    html += sops.map(s => `<div class="sop-chip">${escHtml(s)}</div>`).join('');
  }
  if (plan.length) {
    html += '<div class="plan-list">';
    html += plan.map((st, idx) => {
      const deps = (st.dependencies && st.dependencies.length)
        ? `<span class="plan-dep">depends on #${st.dependencies.map(d => d + 1).join(', #')}</span>`
        : '';
      const skw = (st.keywords || []).length
        ? `<div class="plan-kw">${st.keywords.map(k => `<span class="kw-chip">${escHtml(k)}</span>`).join('')}</div>`
        : '';
      const stg = renderTagChips(st.tags || {});
      const stagRow = stg ? `<div class="plan-kw">${stg}</div>` : '';
      return `<div class="plan-step"><span class="idx">${idx + 1}</span><div>${escHtml(st.description || '')}${deps}${skw}${stagRow}</div></div>`;
    }).join('');
    html += '</div>';
  }
  commitHTML(el, html);
}

function renderCurrentTask(state) {
  const el = document.getElementById('task-content');
  if (!state.current_task) {
    commitHTML(el, '<div class="task-empty">Waiting for task...</div>');
    return;
  }

  const task = state.current_task;
  const taskId = task.task_id ? String(task.task_id) : '';
  const context = task.context || {};
  const meta = [
    taskId ? `ID ${taskId.slice(0, 8)}...` : null,
    task.started_at ? `Started ${formatTime(task.started_at)}` : null,
    context.item_id ? `Item ${context.item_id}` : null,
  ].filter(Boolean);
  let html = '<div class="task-grid">';
  html += '<div>';
  html += '<div class="eyebrow">Current Task</div>';
  html += `<div class="task-query">${escHtml(task.query || 'Untitled task')}</div>`;
  if (meta.length) {
    html += `<div class="task-meta-row">${meta.map(item => `<span class="meta-pill">${escHtml(item)}</span>`).join('')}</div>`;
  }
  html += '</div>';
  // Media preview via the standardized context.media descriptor
  // { type: "video"|"image"|"frames", path?, paths? }, with a legacy fallback.
  let mediaType = '';
  let mediaPath = '';
  let framePaths = [];
  const media = context.media;
  if (media && typeof media === 'object') {
    mediaType = media.type || '';
    if (mediaType === 'frames') {
      framePaths = Array.isArray(media.paths) ? media.paths : [];
    } else {
      mediaPath = media.path || '';
    }
  } else {
    // Legacy fallback.
    framePaths = Array.isArray(context.frame_paths) ? context.frame_paths : [];
    mediaPath = context.video_path || context.image_path || context.media_path || '';
  }

  if (framePaths.length) {
    html += '<div class="media-preview media-frames">';
    framePaths.forEach((fp, i) => {
      const u = resolveMediaUrl(fp);
      html += `<img class="media-thumb" src="${escHtml(u)}" loading="lazy" onclick="openMediaOverlay('${escHtml(u)}', 'image')" title="Frame ${i + 1} — click to enlarge" />`;
    });
    html += '</div>';
  } else if (mediaPath) {
    const mediaUrl = resolveMediaUrl(mediaPath);
    const ext = mediaPath.split('.').pop().toLowerCase();
    const isVideo = ['mp4', 'webm', 'mov', 'avi', 'mkv'].includes(ext);
    const isImage = ['jpg', 'jpeg', 'png', 'gif', 'webp', 'bmp'].includes(ext);
    html += '<div class="media-preview">';
    if (isVideo) {
      html += `<video class="media-thumb" src="${escHtml(mediaUrl)}" muted preload="metadata" onclick="openMediaOverlay('${escHtml(mediaUrl)}', 'video')" title="Click to view full video"></video>`;
    } else if (isImage) {
      html += `<img class="media-thumb" src="${escHtml(mediaUrl)}" onclick="openMediaOverlay('${escHtml(mediaUrl)}', 'image')" title="Click to view full image" />`;
    } else {
      html += `<span class="meta-pill">Media: ${escHtml(mediaPath.split('/').pop())}</span>`;
    }
    html += '</div>';
  }
  html += '</div>';
  commitHTML(el, html);
}

// Track which subtask groups are collapsed (by index)
const collapsedSubtasks = new Set();

function renderTimeline(trajectory, subtasksMeta) {
  const el = document.getElementById('timeline-content');
  const scroller = document.querySelector('.main-stage');
  document.getElementById('trajectory-count').textContent = trajectory.length;
  if (!trajectory.length) {
    el.innerHTML = '<div class="empty-state">No steps yet</div>';
    return;
  }

  const wasNearBottom = scroller
    ? (scroller.scrollHeight - scroller.scrollTop - scroller.clientHeight < 160)
    : false;

  // Group steps by subtask_index
  const groups = {};
  const order = [];
  trajectory.forEach((step, gIndex) => {
    const si = step.subtask_index || 0;
    if (!groups[si]) { groups[si] = []; order.push(si); }
    groups[si].push({ step, gIndex });
  });

  const metaByIndex = {};
  (subtasksMeta || []).forEach(m => { metaByIndex[m.index] = m; });

  // If no subtask grouping info at all, fall back to a flat list
  if (order.length === 1 && order[0] === 0 && !subtasksMeta.length) {
    el.innerHTML = trajectory.map((step, index) => stepCard(step, index + 1)).join('');
    if (wasNearBottom && scroller) scroller.scrollTop = scroller.scrollHeight;
    return;
  }

  // Render one subtask group to HTML; pulled out so a parallel layer can lay
  // several side-by-side as columns.
  function renderSubtaskGroup(si) {
    const meta = metaByIndex[si] || {};
    const steps = groups[si] || [];
    const isCollapsed = collapsedSubtasks.has(si);
    const title = meta.description || (si === 0 ? 'Ungrouped steps' : `Sub-task ${si}`);

    // Badges: injected counts, toolforge
    const badges = [];
    const memCount = (meta.injected_memories || []).length;
    const skillCount = (meta.injected_skills || []).length;
    const forgeCount = (meta.toolforge_events || []).length;
    if (memCount) badges.push(`<span class="mini-badge mem">+${memCount} memory</span>`);
    if (skillCount) badges.push(`<span class="mini-badge skill">+${skillCount} skill</span>`);
    if (forgeCount) badges.push(`<span class="mini-badge forge">forge ×${forgeCount}</span>`);
    const searchN = (meta.search_memory_events || []).length;
    const packedN = (meta.packed_skills || []).length;
    const lessonN = (meta.distilled_lessons || []).length;
    if (searchN) badges.push(`<span class="mini-badge mem">🔍 ${searchN} search</span>`);
    if (packedN) badges.push(`<span class="mini-badge skill">📦 ${packedN} packed</span>`);
    if (lessonN) badges.push(`<span class="mini-badge mem">✎ ${lessonN} lesson</span>`);
    badges.push(`<span class="mini-badge">${steps.length} steps</span>`);

    // Injected resources fed INTO this subtask (memory/skill/forge).
    let injected = '';
    const memCards = (meta.injected_memories || []).map(m =>
      `<div class="injected-card mem">${escHtml(m.content || '')}</div>`).join('');
    const skillCards = (meta.injected_skills || []).map(s =>
      `<div class="injected-card skill"><strong>${escHtml(s.name || '')}</strong> · tools: ${escHtml((s.tools || []).join(', '))}</div>`).join('');
    const forgeCards = (meta.toolforge_events || []).map(f =>
      `<div class="injected-card forge">[${escHtml(f.status || '')}] ${escHtml(f.tool_name || f.description || '')}</div>`).join('');

    // Manager always acts on every subtask (deliver + capability check); show
    // its presence explicitly so the role is visible per-subtask.
    const memN = (meta.injected_memories || []).length;
    const skillN = (meta.injected_skills || []).length;
    let injectedSummary = `delivered ${memN} memory · ${skillN} skill`;
    if ((meta.toolforge_events || []).length) injectedSummary += ` · forge ×${(meta.toolforge_events || []).length}`;

    injected = '<div class="subtask-injected">';
    injected += `<div class="subtask-role-note"><span class="role-tag manager">MANAGER</span>${injectedSummary}</div>`;
    // Recall signals actually used for THIS subtask (merged task + subtask level).
    const subKw = (meta.keywords || []).length
      ? `<div style="margin-bottom:8px;">${meta.keywords.map(k => `<span class="kw-chip">${escHtml(k)}</span>`).join('')}</div>`
      : '';
    if (subKw) injected += `<div class="injected-label">Recall Keywords</div>${subKw}`;
    const subTagChips = renderTagChips(meta.tags || {});
    if (subTagChips) injected += `<div class="injected-label">Recall Tags</div><div style="margin-bottom:8px;">${subTagChips}</div>`;
    // Curation reasoning: why the Manager selected these assets.
    if (meta.curation_reasoning) {
      injected += `<div class="injected-label">Curation Reasoning</div>`;
      injected += `<div class="injected-card">${escHtml(meta.curation_reasoning)}</div>`;
    }
    if (skillCards) injected += `<div class="injected-label">Injected Skills</div>${skillCards}`;
    if (memCards) injected += `<div class="injected-label">Injected Memory</div>${memCards}`;
    if (forgeCards) injected += `<div class="injected-label">ToolForge Events</div>${forgeCards}`;
    injected += '</div>';

    const body = steps.map(({ step, gIndex }) => stepCard(step, gIndex + 1)).join('');

    // Worker-initiated memory pulls during execution: search_memory calls + the
    // gated lessons returned.
    let searchBlock = '';
    const searches = meta.search_memory_events || [];
    if (searches.length) {
      searchBlock = '<div class="subtask-injected">';
      searchBlock += `<div class="subtask-role-note"><span class="role-tag worker">WORKER</span>pulled memory ${searches.length}× (search_memory)</div>`;
      searchBlock += searches.map(s => {
        const kw = (s.keywords || []).length ? ` · keywords: ${escHtml((s.keywords || []).join(', '))}` : '';
        const res = s.result ? `<div class="search-r">${escHtml(s.result)}</div>` : `<div class="search-r" style="color:var(--text-faint)">(no relevant lessons)</div>`;
        return `<div class="search-card"><div class="search-q">🔍 ${escHtml(s.query || '(no query)')}${kw}</div>${res}</div>`;
      }).join('');
      searchBlock += '</div>';
    }

    // Per-subtask Judge rulings (asset verdicts) + Manager retirements + output.
    let judgeBlock = '';
    const verdicts = meta.asset_verdicts || [];
    const legacyAttribs = meta.error_attribution || [];
    const rets = meta.executed_retirements || [];
    const subOutcome = meta.subtask_outcome || '';
    const handoff = meta.handoff || '';
    const packed = meta.packed_skills || [];
    const lessons = meta.distilled_lessons || [];
    const hasJudge = verdicts.length || legacyAttribs.length || rets.length || subOutcome || handoff || packed.length || lessons.length;
    if (hasJudge) {
      judgeBlock = '<div class="subtask-injected">';
      judgeBlock += `<div class="subtask-role-note"><span class="role-tag judge">JUDGE</span>subtask: ${escHtml(subOutcome || 'n/a')}${meta.judge_diagnosis ? ' · ' + escHtml(String(meta.judge_diagnosis).slice(0,200)) : ''}</div>`;
      // Asset verdicts. Show every ruling; highlight contribution.
      if (verdicts.length) {
        judgeBlock += `<div class="injected-label">Asset Verdicts (keep / retire / amend)</div>`;
        judgeBlock += verdicts.map(v => {
          const act = (v.action || 'keep').toLowerCase();
          const contrib = (v.contribution || 'neutral').toLowerCase();
          // 'core' is the pre-rename label; historical trajectories still carry it.
          const contribLabel = contrib === 'core' ? 'useful' : contrib;
          const contribTag = (contribLabel === 'useful' || contribLabel === 'harmful')
            ? `<span class="contrib-tag ${contribLabel}">${contribLabel}</span>` : '';
          const amendOps = (v.amendments || []).map(a =>
            `<div class="amend-op">${escHtml(a.op || '')}${a.target ? ': ' + escHtml(String(a.target).slice(0,80)) : ''}${a.content ? ' → ' + escHtml(String(a.content).slice(0,120)) : ''}</div>`).join('');
          return `<div class="verdict-card ${normalizeType(act)}"><span class="verdict-act">${escHtml(act)}</span> <span class="retire-kind ${normalizeType(v.kind||'')}">${escHtml(v.kind||'')}</span> <strong>${escHtml((v.ref||'').slice(0,48))}</strong>${contribTag}${v.evidence ? `<div style="margin-top:3px;color:var(--text-muted)">${escHtml(v.evidence)}</div>` : ''}${amendOps}</div>`;
        }).join('');
      } else if (legacyAttribs.length) {
        // Backward-compat: old trajectories only have error_attribution.
        judgeBlock += `<div class="injected-label">Error Attribution (legacy)</div>`;
        judgeBlock += legacyAttribs.map(a => {
          const cat = a.category || 'agent_misuse';
          const tool = a.tool_name ? ` · ${escHtml(a.tool_name)}` : '';
          return `<div class="attrib-card ${normalizeType(cat)}"><span class="attrib-cat">${escHtml(cat)}</span><span style="color:var(--text-faint)">${tool}</span><div style="margin-top:3px;">${escHtml(a.evidence || '')}</div></div>`;
        }).join('');
      }
      // Judge-refined handoff (substantive output passed downstream).
      if (handoff) {
        judgeBlock += `<div class="injected-label" style="margin-top:8px;">Handoff (to downstream subtasks)</div>`;
        judgeBlock += `<div class="handoff-box">${escHtml(String(handoff).slice(0,1200))}</div>`;
      }
      // MANAGER: what was executed (retirements) and produced (skills/lessons).
      if (rets.length) {
        judgeBlock += `<div class="subtask-role-note" style="margin-top:8px;"><span class="role-tag manager">MANAGER</span>retired ${rets.length} asset(s)</div>`;
        judgeBlock += rets.map(r => {
          const action = r.action || 'retired';
          const deleted = (action === 'retired' || action === 'cascade_retired');
          const icon = deleted ? '🗑' : (action === 'refused_builtin' ? '🛡' : '·');
          return `<div class="retire-card ${normalizeType(action)}"><span class="retire-icon">${icon}</span><div><span class="retire-kind ${normalizeType(r.kind||'')}">${escHtml(r.kind||'')}</span> <strong>${escHtml(r.ref||'')}</strong> <span class="retire-action ${normalizeType(action)}">— ${escHtml(action.replace(/_/g,' '))}</span>${r.evidence ? `<div style="margin-top:3px;color:var(--text-muted)">${escHtml(r.evidence)}</div>` : ''}</div></div>`;
        }).join('');
      }
      if (packed.length) {
        judgeBlock += `<div class="subtask-role-note" style="margin-top:8px;"><span class="role-tag manager">MANAGER</span>packed ${packed.length} skill(s) [stage 6.3]</div>`;
        judgeBlock += packed.map(p =>
          `<div class="injected-card skill"><strong>${escHtml(p.name || '')}</strong>${(p.tools||[]).length ? ' · tools: ' + escHtml((p.tools||[]).join(', ')) : ''}${p.abstract ? `<div style="margin-top:3px;color:var(--text-muted)">${escHtml(p.abstract)}</div>` : ''}</div>`).join('');
      }
      if (lessons.length) {
        judgeBlock += `<div class="subtask-role-note" style="margin-top:8px;"><span class="role-tag manager">MANAGER</span>distilled ${lessons.length} lesson(s) [stage 6.1]</div>`;
        judgeBlock += lessons.map(l =>
          `<div class="lesson-card"><span class="lesson-type">${escHtml(l.type || '')}</span>${escHtml(l.content || '')}</div>`).join('');
      }
      judgeBlock += '</div>';
    }

    return `
      <div class="subtask-group ${isCollapsed ? 'collapsed' : ''}" data-subtask="${si}">
        <div class="subtask-head" data-toggle-subtask="${si}">
          <span class="subtask-caret">▼</span>
          <span class="subtask-title">${si === 0 ? '' : `#${si} `}${escHtml(title)}</span>
          <span class="subtask-badges">${badges.join('')}</span>
        </div>
        ${injected}
        <div class="subtask-body">
          <div class="subtask-role-note"><span class="role-tag worker">WORKER</span>executed ${steps.length} step(s)</div>
          ${body}
        </div>
        ${searchBlock}
        ${judgeBlock}
      </div>
    `;
  }

  // Group ordered subtask indices by parallel layer: subtasks sharing a layer
  // ran concurrently (rendered side-by-side); solo/legacy ones render full-width.
  const layerOrder = [];
  const layerGroups = {};
  order.forEach(si => {
    const meta = metaByIndex[si] || {};
    // Unique pseudo-layer for ungrouped steps so they aren't merged into a real one.
    const lyr = (si !== 0 && meta.layer) ? `L${meta.layer}` : `solo-${si}`;
    if (!layerGroups[lyr]) { layerGroups[lyr] = []; layerOrder.push(lyr); }
    layerGroups[lyr].push(si);
  });

  el.innerHTML = layerOrder.map(lyr => {
    const sis = layerGroups[lyr];
    if (sis.length <= 1) {
      return renderSubtaskGroup(sis[0]);
    }
    // Parallel layer: header badge + side-by-side columns.
    const layerNum = (metaByIndex[sis[0]] || {}).layer || '';
    const cols = sis.map(si =>
      `<div class="parallel-col">${renderSubtaskGroup(si)}</div>`
    ).join('');
    return `
      <div class="parallel-layer">
        <div class="parallel-layer-head">
          <span class="parallel-badge">⇉ Parallel layer ${layerNum} · ${sis.length} ways</span>
          <span class="parallel-hint">these sub-tasks ran concurrently</span>
        </div>
        <div class="parallel-cols" style="grid-template-columns: repeat(${sis.length}, minmax(0, 1fr));">
          ${cols}
        </div>
      </div>
    `;
  }).join('');

  // Bind collapse toggles
  el.querySelectorAll('[data-toggle-subtask]').forEach(head => {
    head.addEventListener('click', () => {
      const si = Number(head.dataset.toggleSubtask);
      if (collapsedSubtasks.has(si)) collapsedSubtasks.delete(si);
      else collapsedSubtasks.add(si);
      head.closest('.subtask-group').classList.toggle('collapsed');
    });
  });

  if (wasNearBottom && scroller) scroller.scrollTop = scroller.scrollHeight;
}

function stepCard(step, displayIndex) {
  const type = step.step_type || 'thought';
  const typeClass = normalizeType(type);
  const tool = step.tool_name ? `<span class="step-tool">tool: ${escHtml(step.tool_name)}</span>` : '';
  return `
    <article class="step-card ${typeClass}">
      <div class="step-index">${displayIndex}</div>
      <div>
        <div class="step-topline">
          <span class="step-label">${escHtml(type)}</span>
          <span class="step-time">${formatTime(step.timestamp)}</span>
        </div>
        <div class="step-text">${escHtml(step.content || '')}</div>
        ${tool}
      </div>
    </article>
  `;
}

function renderJudge(state) {
  const panel = document.getElementById('judge-panel');
  const el = document.getElementById('judge-content');
  const reflection = state.reflection;
  const finalAnswer = state.final_answer || (state.current_task && state.current_task.final_answer);
  const metrics = state.run_metrics || {};

  if (!reflection && !finalAnswer) {
    panel.style.display = 'none';
    return;
  }
  panel.style.display = 'flex';

  const badgeEl = document.getElementById('reflection-badge');
  const outcome = reflection ? (reflection.outcome || 'unknown') : 'pending';
  badgeEl.textContent = outcome.toUpperCase();
  badgeEl.className = 'badge ' + (outcome === 'success' ? 'done' : outcome === 'failure' ? 'disconnected' : 'memorizing');

  let html = '';

  // Final answer (what the Judge graded)
  if (finalAnswer) {
    html += `<div class="injected-label">Final Answer (graded by Judge)</div>`;
    html += `<div class="final-answer-box">${escHtml(finalAnswer)}</div>`;
  }

  // Verdict details (task-level grade only; asset cleanup is shown per-subtask)
  if (reflection) {
    html += `<div class="reflection-card ${normalizeType(outcome)}" style="margin-top:12px;">`;
    html += `<div class="reflection-row"><strong>Verdict:</strong> ${escHtml(outcome)}</div>`;
    if (reflection.diagnosis) {
      html += `<div class="reflection-row"><strong>Diagnosis:</strong> ${escHtml(reflection.diagnosis)}</div>`;
    }
    if (reflection.memory) {
      html += `<div class="reflection-row"><strong>Failure tip (saved to memory):</strong> ${escHtml(reflection.memory)}</div>`;
    }
    html += `<div class="reflection-row"><strong>Replan:</strong> ${reflection.outcome === 'success' ? 'Not needed (success)' : 'Triggered on non-success'}`;
    if (metrics.replan_triggered) html += ' (retry triggered)';
    html += `</div>`;
    if (reflection.has_ground_truth !== undefined) {
      html += `<div class="reflection-row"><strong>Ground-truth check:</strong> ${reflection.has_ground_truth ? 'Yes' : 'No'}</div>`;
    }
    if (typeof metrics.token_usage === 'number') {
      html += `<div class="reflection-row"><strong>Token usage:</strong> ${metrics.token_usage}</div>`;
    }
    html += '</div>';
    html += `<div class="reflection-row" style="margin-top:8px;color:var(--text-faint)">Asset cleanup (error attribution + retirements) is shown per-subtask in the trajectory above.</div>`;
  }

  commitHTML(el, html || '<div class="empty-state">No verdict yet</div>');
}

function renderManager(state) {
  const panel = document.getElementById('manager-panel');
  const el = document.getElementById('manager-content');
  const distilled = state.distilled || { memories: [], skills: [], tools: [] };
  const retirements = state.retirements || [];
  const govEvents = state.governance_events || [];
  const hasProduced = (distilled.memories || []).length || (distilled.skills || []).length || (distilled.tools || []).length;

  if (!hasProduced && !retirements.length && !govEvents.length) {
    panel.style.display = 'none';
    return;
  }
  panel.style.display = 'flex';
  document.getElementById('manager-badge').textContent = retirements.length + (distilled.memories||[]).length + (distilled.skills||[]).length + (distilled.tools||[]).length + govEvents.length;

  let html = '';

  // What the Manager actually retired (executed Judge rulings).
  if (retirements.length) {
    html += `<div class="injected-label">Retired this run (executed)</div>`;
    html += retirements.map(r => {
      const action = r.action || 'retired';
      const deleted = (action === 'retired' || action === 'cascade_retired');
      const icon = deleted ? '🗑' : (action === 'refused_builtin' || action === 'refused_base' ? '🛡' : '·');
      const actionLabel = action.replace(/_/g, ' ');
      return `<div class="retire-card ${normalizeType(action)}">
        <span class="retire-icon">${icon}</span>
        <div>
          <span class="retire-kind ${normalizeType(r.kind || '')}">${escHtml(r.kind || '')}</span>
          <strong>${escHtml(r.ref || '')}</strong>
          <span class="retire-action ${normalizeType(action)}">— ${escHtml(actionLabel)}</span>
          ${r.evidence ? `<div style="margin-top:3px;color:var(--text-muted)">${escHtml(r.evidence)}</div>` : ''}
        </div>
      </div>`;
    }).join('');
  }

  // What this run produced (distinct from accumulated pools)
  if (hasProduced) {
    html += `<div class="injected-label" style="margin-top:12px;">Produced this run</div>`;
    html += '<div class="produced-grid">';
    html += producedCard('New Memory', (distilled.memories || []).map(m => m.content || ''));
    html += producedCard('New Skill', (distilled.skills || []).map(s => `${s.name} (${(s.tools || []).join(', ')})`));
    html += producedCard('New Tool', (distilled.tools || []).map(t => `${t.name} — ${t.description || ''}`));
    html += '</div>';
  }

  // Periodic cross-task evolution events (pairwise merge / governance).
  if (govEvents.length) {
    html += `<div class="injected-label" style="margin-top:12px;">Periodic Evolution Events (11.2 merge / 11.4 governance)</div>`;
    html += govEvents.map(ev => renderGovEvent(ev)).join('');
  }

  commitHTML(el, html);
}

function renderGovEvent(ev) {
  const kind = ev.kind || '';
  if (kind === 'pairwise_merge') {
    const head = `<span class="gov-act merge">merge</span>Mode ${escHtml(ev.mode || '?')} · reviewed ${ev.pairs_reviewed || 0} pair(s) → merged ${ev.merged || 0}, kept ${ev.kept || 0}`;
    const items = (ev.merged_events || []).map(m => {
      const from = (m.from || []).map(f => `<div class="lesson-card"><span class="lesson-type">${escHtml(f.type || '')}</span>${escHtml(String(f.content || '').slice(0,200))}</div>`).join('');
      return `<div style="margin-top:6px;">${from}<div class="gov-card" style="border-left-color:var(--purple);margin-top:4px;"><span class="lesson-type">→ ${escHtml(m.merged_type || '')}</span>${escHtml(String(m.content || '').slice(0,240))}</div></div>`;
    }).join('');
    return `<div class="gov-card">${head}${items}</div>`;
  }
  if (kind === 'governance') {
    const head = `<span class="gov-act">governance</span>reviewed ${ev.reviewed || 0} · promoted ${ev.promoted || 0} (dup ${ev.promoted_duplicate || 0}) · amended ${ev.amended || 0} · retired ${ev.retired || 0}`;
    const items = (ev.events || []).map(e => {
      const act = (e.action || '').toLowerCase();
      const meta = [
        e.useful_count != null ? `useful ${e.useful_count}` : '',
        e.harmful_count != null ? `harm ${e.harmful_count}` : '',
        e.score != null ? `score ${Number(e.score).toFixed(2)}` : '',
      ].filter(Boolean).join(' · ');
      return `<div class="gov-card" style="margin-top:4px;"><span class="gov-act ${normalizeType(act)}">${escHtml(act.replace(/_/g,' '))}</span><span style="color:var(--text-faint)">${escHtml(meta)}</span><div style="margin-top:3px;color:var(--text-muted)">${escHtml(String(e.content || '').slice(0,240))}</div></div>`;
    }).join('');
    return `<div class="gov-card">${head}${items}</div>`;
  }
  return `<div class="gov-card">${escHtml(JSON.stringify(ev).slice(0,200))}</div>`;
}

function producedCard(title, items) {
  const body = items.length
    ? items.map(t => `<div class="produced-item">${escHtml(t)}</div>`).join('')
    : '<div class="produced-item" style="color:var(--text-faint)">—</div>';
  return `<div class="produced-card"><div class="ptitle">${escHtml(title)} (${items.length})</div>${body}</div>`;
}

function renderInspector(state) {
  window._lastState = state; // Cache for AssetMgmt.refreshInspector()
  // Prefer LIVE asset data (/api/) over the frozen snapshot pools, which carry
  // no live memory pool and would otherwise revert the Inspector to stale data.
  const live = window._liveAssets || {};
  const memories = (live.memories !== undefined ? live.memories : state.memories) || [];
  const tools = (live.tools !== undefined ? live.tools : state.tools) || [];
  const skills = (live.skills !== undefined ? live.skills : state.skills) || [];

  if (activeInspector === 'memory') {
    renderMemoryInspector(memories);
    return;
  }
  if (activeInspector === 'skills') {
    renderSkillsInspector(skills);
    return;
  }
  renderRegistryInspector(tools, state.stats || {});
}

function renderMemoryInspector(memories) {
  const el = document.getElementById('inspector-content');
  const searchResults = AssetMgmt.getSearchResults();
  const displayMemories = (activeInspector === 'memory' && searchResults !== null) ? searchResults : memories;

  const counts = displayMemories.reduce((acc, item) => {
    if (isSeed(item)) {
      acc.base = (acc.base || 0) + 1;
    } else {
      const type = item.type || 'unknown';
      acc[type] = (acc[type] || 0) + 1;
    }
    return acc;
  }, {});
  const filters = [
    ['all', `All ${displayMemories.length}`],
    ['strategic', `Strategic ${counts.strategic || 0}`],
    ['procedural', `Procedural ${counts.procedural || 0}`],
    ['tool', `Tool ${counts.tool || 0}`],
    ['base', `Base ${counts.base || 0}`],
  ];
  const filtered = memoryFilter === 'all'
    ? displayMemories
    : memoryFilter === 'base'
      ? displayMemories.filter(isSeed)
      : displayMemories.filter(item => !isSeed(item) && item.type === memoryFilter);

  let html = inspectorHeader('Memory Vault');
  html += AssetMgmt.toolbarHTML('memory');
  html += `<div class="filter-row">${filters.map(([type, label]) => `<button class="filter-chip ${type === 'base' ? 'seed-filter-chip ' : ''}${memoryFilter === type ? 'active' : ''}" type="button" data-memory-filter="${type}">${escHtml(label)}</button>`).join('')}</div>`;

  if (!filtered.length) {
    html += '<div class="empty-state">No memories yet</div>';
    commitHTML(el, html);
    return;
  }

  html += filtered.slice().reverse().map(memory => {
    const type = memory.type || 'unknown';
    const score = Number(memory.score || 0).toFixed(2);
    const mid = memory.id || '';
    const checked = window.AssetMgmt && _selected_has('memory', mid) ? 'checked' : '';
    const selClass = checked ? ' selected' : '';
    // Cross-task attribution counts driving governance (promote/amend/retire).
    const useful = Number(memory.useful_count || 0);
    const harm = Number(memory.harmful_count || 0);
    const succ = Number(memory.success_count || 0);
    const fail = Number(memory.failure_count || 0);
    // Frozen-run subset of the two counters above; only shown when non-zero.
    const fUseful = Number(memory.frozen_useful_count || 0);
    const fHarm = Number(memory.frozen_harmful_count || 0);
    let attrib = '';
    if (useful) attrib += ` · <span class="attrib-useful">useful ${useful}${fUseful ? ` <span class="attrib-frozen">(frozen ${fUseful})</span>` : ''}</span>`;
    if (harm) attrib += ` · <span class="attrib-harm">harmful ${harm}${fHarm ? ` <span class="attrib-frozen">(frozen ${fHarm})</span>` : ''}</span>`;
    if (succ || fail) attrib += ` · win/loss ${succ}/${fail}`;
    const promoted = memory.promoted_to_skill ? ' <span class="attrib-promoted">PROMOTED→skill</span>' : '';
    return `
      <article class="memory-item ${normalizeType(type)}${seedClass(memory)}${selClass}" data-mgmt-edit data-mgmt-type="memory" data-mgmt-id="${escHtml(mid)}">
        <div style="display:flex;align-items:start;gap:4px">
          <input type="checkbox" class="asset-checkbox" data-mgmt-type="memory" data-mgmt-id="${escHtml(mid)}" ${checked} />
          <div style="flex:1">
            <div class="item-type">${isSeed(memory) ? '<span class="seed-tag" title="Pre-registered seed asset from base_SOP/">base</span>' : escHtml(type)}${promoted}${memory._score != null ? ` · relevance ${memory._score.toFixed(3)}` : ''}</div>
            <div class="step-text">${escHtml(memory.content || '')}</div>
            <div class="memory-meta">score ${score} · access ${memory.access_count || 0}${attrib}</div>
            ${tagChips(memory)}
          </div>
        </div>
      </article>
    `;
  }).join('');
  commitHTML(el, html);
}

function renderSkillsInspector(skills) {
  const el = document.getElementById('inspector-content');
  const searchResults = AssetMgmt.getSearchResults();
  const displaySkills = (activeInspector === 'skills' && searchResults !== null) ? searchResults : skills;

  let html = inspectorHeader('Skills');
  html += AssetMgmt.toolbarHTML('skill');
  html += '<div class="stat-grid">';
  html += `<div class="stat-card"><span>Packed</span><strong>${displaySkills.length}</strong></div>`;
  html += `<div class="stat-card"><span>Base (seed)</span><strong>${displaySkills.filter(isSeed).length}</strong></div>`;
  html += '</div>';

  if (!displaySkills.length) {
    html += '<div class="empty-state">No skills packed yet</div>';
    commitHTML(el, html);
    return;
  }

  html += displaySkills.map((skill, idx) => {
    const sname = skill.name || 'unnamed_skill';
    const checked = _selected_has('skill', sname) ? 'checked' : '';
    const selClass = checked ? ' selected' : '';
    return `
    <article class="skill-item${seedClass(skill)}${selClass}" data-skill-index="${idx}" data-mgmt-edit data-mgmt-type="skill" data-mgmt-id="${escHtml(sname)}" style="cursor:pointer">
      <div style="display:flex;align-items:start;gap:4px">
        <input type="checkbox" class="asset-checkbox" data-mgmt-type="skill" data-mgmt-id="${escHtml(sname)}" ${checked} />
        <div style="flex:1">
          <div class="skill-name">${escHtml(sname)}${seedTag(skill)}</div>
          <div class="skill-tools">Tools: ${escHtml((skill.tools || []).join(', ') || 'none')}</div>
          <div class="skill-instructions" id="skill-detail-${idx}" style="display:none; margin-top:8px; padding:8px; background:var(--bg-secondary); border-radius:6px; font-size:12px; white-space:pre-wrap; max-height:300px; overflow-y:auto;">${escHtml(skill.instructions || skill.description || '(no instructions content)')}</div>
        </div>
      </div>
    </article>
  `}).join('');
  // Only re-bind handlers when we actually re-rendered (preserve expand state).
  if (!commitHTML(el, html)) return;

  // Toggle skill instructions on click (skip checkbox clicks).
  el.querySelectorAll('.skill-item[data-skill-index]').forEach(item => {
    item.addEventListener('click', (e) => {
      if (e.target.classList.contains('asset-checkbox')) return;
      const detail = item.querySelector('.skill-instructions');
      if (detail) detail.style.display = detail.style.display === 'none' ? 'block' : 'none';
    });
  });
}

// Render the layered suppression banner (core + this dataset's patch) for the
// Tool Registry inspector. Shows exactly which base seed assets are retired and
// by which layer, so the per-dataset suppression is auditable at a glance.
function suppressionBannerHTML() {
  const info = suppressedInfo;
  if (!info) return '';
  const core = info.core || { tools: [], skills: [], memory: [] };
  const patch = info.patch_suppressed || { tools: [], skills: [], memory: [] };
  const chip = (name, layer) =>
    `<span class="seed-tag" title="suppressed by ${layer} layer">${escHtml(name)}<span style="opacity:.6"> · ${layer}</span></span>`;
  const rows = [];
  for (const kind of ['tools', 'skills', 'memory']) {
    const items = []
      .concat((core[kind] || []).map(n => chip(n, 'core')))
      .concat((patch[kind] || []).map(n => chip(n, info.patch || 'patch')));
    if (items.length) {
      rows.push(`<div class="kv-row"><span>${kind}</span><span style="display:flex;flex-wrap:wrap;gap:4px;justify-content:flex-end">${items.join('')}</span></div>`);
    }
  }
  const body = rows.length
    ? `<div class="kv-list">${rows.join('')}</div>`
    : `<div class="tool-desc" style="padding:4px 0">None — all base assets active for this dataset.</div>`;
  return `<div class="suppression-banner" style="margin:8px 0;padding:8px;border:1px solid var(--border,#333);border-radius:6px">
    <div class="registry-name" style="margin-bottom:4px">Suppressed base assets <span style="opacity:.6">(${escHtml(info.patch || 'no patch')})</span></div>
    ${body}
  </div>`;
}

function renderRegistryInspector(tools, stats) {
  const el = document.getElementById('inspector-content');
  const searchResults = AssetMgmt.getSearchResults();
  const displayTools = (activeInspector === 'registry' && searchResults !== null) ? searchResults : tools;

  let html = inspectorHeader('Tool Registry');
  html += AssetMgmt.toolbarHTML('tool');
  const toolStats = stats.tools || {};
  const statEntries = Object.entries(toolStats).filter(([, value]) => value !== null && value !== undefined);

  if (statEntries.length) {
    html += '<div class="kv-list">';
    html += statEntries.map(([key, value]) => `<div class="kv-row"><span>${escHtml(key)}</span><strong>${escHtml(String(value))}</strong></div>`).join('');
    html += '</div>';
  }

  html += suppressionBannerHTML();

  if (!displayTools.length) {
    html += '<div class="empty-state">No registry entries yet</div>';
    commitHTML(el, html);
    return;
  }

  html += displayTools.map(tool => {
    const tname = tool.name || 'unnamed_tool';
    const checked = _selected_has('tool', tname) ? 'checked' : '';
    const selClass = checked ? ' selected' : '';
    // Judge attribution, exported since the tool contribution leg landed but
    // never shown: `score` is only a success rate (did the call raise), so a
    // tool returning clean-but-irrelevant content looked perfect here.
    const tUseful = Number(tool.useful_count || 0);
    const tHarm = Number(tool.harmful_count || 0);
    const tfUseful = Number(tool.frozen_useful_count || 0);
    const tfHarm = Number(tool.frozen_harmful_count || 0);
    let tAttrib = '';
    if (tUseful) tAttrib += ` · <span class="attrib-useful">useful ${tUseful}${tfUseful ? ` <span class="attrib-frozen">(frozen ${tfUseful})</span>` : ''}</span>`;
    if (tHarm) tAttrib += ` · <span class="attrib-harm">harmful ${tHarm}${tfHarm ? ` <span class="attrib-frozen">(frozen ${tfHarm})</span>` : ''}</span>`;
    return `
    <article class="registry-item${seedClass(tool)}${selClass}" data-mgmt-edit data-mgmt-type="tool" data-mgmt-id="${escHtml(tname)}">
      <div style="display:flex;align-items:start;gap:4px">
        <input type="checkbox" class="asset-checkbox" data-mgmt-type="tool" data-mgmt-id="${escHtml(tname)}" ${checked} />
        <div style="flex:1">
          <div class="registry-name">${escHtml(tname)}${seedTag(tool)}</div>
          <div class="registry-meta">${escHtml(tool.source || 'unknown source')} · usage ${tool.usage_count || 0}${tAttrib}</div>
          <div class="tool-desc">${escHtml(tool.description || '')}</div>
        </div>
      </div>
      <div class="registry-score">${Number(tool.score || 0).toFixed(2)}</div>
    </article>
  `}).join('');
  commitHTML(el, html);
}

function renderTaskGrid(index) {
  const listEl = document.getElementById('history-content');
  const detailEl = document.getElementById('history-detail');
  const tasks = (index && Array.isArray(index.tasks)) ? index.tasks : [];
  document.getElementById('history-count-mini').textContent = tasks.length;

  if (!tasks.length) {
    listEl.innerHTML = '<div class="empty-state">No tasks yet</div>';
    if (detailEl) detailEl.hidden = true;
    return;
  }

  // Most recent first so active/just-updated tasks float to the top.
  const ordered = tasks.slice().sort(
    (a, b) => String(b.updated_at || '').localeCompare(String(a.updated_at || ''))
  );
  const html = ordered.map(t => {
    const isAttempt = !!t.is_attempt;
    // Attempt files share the final's task_id; key by the unique item_id.
    const tid = isAttempt ? (t.item_id || '') : (t.task_id || t.item_id || '');
    const cls = taskStatusClass(t);
    const isSel = tid === selectedTaskId;
    const label = String(t.item_id || tid) || '??';
    const replanNote = (t.replanned && !isAttempt)
      ? (String(t.outcome || '').toLowerCase() === 'success'
          ? '\n(succeeded after a replan retry)'
          : '\n(went through a replan retry)')
      : '';
    const title = `${t.item_id || tid}\n${t.query || ''}\n[${t.status || ''}${t.outcome ? ' · ' + t.outcome : ''}]${replanNote}${isAttempt ? '\n(discarded attempt from a failed retry)' : ''}`;
    const delKey = _delKey(t);
    const isChecked = manageMode && selectedForDelete.has(delKey);
    const checkbox = manageMode
      ? `<input type="checkbox" class="cell-check" ${isChecked ? 'checked' : ''} tabindex="-1" />`
      : '';
    return `
      <button class="task-cell ${cls} ${isSel ? 'selected' : ''}${isAttempt ? ' attempt' : ''}${isChecked ? ' checked' : ''}" type="button"
              data-task-id="${escHtml(tid)}" data-task-file="${escHtml(t.task_file || '')}"
              data-del-dataset="${escHtml(t.dataset || '')}" data-del-item="${escHtml(t.item_id || '')}" title="${escHtml(title)}">
        ${checkbox}
        <span class="cell-dot"></span>
        <span class="cell-id">${isAttempt ? '↻ ' : ''}${escHtml(label)}</span>
      </button>
    `;
  }).join('');

  // Only touch the DOM when the markup actually changed (avoid flicker/scroll reset).
  if (html !== lastGridSignature) {
    const prevScroll = listEl.scrollTop;
    listEl.innerHTML = html;
    listEl.scrollTop = prevScroll;
    lastGridSignature = html;
  }
  if (detailEl) detailEl.hidden = true;
}

// Map an index row to a status color class: running (active) vs terminal
// outcome (success/failure/partial/error) vs idle.
function taskStatusClass(t) {
  const status = String(t.status || '').toLowerCase();
  const outcome = String(t.outcome || '').toLowerCase();
  if (status.startsWith('done') || outcome) {
    // Success is split by whether it needed a replan: a first-try success is
    // green ('success'); a success that only landed after a replan retry is
    // amber ('success-replan'), so recovered tasks are visible at a glance.
    if (outcome === 'success') return t.replanned ? 'success-replan' : 'success';
    if (outcome === 'failure') return 'failure';
    if (outcome === 'partial') return 'partial';
    if (outcome === 'error') return 'error';
    return t.replanned ? 'success-replan' : 'success';
  }
  if (status === 'idle' || !status) return 'idle';
  return 'running';
}

function inspectorHeader(title, description = '') {
  return `
    <div class="inspector-section-head">
      <div>
        <h3>${escHtml(title)}</h3>
        ${description ? `<p>${escHtml(description)}</p>` : ''}
      </div>
    </div>
  `;
}

function normalizeStatus(status) {
  const normalized = String(status || 'idle').toLowerCase().split(/[^a-z0-9_-]+/)[0];
  return normalized || 'idle';
}

function normalizeType(type) {
  return String(type || 'unknown').toLowerCase().replace(/[^a-z0-9_-]/g, '-');
}

// Seed (base_SOP) provenance helpers: unified tag + class for pre-registered assets.
function isSeed(item) {
  return item && String(item.provenance || 'evolved').toLowerCase() === 'base';
}
function seedTag(item) {
  return isSeed(item) ? '<span class="seed-tag" title="Pre-registered seed asset from base_SOP/">base</span>' : '';
}
function seedClass(item) {
  return isSeed(item) ? ' is-seed' : '';
}

// Write-time classification tags (configs/memory_tags.json) as memory-card chips.
// tags is {axis: [value, ...]}; chips show "axis:value".
function tagChips(item) {
  const tags = item && item.tags;
  if (!tags || typeof tags !== 'object') return '';
  const chips = [];
  for (const axis of Object.keys(tags)) {
    const values = tags[axis];
    if (!Array.isArray(values)) continue;
    for (const v of values) {
      if (v) chips.push(`<span class="mem-tag" title="${escHtml(axis)}">${escHtml(axis)}:${escHtml(String(v))}</span>`);
    }
  }
  return chips.length ? `<div class="mem-tags">${chips.join('')}</div>` : '';
}

function escHtml(value) {
  const div = document.createElement('div');
  div.textContent = value == null ? '' : String(value);
  return div.innerHTML;
}

function formatTime(iso) {
  if (!iso) return '--';
  try {
    const d = new Date(iso);
    return d.toLocaleTimeString();
  } catch {
    return iso;
  }
}

function resolveMediaUrl(absolutePath) {
  // HTTP server root is the project root; the dashboard lives at
  // <root>/code/ouroboros-framework/dashboard/, so the root is ../../../ from here.
  // Map an absolute host path onto the root via the project's own top-level dirs
  // (the last match wins, so a parent dir sharing a name does not mislead it).
  const markers = ['/dataset/', '/code/', '/experience/'];
  let best = -1;
  for (const m of markers) {
    const idx = absolutePath.lastIndexOf(m);
    if (idx > best) best = idx;
  }
  if (best !== -1) {
    return '../../../' + absolutePath.slice(best + 1);
  }
  return absolutePath;  // fallback: use the path as-is
}

function openMediaOverlay(url, type) {
  const existing = document.getElementById('media-overlay');
  if (existing) existing.remove();

  const overlay = document.createElement('div');
  overlay.id = 'media-overlay';
  overlay.className = 'media-overlay';
  overlay.onclick = () => overlay.remove();

  let mediaEl;
  if (type === 'video') {
    mediaEl = document.createElement('video');
    mediaEl.src = url;
    mediaEl.controls = true;
    mediaEl.autoplay = true;
    mediaEl.onclick = (e) => e.stopPropagation();
  } else {
    mediaEl = document.createElement('img');
    mediaEl.src = url;
  }

  const hint = document.createElement('div');
  hint.className = 'close-hint';
  hint.textContent = 'Click outside or press ESC to close';

  overlay.appendChild(mediaEl);
  overlay.appendChild(hint);
  document.body.appendChild(overlay);

  // ESC to close
  const escHandler = (e) => {
    if (e.key === 'Escape') {
      overlay.remove();
      document.removeEventListener('keydown', escHandler);
    }
  };
  document.addEventListener('keydown', escHandler);
}

// Optional deep-link: ?task=<item_id> opens directly on that task (task view),
// overriding the default home screen. Absent => home.
let _deepLinkedTask = false;
(function applyTaskQueryParam() {
  try {
    const params = new URLSearchParams(window.location.search);
    const t = params.get('task');
    if (t) {
      selectedTaskId = t;
      userPinnedSelection = true;
      _deepLinkedTask = true;
    }
  } catch (e) { /* no-op: malformed URL just falls back to home */ }
})();

// ═══════════════════════════════════════════════════════════════════════════════
// Inline task composer (top of main stage). A task typed here POSTs /api/chat;
// the server drives Worker.run() and writes the same snapshot files the dashboard
// polls, so the new task renders through the existing pipeline. We drop the pin
// so the dashboard auto-follows the freshly started task.
// ═══════════════════════════════════════════════════════════════════════════════
(function initTaskComposer() {
  let pendingMedia = [];   // uploaded media descriptors for the next submit
  const composer = document.getElementById('task-composer');
  const input = document.getElementById('tc-input');
  const fileInput = document.getElementById('tc-file');
  const attachBtn = document.getElementById('tc-attach-btn');
  const sendBtn = document.getElementById('tc-send');
  const msg = document.getElementById('tc-msg');
  const attachRow = document.getElementById('tc-attach-row');
  if (!input) return;

  function esc(s){ return (s||'').replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;'); }

  // Auto-grow the textarea up to its max-height.
  function autoGrow() {
    input.style.height = 'auto';
    input.style.height = Math.min(input.scrollHeight, 220) + 'px';
  }
  input.addEventListener('input', autoGrow);

  function renderAttachRow() {
    attachRow.innerHTML = pendingMedia.map((m, i) =>
      `<span class="tc-chip">📎 ${esc(m.filename || m.type)}<span class="x" data-i="${i}">×</span></span>`
    ).join('');
    attachRow.querySelectorAll('.x').forEach(x => {
      x.onclick = () => { pendingMedia.splice(+x.dataset.i, 1); renderAttachRow(); };
    });
  }

  async function uploadFile(file) {
    const fd = new FormData();
    fd.append('file', file);
    const res = await fetch('/api/upload', { method: 'POST', body: fd });
    if (!res.ok) {
      let m = 'HTTP ' + res.status;
      try { const j = await res.json(); if (j.detail) m = j.detail; } catch (_) {}
      throw new Error(m);
    }
    return res.json();
  }

  attachBtn.onclick = () => fileInput.click();
  fileInput.onchange = async () => {
    const file = fileInput.files && fileInput.files[0];
    fileInput.value = '';
    if (!file) return;
    const chip = { filename: file.name, type: '(uploading…)' };
    pendingMedia.push(chip);
    renderAttachRow();
    try {
      const desc = await uploadFile(file);
      Object.assign(chip, desc);
      msg.textContent = ''; msg.className = 'tc-msg';
    } catch (e) {
      pendingMedia = pendingMedia.filter(m => m !== chip);
      msg.textContent = 'Upload failed: ' + e.message; msg.className = 'tc-msg err';
    }
    renderAttachRow();
  };

  input.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); submit(); }
  });
  sendBtn.onclick = submit;

  async function submit() {
    const text = input.value.trim();
    if (!text) { msg.textContent = 'Please enter task content.'; msg.className = 'tc-msg err'; return; }
    const media = pendingMedia.filter(m => m.media_id);
    sendBtn.disabled = true;
    msg.textContent = 'Starting…'; msg.className = 'tc-msg';
    try {
      const res = await fetch('/api/chat', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ message: text, media_ids: media.map(m => m.media_id) }),
      });
      if (!res.ok) {
        let m = 'HTTP ' + res.status;
        try { const j = await res.json(); if (j.detail) m = j.detail; } catch (_) {}
        throw new Error(m);
      }
      const info = await res.json();
      // Auto-follow the freshly started task: drop the pin and leave home.
      userPinnedSelection = false;
      selectedTaskId = info.task_id;
      input.value = ''; autoGrow();
      pendingMedia = []; renderAttachRow();
      msg.textContent = ''; msg.className = 'tc-msg';
      showTaskView();
      pollState();   // immediate refresh so the new task shows up at once
    } catch (e) {
      msg.textContent = '✗ ' + e.message; msg.className = 'tc-msg err';
    } finally {
      sendBtn.disabled = false;
    }
  }
})();

// Open on HOME (the chat composer), unless a ?task= deep-link asked for a task.
if (_deepLinkedTask) showTaskView(); else goHome();

// Resolve the active dataset FIRST (points INDEX_URL/TASKS_DIR at the
// per-dataset log dir), then start polling. The immediate pollState() waits for
// resolution so the very first fetch already targets the right dataset; the
// interval keeps refreshing regardless.
setInterval(pollState, POLL_INTERVAL);
resolveActiveDataset().finally(() => pollState());
loadFreezeState();   // pull authoritative live freeze state for the clickable switches
fetchSuppressed();   // populate the Tool Registry suppression banner at startup

// One-shot: show which model drives each agent role, one box per role
// (configs/models.yaml via /api/model).
async function refreshModelBadge() {
  const container = document.getElementById('model-badges');
  if (!container) return;

  function thinkingLabel(cfg) {
    const t = cfg && cfg.thinking;
    const capped = t && typeof t === 'object' && (t.budget_tokens != null);
    return capped ? `thinking=${t.budget_tokens}` : 'thinking=default';
  }
  function isCapped(cfg) {
    const t = cfg && cfg.thinking;
    return !!(t && typeof t === 'object' && (t.budget_tokens != null));
  }
  function envLabel(cfg) {
    const key = cfg && cfg.api_key_present ? 'key ok' : 'key missing';
    const base = cfg && cfg.base_url_present ? 'base ok' : 'base missing';
    return `${key}, ${base}`;
  }
  function paintBadge(role, label, cfg) {
    const el = document.getElementById('model-badge-' + role);
    if (!el) return;
    const name = (cfg && cfg.model) || '--';
    el.querySelector('.model-name').textContent = name;
    el.classList.toggle('capped', isCapped(cfg));
    el.title = cfg && cfg.model
      ? `${label}: ${cfg.model} (provider=${cfg.provider || '?'}, ${envLabel(cfg)}, ${thinkingLabel(cfg)})\nSource: configs/models.yaml`
      : `${label}: model not resolved\nSource: configs/models.yaml`;
  }

  try {
    const resp = await fetch('/api/model?t=' + Date.now());
    if (!resp.ok) return;
    const m = await resp.json();
    const roles = m.roles || {};
    // Each role falls back to the global default config when it has no override.
    const fallback = m.default || { model: m.model, provider: m.provider, thinking: m.thinking };
    paintBadge('worker', 'Worker', roles.worker || fallback);
    paintBadge('manager', 'Manager', roles.manager || fallback);
    paintBadge('judge', 'Judge', roles.judge || fallback);
  } catch (_) { /* leave the dashes */ }
}
refreshModelBadge();

// ═══════════════════════════════════════════════════════════════════════════════
// Asset Management Module — search, select, delete, edit via /api/ endpoints
// ═══════════════════════════════════════════════════════════════════════════════
const AssetMgmt = (() => {
  const API_BASE = '/api';
  let _selected = { memory: new Set(), tool: new Set(), skill: new Set() };
  let _searchQuery = '';
  let _searchResults = null; // null = use poll data; array = API search results

  function toast(msg, type = 'info') {
    const el = document.createElement('div');
    el.className = `toast ${type}`;
    el.textContent = msg;
    document.body.appendChild(el);
    setTimeout(() => el.remove(), 3000);
  }

  async function apiCall(method, path, body) {
    const opts = { method, headers: { 'Content-Type': 'application/json' } };
    if (body) opts.body = JSON.stringify(body);
    const resp = await fetch(API_BASE + path, opts);
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.detail || `HTTP ${resp.status}`);
    return data;
  }

  // ─── Toolbar HTML ───
  function toolbarHTML(assetType) {
    const count = _selected[assetType]?.size || 0;
    return `<div class="mgmt-toolbar">
      <input type="text" placeholder="Search ${assetType}..." id="mgmt-search-${assetType}"
        value="${escHtml(_searchQuery)}" />
      <button onclick="AssetMgmt.doSearch('${assetType}')">Search</button>
      <button onclick="AssetMgmt.selectAll('${assetType}')">All</button>
      <button onclick="AssetMgmt.selectNone('${assetType}')">None</button>
      <button class="danger" onclick="AssetMgmt.deleteSelected('${assetType}')"
        ${count === 0 ? 'disabled' : ''}>Delete (${count})</button>
      ${_searchResults !== null ? `<button onclick="AssetMgmt.clearSearch('${assetType}')">Clear search</button>` : ''}
      <span class="select-count">${count} selected</span>
    </div>`;
  }

  // ─── Search ───
  async function doSearch(assetType) {
    const input = document.getElementById(`mgmt-search-${assetType}`);
    _searchQuery = (input?.value || '').trim();
    if (!_searchQuery) { clearSearch(assetType); return; }
    try {
      if (assetType === 'memory') {
        const data = await apiCall('GET', `/memories?q=${encodeURIComponent(_searchQuery)}&limit=500`);
        _searchResults = data.memories || [];
      } else if (assetType === 'tool') {
        const data = await apiCall('GET', '/tools');
        const q = _searchQuery.toLowerCase();
        _searchResults = (data.tools || []).filter(t =>
          (t.name || '').toLowerCase().includes(q) || (t.description || '').toLowerCase().includes(q));
      } else {
        const data = await apiCall('GET', '/skills');
        const q = _searchQuery.toLowerCase();
        _searchResults = (data.skills || []).filter(s =>
          (s.name || '').toLowerCase().includes(q) || (s.abstract || '').toLowerCase().includes(q));
      }
      _selected[assetType].clear();
      refreshInspector();
    } catch (e) { toast(`Search failed: ${e.message}`, 'error'); }
  }

  function clearSearch(assetType) {
    _searchQuery = '';
    _searchResults = null;
    _selected[assetType].clear();
    refreshInspector();
  }

  // ─── Selection ───
  function toggleSelect(assetType, id) {
    const set = _selected[assetType];
    if (set.has(id)) set.delete(id); else set.add(id);
    refreshInspector();
  }

  function selectAll(assetType) {
    const items = _getVisibleItems(assetType);
    items.forEach(item => _selected[assetType].add(_itemId(assetType, item)));
    refreshInspector();
  }

  function selectNone(assetType) {
    _selected[assetType].clear();
    refreshInspector();
  }

  function _itemId(assetType, item) {
    if (assetType === 'memory') return item.id;
    return item.name;
  }

  function _getVisibleItems(assetType) {
    if (_searchResults !== null) return _searchResults;
    // Prefer the LIVE asset pool (full, untruncated /api/ content) over the
    // snapshot, whose memory content is capped at 300 chars; the edit modal
    // reads from here so it must not feed a truncated body to Save.
    const live = window._liveAssets || {};
    if (assetType === 'memory') return (live.memories !== undefined ? live.memories : (window._lastState && window._lastState.memories)) || [];
    if (assetType === 'tool') return (live.tools !== undefined ? live.tools : (window._lastState && window._lastState.tools)) || [];
    return (live.skills !== undefined ? live.skills : (window._lastState && window._lastState.skills)) || [];
  }

  // ─── Delete ───
  async function deleteSelected(assetType) {
    const ids = Array.from(_selected[assetType]);
    if (!ids.length) return;
    if (!confirm(`Delete ${ids.length} ${assetType}(s)? This cannot be undone.`)) return;
    try {
      if (assetType === 'memory') {
        await apiCall('DELETE', '/memories', { ids });
      } else if (assetType === 'tool') {
        await apiCall('DELETE', '/tools', { names: ids });
      } else {
        await apiCall('DELETE', '/skills', { names: ids });
      }
      toast(`Deleted ${ids.length} ${assetType}(s)`, 'success');
      _selected[assetType].clear();
      _searchResults = null;
      await loadLiveAssets(assetType);  // re-pull so the list reflects the deletion
    } catch (e) { toast(`Delete failed: ${e.message}`, 'error'); }
  }

  // ─── Edit Modal ───
  function openEdit(assetType, item) {
    const overlay = document.createElement('div');
    overlay.className = 'edit-modal-overlay';
    let fields = '';
    if (assetType === 'memory') {
      fields = `<textarea id="edit-content">${escHtml(item.content || '')}</textarea>
        <select id="edit-type">
          <option value="strategic" ${item.type === 'strategic' ? 'selected' : ''}>strategic</option>
          <option value="procedural" ${item.type === 'procedural' ? 'selected' : ''}>procedural</option>
          <option value="tool" ${item.type === 'tool' ? 'selected' : ''}>tool</option>
        </select>`;
    } else if (assetType === 'tool') {
      fields = `<textarea id="edit-content">${escHtml(item.description || '')}</textarea>`;
    } else {
      fields = `<label style="font-size:12px;color:var(--text-dim)">Abstract:</label>
        <input type="text" id="edit-abstract" value="${escHtml(item.abstract || '')}" style="width:100%;padding:5px;margin-bottom:8px;border-radius:6px;border:1px solid var(--border);background:var(--bg-secondary);color:var(--text)"/>
        <label style="font-size:12px;color:var(--text-dim)">Instructions:</label>
        <textarea id="edit-content">${escHtml(item.instructions || '')}</textarea>`;
    }
    overlay.innerHTML = `<div class="edit-modal">
      <h3>Edit ${assetType}: ${escHtml(assetType === 'memory' ? (item.id || '').slice(0,8) : item.name)}</h3>
      ${fields}
      <div class="edit-modal-actions">
        <button class="cancel-btn" id="edit-cancel">Cancel</button>
        <button class="save-btn" id="edit-save">Save</button>
      </div>
    </div>`;
    document.body.appendChild(overlay);

    overlay.querySelector('#edit-cancel').onclick = () => overlay.remove();
    overlay.addEventListener('click', (e) => { if (e.target === overlay) overlay.remove(); });

    overlay.querySelector('#edit-save').onclick = async () => {
      try {
        if (assetType === 'memory') {
          const content = overlay.querySelector('#edit-content').value;
          const type = overlay.querySelector('#edit-type').value;
          await apiCall('PATCH', `/memories/${item.id}`, { content, type });
        } else if (assetType === 'tool') {
          const description = overlay.querySelector('#edit-content').value;
          await apiCall('PATCH', `/tools/${item.name}`, { description });
        } else {
          const instructions = overlay.querySelector('#edit-content').value;
          const abstract = overlay.querySelector('#edit-abstract')?.value || null;
          await apiCall('PATCH', `/skills/${item.name}`, { instructions, abstract });
        }
        toast('Saved', 'success');
        overlay.remove();
        _searchResults = null;
        await loadLiveAssets(assetType);
      } catch (e) { toast(`Save failed: ${e.message}`, 'error'); }
    };
  }

  // ─── Refresh inspector from management state ───
  function refreshInspector() {
    if (window._lastState) renderInspector(window._lastState);
  }

  // Cheap real-time memory count via /api/memories/count (no payload scroll),
  // called every poll tick. Fail-safe: errors leave the count untouched.
  async function refreshMemoryCount() {
    try {
      const data = await apiCall('GET', '/memories/count');
      if (typeof data.total === 'number') {
        const live = window._liveAssets || (window._liveAssets = {});
        live.memoriesTotal = data.total;
        const el = document.getElementById('memory-count');
        if (el) el.textContent = data.total;
      }
    } catch (e) { /* leave count as-is (e.g. server not running) */ }
  }

  // Pull LIVE asset data from /api/ and overlay it onto the snapshot state, then
  // re-render. The polled snapshots are frozen and carry no live memory pool, so
  // this keeps the Inspector reflecting the real .sea/ store. Fail-safe.
  async function loadLiveAssets(assetType) {
    const live = window._liveAssets || (window._liveAssets = {});
    try {
      if (assetType === 'memory') {
        // High limit to fetch the full library; the count card uses `total`.
        const data = await apiCall('GET', '/memories?limit=100000');
        live.memories = data.memories || [];
        // The list is capped at `limit`; keep the authoritative total for the count card.
        live.memoriesTotal = (typeof data.total === 'number') ? data.total : live.memories.length;
      } else if (assetType === 'tool') {
        const data = await apiCall('GET', '/tools');
        live.tools = data.tools || [];
      } else {
        const data = await apiCall('GET', '/skills');
        live.skills = data.skills || [];
      }
    } catch (e) {
      toast(`Live ${assetType} load failed: ${e.message}`, 'error');
    }
    renderInspector(window._lastState || {});
  }

  // ─── Intercept rendering: wrap items with checkboxes ───
  function getSearchResults() { return _searchResults; }

  // Search input Enter key
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && e.target.id?.startsWith('mgmt-search-')) {
      const type = e.target.id.replace('mgmt-search-', '');
      doSearch(type);
    }
  });

  // Checkbox clicks via delegation
  document.addEventListener('change', (e) => {
    if (e.target.classList.contains('asset-checkbox')) {
      const type = e.target.dataset.mgmtType;
      const id = e.target.dataset.mgmtId;
      if (type && id) toggleSelect(type, id);
    }
  });

  // Double-click to edit
  document.addEventListener('dblclick', (e) => {
    const article = e.target.closest('[data-mgmt-edit]');
    if (!article) return;
    const type = article.dataset.mgmtType;
    const id = article.dataset.mgmtId;
    const items = _getVisibleItems(type);
    const item = items.find(i => _itemId(type, i) === id);
    if (item) openEdit(type, item);
  });

  return { doSearch, clearSearch, toggleSelect, selectAll, selectNone,
           deleteSelected, openEdit, toolbarHTML,
           getSearchResults, refreshInspector, loadLiveAssets,
           refreshMemoryCount, toast,
           _sel: _selected };
})();

window.AssetMgmt = AssetMgmt;  // for inline onclick handlers
function _selected_has(type, id) {
  return AssetMgmt._sel?.[type]?.has(id) || false;
}

// Initial live load for the default Memory tab so the Inspector shows the real
// .sea/ store from the start instead of the frozen snapshot. Fail-safe inside.
if (window.AssetMgmt && AssetMgmt.loadLiveAssets) {
  AssetMgmt.loadLiveAssets('memory');
}

