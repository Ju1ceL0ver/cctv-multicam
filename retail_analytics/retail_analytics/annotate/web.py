"""The annotation web app.

Every frame opens showing the CURRENT detector's own suggested boxes (dashed,
dim -- unconfirmed) so the job is almost always *correcting*, not drawing from
scratch: drag an edge, delete a false positive, draw the one box it missed,
save. A frame the detector already gets right needs one keystroke. A frame it
garbles is exactly the one worth spending time on -- which is also exactly the
training signal a fine-tune most needs.

Saving writes a standard YOLO-format label file; an intentionally empty one
means "confirmed: no people here", not "not reviewed yet" -- the two are
distinguished by whether the file exists at all, so nothing needs a separate
progress database.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

from flask import Flask, abort, jsonify, render_template_string, request, send_file

from .boxes import Box, read_yolo_labels, write_yolo_labels

LOGGER = logging.getLogger(__name__)

PAGE = r"""<!doctype html><meta charset="utf-8"><title>Annotate</title>
<style>
:root{color-scheme:dark}
*{box-sizing:border-box}
body{margin:0;background:#14161a;color:#e8eaed;font:14px/1.4 system-ui,sans-serif;overflow:hidden}
#app{display:flex;flex-direction:column;height:100vh}
header{display:flex;align-items:center;gap:16px;padding:10px 16px;background:#1a1d23;
       border-bottom:1px solid #2a2e35;flex:0 0 auto}
header h1{font-size:15px;margin:0;font-weight:600;color:#e8eaed}
.progress{flex:1;display:flex;align-items:center;gap:10px;min-width:200px}
.bar{flex:1;height:8px;background:#2a2e35;border-radius:5px;overflow:hidden}
.bar > div{height:100%;background:linear-gradient(90deg,#2563eb,#22c55e);transition:width .15s}
.stat{color:#9aa0a6;font-size:12px;white-space:nowrap}
.group-select{background:#22252c;color:#e8eaed;border:1px solid #33373f;border-radius:6px;
              padding:6px 10px;font:inherit}
main{flex:1;display:flex;overflow:hidden}
#canvas-wrap{flex:1;display:flex;align-items:center;justify-content:center;
            background:#0b0c0f;position:relative;overflow:hidden}
canvas{cursor:crosshair;box-shadow:0 0 0 1px #2a2e35}
aside{width:260px;background:#1a1d23;border-left:1px solid #2a2e35;padding:16px;
     display:flex;flex-direction:column;gap:14px;overflow-y:auto}
aside h2{font-size:12px;text-transform:uppercase;letter-spacing:.05em;color:#9aa0a6;margin:0}
.boxlist{display:flex;flex-direction:column;gap:4px}
.boxrow{display:flex;align-items:center;gap:8px;padding:6px 8px;border-radius:6px;
        background:#22252c;font-size:12px;cursor:pointer}
.boxrow.selected{background:#2a3a5c;outline:1px solid #4a7fe8}
.boxrow .dot{width:8px;height:8px;border-radius:50%;flex:0 0 auto}
.boxrow .dot.model{background:#f59e0b}
.boxrow .dot.manual{background:#22c55e}
.boxrow .del{margin-left:auto;color:#9aa0a6;cursor:pointer;padding:0 4px}
.boxrow .del:hover{color:#f87171}
.hint{color:#9aa0a6;font-size:12px;line-height:1.6}
kbd{background:#2a2e35;border-radius:4px;padding:1px 6px;font-size:11px;font-family:inherit}
footer{display:flex;align-items:center;gap:8px;padding:10px 16px;background:#1a1d23;
       border-top:1px solid #2a2e35;flex:0 0 auto}
button{font:inherit;background:#22252c;color:#e8eaed;border:1px solid #33373f;
      border-radius:8px;padding:9px 16px;cursor:pointer}
button:hover{background:#2a2e35}
button.primary{background:#1a7f37;border-color:#1a7f37}
button.primary:hover{background:#1c8f3d}
button.danger{background:#5c1d1d;border-color:#5c1d1d}
button.ghost{background:transparent}
.spacer{flex:1}
.filename{color:#9aa0a6;font-size:12px;font-family:ui-monospace,monospace}
.empty-msg{text-align:center;color:#9aa0a6;padding:60px 20px}
.badge{font-size:10px;padding:2px 6px;border-radius:10px;background:#2a2e35;color:#9aa0a6}
.badge.reviewed{background:#14532d;color:#86efac}
</style>
<div id="app">
  <header>
    <h1>&#128065; Annotate</h1>
    <select id="group" class="group-select"></select>
    <div class="progress">
      <div class="bar"><div id="bar-fill" style="width:0%"></div></div>
      <span class="stat" id="stat">0 / 0</span>
    </div>
    <span class="badge" id="reviewed-badge">unreviewed</span>
  </header>
  <main>
    <div id="canvas-wrap"><canvas id="canvas"></canvas></div>
    <aside>
      <div>
        <h2>Boxes</h2>
        <div class="boxlist" id="boxlist"></div>
      </div>
      <div class="hint">
        <div><b>Drag</b> empty area &mdash; new box</div>
        <div><b>Drag</b> a box &mdash; move it</div>
        <div><b>Drag</b> a corner &mdash; resize</div>
        <div><kbd>Del</kbd> &mdash; remove selected</div>
        <div><kbd>&larr;</kbd><kbd>&rarr;</kbd> &mdash; prev / next</div>
        <div><kbd>S</kbd> &mdash; save &amp; next</div>
        <div><kbd>0</kbd> &mdash; no people, next</div>
        <div><kbd>U</kbd> &mdash; jump to next unreviewed</div>
      </div>
      <div class="spacer"></div>
      <div class="filename" id="filename"></div>
    </aside>
  </main>
  <footer>
    <button id="prev">&larr; Prev</button>
    <button id="next">Next &rarr;</button>
    <div class="spacer"></div>
    <button id="empty" class="ghost">No people here <kbd>0</kbd></button>
    <button id="jump">Next unreviewed <kbd>U</kbd></button>
    <button id="save" class="primary">Save &amp; next <kbd>S</kbd></button>
  </footer>
</div>
<script>
const canvas = document.getElementById('canvas');
const ctx = canvas.getContext('2d');
const image = new Image();
let frames = [];          // [{group, stem, reviewed}]
let cursor = -1;
let boxes = [];           // image-space {x1,y1,x2,y2,source}
let selected = -1;
let scale = 1, offX = 0, offY = 0;
let imgW = 0, imgH = 0;
let drag = null;          // {mode, handle, start:{x,y}, snapshot}
const HANDLE = 9;

function toCanvas(x, y) { return [x * scale + offX, y * scale + offY]; }
function toImage(x, y) { return [(x - offX) / scale, (y - offY) / scale]; }

function fit() {
  const wrap = document.getElementById('canvas-wrap');
  const availW = wrap.clientWidth - 24, availH = wrap.clientHeight - 24;
  scale = Math.min(availW / imgW, availH / imgH, 1.5);
  canvas.width = imgW * scale; canvas.height = imgH * scale;
  offX = 0; offY = 0;
}

function draw() {
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (image.complete && imgW) ctx.drawImage(image, 0, 0, canvas.width, canvas.height);
  boxes.forEach((b, i) => {
    const [x1, y1] = toCanvas(b.x1, b.y1), [x2, y2] = toCanvas(b.x2, b.y2);
    const isSel = i === selected;
    ctx.lineWidth = isSel ? 3 : 2;
    ctx.strokeStyle = isSel ? '#4a7fe8' : (b.source === 'model' ? '#f59e0b' : '#22c55e');
    ctx.setLineDash(b.source === 'model' ? [6, 4] : []);
    ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
    ctx.setLineDash([]);
    if (isSel) {
      ctx.fillStyle = '#4a7fe8';
      [[x1,y1],[x2,y1],[x1,y2],[x2,y2]].forEach(([hx,hy]) => {
        ctx.fillRect(hx - HANDLE/2, hy - HANDLE/2, HANDLE, HANDLE);
      });
    }
  });
  renderBoxList();
}

function renderBoxList() {
  const el = document.getElementById('boxlist');
  el.innerHTML = '';
  if (!boxes.length) { el.innerHTML = '<div class="hint">No boxes yet.</div>'; return; }
  boxes.forEach((b, i) => {
    const row = document.createElement('div');
    row.className = 'boxrow' + (i === selected ? ' selected' : '');
    row.innerHTML = `<span class="dot ${b.source}"></span><span>#${i+1} ${Math.round(b.x2-b.x1)}&times;${Math.round(b.y2-b.y1)}</span><span class="del">&times;</span>`;
    row.onclick = (e) => { if (e.target.className === 'del') { removeBox(i); } else { selected = i; draw(); } };
    el.appendChild(row);
  });
}

function removeBox(i) { boxes.splice(i, 1); selected = -1; draw(); }

function hitHandle(mx, my) {
  if (selected < 0) return null;
  const b = boxes[selected];
  const [x1, y1] = toCanvas(b.x1, b.y1), [x2, y2] = toCanvas(b.x2, b.y2);
  const pts = {nw:[x1,y1], ne:[x2,y1], sw:[x1,y2], se:[x2,y2]};
  for (const [name, [hx, hy]] of Object.entries(pts)) {
    if (Math.abs(mx - hx) < HANDLE && Math.abs(my - hy) < HANDLE) return name;
  }
  return null;
}

function hitBox(mx, my) {
  const [ix, iy] = toImage(mx, my);
  for (let i = boxes.length - 1; i >= 0; i--) {
    const b = boxes[i];
    if (ix >= b.x1 && ix <= b.x2 && iy >= b.y1 && iy <= b.y2) return i;
  }
  return -1;
}

canvas.addEventListener('mousedown', (e) => {
  const rect = canvas.getBoundingClientRect();
  const mx = e.clientX - rect.left, my = e.clientY - rect.top;
  const handle = hitHandle(mx, my);
  if (handle) {
    drag = { mode: 'resize', handle, snapshot: { ...boxes[selected] } };
    return;
  }
  const hit = hitBox(mx, my);
  if (hit >= 0) {
    selected = hit;
    const [ix, iy] = toImage(mx, my);
    drag = { mode: 'move', start: { x: ix, y: iy }, snapshot: { ...boxes[hit] } };
    draw();
    return;
  }
  const [ix, iy] = toImage(mx, my);
  boxes.push({ x1: ix, y1: iy, x2: ix, y2: iy, source: 'manual' });
  selected = boxes.length - 1;
  drag = { mode: 'draw', start: { x: ix, y: iy } };
  draw();
});

canvas.addEventListener('mousemove', (e) => {
  if (!drag) return;
  const rect = canvas.getBoundingClientRect();
  const [ix, iy] = toImage(e.clientX - rect.left, e.clientY - rect.top);
  const b = boxes[selected];
  if (drag.mode === 'draw') {
    b.x1 = Math.min(drag.start.x, ix); b.x2 = Math.max(drag.start.x, ix);
    b.y1 = Math.min(drag.start.y, iy); b.y2 = Math.max(drag.start.y, iy);
  } else if (drag.mode === 'move') {
    const dx = ix - drag.start.x, dy = iy - drag.start.y;
    b.x1 = drag.snapshot.x1 + dx; b.x2 = drag.snapshot.x2 + dx;
    b.y1 = drag.snapshot.y1 + dy; b.y2 = drag.snapshot.y2 + dy;
  } else if (drag.mode === 'resize') {
    if (drag.handle.includes('n')) b.y1 = iy; if (drag.handle.includes('s')) b.y2 = iy;
    if (drag.handle.includes('w')) b.x1 = ix; if (drag.handle.includes('e')) b.x2 = ix;
  }
  draw();
});

window.addEventListener('mouseup', () => {
  if (drag && selected >= 0) {
    const b = boxes[selected];
    if (b.x2 < b.x1) [b.x1, b.x2] = [b.x2, b.x1];
    if (b.y2 < b.y1) [b.y1, b.y2] = [b.y2, b.y1];
    b.source = 'manual';
    if (Math.abs(b.x2 - b.x1) < 3 && Math.abs(b.y2 - b.y1) < 3) removeBox(selected);
  }
  drag = null;
});

async function loadGroups() {
  const res = await fetch('/api/state');
  const data = await res.json();
  const select = document.getElementById('group');
  select.innerHTML = data.groups.map(g =>
    `<option value="${g.name}">${g.name} (${g.reviewed}/${g.total})</option>`).join('');
  select.onchange = () => loadFrames(select.value);
  frames = data.frames;
  cursor = data.first_unreviewed >= 0 ? data.first_unreviewed : 0;
  if (data.groups.length) select.value = data.groups[0].name;
  await loadFrame();
}

async function loadFrame() {
  if (cursor < 0 || cursor >= frames.length) return;
  const f = frames[cursor];
  const res = await fetch(`/api/frame/${f.group}/${f.stem}`);
  const data = await res.json();
  imgW = data.width; imgH = data.height;
  boxes = data.boxes; selected = -1;
  image.onload = () => { fit(); draw(); };
  image.src = `/api/image/${f.group}/${f.stem}?t=${Date.now()}`;
  document.getElementById('filename').textContent = `${f.group}/${f.stem}.jpg`;
  document.getElementById('reviewed-badge').textContent = data.reviewed ? 'reviewed' : 'unreviewed';
  document.getElementById('reviewed-badge').className = 'badge' + (data.reviewed ? ' reviewed' : '');
  updateProgress();
}

function updateProgress() {
  const reviewed = frames.filter(f => f.reviewed).length;
  document.getElementById('stat').textContent = `${reviewed} / ${frames.length}`;
  document.getElementById('bar-fill').style.width = frames.length ? (100 * reviewed / frames.length) + '%' : '0%';
}

async function save(advance) {
  if (cursor < 0) return;
  const f = frames[cursor];
  await fetch('/api/save', {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ group: f.group, stem: f.stem, boxes, width: imgW, height: imgH }),
  });
  f.reviewed = true;
  updateProgress();
  if (advance) go(1);
}

async function saveEmpty() {
  boxes = [];
  await save(true);
}

function go(delta) {
  cursor = Math.max(0, Math.min(frames.length - 1, cursor + delta));
  loadFrame();
}

function jumpToUnreviewed() {
  for (let i = cursor + 1; i < frames.length; i++) {
    if (!frames[i].reviewed) { cursor = i; loadFrame(); return; }
  }
  for (let i = 0; i <= cursor; i++) {
    if (!frames[i].reviewed) { cursor = i; loadFrame(); return; }
  }
}

document.getElementById('prev').onclick = () => go(-1);
document.getElementById('next').onclick = () => go(1);
document.getElementById('save').onclick = () => save(true);
document.getElementById('empty').onclick = () => saveEmpty();
document.getElementById('jump').onclick = () => jumpToUnreviewed();
window.addEventListener('resize', () => { if (imgW) { fit(); draw(); } });

document.addEventListener('keydown', (e) => {
  if (e.target.tagName === 'SELECT') return;
  if (e.key === 'Delete' || e.key === 'Backspace') { if (selected >= 0) removeBox(selected); e.preventDefault(); }
  else if (e.key === 'ArrowLeft') go(-1);
  else if (e.key === 'ArrowRight') go(1);
  else if (e.key === 's' || e.key === 'S') save(true);
  else if (e.key === '0') saveEmpty();
  else if (e.key === 'u' || e.key === 'U') jumpToUnreviewed();
});

loadGroups();
</script>
"""


def create_app(root: Path) -> Flask:
    root = Path(root)
    images_root = root / "images"
    labels_root = root / "labels"
    suggestions_root = root / "suggestions"
    labels_root.mkdir(parents=True, exist_ok=True)
    app = Flask(__name__)

    def all_frames() -> list[dict]:
        frames = []
        for group_dir in sorted(images_root.iterdir()) if images_root.is_dir() else []:
            if not group_dir.is_dir():
                continue
            for image_path in sorted(group_dir.glob("*.jpg")):
                stem = image_path.stem
                reviewed = (labels_root / group_dir.name / f"{stem}.txt").exists()
                frames.append({"group": group_dir.name, "stem": stem, "reviewed": reviewed})
        return frames

    def image_path(group: str, stem: str) -> Path:
        # A group/stem come back from our own JSON; guard the join anyway.
        path = (images_root / group / f"{stem}.jpg").resolve()
        if images_root.resolve() not in path.parents:
            abort(404)
        return path

    @app.get("/")
    def index():
        return render_template_string(PAGE)

    @app.get("/api/state")
    def state():
        frames = all_frames()
        groups: dict[str, dict] = {}
        for frame in frames:
            entry = groups.setdefault(frame["group"], {"name": frame["group"], "total": 0, "reviewed": 0})
            entry["total"] += 1
            entry["reviewed"] += int(frame["reviewed"])
        first_unreviewed = next((i for i, f in enumerate(frames) if not f["reviewed"]), -1)
        return jsonify({"groups": list(groups.values()), "frames": frames,
                        "first_unreviewed": first_unreviewed})

    @app.get("/api/image/<group>/<stem>")
    def image(group: str, stem: str):
        path = image_path(group, stem)
        if not path.is_file():
            abort(404)
        return send_file(path, mimetype="image/jpeg")

    @app.get("/api/frame/<group>/<stem>")
    def frame(group: str, stem: str):
        suggestion_path = suggestions_root / group / f"{stem}.json"
        label_path = labels_root / group / f"{stem}.txt"
        meta = json.loads(suggestion_path.read_text(encoding="utf-8")) if suggestion_path.exists() else {}
        width, height = meta.get("width"), meta.get("height")
        if width is None or height is None:
            path = image_path(group, stem)
            import cv2
            probe = cv2.imread(str(path))
            height, width = probe.shape[:2]

        if label_path.exists():
            boxes = read_yolo_labels(label_path, width, height)
            reviewed = True
        else:
            boxes = [Box(**{k: v for k, v in b.items() if k in ("x1", "y1", "x2", "y2", "confidence")},
                        source="model") for b in meta.get("boxes", [])]
            reviewed = False
        return jsonify({"width": width, "height": height, "reviewed": reviewed,
                        "boxes": [{"x1": b.x1, "y1": b.y1, "x2": b.x2, "y2": b.y2,
                                  "source": b.source} for b in boxes]})

    @app.post("/api/save")
    def save():
        payload = request.get_json(force=True)
        group, stem = payload["group"], payload["stem"]
        width, height = int(payload["width"]), int(payload["height"])
        boxes = [Box(b["x1"], b["y1"], b["x2"], b["y2"]) for b in payload.get("boxes", [])]
        write_yolo_labels(labels_root / group / f"{stem}.txt", boxes, width, height)
        return jsonify({"ok": True, "boxes_saved": len(boxes)})

    return app
