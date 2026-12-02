"""Browser labelling tool: customer / staff / bad crop.

Condensed from ``online_labeler.py``.  Same job -- show a person crop next to
its masked version, take one keystroke, move the pair into
``<dataset>/<label>/{original,masked}/`` -- with the parts that mattered kept:

* labelling is a MOVE, so a crop can never be labelled twice;
* undo restores the files to where they came from;
* a name collision gets a ``__dup_NNN`` suffix rather than overwriting, and
  ``training/data.py`` now understands that suffix instead of dropping the file.

Keyboard: 1 = customer, 2 = staff, 3 = bad crop, u = undo.
"""

from __future__ import annotations

import logging
import random
import secrets
import shutil
from dataclasses import dataclass
from pathlib import Path

from flask import Flask, abort, jsonify, render_template_string, request, send_file, session

LOGGER = logging.getLogger(__name__)

LABELS = ("customer", "staff", "bad_crop")


@dataclass
class Sample:
    key: str
    original: Path
    masked: Path


@dataclass
class HistoryItem:
    key: str
    label: str
    moved: list[tuple[Path, Path]]


PAGE = """<!doctype html><meta charset="utf-8"><title>CCTV labeller</title>
<style>
:root{color-scheme:dark}
body{margin:0;background:#14161a;color:#e8eaed;font:15px system-ui,sans-serif}
main{max-width:1180px;margin:auto;padding:18px}
h1{font-size:18px;margin:0 0 12px}
.images{display:grid;grid-template-columns:1fr 1fr;gap:14px}
.images figure{margin:0;background:#1d2026;border-radius:10px;padding:10px}
.images img{width:100%;height:auto;border-radius:6px;background:#000}
figcaption{color:#9aa0a6;font-size:13px;padding-top:6px}
.row{display:flex;gap:10px;flex-wrap:wrap;margin:16px 0}
button{font:inherit;padding:11px 18px;border:0;border-radius:8px;cursor:pointer;color:#fff}
.customer{background:#1a7f37}.staff{background:#0b5cad}.bad{background:#8a2f2f}.undo{background:#4a4f58}
.stats{color:#9aa0a6;font-size:13px}
kbd{background:#2a2e35;border-radius:4px;padding:1px 6px;font-size:12px}
</style>
<main>
<h1>Customer / staff labelling</h1>
<div class="stats" id="stats">loading...</div>
<div class="images">
  <figure><img id="original"><figcaption>original crop</figcaption></figure>
  <figure><img id="masked"><figcaption>segmentation mask</figcaption></figure>
</div>
<div class="row">
  <button class="customer" onclick="label('customer')">Customer <kbd>1</kbd></button>
  <button class="staff" onclick="label('staff')">Staff <kbd>2</kbd></button>
  <button class="bad" onclick="label('bad_crop')">Bad crop <kbd>3</kbd></button>
  <button class="undo" onclick="undo()">Undo <kbd>u</kbd></button>
</div>
<div class="stats" id="name"></div>
</main>
<script>
let current=null;
async function next(){
  const r=await fetch('/api/next'); const d=await r.json();
  document.getElementById('stats').textContent=d.stats||'';
  if(!d.sample){document.getElementById('name').textContent='Nothing left to label.';current=null;return;}
  current=d.sample.key;
  document.getElementById('original').src='/media/'+encodeURIComponent(current)+'/original?t='+Date.now();
  document.getElementById('masked').src='/media/'+encodeURIComponent(current)+'/masked?t='+Date.now();
  document.getElementById('name').textContent=d.sample.name;
}
async function label(l){
  if(!current)return;
  await fetch('/api/label',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({key:current,label:l})});
  next();
}
async function undo(){await fetch('/api/undo',{method:'POST'});next();}
document.addEventListener('keydown',e=>{
  if(e.key==='1')label('customer');else if(e.key==='2')label('staff');
  else if(e.key==='3')label('bad_crop');else if(e.key==='u')undo();});
next();
</script>"""


class LabelSession:
    def __init__(self, source_root: Path, output_root: Path, seed: int = 0):
        self.source_root, self.output_root = Path(source_root), Path(output_root)
        for label in LABELS:
            for kind in ("original", "masked"):
                (self.output_root / label / kind).mkdir(parents=True, exist_ok=True)
        self.samples = self._scan()
        random.Random(seed or None).shuffle(self.samples)
        self.index = 0
        self.history: list[HistoryItem] = []
        LOGGER.info("%d unlabelled pairs under %s", len(self.samples), self.source_root)

    def _scan(self) -> list[Sample]:
        samples = []
        for original_dir in sorted(self.source_root.rglob("original")):
            masked_dir = original_dir.parent / "masked"
            if not masked_dir.is_dir():
                continue
            masks = {p.stem: p for p in masked_dir.glob("*.png")}
            for original in sorted(original_dir.glob("*.jpg")):
                mask = masks.get(original.stem)
                if mask is not None:
                    samples.append(Sample(original.stem, original, mask))
        return samples

    def current(self) -> Sample | None:
        while self.index < len(self.samples):
            sample = self.samples[self.index]
            if sample.original.exists() and sample.masked.exists():
                return sample
            self.index += 1        # already labelled in another tab
        return None

    def find(self, key: str) -> Sample | None:
        for sample in self.samples:
            if sample.key == key:
                return sample
        return None

    def counts(self) -> dict[str, int]:
        return {label: len(list((self.output_root / label / "original").glob("*.jpg")))
                for label in LABELS}

    def _destination(self, label: str, sample: Sample) -> tuple[Path, Path]:
        stem = sample.key
        original = self.output_root / label / "original" / f"{stem}.jpg"
        masked = self.output_root / label / "masked" / f"{stem}.png"
        suffix = 1
        while original.exists() or masked.exists():
            stem = f"{sample.key}__dup_{suffix:03d}"
            original = self.output_root / label / "original" / f"{stem}.jpg"
            masked = self.output_root / label / "masked" / f"{stem}.png"
            suffix += 1
        return original, masked

    def label(self, key: str, label: str) -> bool:
        if label not in LABELS:
            return False
        sample = self.find(key)
        if sample is None or not sample.original.exists():
            return False
        original_target, masked_target = self._destination(label, sample)
        moved = []
        for source, target in ((sample.original, original_target), (sample.masked, masked_target)):
            shutil.move(str(source), str(target))
            moved.append((target, source))
        self.history.append(HistoryItem(key, label, moved))
        self.index += 1
        return True

    def undo(self) -> bool:
        if not self.history:
            return False
        item = self.history.pop()
        for target, source in item.moved:
            if target.exists():
                source.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(target), str(source))
        self.index = max(0, self.index - 1)
        return True


def create_app(source_root: Path, output_root: Path, password: str = "") -> Flask:
    state = LabelSession(source_root, output_root)
    app = Flask(__name__)
    app.secret_key = secrets.token_hex(16)

    def authorised() -> bool:
        return not password or session.get("ok") is True

    @app.before_request
    def _guard():
        if not authorised() and request.path not in ("/login",):
            if request.args.get("password") == password:
                session["ok"] = True
                return None
            return ("Add ?password=... to the URL", 401)
        return None

    @app.get("/")
    def index():
        return render_template_string(PAGE)

    @app.get("/api/next")
    def api_next():
        sample = state.current()
        counts = state.counts()
        stats = (f"labelled: {sum(counts.values())} "
                 f"({', '.join(f'{k}={v}' for k, v in counts.items())})  |  "
                 f"remaining: {max(0, len(state.samples) - state.index)}")
        if sample is None:
            return jsonify({"sample": None, "stats": stats})
        return jsonify({"sample": {"key": sample.key, "name": sample.original.name},
                        "stats": stats})

    @app.get("/media/<path:key>/<kind>")
    def media(key: str, kind: str):
        sample = state.find(key)
        if sample is None:
            abort(404)
        path = sample.original if kind == "original" else sample.masked
        if not path.exists():
            abort(404)
        return send_file(path)

    @app.post("/api/label")
    def api_label():
        payload = request.get_json(silent=True) or {}
        ok = state.label(payload.get("key", ""), payload.get("label", ""))
        return jsonify({"ok": ok})

    @app.post("/api/undo")
    def api_undo():
        return jsonify({"ok": state.undo()})

    return app
