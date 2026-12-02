#!/usr/bin/env python3
"""A local stand-in for the Refloor CRM Camera Cards API.

Point the pipeline at this instead of production while you check that events
fire correctly and that the cards look right.  It implements the same contract
(https://crm.refloor-nsk.ru/pub/docs/cam/): Bearer auth, multipart/form-data,
the same required fields, the same {"ok": ...} envelope and the same errors.

    python scripts/mock_crm.py --port 8770
    python scripts/run_live.py --source clip.avi --crm-url http://127.0.0.1:8770

Every card received is saved to <store>/cards.jsonl with its images, and the
browser view at http://127.0.0.1:8770/ shows them newest first, so you can see
exactly what the CRM would have got.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from flask import Flask, jsonify, render_template_string, request, send_file

REQUIRED = ("tt", "camera", "role", "time")
ROLES = {"employee", "guest", "сотрудник", "гость"}

PAGE = """<!doctype html><meta charset="utf-8"><title>Mock CRM - camera cards</title>
<meta http-equiv="refresh" content="5">
<style>
:root{color-scheme:dark}
body{margin:0;background:#14161a;color:#e8eaed;font:15px system-ui,sans-serif}
main{max-width:1100px;margin:auto;padding:20px}
h1{font-size:19px;margin:0 0 4px}
.sub{color:#9aa0a6;font-size:13px;margin-bottom:18px}
.card{background:#1d2026;border-radius:10px;padding:14px;margin-bottom:14px;
      display:grid;grid-template-columns:260px 1fr;gap:16px}
.card img{width:100%;border-radius:6px;background:#000}
table{border-collapse:collapse;font-size:14px}
td{padding:3px 12px 3px 0;vertical-align:top}
td.k{color:#9aa0a6;white-space:nowrap}
.employee{color:#4da3ff;font-weight:600}.guest{color:#4ade80;font-weight:600}
.empty{color:#9aa0a6;padding:40px 0;text-align:center}
</style>
<main>
<h1>Mock CRM &mdash; camera cards</h1>
<div class="sub">{{ n }} card(s) received &middot; auto-refresh 5 s &middot; store: {{ store }}</div>
{% if not cards %}<div class="empty">Nothing yet. Run the pipeline with
<code>--crm-url http://127.0.0.1:{{ port }}</code>.</div>{% endif %}
{% for c in cards %}
<div class="card">
  <div>{% if c.photo_file %}<img src="/media/{{ c.photo_file }}">{% else %}<em>no photo</em>{% endif %}</div>
  <div>
    <table>
      <tr><td class="k">id</td><td>{{ c.id }}</td></tr>
      <tr><td class="k">role</td><td class="{{ c.role }}">{{ c.role }}</td></tr>
      <tr><td class="k">event</td><td>{{ c.event }}</td></tr>
      <tr><td class="k">time</td><td>{{ c.time }}</td></tr>
      <tr><td class="k">probability</td><td>{{ c.probability }}</td></tr>
      <tr><td class="k">tt / camera</td><td>{{ c.tt }} / {{ c.camera }}</td></tr>
      <tr><td class="k">received</td><td>{{ c.received_at }}</td></tr>
    </table>
    {% if c.crop_file %}<img src="/media/{{ c.crop_file }}" style="max-width:150px;margin-top:10px">{% endif %}
  </div>
</div>
{% endfor %}
</main>"""


def create_app(store: Path, token: str, port: int) -> Flask:
    store.mkdir(parents=True, exist_ok=True)
    media = store / "media"
    media.mkdir(exist_ok=True)
    ledger = store / "cards.jsonl"
    app = Flask(__name__)
    state = {"next_id": 1 + sum(1 for _ in ledger.open(encoding="utf-8"))
             if ledger.exists() else 1}

    def unauthorized():
        header = request.headers.get("Authorization", "")
        if not token:
            return None                       # accept anything when no token is set
        return None if header == f"Bearer {token}" else (
            jsonify({"ok": False, "error": "Unauthorized"}), 401)

    def save_upload(key: str, card_id: int) -> str:
        upload = request.files.get(key)
        if upload is None or not upload.filename:
            return ""
        suffix = Path(upload.filename).suffix or ".jpg"
        name = f"{card_id:06d}_{key}{suffix}"
        upload.save(media / name)
        return name

    def handle(is_update: bool):
        denied = unauthorized()
        if denied:
            return denied
        form = request.form.to_dict()

        if is_update:
            if not form.get("id"):
                return jsonify({"ok": False, "error": "id is required"}), 400
            if len(form) == 1 and not request.files:
                return jsonify({"ok": False, "error": "Nothing to update"}), 400
        else:
            for name in REQUIRED:
                if not form.get(name):
                    return jsonify({"ok": False, "error": f"{name} is required"}), 400
        role = form.get("role")
        if role and role not in ROLES:
            return jsonify({"ok": False, "error": "role must be employee or guest"}), 400

        card_id = int(form["id"]) if is_update else state["next_id"]
        if not is_update:
            state["next_id"] += 1

        photo_file = save_upload("photo", card_id)
        crop_file = save_upload("crop", card_id)
        record = {
            "id": card_id, "tt": form.get("tt"), "camera": form.get("camera"),
            "role": role, "time": form.get("time"),
            "probability": float(form["probability"]) if form.get("probability") else None,
            "event": form.get("event"),
            "photo_url": f"http://127.0.0.1:{port}/media/{photo_file}" if photo_file else None,
            "crop_url": f"http://127.0.0.1:{port}/media/{crop_file}" if crop_file else None,
            "photo_file": photo_file, "crop_file": crop_file,
            "received_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "method": "update" if is_update else "add",
        }
        with ledger.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(f"[mock-crm] {record['method']} id={card_id} {record['event']} "
              f"{record['role']} p={record['probability']} "
              f"photo={photo_file or '-'} crop={crop_file or '-'}", flush=True)
        public = {k: v for k, v in record.items()
                  if k not in ("photo_file", "crop_file", "received_at", "method")}
        return jsonify({"ok": True, "data": public})

    @app.post("/pub/api/camera-cards/add/")
    def add():
        return handle(False)

    @app.post("/pub/api/camera-cards/update/")
    def update():
        return handle(True)

    @app.get("/pub/api/camera-cards/add/")
    @app.get("/pub/api/camera-cards/update/")
    def method_not_allowed():
        return jsonify({"ok": False, "error": "POST required"}), 405

    @app.get("/media/<name>")
    def media_file(name: str):
        path = media / name
        return send_file(path) if path.is_file() else ("not found", 404)

    @app.get("/")
    def index():
        cards = []
        if ledger.exists():
            cards = [json.loads(l) for l in ledger.read_text(encoding="utf-8").splitlines() if l.strip()]
        return render_template_string(PAGE, cards=list(reversed(cards))[:50],
                                      n=len(cards), store=str(store), port=port)

    @app.get("/cards")
    def cards_json():
        if not ledger.exists():
            return jsonify({"items": []})
        return jsonify({"items": [json.loads(l) for l in
                                  ledger.read_text(encoding="utf-8").splitlines() if l.strip()]})

    return app


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8770)
    parser.add_argument("--store", type=Path, default=Path("runs/mock_crm"))
    parser.add_argument("--token", default="", help="Require this Bearer token (default: accept any)")
    args = parser.parse_args()

    app = create_app(args.store, args.token, args.port)
    print(f"mock CRM on http://{args.host}:{args.port}  (view cards in a browser at that URL)")
    app.run(host=args.host, port=args.port, threaded=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
