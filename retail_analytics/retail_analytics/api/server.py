"""Read-only HTTP API over the pipeline's output -- the integration stub.

Flask is used because it is already a dependency of the labelling tool.  The
routes are the contract; the storage behind them is swappable (see store.py).

    GET  /health
    GET  /api/v1/occupancy                 who is in the shop right now
    GET  /api/v1/events?since=&limit=&event=&role=
    GET  /api/v1/counts?since=             aggregated entries/exits
    GET  /api/v1/sessions?limit=           recorded visit sessions
    GET  /api/v1/sessions/<id>/video       the session recording
    GET  /api/v1/snapshots/<path>          a crossing snapshot
    POST /api/v1/events                    ingest (mirror of ApiSink's payload)
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

from flask import Flask, abort, jsonify, request, send_file

from ..config import AppConfig, load_config
from .store import JsonlStore

LOGGER = logging.getLogger(__name__)


def create_app(config: AppConfig | None = None) -> Flask:
    config = config or load_config()
    store = JsonlStore(config.output_root)
    app = Flask(__name__)
    app.config["RA_CONFIG"] = config
    app.config["RA_STORE"] = store

    def token_ok() -> bool:
        # The stub accepts everything when no token is configured, so a local
        # demo needs no setup; set RA_API_TOKEN to turn the check on.
        import os
        expected = os.environ.get(config.api.push_token_env, "")
        if not expected:
            return True
        header = request.headers.get("Authorization", "")
        return header == f"Bearer {expected}"

    @app.before_request
    def _guard():
        if request.path.startswith("/api/") and not token_ok():
            return jsonify({"error": "unauthorized"}), 401
        return None

    @app.get("/health")
    def health():
        return jsonify({
            "status": "ok",
            "site_id": config.api.site_id,
            "camera": config.camera.name,
            "output_root": str(config.output_root),
        })

    @app.get("/api/v1/occupancy")
    def occupancy():
        return jsonify(store.occupancy())

    @app.get("/api/v1/events")
    def events():
        return jsonify({"items": store.events(
            since=request.args.get("since", ""),
            limit=int(request.args.get("limit", 200)),
            event=request.args.get("event", ""),
            role=request.args.get("role", ""),
        )})

    @app.get("/api/v1/counts")
    def counts():
        return jsonify(store.counts(since=request.args.get("since", "")))

    @app.get("/api/v1/sessions")
    def sessions():
        return jsonify({"items": store.sessions(limit=int(request.args.get("limit", 100)))})

    @app.get("/api/v1/sessions/<session_id>/video")
    def session_video(session_id: str):
        for row in store.sessions(limit=10 ** 6):
            if row.get("session_id") == session_id:
                path = Path(row.get("video_path", ""))
                if path.is_file():
                    return send_file(path, as_attachment=False)
                abort(404, "video file missing")
        abort(404, "unknown session")

    @app.get("/api/v1/snapshots/<path:name>")
    def snapshot(name: str):
        path = store.snapshot_path(name)
        if path is None:
            abort(404)
        return send_file(path, mimetype="image/jpeg")

    @app.post("/api/v1/events")
    def ingest():
        """Receiving end of ApiSink -- useful for testing the push path locally."""
        payload = request.get_json(silent=True) or {}
        items = payload.get("items", [])
        inbox = config.output_root / "ingested_events.jsonl"
        inbox.parent.mkdir(parents=True, exist_ok=True)
        with inbox.open("a", encoding="utf-8") as handle:
            for item in items:
                handle.write(json.dumps(item, ensure_ascii=False, default=str) + "\n")
        return jsonify({"accepted": len(items)}), 202

    return app


def serve(config: AppConfig | None = None) -> None:
    config = config or load_config()
    app = create_app(config)
    LOGGER.info("API on http://%s:%d", config.api.serve_host, config.api.serve_port)
    app.run(host=config.api.serve_host, port=config.api.serve_port, threaded=True)
