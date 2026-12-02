"""The annotation web app: state, suggestions-vs-saved boxes, and saving."""

from __future__ import annotations

import json

import cv2
import numpy as np
import pytest

from retail_analytics.annotate.web import create_app


def make_dataset(tmp_path, group="cam1_20260101", frames=3):
    root = tmp_path / "annotate"
    image_dir = root / "images" / group
    suggestion_dir = root / "suggestions" / group
    image_dir.mkdir(parents=True)
    suggestion_dir.mkdir(parents=True)
    for i in range(frames):
        stem = f"{i:07d}"
        image = np.full((100, 160, 3), 50, np.uint8)
        cv2.imwrite(str(image_dir / f"{stem}.jpg"), image)
        (suggestion_dir / f"{stem}.json").write_text(json.dumps({
            "width": 160, "height": 100,
            "boxes": [{"x1": 10, "y1": 10, "x2": 60, "y2": 90, "confidence": 0.4}],
        }), encoding="utf-8")
    return root


@pytest.fixture
def client(tmp_path):
    root = make_dataset(tmp_path)
    app = create_app(root)
    app.config["TESTING"] = True
    return app.test_client(), root


def test_state_lists_the_group_and_every_frame(client):
    web, _ = client
    data = web.get("/api/state").get_json()
    assert data["groups"] == [{"name": "cam1_20260101", "total": 3, "reviewed": 0}]
    assert [f["stem"] for f in data["frames"]] == ["0000000", "0000001", "0000002"]
    assert data["first_unreviewed"] == 0


def test_an_unreviewed_frame_shows_the_model_suggestion(client):
    web, _ = client
    data = web.get("/api/frame/cam1_20260101/0000000").get_json()
    assert data["reviewed"] is False
    assert len(data["boxes"]) == 1
    assert data["boxes"][0]["source"] == "model"


def test_saving_marks_the_frame_reviewed_and_state_reflects_it(client):
    web, root = client
    web.post("/api/save", json={"group": "cam1_20260101", "stem": "0000000",
                                "width": 160, "height": 100,
                                "boxes": [{"x1": 5, "y1": 5, "x2": 50, "y2": 80}]})
    assert (root / "labels" / "cam1_20260101" / "0000000.txt").exists()
    data = web.get("/api/frame/cam1_20260101/0000000").get_json()
    assert data["reviewed"] is True
    assert data["boxes"][0]["source"] == "manual"

    state = web.get("/api/state").get_json()
    assert state["groups"][0]["reviewed"] == 1
    assert state["first_unreviewed"] == 1


def test_saving_with_no_boxes_confirms_an_empty_frame(client):
    """An explicit empty save must count as reviewed, not as untouched."""
    web, root = client
    web.post("/api/save", json={"group": "cam1_20260101", "stem": "0000001",
                                "width": 160, "height": 100, "boxes": []})
    label_path = root / "labels" / "cam1_20260101" / "0000001.txt"
    assert label_path.exists()
    assert label_path.read_text(encoding="utf-8") == ""
    data = web.get("/api/frame/cam1_20260101/0000001").get_json()
    assert data["reviewed"] is True
    assert data["boxes"] == []


def test_the_image_itself_is_served(client):
    web, _ = client
    response = web.get("/api/image/cam1_20260101/0000000")
    assert response.status_code == 200
    assert response.mimetype == "image/jpeg"


def test_a_missing_image_is_404(client):
    web, _ = client
    assert web.get("/api/image/cam1_20260101/9999999").status_code == 404


def test_path_traversal_in_the_group_or_stem_is_rejected(client):
    web, _ = client
    assert web.get("/api/image/../../etc/passwd/0").status_code in (404, 400)
    assert web.get("/api/image/cam1_20260101/..%2F..%2Fsecret").status_code in (404, 400)


def test_saving_twice_overwrites_rather_than_duplicating(client):
    web, root = client
    for boxes in ([{"x1": 0, "y1": 0, "x2": 10, "y2": 10}],
                  [{"x1": 0, "y1": 0, "x2": 10, "y2": 10}, {"x1": 20, "y1": 20, "x2": 40, "y2": 40}]):
        web.post("/api/save", json={"group": "cam1_20260101", "stem": "0000002",
                                    "width": 160, "height": 100, "boxes": boxes})
    data = web.get("/api/frame/cam1_20260101/0000002").get_json()
    assert len(data["boxes"]) == 2


def test_an_empty_dataset_root_returns_an_empty_state(tmp_path):
    root = tmp_path / "empty_annotate"
    app = create_app(root)
    web = app.test_client()
    data = web.get("/api/state").get_json()
    assert data == {"groups": [], "frames": [], "first_unreviewed": -1}
