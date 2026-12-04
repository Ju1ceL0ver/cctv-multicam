"""load_dotenv must survive a UTF-8 BOM.

PowerShell's `Out-File -Encoding utf8` writes a BOM by default. Without
utf-8-sig, the BOM bytes prepend to the first key, which silently becomes
"\\ufeffKEY_NAME" and is never found -- so a camera password entered exactly as
instructed appears to do nothing.
"""

from __future__ import annotations

import os

from retail_analytics.config import load_dotenv


def test_a_bom_prefixed_env_file_is_read_correctly(tmp_path, monkeypatch):
    path = tmp_path / ".env"
    path.write_bytes(b"\xef\xbb\xbfRA_CAM_CAM1_PASSWORD=Reflor!2024!!\r\n")
    monkeypatch.delenv("RA_CAM_CAM1_PASSWORD", raising=False)
    load_dotenv(path)
    assert os.environ["RA_CAM_CAM1_PASSWORD"] == "Reflor!2024!!"
    del os.environ["RA_CAM_CAM1_PASSWORD"]


def test_a_plain_utf8_env_file_still_works(tmp_path, monkeypatch):
    path = tmp_path / ".env"
    path.write_text("RA_API_TOKEN=abc123\n", encoding="utf-8")
    monkeypatch.delenv("RA_API_TOKEN", raising=False)
    load_dotenv(path)
    assert os.environ["RA_API_TOKEN"] == "abc123"
    del os.environ["RA_API_TOKEN"]


def test_a_value_with_an_exclamation_mark_survives(tmp_path, monkeypatch):
    """Exclamation marks are meaningful to cmd.exe delayed expansion; the .env
    parser itself must not choke on them either way."""
    path = tmp_path / ".env"
    path.write_bytes("RA_CAM_CAM1_PASSWORD=we!rd!pass!\r\n".encode("utf-8-sig"))
    monkeypatch.delenv("RA_CAM_CAM1_PASSWORD", raising=False)
    load_dotenv(path)
    assert os.environ["RA_CAM_CAM1_PASSWORD"] == "we!rd!pass!"
    del os.environ["RA_CAM_CAM1_PASSWORD"]
