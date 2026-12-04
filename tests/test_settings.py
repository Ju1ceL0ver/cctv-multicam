"""The settings file: comments, empty values, quotes; the environment wins."""
import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'multicam'))


def test_settings_file(tmp_path, monkeypatch):
    f = tmp_path / 'cctv.env'
    f.write_text('# comment\nRA_CAM_CAM1_PASSWORD=se#cret   # required\nCCTV_HOME=\nRA_CRM_TT="NSK 01"\n'
                 'CCTV_SITE_PORT=6000\nCCTV_DOOR=0\nCCTV_DOOR_MODEL=    # weights; empty = default\n', encoding='utf-8')
    for k in ('RA_CAM_CAM1_PASSWORD', 'CCTV_HOME', 'RA_CRM_TT', 'CCTV_SITE_PORT', 'CCTV_DOOR', 'CCTV_DOOR_MODEL'):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv('CCTV_CONFIG', str(f))
    monkeypatch.setenv('CCTV_DOOR', '1')
    import settings
    s = importlib.reload(settings)
    import os
    assert os.environ['RA_CAM_CAM1_PASSWORD'] == 'se#cret'
    assert 'CCTV_HOME' not in os.environ or os.environ['CCTV_HOME'] == s.HOME
    assert os.environ['RA_CRM_TT'] == 'NSK 01'
    assert s.SITE_PORT == 6000
    assert 'CCTV_DOOR_MODEL' not in os.environ
    assert s.flag('CCTV_DOOR')            # the environment wins over the file
    assert s.CONFIG_FILE == str(f)


def test_windows_ignores_tz(tmp_path, monkeypatch):
    """04.12: TZ=Asia/Novosibirsk put every Windows child process on UTC (door closed at 04:00, CRM times 7 h off)."""
    import os
    f = tmp_path / 'cctv.env'
    f.write_text('TZ=Asia/Novosibirsk   # zone\n', encoding='utf-8')
    monkeypatch.setenv('CCTV_CONFIG', str(f))
    monkeypatch.setenv('TZ', 'Asia/Novosibirsk')          # left by an older keeper
    monkeypatch.setattr(os, 'name', 'nt')
    import settings
    importlib.reload(settings)
    assert 'TZ' not in os.environ
    monkeypatch.setattr(os, 'name', 'posix')
    monkeypatch.delenv('TZ', raising=False)
    importlib.reload(settings)
    assert os.environ['TZ'] == 'Asia/Novosibirsk'      # Docker / Linux: the file's zone is used


def test_config_folder_is_a_clear_error(tmp_path, monkeypatch):
    import pytest
    d = tmp_path / 'cctv.env'
    d.mkdir()
    monkeypatch.setenv('CCTV_CONFIG', str(d))
    import settings
    with pytest.raises(SystemExit, match='is a folder'):
        importlib.reload(settings)
    monkeypatch.delenv('CCTV_CONFIG')
    importlib.reload(settings)
