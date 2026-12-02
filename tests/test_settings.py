"""The settings file: comments, empty values, quotes; the environment wins."""
import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'multicam'))


def test_settings_file(tmp_path, monkeypatch):
    f = tmp_path / 'cctv.env'
    f.write_text('# comment\nRA_CAM_CAM1_PASSWORD=se#cret   # required\nCCTV_HOME=\nRA_CRM_TT="NSK 01"\n'
                 'CCTV_SITE_PORT=6000\nCCTV_DOOR=0\n', encoding='utf-8')
    for k in ('RA_CAM_CAM1_PASSWORD', 'CCTV_HOME', 'RA_CRM_TT', 'CCTV_SITE_PORT', 'CCTV_DOOR'):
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
    assert s.flag('CCTV_DOOR')            # the environment wins over the file
    assert s.CONFIG_FILE == str(f)
