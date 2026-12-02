"""Where things live on this machine. Every path the system needs comes from here.

Defaults reproduce the shop machine (Windows, <home>/cctv_ai/multicam); any other machine or the
Docker image sets the CCTV_* environment variables instead (see .env.example)."""
import os
import shutil
import sys

WINDOWS = os.name == 'nt'
ROOT = os.path.dirname(os.path.abspath(__file__))                  # .../multicam
DATA = os.path.join(ROOT, 'data')                                  # in Docker: a mounted volume
def _home():
    """The folder that holds cctv_ai: <home>/cctv_ai/multicam (old layout) or <home>/cctv_ai/<checkout>/multicam."""
    p = ROOT
    while os.path.dirname(p) != p:
        if os.path.basename(p).lower() == 'cctv_ai':
            return os.path.dirname(p)
        p = os.path.dirname(p)
    return os.path.dirname(os.path.dirname(ROOT))


HOME = os.environ.get('CCTV_HOME') or _home()
AI = os.environ.get('CCTV_AI_DIR') or os.path.join(HOME, 'cctv_ai')  # venvs, models, the old counter
RETAIL = os.environ.get('CCTV_RETAIL') or os.path.join(AI, 'retail_analytics')
MODELS = os.environ.get('CCTV_MODELS') or os.path.join(RETAIL, 'models')
RAW = os.environ.get('CCTV_RAW') or os.path.join(RETAIL, 'runs', 'raw')
EXT = os.environ.get('CCTV_EXT') or os.path.join(AI, 'ext')         # third-party model code (TransReID, CSCI)


def _venv_python(name):
    exe = os.path.join(AI, name, 'Scripts' if WINDOWS else 'bin', 'python.exe' if WINDOWS else 'python')
    return exe if os.path.exists(exe) else sys.executable


PY_SEG = os.environ.get('CCTV_PY_SEG') or _venv_python('venv_sam3')       # segmentation on the card
PY_REID = os.environ.get('CCTV_PY_REID') or _venv_python('venv_rfdetr')   # ReID, role
_conda = os.path.join(HOME, 'AppData', 'Local', 'miniconda3', 'envs', 'cctv_base', 'python.exe')
PY_BASE = os.environ.get('CCTV_PY_BASE') or (_conda if os.path.exists(_conda) else sys.executable)


def _ffmpeg():
    if os.environ.get('RA_FFMPEG'):
        return os.environ['RA_FFMPEG']
    shop = os.path.join(HOME, 'AppData', 'Local', 'miniconda3', 'envs', 'cctv_base', 'Lib', 'site-packages',
                        'imageio_ffmpeg', 'binaries', 'ffmpeg-win-x86_64-v7.1.exe')
    if os.path.exists(shop):                                       # the shop machine's own build, as before
        return shop
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return shutil.which('ffmpeg') or 'ffmpeg'


FFMPEG = _ffmpeg()

RAW_RECORDER = os.environ.get('CCTV_RAW_RECORDER') or (
    os.path.join(HOME, '_raw_recorder.py') if os.path.exists(os.path.join(HOME, '_raw_recorder.py'))
    else os.path.join(os.path.dirname(ROOT), 'jobs', 'raw_recorder.py'))
CLOUDFLARED = os.environ.get('CCTV_CLOUDFLARED') or (
    r'C:\Program Files (x86)\cloudflared\cloudflared.exe' if WINDOWS else shutil.which('cloudflared') or '')


def flag(name):
    """True unless the variable is set to 0/false/no (CCTV_TUNNELS, CCTV_JUPYTER)."""
    return os.environ.get(name, '1').strip().lower() not in ('0', 'false', 'no', '')


def model(name):
    return os.path.join(MODELS, name)
