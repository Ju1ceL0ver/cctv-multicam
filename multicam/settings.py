"""Where things live on this machine. Every path the system needs comes from here.

Defaults reproduce the shop machine (Windows, <home>/cctv_ai/multicam); any other machine or the
Docker image sets the CCTV_* environment variables instead (see config/cctv.env.example)."""
import os
import shutil
import sys

WINDOWS = os.name == 'nt'
ROOT = os.path.dirname(os.path.abspath(__file__))                  # .../multicam
REPO = os.path.dirname(ROOT)


def _load_config_file():
    """config/cctv.env (or the file CCTV_CONFIG names): KEY=VALUE lines, # comments. What is already in the
    environment wins, so Docker's env_file and a one-off variable on the command line still work."""
    path = os.environ.get('CCTV_CONFIG') or os.path.join(REPO, 'config', 'cctv.env')
    if not os.path.exists(path):
        return None
    if os.path.isdir(path):     # docker compose made a folder because config/cctv.env was not created before the start
        sys.exit('%s is a folder, not a file: remove it, then cp config/cctv.env.example config/cctv.env and fill it in'
                 % path)
    with open(path, encoding='utf-8-sig') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#') or '=' not in line:
                continue
            key, _, value = line.partition('=')
            value = value.strip()
            if value.startswith('#'):                   # "KEY=   # comment": empty, the comment is not the value
                value = ''
            elif value[:1] in ('"', "'"):
                value = value[1:].split(value[0], 1)[0]
            else:
                value = value.split(' #', 1)[0].split('\t#', 1)[0].strip()
            if value and not (WINDOWS and key.strip() == 'TZ'):      # empty = the default; TZ: see _windows_tz
                os.environ.setdefault(key.strip(), value)
    if os.environ.get('TZ') and hasattr(__import__('time'), 'tzset'):
        __import__('time').tzset()
    return path


def _windows_tz():
    """04.12: Windows' C runtime does not know names like Asia/Novosibirsk: with TZ=Asia/Novosibirsk in the environment
    every child process ran in UTC (the door closed at 04:00, event and CRM times 7 h behind). Windows keeps the
    system's own time zone; a TZ left in the environment by an older keeper is removed so children start clean."""
    if WINDOWS and '/' in os.environ.get('TZ', ''):
        os.environ.pop('TZ', None)


_windows_tz()


CONFIG_FILE = _load_config_file()
try:
    VERSION = open(os.path.join(REPO, 'VERSION')).read().strip()
except OSError:
    VERSION = 'dev'
SITE_PORT = int(os.environ.get('CCTV_SITE_PORT') or 5070)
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

RAW_RECORDER = os.environ.get('CCTV_RAW_RECORDER') or os.path.join(REPO, 'jobs', 'raw_recorder.py')
RA_CODE = os.path.join(REPO, 'retail_analytics')                      # camera config + CRM sender (code)
# every child process (recorders, CRM, the door) sees the same folders
os.environ.setdefault('CCTV_HOME', HOME)
os.environ.setdefault('CCTV_RETAIL', RETAIL)
CLOUDFLARED = os.environ.get('CCTV_CLOUDFLARED') or (
    r'C:\Program Files (x86)\cloudflared\cloudflared.exe' if WINDOWS else shutil.which('cloudflared') or '')


def flag(name):
    """True unless the variable is set to 0/false/no (CCTV_TUNNELS, CCTV_JUPYTER)."""
    return os.environ.get(name, '1').strip().lower() not in ('0', 'false', 'no', '')


def model(name):
    return os.path.join(MODELS, name)
