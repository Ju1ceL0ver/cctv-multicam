"""The owner's site (port CCTV_SITE_PORT, 5070): the live door and the checks of its answers.

  /livestream   camera 1 with the door's marks, about a second behind
  /liveevents   the day's door events: photo, clip, role; the owner's verdicts
  /idcheck      only the events the visit IDs doubt, one key each
  /visitpairs   who is who among the day's events (N / digit / X / S)
  /doorrank     the same person among entries, ranked

Every page needs the key: open a link with ?key=... once, a cookie keeps it for 30 days. The key comes from the
settings file (CCTV_SITE_KEY) or <home>/_labelers_key.txt; with neither, one is made and written to that file."""
import os
import secrets
import sys
import time
from pathlib import Path

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
import settings  # noqa: E402
from flask import Flask, Response, make_response, redirect, request  # noqa: E402

KEY_FILE = os.path.join(settings.HOME, '_labelers_key.txt')


def site_key():
    if os.environ.get('CCTV_SITE_KEY'):
        return os.environ['CCTV_SITE_KEY']
    if os.path.exists(KEY_FILE):
        return open(KEY_FILE).read().strip()
    key = secrets.token_urlsafe(16)
    os.makedirs(os.path.dirname(KEY_FILE), exist_ok=True)
    with open(KEY_FILE, 'w') as f:
        f.write(key)
    return key


KEY = site_key()
app = Flask(__name__)

PAGES = [('/livestream', 'Дверь вживую'), ('/liveevents', 'События дня'), ('/idcheck', 'Проверка ID визитов'),
         ('/visitpairs', 'Кто есть кто'), ('/doorrank', 'Похожие входы')]


@app.before_request
def gate():
    if request.args.get('key') and secrets.compare_digest(request.args['key'], KEY):
        args = {k: v for k, v in request.args.items() if k != 'key'}
        target = request.path + (('?' + '&'.join('%s=%s' % kv for kv in args.items())) if args else '')
        r = make_response(redirect(target))
        r.set_cookie('labeler_key', KEY, max_age=30 * 24 * 3600, httponly=True, samesite='Lax')
        return r
    if secrets.compare_digest(request.cookies.get('labeler_key', ''), KEY):
        return None
    return ('<meta charset="utf-8"><body style="font:16px system-ui;padding:40px">Нужен ключ: откройте ссылку с ?key=…</body>', 401)


@app.get('/')
def index():
    links = ''.join('<li><a href="%s">%s</a></li>' % p for p in PAGES)
    return ('<!doctype html><html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,'
            'initial-scale=1"><title>cctv %s</title><style>body{font:16px system-ui;padding:24px}li{margin:8px 0}</style>'
            '</head><body><h3>Учёт посетителей, версия %s</h3><ul>%s</ul></body></html>' % (settings.VERSION, settings.VERSION, links))


@app.get('/livestream')
def livestream_page():
    return ('<!doctype html><html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            '<title>Дверь вживую</title><style>body{margin:0;background:#000;color:#ccc;font:14px system-ui}'
            'img{width:100%;max-width:1280px;display:block;margin:0 auto}p{text-align:center}</style></head><body>'
            '<img src="/api/livestream.mjpg" alt="поток"><p>Новая дверь: зелёный — внутри, фиолетовый — снаружи, серый — не решено. '
            'Отставание от камеры около секунды.</p></body></html>')


@app.get('/api/livestream.mjpg')
def livestream_mjpg():
    f = Path(ROOT) / 'data' / 'live' / 'stream' / 'latest.jpg'

    def gen():
        last = 0
        t_end = time.time() + 3600
        while time.time() < t_end:
            try:
                m = f.stat().st_mtime
                if m != last:
                    last = m
                    b = f.read_bytes()
                    yield b'--frame\r\nContent-Type: image/jpeg\r\nContent-Length: ' + str(len(b)).encode() + b'\r\n\r\n' + b + b'\r\n'
            except OSError:
                pass
            time.sleep(0.07)
    return Response(gen(), mimetype='multipart/x-mixed-replace; boundary=frame')


from live_events import register as register_live_events  # noqa: E402
register_live_events(app)

from visit_pairs_page import register as register_visit_pairs  # noqa: E402  (also /doorrank)
register_visit_pairs(app, lambda: ROOT)

from id_check_page import register as register_id_check  # noqa: E402
register_id_check(app, lambda: ROOT)

if __name__ == '__main__':
    app.run(host=os.environ.get('CCTV_SITE_HOST', '127.0.0.1'), port=settings.SITE_PORT, threaded=True)
