"""The keeper: starts every live service by the plan and brings back whatever died. Nothing else needs a person.

Runs as the Windows task `cctv-keeper` (at boot, re-checked every 15 minutes by `cctv-keeper-watchdog`) or as the
Docker container's main process. Every minute:
  - camera 1 answers -> the live door (door_live_seg.py) in door_hours, the visit IDs (door_event_feats.py) 09:50-21:40,
    after 21:40 once a day the count comparison (door_count_compare.py);
  - the CRM sender (door_crm.py), all day;
  - raw recording of both cameras while a customer is inside (customer_recording.py -> jobs/raw_recorder.py);
  - the review site (review_site.py), Jupyter and the tunnels (when switched on in the settings file);
  - when the disk runs low, the oldest raw days go.
What runs is decided by data/keeper_plan.json (read every minute): "door_seg", "crm", "raw", "identity", "door_hours"."""
import os, re, sys, time, json, shutil, subprocess
from datetime import datetime, timedelta

ROOT = os.path.dirname(os.path.abspath(__file__)); os.chdir(ROOT); sys.path.insert(0, ROOT)
from bg import spawn, running, kill, winflags, detached
import settings
from storage import atomic_json, file_lock

HOME = settings.HOME   # the box's own home: as SYSTEM, expanduser points at system32
RAW = settings.RAW
PY = sys.executable
LOGS = os.path.join(ROOT, 'data', 'logs')
LOG = os.path.join(LOGS, 'keeper.log')
LOCK = os.path.join(LOGS, 'keeper.heartbeat')
URLS = os.path.join(LOGS, 'urls.json')
CLOUDFLARED = settings.CLOUDFLARED
KEEP_DAYS = int(os.environ.get('RA_KEEP_DAYS', '14'))        # raw footage older than this may go when the disk is low
FREE_FLOOR_GB = float(os.environ.get('RA_FREE_GB', '150'))
PLAN = os.path.join(ROOT, 'data', 'keeper_plan.json')
# What runs: the settings file (CCTV_DOOR, CCTV_CRM, CCTV_RAW, CCTV_IDENTITY, CCTV_DOOR_HOURS); data/keeper_plan.json,
# when it exists, wins key by key -- it is read every minute, so a switch there needs no restart.
PLAN_DEFAULT = {'door_seg': settings.flag('CCTV_DOOR'), 'crm': settings.flag('CCTV_CRM'), 'raw': settings.flag('CCTV_RAW'),
                'identity': settings.flag('CCTV_IDENTITY'), 'door_hours': os.environ.get('CCTV_DOOR_HOURS', '09:50-21:00')}


def plan():
    try:
        with open(PLAN, encoding='utf-8') as f:
            return dict(PLAN_DEFAULT, **json.load(f))
    except (OSError, ValueError):
        return dict(PLAN_DEFAULT)


def log(*a):
    line = '%s %s' % (datetime.now().strftime('%m-%d %H:%M:%S'), ' '.join(str(x) for x in a))
    os.makedirs(LOGS, exist_ok=True)   # stdout already lands in this same file
    with open(LOG, 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def beat():
    open(LOCK, 'w').write('%d %s' % (os.getpid(), datetime.now().isoformat(timespec='seconds')))


# ---------------------------------------------------------------- the services


def ensure(name, pattern, start):
    if running(pattern):
        return False
    start()
    log('%s was not running, started it' % name)
    return True


def ensure_recorders():
    """Both cameras, endlessly. The two processes share a script name and differ only by
    an environment variable, so each one's pid file is what says whether it is alive."""
    for cam in ('cam1', 'cam2'):
        pf = os.path.join(HOME, '_raw_recorder_%s.pid' % cam)
        try:
            pid = int(open(pf).read().strip())
        except Exception:
            pid = 0
        # 21.10: the pid alone is not enough -- after a stop Windows gave 25152 to rudesktop.exe and cam1 was never
        # started again (19-20.10). The pid must belong to a running _raw_recorder.py.
        if pid and any(l.split('|')[0].strip() == str(pid) for l in running(os.path.basename(settings.RAW_RECORDER))):
            continue
        stopfile = os.path.join(HOME, '_raw_recorder_%s.stop' % cam)
        if os.path.exists(stopfile):
            os.remove(stopfile)
        spawn('raw_%s' % cam, [settings.RAW_RECORDER],
              env={'RA_RAW_CAMERA': cam, 'RA_RAW_DAYS': '3650', 'RA_RAW_MANAGED': '1',
                   'RA_RAW_FREE_GB': str(FREE_FLOOR_GB)}, cwd=HOME)
        log('recorder %s was not running, started it' % cam)
        time.sleep(3)


def stop_recorders():
    """The plan switched raw recording off: end both recorders, found by their pid files,
    and only after checking that the pid really is a recorder."""
    for cam in ('cam1', 'cam2'):
        pf = os.path.join(HOME, '_raw_recorder_%s.pid' % cam)
        try:
            pid = int(open(pf).read().strip())
        except Exception:
            continue
        if not any(l.split('|')[0].strip() == str(pid) for l in running(os.path.basename(settings.RAW_RECORDER))):
            continue
        stopfile = os.path.join(HOME, '_raw_recorder_%s.stop' % cam)
        if not os.path.exists(stopfile):
            open(stopfile, 'w').close()
            log('raw: requested clean stop of recorder %s (pid %d)' % (cam, pid))


CAMERA1 = (os.environ.get('RA_CAM_CAM1_IP', '192.168.99.241'), 554)

_camera_was = [None]


def camera_up(addr=CAMERA1, timeout=3):
    """Does camera 1 answer on its RTSP port? From 24.09 both cameras were off the network, and the
    live counter crashed and was restarted every 2-5 minutes all day for nothing (25.09)."""
    import socket
    try:
        socket.create_connection(addr, timeout).close()
        up = True
    except OSError:
        up = False
    if up != _camera_was[0]:
        log('camera 1 %s: %s' % ('answers' if up else 'does not answer', '%s:%d' % addr))
        _camera_was[0] = up
    return up


def start_door_seg():
    """14.10 owner: the live door on the new system (door_live_seg.py: doorseg_c + the owner's zones), not SAM"""
    py = settings.PY_SEG
    env = {k: v for k, v in os.environ.items() if not k.startswith('RA_')}
    env.update(PYTHONIOENCODING='utf-8', RA_ROLE_DEVICE='cpu', RA_ROLE_THREADS='3')
    until = plan().get('door_hours', '10:00-21:00').split('-')[1]
    out = open(os.path.join(ROOT, 'data', 'live', 'door_live_seg.out'), 'a', encoding='utf-8')
    p = subprocess.Popen([py, '-X', 'faulthandler', os.path.join(ROOT, 'door_live_seg.py'), '--until', until], cwd=ROOT, env=env,
                         stdout=out, stderr=subprocess.STDOUT, **({'creationflags': 0x00000008 | 0x00000200} if settings.WINDOWS else {'start_new_session': True}))
    with open(os.path.join(ROOT, 'data', 'live', 'door_live_seg.pid'), 'w') as f:
        f.write(str(p.pid))


IDENTITY_HOURS = ('09:50', '21:40')     # 20.10 owner: the visit ID of every door event, every day


def start_identity():
    """20.10: door_event_feats.py -- features of each event's views, entry/exit -> one visit ID once a minute
    (data/live/records/identity_<day>.json). Processor, 3 threads, below normal; the CRM is not touched."""
    py = settings.PY_REID
    env = {k: v for k, v in os.environ.items() if not k.startswith('RA_')}
    env.update(PYTHONIOENCODING='utf-8', RA_ID_THREADS='3')
    day = datetime.now().strftime('%Y%m%d')
    os.makedirs(os.path.join(ROOT, 'data', 'door_identity'), exist_ok=True)
    out = open(os.path.join(ROOT, 'data', 'door_identity', 'event_feats_%s.log' % day), 'a', encoding='utf-8')
    subprocess.Popen([py, os.path.join(ROOT, 'door_event_feats.py'), day, '--loop', IDENTITY_HOURS[1]], cwd=ROOT, env=env,
                     stdout=out, stderr=subprocess.STDOUT, **detached())


def door_hours(now):
    a, b = plan().get('door_hours', '10:00-21:00').split('-')
    return a <= now.strftime('%H:%M') < b


def start_crm():
    """09.10: the live door's crossings -> the Refloor CRM (door_crm.py, the base python, no GPU)."""
    out = os.path.join(ROOT, 'data', 'live', 'crm')
    os.makedirs(out, exist_ok=True)
    log_ = open(os.path.join(out, 'door_crm.out'), 'a', encoding='utf-8')
    log_.write('\n==== %s ====\n' % time.strftime('%Y-%m-%d %H:%M:%S'))
    py = os.path.join(os.path.dirname(PY), 'python.exe') if PY.lower().endswith('pythonw.exe') else PY
    subprocess.Popen([py, os.path.join(ROOT, 'door_crm.py')], cwd=ROOT, stdout=log_, stderr=subprocess.STDOUT,
                     env=dict(os.environ, PYTHONIOENCODING='utf-8'), **detached())


def ensure_jupyter():
    """The way this box is reached from outside. Nothing else starts it, so after a
    reboot it has to come back on its own -- together with its tunnel. Windows only (CCTV_JUPYTER=0 switches it off)."""
    if not settings.WINDOWS or not settings.flag('CCTV_JUPYTER'):
        return
    if running('jupyter-lab') or running('jupyter.exe'):
        return
    tf = os.path.join(HOME, '_jupyter_token.txt')
    token = open(tf).read().strip() if os.path.exists(tf) else ''
    args = [os.path.join(os.path.dirname(PY), 'Scripts', 'jupyter-lab.exe'),
            '--ip=127.0.0.1', '--port=8888', '--no-browser',
            '--ServerApp.allow_remote_access=True', '--ServerApp.trust_xheaders=True']
    if token:
        args.append('--IdentityProvider.token=%s' % token)
    subprocess.Popen(['powershell', '-NoProfile', '-Command',
                      "Start-Process -FilePath '%s' -ArgumentList %s -WorkingDirectory '%s' "
                      "-RedirectStandardOutput '%s' -RedirectStandardError '%s' -WindowStyle Hidden"
                      % (args[0], ','.join("'%s'" % a for a in args[1:]), HOME,
                         os.path.join(LOGS, 'jupyter.log'), os.path.join(LOGS, 'jupyter.log.err'))],
                     close_fds=True, stdin=subprocess.DEVNULL,
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    log('jupyter was not running, started it')
    time.sleep(10)


def start_site():
    spawn('site', ['review_site.py'])


def tunnel_up(port, name):
    """A quick-tunnel address changes every restart, so whatever it is now is written
    down where the review site can show it -- that is how the owner gets the new link. CCTV_TUNNELS=0: no tunnels."""
    if not settings.flag('CCTV_TUNNELS') or not CLOUDFLARED:
        return False
    if settings.WINDOWS:
        out = subprocess.run(['powershell', '-NoProfile', '-Command',
                              "Get-CimInstance Win32_Process -Filter \"name='cloudflared.exe'\" | "
                              "%{ $_.CommandLine }"], capture_output=True, text=True).stdout
    else:
        out = '\n'.join(running('tunnel', names=('cloudflared',)))
    if (':%d' % port) in out:
        return False
    logf = os.path.join(LOGS, 'cf_%s.log' % name)
    subprocess.Popen('"%s" tunnel --no-autoupdate --url http://127.0.0.1:%d > "%s" 2>&1'
                     % (CLOUDFLARED, port, logf), shell=True, cwd=ROOT)
    log('tunnel for %s was down, started it' % name)
    time.sleep(25)
    return True


GIT_PORT = int(os.environ.get('CCTV_GIT_PORT') or 3000)     # the local git server (Gitea), when installed


def listening(port):
    import socket
    with socket.socket() as s:
        s.settimeout(1)
        return s.connect_ex(('127.0.0.1', port)) == 0


def answers(url, port):
    """An address is only worth writing down if it actually reaches this box."""
    import urllib.request, urllib.error
    try:
        urllib.request.urlopen(url, timeout=12)
        return True
    except urllib.error.HTTPError:
        return True                    # 401 from the review site still proves it is there
    except Exception:
        return False


def read_urls():
    found = {}
    for name, port, extra in (('labeler', settings.SITE_PORT, ('cf_label.log', '_cf_pairs.log', '_cf_annotate.log')),
                              ('jupyter', 8888, ('cf_jupyter.log',)), ('git', GIT_PORT, ())):
        cands, seen = [], set()
        for c in [os.path.join(LOGS, 'cf_%s.log' % name)] + [os.path.join(base, e) for base in (LOGS, HOME) for e in extra]:
            if not os.path.exists(c):
                continue
            for u in re.findall(r'https://[a-z0-9-]+\.trycloudflare\.com',
                                open(c, encoding='utf-8', errors='replace').read()):
                if u == 'https://api.trycloudflare.com':      # 26.10: cloudflared's own API in its errors, not a tunnel
                    continue
                if u not in seen:
                    seen.add(u); cands.append((os.path.getmtime(c), u))
        for _, u in sorted(cands, reverse=True):
            if answers(u, port):
                found[name] = u
                break
    if found:
        old = json.load(open(URLS)) if os.path.exists(URLS) else {}
        updated = {**old, **found}
        if updated != old:
            atomic_json(URLS, updated)
            log('addresses now:', json.dumps(updated))
            notify_urls(updated)


def notify_urls(urls):
    """21.10 owner: after a reboot the new tunnel addresses reach his phone (ntfy.sh, a private random topic in
    data/logs/notify_topic.txt; no file -> nothing is sent). Addresses only: no site key, no Jupyter token."""
    import urllib.request
    tf = os.path.join(LOGS, 'notify_topic.txt')
    topic = os.environ.get('CCTV_NTFY_TOPIC') or (open(tf).read().strip() if os.path.exists(tf) else '')
    if not topic:
        return
    text = 'Новые адреса машины магазина (%s):\nсайт: %s/visitpairs\njupyter: %s' % (
        datetime.now().strftime('%d.%m %H:%M'), urls.get('labeler', '?'), urls.get('jupyter', '?'))
    if urls.get('git'):
        text += '\ngit: %s' % urls['git']
    try:
        req = urllib.request.Request('https://ntfy.sh/' + topic, data=text.encode('utf-8'),
                                     headers={'Title': 'cctv: tunnels'})
        urllib.request.urlopen(req, timeout=15)
        log('addresses sent to ntfy')
    except Exception as exc:
        log('ntfy failed: %s' % str(exc)[:200])


# ---------------------------------------------------------------- disk


def recorded_days():
    days = set()
    for cam in ('cam1', 'cam2'):
        d = os.path.join(RAW, cam)
        if os.path.isdir(d):
            days |= {x for x in os.listdir(d) if x.isdigit() and len(x) == 8}
    return sorted(days)


def prune_raw():
    """When the disk runs low, remove raw days older than KEEP_DAYS, oldest first."""
    free = shutil.disk_usage(ROOT).free / 2**30
    if free > FREE_FLOOR_GB:
        return
    cutoff = (datetime.now() - timedelta(days=KEEP_DAYS)).strftime('%Y%m%d')
    for day in recorded_days():
        if free > FREE_FLOOR_GB:
            return
        if day >= cutoff:
            continue
        for cam in ('cam1', 'cam2'):
            d = os.path.join(RAW, cam, day)
            if os.path.isdir(d):
                shutil.rmtree(d, ignore_errors=True)
        log('disk at %.0f GB: removed raw %s (older than %d days)' % (free, day, KEEP_DAYS))
        free = shutil.disk_usage(ROOT).free / 2**30


# ---------------------------------------------------------------- loop


def main():
    try:
        singleton = file_lock(os.path.join(LOGS, 'keeper.instance.lock'), timeout=0)
        singleton.__enter__()
    except TimeoutError:
        return
    log('keeper up')
    last_disk = 0
    while True:
        try:
            beat()
            p = plan()
            from customer_recording import load_state
            capture = load_state(ROOT)
            atomic_json(os.path.join(ROOT, 'data', 'live', 'recording_state.json'), capture)
            if p['raw'] and door_hours(datetime.now()) and capture['record']:
                ensure_recorders()
            else:
                stop_recorders()
            if p.get('door_seg') and door_hours(datetime.now()) and camera_up():    # 14.10: the live door
                ensure('live door (doorseg_c)', 'door_live_seg.py', start_door_seg)
            # 20.10 owner: one visit ID per door event, 09:50-21:40 ('identity': false in the plan switches it off)
            if p.get('identity', True) and IDENTITY_HOURS[0] <= datetime.now().strftime('%H:%M') < IDENTITY_HOURS[1]:
                ensure('visit IDs', 'door_event_feats.py', start_identity)
            # 21.10 owner: after the visit IDs stop, the raw door count against the count by visit, once a day
            today = datetime.now().strftime('%Y%m%d')
            if p.get('identity', True) and datetime.now().strftime('%H:%M') >= IDENTITY_HOURS[1] and \
                    not running('door_event_feats.py') and \
                    not os.path.exists(os.path.join(ROOT, 'data', 'door_identity', today, 'compare.json')):
                try:
                    subprocess.run([PY.replace('pythonw.exe', 'python.exe'), os.path.join(ROOT, 'door_count_compare.py'),
                                    today], cwd=ROOT, timeout=120, capture_output=True, creationflags=winflags(0x08000000))
                    log('door count compared for %s' % today)
                except Exception as exc:
                    log('door count compare failed: %s' % str(exc)[:200])
            # 09.10: the crossings -> the Refloor CRM, all day (cards that did not go are retried until they do)
            if p.get('crm'):
                ensure('CRM sender', 'door_crm.py', start_crm)
            else:
                for l in running('door_crm.py'):
                    kill(l.split('|')[0].strip(), tree=False)
                    log('plan: CRM sender switched off, stopped')
            ensure('review site', 'review_site.py', start_site)
            ensure_jupyter()
            tunnel_up(settings.SITE_PORT, 'labeler')
            tunnel_up(8888, 'jupyter')
            if listening(GIT_PORT):
                tunnel_up(GIT_PORT, 'git')
            read_urls()
            if time.time() - last_disk > 1800:
                prune_raw(); last_disk = time.time()
        except Exception:
            import traceback
            log('keeper error\n' + traceback.format_exc())
        time.sleep(60)


if __name__ == '__main__':
    main()
