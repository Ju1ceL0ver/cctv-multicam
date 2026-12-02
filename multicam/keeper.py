"""Everything this box does, kept running without anyone watching it.

The day has two modes and they must never fight over the video card: from 10:00 the
live counter serves the shop, and from 21:00 until 09:45 the teachers label whole
recorded days for review. Around both, three things must simply always be true --
both cameras are being recorded, the review site is reachable, and nothing that died
stays dead.

Started by the Windows task `cctv-keeper` at logon and re-checked every 15 minutes, so
a reboot at closing time (which happened on 17.09 and cost a night of recording) no
longer needs a person."""
import os, re, sys, glob, time, json, shutil, subprocess
from datetime import datetime, timedelta

ROOT = os.path.dirname(os.path.abspath(__file__)); os.chdir(ROOT); sys.path.insert(0, ROOT)
from bg import spawn, running, kill, pid_alive, winflags, detached
import settings
from rawsource import RAW
from auto_label import windows
from clip_registry import clip_key, clip_ready, load_failures, set_aside
from storage import atomic_json, file_lock

HOME = settings.HOME   # the box's own home: as SYSTEM, expanduser points at system32
PY = sys.executable
CONDA = os.path.join(os.path.dirname(PY), 'python.exe')
LOGS = os.path.join(ROOT, 'data', 'logs')
LOG = os.path.join(LOGS, 'keeper.log')
LOCK = os.path.join(LOGS, 'keeper.heartbeat')
URLS = os.path.join(LOGS, 'urls.json')
CLOUDFLARED = settings.CLOUDFLARED

NIGHT_START = os.environ.get('RA_NIGHT_START', '21:00')
NIGHT_STOP = os.environ.get('RA_NIGHT_STOP', '09:45')
MINUTES = int(os.environ.get('RA_WINDOW', '10'))
WORKERS = [('_am', '00:00-14:30'), ('_pm', '14:30-23:59')]   # two passes fill the card better than one
TRAIN_FROM = os.environ.get('RA_TRAIN_FROM', '05:00')   # the night's last hours go to the student
MARGIN = int(os.environ.get('RA_MARGIN', '45'))          # auto_label will not start a window it cannot finish before that
RESPAWN_GAP = 300                                        # seconds; a pass that dies at once is not restarted every minute
KEEP_DAYS = int(os.environ.get('RA_KEEP_DAYS', '14'))        # raw footage older than this may go
FREE_FLOOR_GB = float(os.environ.get('RA_FREE_GB', '150'))
PLAN = os.path.join(ROOT, 'data', 'keeper_plan.json')
# What the nights are for, read every minute so it changes without a restart. On 23.09 the
# owner stopped the teachers' whole-day labelling and the nightly student: the ground truth
# now comes from his own door labels, and the nights go to ReID and the live system.
# 25.09: 'raw': false stops the raw recording of both cameras; the live counter keeps running.
# 06.10: 'live': false -- the owner retired the live counter (retail_analytics run_live.py): it is not started and a
# running one is stopped; the system that replaces it is built on SAM 3.1's design (docs/HISTORY.md, section 52).
PLAN_DEFAULT = {'teachers': True, 'student_seg': True, 'raw': True, 'live': True, 'door': False, 'door_hours': '10:00-21:00'}
# 08.10: 'door': true -- the new live door (door_live.py: small SAM 3.1, the owner's inside/outside model and shop line,
# the role by accumulation) runs on camera 1 in door_hours, restarted when it dies; it ends itself at closing time.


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


def stop_live():
    """The plan retired the live counter: end every run_live.py of retail_analytics, with its children."""
    for l in running('run_live.py'):
        pid, _, cmd = l.partition('|')
        if 'retail_analytics' not in cmd or 'run_live.py' not in cmd:
            continue
        kill(pid.strip())
        log('plan: live counter switched off, stopped run_live.py (pid %s)' % pid.strip())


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


def start_door():
    import door_live_ctl
    door_live_ctl.start(until=plan().get('door_hours', '10:00-21:00').split('-')[1])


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


def raw_hours(now):
    """15.10 owner: record both cameras only an hour or two a day, the busiest (plan 'raw_hours', e.g. '15:00-17:00');
    no 'raw_hours' -> all day, as before."""
    h = plan().get('raw_hours')
    if not h:
        return True
    a, b = h.split('-')
    return a <= now.strftime('%H:%M') < b


def door_hours(now):
    a, b = plan().get('door_hours', '10:00-21:00').split('-')
    return a <= now.strftime('%H:%M') < b


def start_live():
    spawn('run_live', [os.path.join(settings.RETAIL, 'scripts', 'run_live.py'),
                       '--crm', '--hours', '10-21'],
          cwd=settings.RETAIL)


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


def start_labeler():
    spawn('labeler', ['label_pieces.py'])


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
    for name, port, extra in (('labeler', 5070, ('cf_label.log', '_cf_pairs.log', '_cf_annotate.log')),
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
    if not os.path.exists(tf):
        return
    topic = open(tf).read().strip()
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


# ---------------------------------------------------------------- night work


def recorded_days():
    days = set()
    for cam in ('cam1', 'cam2'):
        d = os.path.join(RAW, cam)
        if os.path.isdir(d):
            days |= {x for x in os.listdir(d) if x.isdigit() and len(x) == 8}
    return sorted(days)


def coverage(day, rng=None):
    """(windows ready, windows of the day or of one worker's part of it, windows set aside).
    A set-aside window is one that failed again and again: it must not hold the queue."""
    try:
        todo = windows(day, MINUTES)
    except Exception:
        return 0, 0, 0
    if rng:
        a, b = [datetime.strptime(x, '%H:%M').time() for x in rng.split('-')]
        todo = [t for t in todo if a <= t.time() < b]
    clips = os.path.join(ROOT, 'data', 'raw_clips')
    failures = load_failures(ROOT)
    done = held = 0
    for t in todo:
        key = clip_key(day, t, clips)
        if clip_ready(os.path.join(clips, key)):
            done += 1
        elif set_aside(failures.get(key)):
            held += 1
    return done, len(todo), held


def still_recording(day):
    last = 0.0
    for cam in ('cam1', 'cam2'):
        for p in glob.glob(os.path.join(RAW, cam, day, '*.mp4')):
            last = max(last, os.path.getmtime(p))
    return last and (time.time() - last) < 3600


def next_day(rng=None):
    """Oldest day that still has windows to label in this worker's part of it."""
    for day in recorded_days():
        if still_recording(day):
            continue
        done, total, held = coverage(day, rng)
        if total and done + held < total:
            return day, done, total, held
    return None, 0, 0, 0


def pass_alive(tag):
    """Fresh heartbeat AND a live process: a pass that finished used to keep its slot for
    45 minutes, so the next day started an hour late and the card sat idle."""
    hb = os.path.join(LOGS, 'autolabel%s.heartbeat' % tag)
    if not os.path.exists(hb) or time.time() - os.path.getmtime(hb) >= 2700:
        return False
    try:
        pid = int(open(hb).read().split()[0])
    except Exception:
        return True                    # cannot tell whose it is: keep the patient rule
    return pid_alive(pid)


def window_fits(now):
    """auto_label refuses to start a window it cannot finish before the student's hours;
    do not launch a pass only to hear that."""
    end = datetime.strptime(TRAIN_FROM, '%H:%M').time()
    stop = datetime.combine(now.date(), end)
    if stop <= now:
        stop += timedelta(days=1)
    return now + timedelta(minutes=MARGIN) < stop


def clear_stale(tag):
    """A pass that stopped reporting is killed with its children before a new one starts:
    two workers grinding the same window would waste the night and race on its files."""
    hb = os.path.join(LOGS, 'autolabel%s.heartbeat' % tag)
    if not os.path.exists(hb):
        return
    try:
        pid = int(open(hb).read().split()[0])
    except Exception:
        pid = 0
    if pid and pid_alive(pid):
        kill(pid)
        log('pass%s stopped reporting, killed it (pid %d) before starting a new one' % (tag, pid))
    os.remove(hb)


def training_hours(now):
    """The tail of the night: teachers stop labelling and the student learns from what
    the owner reviewed during the day."""
    a = datetime.strptime(TRAIN_FROM, '%H:%M').time()
    b = datetime.strptime(NIGHT_STOP, '%H:%M').time()
    return a <= now.time() < b


def in_night(now):
    a = datetime.strptime(NIGHT_START, '%H:%M').time()
    b = datetime.strptime(NIGHT_STOP, '%H:%M').time()
    return now.time() >= a or now.time() < b


def authorized_visit_worker(pid, now=None):
    """Owner-approved night visits are separate from disabled legacy teachers."""
    now = now or datetime.now()
    h = now.strftime('%H:%M')
    if not (h >= '21:05' or h < '09:30'):
        return False
    try:
        import psutil
        worker = psutil.Process(pid)
        if worker.environ().get('RA_VISITS_NIGHT') != '1':
            return False
        return any(any(os.path.basename(arg) == 'night_visits.py' for arg in parent.cmdline())
                   and os.path.normcase(parent.cwd()) == os.path.normcase(ROOT)
                   for parent in worker.parents())
    except (OSError, ValueError, psutil.Error):
        return False


def stop_teachers():
    stopped = []
    for pat in ('auto_label.py', 'detect_raw.py'):   # only what holds the card; cutting pictures is free
        for l in running(pat):
            pid = int(l.split('|')[0].strip())
            if pat == 'detect_raw.py' and authorized_visit_worker(pid):
                continue
            kill(pid)
            stopped.append(pat)
    if stopped:
        log('shop hours: teachers stopped, the card is the counter\'s')
    for f in glob.glob(os.path.join(LOGS, 'autolabel*.heartbeat')):
        os.remove(f)


# ---------------------------------------------------------------- disk


def prune_raw():
    """Only remove fully labelled days older than KEEP_DAYS when disk space is low."""
    free = shutil.disk_usage(ROOT).free / 2**30
    if free > FREE_FLOOR_GB:
        return
    cutoff = (datetime.now() - timedelta(days=KEEP_DAYS)).strftime('%Y%m%d')
    for day in recorded_days():
        if free > FREE_FLOOR_GB:
            return
        done, total, _ = coverage(day)       # strict: a set-aside window was never labelled
        covered = total and done >= total
        # with the teachers off no day ever becomes covered: then age alone decides
        if day >= cutoff or (not covered and plan()['teachers']):
            continue
        for cam in ('cam1', 'cam2'):
            d = os.path.join(RAW, cam, day)
            if os.path.isdir(d):
                shutil.rmtree(d, ignore_errors=True)
        log('disk at %.0f GB: removed raw %s (%s)' % (free, day, 'labelled' if covered else 'older than %d days' % KEEP_DAYS))
        free = shutil.disk_usage(ROOT).free / 2**30


# ---------------------------------------------------------------- loop


def main():
    try:
        singleton = file_lock(os.path.join(LOGS, 'keeper.instance.lock'), timeout=0)
        singleton.__enter__()
    except TimeoutError:
        return
    log('keeper up: nights %s-%s, %d-minute windows, two teachers' % (NIGHT_START, NIGHT_STOP, MINUTES))
    last_disk = 0
    last_spawn = {}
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
            if not p['live']:
                stop_live()
            elif camera_up():           # the counter's own RetailAnalytics task restarts it anyway; do not fight it
                ensure('live counter', 'run_live.py', start_live)
            if p.get('door') and door_hours(datetime.now()) and camera_up():
                ensure('live door', 'door_live.py', start_door)
            if p.get('door_seg') and door_hours(datetime.now()) and camera_up():    # 14.10: the new live door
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
                    subprocess.run([sys.executable.replace('pythonw.exe', 'python.exe'), os.path.join(ROOT, 'door_count_compare.py'),
                                    today], cwd=ROOT, timeout=120, capture_output=True, creationflags=winflags(0x08000000))
                    log('door count compared for %s' % today)
                except Exception as exc:
                    log('door count compare failed: %s' % str(exc)[:200])
            # 09.10: the crossings -> the Refloor CRM, all day (cards that did not go are retried until they do)
            if p.get('crm'):
                import door_live_ctl
                ensure('CRM sender', 'door_crm.py', door_live_ctl.crm)
            else:
                for l in running('door_crm.py'):
                    kill(l.split('|')[0].strip(), tree=False)
                    log('plan: CRM sender switched off, stopped')
            # 08.10: after closing, the night teacher over the day's clips (door_night.py), once per day
            end = p.get('door_hours', '10:00-21:00').split('-')[1]
            if p.get('door') and p.get('door_night', True) and datetime.now().strftime('%H:%M') >= end and \
                    not running('door_live.py') and not running('door_night.py'):
                import door_live_ctl
                day = datetime.now().strftime('%Y%m%d')
                if not os.path.exists(os.path.join(ROOT, 'data', 'live', 'night', day + '.started')):
                    door_live_ctl.night(day)
                    log('night teacher started for %s' % day)
            # 09.10: after closing, the role model learns from the owner's /liveevents answers, once per day
            if p.get('door') and p.get('role_learn', True) and datetime.now().strftime('%H:%M') >= end and \
                    not running('door_live.py') and not running('staff_live_learn.py'):
                import door_live_ctl
                day = datetime.now().strftime('%Y%m%d')
                if not os.path.exists(os.path.join(ROOT, 'data', 'staff', 'live_learn', day + '.started')):
                    door_live_ctl.learn(day)
                    log('role learning started for %s' % day)
            ensure('review site', 'label_pieces.py', start_labeler)
            ensure_jupyter()
            tunnel_up(5070, 'labeler')
            tunnel_up(8888, 'jupyter')
            if listening(GIT_PORT):
                tunnel_up(GIT_PORT, 'git')
            read_urls()

            now = datetime.now()
            p = plan()
            if not p['teachers']:
                stop_teachers()
            if not p['student_seg']:
                for l in running('train_student_seg.py'):
                    kill(l.split('|')[0].strip())
                    log('plan: student training switched off, stopped')
            if training_hours(now):
                stop_teachers()
                from train_student_seg import should_train
                if p['student_seg'] and not running('train_student_seg.py') and should_train(now):
                    log('student training hours: starting')
                    spawn('train_student', ['train_student_seg.py'])
                    time.sleep(30)
            elif in_night(now):
                if p['teachers'] and window_fits(now):
                    for tag, rng in WORKERS:      # each worker takes the oldest day with work left in its own half
                        if pass_alive(tag) or time.time() - last_spawn.get(tag, 0) < RESPAWN_GAP:
                            continue
                        day, done, total, held = next_day(rng)
                        if not day:
                            continue
                        clear_stale(tag)
                        log('night work on %s%s (%d/%d windows covered%s)' % (
                            day, tag, done, total, ', %d set aside after repeated failures' % held if held else ''))
                        spawn('autolabel%s' % tag, ['auto_label.py', day, str(MINUTES), TRAIN_FROM],
                              env={'RA_RANGE': rng, 'RA_WORKER': tag})
                        last_spawn[tag] = time.time()
                        time.sleep(20)
            else:
                stop_teachers()
                for l in running('train_student_seg.py'):
                    kill(l.split('|')[0].strip())
                    log('shop hours: student training stopped')

            if time.time() - last_disk > 1800:
                from visit_media import prune_media
                removed = prune_media(ROOT, datetime.now())
                if removed:
                    log('expired visit media: %d files older than 30 days' % removed)
                prune_raw(); last_disk = time.time()
        except Exception:
            import traceback
            log('keeper error\n' + traceback.format_exc())
        time.sleep(60)


if __name__ == '__main__':
    main()
