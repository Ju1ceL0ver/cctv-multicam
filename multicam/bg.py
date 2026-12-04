"""Start, find and stop long jobs that outlive whoever started them.

On Windows (the shop machine) the tunnel drops a call after 100 s and a kernel restart takes its children with it,
so every pass longer than a minute goes through here: Start-Process hands the job to the system, and we do not wait
for powershell to answer. Elsewhere (Linux, the Docker image) the job is a new session. Output lands in
data/logs/NAME.log."""
import os, signal, subprocess, sys, time

ROOT = os.path.dirname(os.path.abspath(__file__))
LOGS = os.path.join(ROOT, 'data', 'logs')
WINDOWS = os.name == 'nt'


def _q(s):
    return "'" + str(s).replace("'", "''") + "'"


def _python():
    """python.exe even when called from the review site, which runs under pythonw: a job started
    with pythonw has no console streams, and its log would stay empty."""
    exe = sys.executable
    if os.path.basename(exe).lower() == 'pythonw.exe':
        sibling = os.path.join(os.path.dirname(exe), 'python.exe')
        if os.path.exists(sibling):
            return sibling
    return exe


def winflags(flags):
    """creationflags for Popen: Windows takes them, everything else must get 0."""
    return flags if WINDOWS else 0


def detached():
    """Popen keywords for a child that lives on after its parent (low priority on Windows)."""
    if WINDOWS:
        return {'creationflags': 0x00000008 | 0x00000200 | 0x00004000}
    return {'start_new_session': True}


def spawn(name, args, env=None, cwd=ROOT, wait=6):
    os.makedirs(LOGS, exist_ok=True)
    log = os.path.join(LOGS, name + '.log')
    err = log + '.err'
    for f in (log, err):
        open(f, 'w').close()
    if not WINDOWS:
        subprocess.Popen([_python()] + [str(a) for a in args], cwd=cwd, env={**os.environ, **(env or {})},
                         stdin=subprocess.DEVNULL, stdout=open(log, 'a'), stderr=open(err, 'a'),
                         close_fds=True, start_new_session=True)
        time.sleep(wait)
        return log
    pre = ''.join('$env:%s=%s; ' % (k, _q(v)) for k, v in (env or {}).items())
    cmd = (pre + 'Start-Process -FilePath %s -ArgumentList %s -WorkingDirectory %s '
           '-RedirectStandardOutput %s -RedirectStandardError %s -WindowStyle Hidden'
           % (_q(_python()), ','.join(_q(a) for a in args), _q(cwd), _q(log), _q(err)))
    subprocess.Popen(['powershell', '-NoProfile', '-Command', cmd], cwd=cwd, close_fds=True,
                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(wait)
    return log


def running(pattern, names=('python',)):
    """'pid|command line' of live processes whose name contains one of names and whose command line contains
    pattern, so nothing starts twice."""
    if WINDOWS and names == ('python',):
        out = subprocess.run(['powershell', '-NoProfile', '-Command',
                              "Get-CimInstance Win32_Process -Filter \"name like '%python%'\" | "
                              "%{ '{0}|{1}' -f $_.ProcessId, ($_.CommandLine -replace '\\s+',' ') }"],
                             capture_output=True, text=True).stdout
        return [l.strip() for l in out.split('\n') if pattern in l]
    import psutil
    found = []
    for p in psutil.process_iter(['pid', 'name', 'cmdline']):
        try:
            name = (p.info['name'] or '').lower()
            cmd = ' '.join(p.info['cmdline'] or [])
        except psutil.Error:
            continue
        if any(n in name or n in cmd.split(' ')[0].lower() for n in names) and pattern in cmd:
            found.append('%d|%s' % (p.info['pid'], cmd))
    return found


def pid_alive(pid):
    if WINDOWS:
        out = subprocess.run(['powershell', '-NoProfile', '-Command',
                              'Get-Process -Id %d -ErrorAction SilentlyContinue | %%{ $_.Id }' % pid],
                             capture_output=True, text=True).stdout
        return str(pid) in out
    import psutil
    return psutil.pid_exists(pid)


def kill(pid, tree=True):
    """Force-stop one process (and its children). Only ever called with a pid that was checked first."""
    pid = int(pid)
    if WINDOWS:
        return subprocess.run(['taskkill', '/PID', str(pid), '/F'] + (['/T'] if tree else []),
                              capture_output=True, text=True).returncode == 0
    import psutil
    try:
        p = psutil.Process(pid)
        victims = (p.children(recursive=True) if tree else []) + [p]
    except psutil.Error:
        return False
    for v in victims:
        try:
            v.send_signal(signal.SIGKILL)
        except psutil.Error:
            pass
    return True


if __name__ == '__main__':
    print('started ->', spawn(sys.argv[1], sys.argv[2:]))
