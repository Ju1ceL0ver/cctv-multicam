# Running it permanently

The goal: the pipeline starts when the machine boots, keeps running when you log
out, keeps running when somebody else logs in, and restarts itself if it ever
stops. No console window has to stay open.

Two pieces do this:

* **`deploy/run_service.bat`** — a supervisor loop. It launches the pipeline and,
  whenever the pipeline exits for any reason, waits 15 seconds and launches it
  again. This is what actually keeps things alive.
* **A Windows scheduled task** — starts the supervisor at boot, under an account
  that does not need anyone logged in.

## Operating hours (optional)

To run only 10:00-21:00 and fully release the GPU the rest of the day:

```bat
set "ARGS=--crm --hours 10-21"
```

in `deploy\run_service.bat` (or `runtime.operating_hours_enabled: true` /
`operating_start_hour` / `operating_end_hour` in `configs\default.yaml` if you
are not using the supervisor script). Outside the window the process:

* never connects to the camera and never loads the detector/classifier, so it
  holds no meaningful GPU memory at all;
* checks the clock every frame while running, so it stops **the instant** the
  window closes rather than drifting past it under load;
* writes a distinct `heartbeat.json` (`status: "waiting_for_hours"`,
  `next_start_at: ...`) so `status.ps1` shows it as waiting, not stale;
* exits the process entirely once the window closes -- the supervisor relaunches
  it ~15s later, and that new process goes straight back into the same wait, so
  there is exactly one relaunch a day, not one every 15 seconds all night.

```bash
powershell -File deploy\status.ps1
```
```
heartbeat: waiting for operating hours (10:00-21:00)
           next start: 2026-08-29T10:00:00+07:00
```

A `--source` replay ignores operating hours entirely -- they only gate the live
camera. `end == start` (e.g. `10-10`) means "always on"; an overnight window
like `22-6` also works.

## Install

1. Check the paths at the top of `deploy\run_service.bat`:

   ```bat
   set "REPO=C:\Users\ArykovAA\cctv_ai\retail_analytics"
   set "PYTHON=C:\Users\ArykovAA\AppData\Local\miniconda3\envs\cctv_base\python.exe"
   set "ARGS=--crm"
   ```

   `ARGS` is what the pipeline is run with. `--crm` sends cards; use
   `--test-mode` to run permanently in collect-only mode.

2. Make sure the token is in `.env` (**not** passed on the command line — the
   task's arguments are visible to anyone who can read the task):

   ```
   RA_CRM_TOKEN=...
   ```

   The pipeline loads `.env` itself, so it works the same under a service.

3. From an **Administrator** PowerShell:

   ```powershell
   cd C:\Users\ArykovAA\cctv_ai\retail_analytics
   powershell -ExecutionPolicy Bypass -File deploy\install_task.ps1
   ```

That registers `RetailAnalytics` to run at startup as `SYSTEM`, with no time
limit, restarting on failure, and starts it immediately.

## Check it

```powershell
powershell -File deploy\status.ps1
```

```
task     : Running  last run 28.08.2026 08:12:03  result 267009
processes: 1 running (pid 24188)
heartbeat: running, updated 12s ago
           uptime 6h  ai 24.8 fps  events 143  inside 2  reconnects 1
           last event 2026-08-28T14:07:51+07:00
crm spool: 0 card(s) undelivered
```

The heartbeat is `runs\live\heartbeat.json`, rewritten every 30 seconds. **If it
is more than a couple of minutes old, the process is hung** even though it still
appears in the task list — that distinction is the whole reason the file exists.

## Control it

```powershell
Stop-ScheduledTask  -TaskName RetailAnalytics    # stop (the supervisor stops too)
Start-ScheduledTask -TaskName RetailAnalytics    # start
powershell -File deploy\uninstall_task.ps1       # remove entirely
```

Logs:

| file | what |
|---|---|
| `runs\live\logs\live.log` | the pipeline's own log, rotating at 20 MB × 5 |
| `runs\live\logs\supervisor.log` | one line per start/exit — read this after an unexpected restart |
| `runs\live\logs\stdout.log` | anything the process printed outside the logger |

`stdout.log` is the only one **not** capped. If the pipeline ever starts printing
in a loop it will grow, so glance at it occasionally, or clear it when you
restart the service.

## SYSTEM vs a named user

The installer defaults to `SYSTEM`: no password to store, and it survives every
logout. CUDA compute works in session 0, so the GPU is fine there.

Run as a real user instead if you hit something SYSTEM cannot reach — a mapped
network drive, or a per-user driver/licence setting:

```powershell
powershell -ExecutionPolicy Bypass -File deploy\install_task.ps1 -RunAsUser ArykovAA
```

Windows asks for that account's password once and stores it. The task still runs
with nobody logged in. Note that the password has to be re-entered whenever it
changes, or the task silently stops starting — a downside `SYSTEM` does not have.

## First-run checklist

After installing, confirm all five, in this order:

1. `deploy\status.ps1` shows `task: Running` and a fresh heartbeat.
2. `heartbeat.json` has `ai_fps` above ~10 and `camera_reconnects` not climbing.
3. Walk through the door. `runs\live\entrance_events.csv` gains a row.
4. `runs\live\crm_outbox\index.html` shows that card with `sent`.
5. `runs\live\crm_spool\` is empty.

Then reboot the machine and check 1–2 again. That is the only real proof the
"starts without anyone logged in" part works.

## Disk

With `recording.mode: "off"` (the default), the only things that grow are:

| what | rate | bounded by |
|---|---|---|
| `crm_outbox/` | ~370 KB per card | `crm.outbox.max_days / max_cards / max_megabytes` |
| `snapshots/` | ~370 KB per crossing | **nothing — see below** |
| `entrance_events.csv/.jsonl` | ~600 B per event | nothing (small) |
| `logs/live.log` | — | 20 MB × 5 rotation |
| `logs/stdout.log` | — | nothing |

At 200 crossings a day that is roughly **150 MB/day**, most of it images —
and the outbox copies are hard links, so it is one copy of the bytes, not two.

`snapshots/` has no retention of its own yet, so once the outbox starts pruning
(after `max_days`), the snapshot files it was linked to stay behind. Until that
is fixed, either delete old `snapshots\<date>\` folders on the same schedule, or
set `crm.outbox.max_days: 0` and let the outbox keep everything. Tracked as
`TODO.md` 5.3.

Turn video back on only if somebody actually needs footage:

```yaml
recording:
  mode: "occupancy"      # ~3 GB per hour that customers are inside
```
