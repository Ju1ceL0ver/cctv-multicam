<#
.SYNOPSIS
  Is it running, and is it healthy?
#>
param(
    [string]$TaskName = "RetailAnalytics",
    [string]$Repo     = "C:\Users\ArykovAA\cctv_ai\retail_analytics"
)

$task = Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
if ($task) {
    $info = Get-ScheduledTaskInfo -TaskName $TaskName
    Write-Host "task     : $($task.State)  last run $($info.LastRunTime)  result $($info.LastTaskResult)"
} else {
    Write-Host "task     : NOT INSTALLED" -ForegroundColor Yellow
}

$processes = Get-CimInstance Win32_Process -Filter "Name = 'python.exe'" |
    Where-Object { $_.CommandLine -like "*run_live.py*" }
Write-Host "processes: $($processes.Count) running $(if ($processes) { '(pid ' + ($processes.ProcessId -join ', ') + ')' })"

$beat = Join-Path $Repo "runs\live\heartbeat.json"
if (Test-Path $beat) {
    $age = [int]((Get-Date) - (Get-Item $beat).LastWriteTime).TotalSeconds
    $data = Get-Content $beat -Raw | ConvertFrom-Json
    if ($data.status -eq "waiting_for_hours") {
        # Outside the configured operating hours: expected and healthy, not a
        # hang, so this does NOT go through the running-process staleness check
        # below -- a 12-hour-old "waiting" heartbeat overnight is correct.
        Write-Host "heartbeat: waiting for operating hours ($($data.operating_hours))" -ForegroundColor Cyan
        Write-Host "           next start: $($data.next_start_at)"
    } else {
        $colour = if ($age -lt 120) { "Green" } else { "Red" }
        Write-Host "heartbeat: $($data.status), updated ${age}s ago" -ForegroundColor $colour
        Write-Host "           uptime $([int]($data.uptime_seconds/3600))h  ai $($data.ai_fps) fps  " `
                   "events $($data.events)  inside $($data.customers_inside)  " `
                   "reconnects $($data.camera_reconnects)"
        if ($data.last_event_at) { Write-Host "           last event $($data.last_event_at)" }
        if ($age -ge 120) { Write-Host "           STALE - the process may be hung" -ForegroundColor Red }
    }
} else {
    Write-Host "heartbeat: missing ($beat)" -ForegroundColor Yellow
}

$spool = Join-Path $Repo "runs\live\crm_spool"
if (Test-Path $spool) {
    $pending = (Get-ChildItem $spool -Filter *.jsonl -ErrorAction SilentlyContinue |
                Get-Content -ErrorAction SilentlyContinue | Measure-Object -Line).Lines
    $colour = if ($pending) { "Yellow" } else { "Green" }
    Write-Host "crm spool: $pending card(s) undelivered" -ForegroundColor $colour
}
