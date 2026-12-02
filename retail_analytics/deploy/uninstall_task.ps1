<#
.SYNOPSIS
  Stop and remove the RetailAnalytics scheduled task.
  Run from an Administrator PowerShell.
#>
param([string]$TaskName = "RetailAnalytics")

$ErrorActionPreference = "Stop"

if (-not (Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue)) {
    Write-Host "No such task: $TaskName"
    exit 0
}

Stop-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false

# The supervisor batch relaunches python, so kill any survivor explicitly.
Get-CimInstance Win32_Process -Filter "Name = 'python.exe'" |
    Where-Object { $_.CommandLine -like "*run_live.py*" } |
    ForEach-Object {
        Write-Host "stopping pid $($_.ProcessId)"
        Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue
    }

Write-Host "Removed: $TaskName" -ForegroundColor Green
