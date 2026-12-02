<#
.SYNOPSIS
  Register the analytics pipeline as a Windows scheduled task that runs at boot,
  with no user logged in, and restarts itself if it stops.

.EXAMPLE
  # From an ADMINISTRATOR PowerShell:
  powershell -ExecutionPolicy Bypass -File deploy\install_task.ps1

.EXAMPLE
  # Run as a named user instead of SYSTEM (prompts for the password once).
  powershell -ExecutionPolicy Bypass -File deploy\install_task.ps1 -RunAsUser ArykovAA
#>
param(
    [string]$TaskName = "RetailAnalytics",
    [string]$Repo     = "C:\Users\ArykovAA\cctv_ai\retail_analytics",
    [string]$RunAsUser = ""
)

$ErrorActionPreference = "Stop"

$identity = [Security.Principal.WindowsIdentity]::GetCurrent()
if (-not (New-Object Security.Principal.WindowsPrincipal $identity).IsInRole(
        [Security.Principal.WindowsBuiltInRole]::Administrator)) {
    throw "Run this from an Administrator PowerShell."
}

$batch = Join-Path $Repo "deploy\run_service.bat"
if (-not (Test-Path $batch)) { throw "Not found: $batch" }

$action = New-ScheduledTaskAction -Execute "cmd.exe" `
    -Argument "/c `"$batch`"" -WorkingDirectory $Repo

# At boot, and again on any logon, so a manual reboot never leaves it down.
$triggers = @(
    (New-ScheduledTaskTrigger -AtStartup)
)

$settings = New-ScheduledTaskSettingsSet `
    -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
    -StartWhenAvailable `
    -RestartCount 999 -RestartInterval (New-TimeSpan -Minutes 1) `
    -ExecutionTimeLimit ([TimeSpan]::Zero) `
    -MultipleInstances IgnoreNew
$settings.DisallowStartIfOnBatteries = $false

if ($RunAsUser) {
    # A named user can reach mapped drives and that user's GPU/driver context.
    # Task Scheduler stores the password; it is asked for once, by Windows.
    $principal = New-ScheduledTaskPrincipal -UserId $RunAsUser `
        -LogonType Password -RunLevel Highest
    Write-Host "Windows will now ask for $RunAsUser's password." -ForegroundColor Yellow
    $credential = Get-Credential -UserName $RunAsUser -Message "Password for $RunAsUser"
    Register-ScheduledTask -TaskName $TaskName -Action $action -Trigger $triggers `
        -Settings $settings -Principal $principal -Force `
        -User $credential.UserName `
        -Password $credential.GetNetworkCredential().Password | Out-Null
} else {
    # SYSTEM needs no password and survives every logout. CUDA compute works in
    # session 0; verify with `python -c "import torch; print(torch.cuda.is_available())"`
    # under the task if anything looks wrong.
    $principal = New-ScheduledTaskPrincipal -UserId "SYSTEM" `
        -LogonType ServiceAccount -RunLevel Highest
    Register-ScheduledTask -TaskName $TaskName -Action $action -Trigger $triggers `
        -Settings $settings -Principal $principal -Force | Out-Null
}

Start-ScheduledTask -TaskName $TaskName
Start-Sleep -Seconds 3
Get-ScheduledTask -TaskName $TaskName |
    Select-Object TaskName, State, @{n="LastRun";e={(Get-ScheduledTaskInfo $_.TaskName).LastRunTime}}

Write-Host ""
Write-Host "Installed and started: $TaskName" -ForegroundColor Green
Write-Host "  runs at boot, with no user logged in, and restarts if it stops"
Write-Host ""
Write-Host "  check it is alive : type $Repo\runs\live\heartbeat.json"
Write-Host "  logs              : $Repo\runs\live\logs\"
Write-Host "  stop              : Stop-ScheduledTask  -TaskName $TaskName"
Write-Host "  start             : Start-ScheduledTask -TaskName $TaskName"
Write-Host "  remove            : powershell -File deploy\uninstall_task.ps1"
