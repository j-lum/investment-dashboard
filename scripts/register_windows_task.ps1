# register_windows_task.ps1 - Registers a daily Windows Scheduled Task for 2-State Weekly DEF Rotation
param(
    [string]$TaskName = "AntigravityWeeklyRotationSentinel",
    [string]$TriggerTime = "06:00"  # 6:00 AM SGT (covers US market close at 4:00 PM ET)
)

$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$ProjectRoot = Split-Path -Parent $ScriptDir
$PythonExe = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
$SentinelScript = Join-Path $ProjectRoot "src\check_weekly_signal.py"

if (-not (Test-Path $PythonExe)) {
    Write-Error "Python executable not found at $PythonExe"
}

$Action = New-ScheduledTaskAction -Execute $PythonExe -Argument "$SentinelScript --save-status" -WorkingDirectory $ProjectRoot
# Trigger: Tuesday to Saturday at TriggerTime (after Mon-Fri US market sessions)
$Trigger = New-ScheduledTaskTrigger -Daily -At $TriggerTime
$Settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -StartWhenAvailable

Register-ScheduledTask -TaskName $TaskName -Action $Action -Trigger $Trigger -Settings $Settings -Description "Runs 2-State Weekly DEF Rotation strategy check after US market close" -Force

Write-Host "Scheduled task '$TaskName' registered successfully." -ForegroundColor Green
Write-Host "Runs daily at $TriggerTime to evaluate latest session closes."
