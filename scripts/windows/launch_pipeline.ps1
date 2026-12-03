param([switch]$Run)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$python = (Resolve-Path -LiteralPath (Join-Path $root 'output/part3/venv/Scripts/python.exe')).Path
$output = Join-Path $root 'output/pipeline'
$state = Join-Path $output 'state.json'
$config = Join-Path $root 'configs/pipeline_config.yaml'
$log = Join-Path $output 'orchestrator.log'

if ($Run) {
    if ((Test-Path -LiteralPath $state) -and (Get-Content -Raw -LiteralPath $state | ConvertFrom-Json).stage -eq 'COMPLETE') {
        return
    }
    Set-Location -LiteralPath $root
    & $python -u -m src.insertion_learning.run_pipeline --config $config --log $log
    exit $LASTEXITCODE
}

$taskName = 'ViperX-SmolVLA-Parts-3-4-6'
$user = [System.Security.Principal.WindowsIdentity]::GetCurrent().Name
$actionOptions = @{
    Execute = (Get-Command powershell.exe).Source
    WorkingDirectory = $root
    Argument = '-NoProfile -NonInteractive -ExecutionPolicy RemoteSigned -WindowStyle Hidden -File "{0}" -Run' -f $PSCommandPath
}
$action = New-ScheduledTaskAction @actionOptions
$triggerOptions = @{
    Once = $true
    At = (Get-Date).AddMinutes(5)
    RepetitionInterval = New-TimeSpan -Minutes 5
    RepetitionDuration = New-TimeSpan -Days 4
}
$trigger = New-ScheduledTaskTrigger @triggerOptions
$principal = New-ScheduledTaskPrincipal -UserId $user -LogonType Interactive -RunLevel Limited
$settingsOptions = @{
    MultipleInstances = 'IgnoreNew'
    StartWhenAvailable = $true
    AllowStartIfOnBatteries = $true
    DontStopIfGoingOnBatteries = $true
    ExecutionTimeLimit = New-TimeSpan -Days 4
}
$settings = New-ScheduledTaskSettingsSet @settingsOptions
Register-ScheduledTask -TaskName $taskName -Action $action -Trigger $trigger -Principal $principal -Settings $settings -Force | Out-Null
Start-ScheduledTask -TaskName $taskName
Get-ScheduledTask -TaskName $taskName | Select-Object TaskName, State
