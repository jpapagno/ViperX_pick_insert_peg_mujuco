param(
    [ValidateSet('train', 'resume')]
    [string]$Mode = 'train',
    [string]$Python = 'output/part3/venv/Scripts/python.exe',
    [string]$Config = 'train_config.yaml'
)
$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
$pythonPath = (Resolve-Path -LiteralPath (Join-Path $root $Python)).Path
$configPath = (Resolve-Path -LiteralPath (Join-Path $root $Config)).Path
$log = Join-Path $root 'output/part3/training/supervisor.log'
$entry = Join-Path $root 'src/train.py'
$command = '"{0}" -u "{1}" {2} --config "{3}" --supervisor-log "{4}"' -f $pythonPath, $entry, $Mode, $configPath, $log
# WMI starts this from its service, outside the calling shell's process tree.
$startup = New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly -Property @{ShowWindow = [uint16]0}
$result = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{
    CommandLine = $command
    CurrentDirectory = $root
    ProcessStartupInformation = $startup
}
if ($result.ReturnValue -ne 0) {
    throw "Detached supervisor launch failed (Win32_Process.Create $($result.ReturnValue))"
}
[pscustomobject]@{ProcessId = $result.ProcessId; Command = $command}
