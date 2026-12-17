param(
    [Parameter(Mandatory=$true)]
    [ValidateSet('mined','propagated','merged')]
    [string]$Dataset
)
$ErrorActionPreference = 'Stop'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTHONUTF8 = '1'
$env:OMP_NUM_THREADS = '2'
$folder = $PSScriptRoot
$root = (Resolve-Path -LiteralPath "$folder\..\..").Path
$python = "$root\.venv\Scripts\python.exe"
$entry = 'launch_host.py'
$free = [int](nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)
Write-Output "Free GPU memory $free MiB"
if ($free -lt 2590) { throw 'Too little memory for concurrent Wang training' }
$task = $Dataset + '_' + (Get-Date -Format 'yyyyMMdd_HHmmss')
$proc = Start-Process -WindowStyle Hidden -FilePath $python -WorkingDirectory $folder -PassThru `
    -ArgumentList @('-B','-u',$entry,$Dataset) -RedirectStandardOutput "$folder\$task.log" `
    -RedirectStandardError "$folder\$task.err"
"$($proc.Id) $task" | Add-Content -LiteralPath "$folder\launched.txt"
Write-Output "PID $($proc.Id) OUT $task"
