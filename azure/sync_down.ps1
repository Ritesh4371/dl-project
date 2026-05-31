# Pull results (logs, models, reports, outputs, job logs) back from the VM.
# Usage:  .\azure\sync_down.ps1
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot '_lib.ps1')

$cfg = Import-AzureConfig
$ip = Get-VmPublicIp -Cfg $cfg
if (-not $ip) { throw "Could not get VM public IP. Is the VM running?" }

$repoLocal = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$user = $cfg.ADMIN_USER
$remoteDir = $cfg.REMOTE_DIR

$pull = @('logs', 'models', 'reports', 'outputs', 'azure/job_logs')

$rsync = Get-Command rsync -ErrorAction SilentlyContinue
foreach ($folder in $pull) {
    $remotePath = "${user}@${ip}:$remoteDir/$folder/"
    $localPath = Join-Path $repoLocal ($folder -replace '/', '\')
    New-Item -ItemType Directory -Force $localPath | Out-Null
    Write-Host "Pulling $folder ..."
    if ($rsync) {
        $localFwd = ($localPath -replace '\\', '/') + '/'
        rsync -az $remotePath $localFwd
    } else {
        scp -r "${user}@${ip}:$remoteDir/$folder/*" $localPath 2>$null
    }
}

Write-Host ""
Write-Host "Results pulled into $repoLocal"
Write-Host "Local inference:  python inference.py --list-models"
