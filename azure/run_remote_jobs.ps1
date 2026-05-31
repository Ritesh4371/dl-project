# Kick off the job runner on the VM over SSH (from Windows).
# Usage:
#   .\azure\run_remote_jobs.ps1                       # run default JOBS
#   .\azure\run_remote_jobs.ps1 exp5_l2_regularization exp3_batch_norm
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot '_lib.ps1')

$cfg = Import-AzureConfig
$ip = Get-VmPublicIp -Cfg $cfg
if (-not $ip) { throw "Could not get VM public IP. Run 01_provision.ps1 first." }

$jobArgs = ($args -join ' ')
$remoteCmd = "cd $($cfg.REMOTE_DIR) && bash azure/03_run_jobs.sh $jobArgs"

Write-Host "Running on $($cfg.VM_NAME) ($ip):"
Write-Host "  $remoteCmd"
Write-Host ""

ssh "$($cfg.ADMIN_USER)@$ip" $remoteCmd

Write-Host ""
Write-Host "Jobs finished. Pull results with:  .\azure\sync_down.ps1"
