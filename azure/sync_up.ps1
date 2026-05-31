# Copy the repo up to the Azure VM (code only; data/logs/models are regenerated there).
# Usage:  .\azure\sync_up.ps1
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot '_lib.ps1')

$cfg = Import-AzureConfig
$ip = Get-VmPublicIp -Cfg $cfg
if (-not $ip) { throw "Could not get VM public IP. Is the VM provisioned? Run 01_provision.ps1." }

$repoLocal = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$remote = "$($cfg.ADMIN_USER)@${ip}:$($cfg.REMOTE_DIR)"
$exclude = @('data', 'logs', 'models', 'outputs', '__pycache__', '.ipynb_checkpoints', '.venv', '.git', 'job_logs')

Write-Host "Syncing $repoLocal  ->  $remote"

$rsync = Get-Command rsync -ErrorAction SilentlyContinue
if ($rsync) {
    $args = @('-az', '--delete')
    foreach ($e in $exclude) { $args += @('--exclude', $e) }
    # rsync needs a trailing slash and forward slashes
    $src = ($repoLocal -replace '\\', '/') + '/'
    $args += @($src, $remote)
    rsync @args
} else {
    Write-Host "rsync not found; falling back to scp (slower, no delete/exclude)."
    # Ensure remote dir exists
    ssh "$($cfg.ADMIN_USER)@$ip" "mkdir -p $($cfg.REMOTE_DIR)"
    # scp the key items
    $items = @('src', 'notebooks', 'azure', 'run_experiment.py', 'run_real_experiments.py',
               'sequential_experiments.py', 'run_all_experiments.py', 'inference.py', 'requirements.txt')
    foreach ($item in $items) {
        $p = Join-Path $repoLocal $item
        if (Test-Path $p) {
            scp -r $p "$remote/"
        }
    }
}

Write-Host "Done. Next on the VM:  bash azure/02_setup_vm.sh"
