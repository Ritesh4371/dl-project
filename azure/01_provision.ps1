# Provision an Azure GPU VM for running the experiment jobs.
# Prereqs: Azure CLI installed and `az login` done.
# Usage:  .\azure\01_provision.ps1
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot '_lib.ps1')

Assert-AzCli
$cfg = Import-AzureConfig

Write-Host "Resource group : $($cfg.RESOURCE_GROUP)"
Write-Host "Location       : $($cfg.LOCATION)"
Write-Host "VM name        : $($cfg.VM_NAME)"
Write-Host "VM size        : $($cfg.VM_SIZE)  (spot=$($cfg.USE_SPOT))"
Write-Host ""

Write-Host "Creating resource group..."
az group create --name $cfg.RESOURCE_GROUP --location $cfg.LOCATION | Out-Null

$createArgs = @(
    'vm', 'create',
    '--resource-group', $cfg.RESOURCE_GROUP,
    '--name', $cfg.VM_NAME,
    '--image', $cfg.VM_IMAGE,
    '--size', $cfg.VM_SIZE,
    '--admin-username', $cfg.ADMIN_USER,
    '--generate-ssh-keys',
    '--public-ip-sku', 'Standard'
)
if ($cfg.USE_SPOT -eq 'true') {
    $createArgs += @('--priority', 'Spot', '--eviction-policy', 'Deallocate', '--max-price', '-1')
}

Write-Host "Creating VM (this can take a few minutes)..."
az @createArgs | Out-Null

Write-Host "Opening SSH port 22..."
az vm open-port --resource-group $cfg.RESOURCE_GROUP --name $cfg.VM_NAME --port 22 | Out-Null

Write-Host "Installing NVIDIA GPU driver extension (a few more minutes)..."
az vm extension set `
    --resource-group $cfg.RESOURCE_GROUP `
    --vm-name $cfg.VM_NAME `
    --name NvidiaGpuDriverLinux `
    --publisher Microsoft.HpcCompute `
    --version 1.6 | Out-Null

$ip = Get-VmPublicIp -Cfg $cfg
Write-Host ""
Write-Host "VM ready. Public IP: $ip"
Write-Host "SSH:  ssh $($cfg.ADMIN_USER)@$ip"
Write-Host ""
Write-Host "Next: .\azure\sync_up.ps1   then   .\azure\run_remote_jobs.ps1"
