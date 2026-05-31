# Delete the resource group to STOP ALL BILLING for the VM and its disks/IP.
# Usage:  .\azure\teardown.ps1
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot '_lib.ps1')

$cfg = Import-AzureConfig

Write-Host "This will DELETE resource group '$($cfg.RESOURCE_GROUP)' and everything in it."
$confirm = Read-Host "Type the resource group name to confirm"
if ($confirm -ne $cfg.RESOURCE_GROUP) {
    Write-Host "Mismatch. Aborted; nothing deleted."
    exit 1
}

Write-Host "Deleting resource group (runs in background)..."
az group delete --name $cfg.RESOURCE_GROUP --yes --no-wait
Write-Host "Delete initiated. Billing stops once resources are removed."
