# Shared helpers for the Azure PowerShell scripts. Dot-sourced by the others.

function Import-AzureConfig {
    $configPath = Join-Path $PSScriptRoot 'config.env'
    if (-not (Test-Path $configPath)) {
        throw "config.env not found at $configPath"
    }
    $cfg = @{}
    foreach ($line in Get-Content $configPath) {
        $trimmed = $line.Trim()
        if ($trimmed -eq '' -or $trimmed.StartsWith('#')) { continue }
        $idx = $trimmed.IndexOf('=')
        if ($idx -lt 1) { continue }
        $key = $trimmed.Substring(0, $idx).Trim()
        $val = $trimmed.Substring($idx + 1).Trim()
        $cfg[$key] = $val
    }
    return $cfg
}

function Assert-AzCli {
    $az = Get-Command az -ErrorAction SilentlyContinue
    if (-not $az) {
        throw "Azure CLI ('az') not found. Install: https://aka.ms/installazurecli, then run 'az login'."
    }
}

function Get-VmPublicIp {
    param([hashtable]$Cfg)
    $ip = az vm show -d -g $Cfg.RESOURCE_GROUP -n $Cfg.VM_NAME --query publicIps -o tsv 2>$null
    return $ip
}
