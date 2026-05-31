# Real-time Progress Monitor for Experiments
# Run this in PowerShell to watch experiments as they complete

function Show-Progress {
    param([switch]$Continuous)

    $logsDir = "E:\New folder (2)\dl_sem6_project\logs"

    do {
        Clear-Host
        Write-Host "═══════════════════════════════════════════════════════" -ForegroundColor Cyan
        Write-Host "  12 REAL DATA EXPERIMENTS - PROGRESS MONITOR" -ForegroundColor Cyan
        Write-Host "═══════════════════════════════════════════════════════" -ForegroundColor Cyan
        Write-Host ""

        $experiments = @(
            "exp1_baseline",
            "exp2_add_dropout",
            "exp3_batch_norm",
            "exp4_batch_norm_dropout",
            "exp5_l2_regularization",
            "exp6_larger_network",
            "exp7_smaller_network",
            "exp8_separable_conv",
            "exp9_large_batch_size",
            "exp10_small_batch_size",
            "exp11_lightweight",
            "exp12_ultra_lightweight"
        )

        $completed = 0
        $results = @()

        foreach ($exp in $experiments) {
            $metricsFile = Join-Path $logsDir $exp "metrics.json"

            if (Test-Path $metricsFile) {
                $json = Get-Content $metricsFile -Raw | ConvertFrom-Json -ErrorAction SilentlyContinue
                if ($json) {
                    $completed++
                    $epochs = $json.metrics.Count
                    $lastMetric = $json.metrics[-1]
                    $valLoss = [Math]::Round($lastMetric.val_loss, 4)
                    $trainLoss = [Math]::Round($lastMetric.train_loss, 4)
                    $trainAcc = if ($lastMetric.train_acc) { [Math]::Round($lastMetric.train_acc, 1) } else { "N/A" }
                    $valAcc = if ($lastMetric.val_acc) { [Math]::Round($lastMetric.val_acc, 1) } else { "N/A" }

                    $results += @{
                        Name = $exp
                        Epochs = $epochs
                        TrainLoss = $trainLoss
                        ValLoss = $valLoss
                        TrainAcc = $trainAcc
                        ValAcc = $valAcc
                    }
                }
            }
        }

        Write-Host "Status: $completed/12 Experiments Completed" -ForegroundColor Green
        Write-Host ""
        Write-Host "RESULTS (sorted by validation loss):" -ForegroundColor Yellow
        Write-Host "─────────────────────────────────────────────────────────────────────────────" -ForegroundColor Yellow
        Write-Host "{0,-35} {1,-8} {2,-12} {3,-12} {4,-10}" -f "Experiment", "Epochs", "Train Loss", "Val Loss", "Val Acc"
        Write-Host "─────────────────────────────────────────────────────────────────────────────" -ForegroundColor Yellow

        $sorted = $results | Sort-Object { [double]$_.ValLoss }
        foreach ($i = 0; $i -lt $sorted.Count; $i++) {
            $r = $sorted[$i]
            $marker = if ($i -eq 0) { " *** BEST" } else { "" }
            Write-Host "{0,-35} {1,-8} {2,-12} {3,-12} {4,-10}{5}" -f `
                $r.Name, $r.Epochs, $r.TrainLoss, $r.ValLoss, $r.ValAcc, $marker
        }

        Write-Host ""
        Write-Host "Last Updated: $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')" -ForegroundColor Gray

        if ($Continuous) {
            Write-Host "`nRefreshing in 10 seconds... (Press Ctrl+C to stop)" -ForegroundColor Gray
            Start-Sleep -Seconds 10
        }
    } while ($Continuous)
}

# Run continuous monitoring
Show-Progress -Continuous
