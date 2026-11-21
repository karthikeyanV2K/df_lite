# STRUCTURE-1 full control grid.
#
# Trains one model per split on that split's own training distribution, then
# scores it on the held-out test distribution. Three seeds each.
#
# Usage (from X:\Ai\df_lite):
#   powershell -ExecutionPolicy Bypass -File scripts\run_control.ps1
#   powershell -ExecutionPolicy Bypass -File scripts\run_control.ps1 -Seeds 1337 -Splits iid

param(
    [string]$Seeds = "1337,2024,7",
    [string]$Splits = "iid,digit,carry,length",
    [int]$Steps = 10000,
    [int]$BatchSize = 256,
    [int]$NLayer = 11,
    [int]$NHead = 8,
    [int]$NEmbd = 512
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

# `powershell -File` turns `a,b,c` into the string "a b c", so split on both.
$SeedList = @($Seeds -split "[,\s]+" | Where-Object { $_ -ne "" } | ForEach-Object { [int]$_ })
$SplitList = @($Splits -split "[,\s]+" | Where-Object { $_ -ne "" })
$Seeds = $SeedList
$Splits = $SplitList

$DataDirs = @{
    "iid"    = "data/structure1_iid"
    "digit"  = "data/structure1_digit"
    "carry"  = "data/structure1_carry"
    "length" = "data/structure1_length"
}

Write-Host "STRUCTURE-1 control grid"
Write-Host "  splits : $($Splits -join ', ')"
Write-Host "  seeds  : $($Seeds -join ', ')"
Write-Host "  model  : ${NLayer}L ${NEmbd}d ${NHead}h, $Steps steps, batch $BatchSize"
Write-Host ""

foreach ($split in $Splits) {
    $data = $DataDirs[$split]
    if (-not (Test-Path $data)) {
        Write-Host "SKIP $split (missing $data)"
        continue
    }
    foreach ($seed in $Seeds) {
        $out = "runs/control_${split}_s${seed}"
        if (Test-Path "$out/result.json") {
            Write-Host "SKIP $out (already done)"
            continue
        }
        Write-Host "=== $split seed=$seed -> $out ==="
        $sw = [System.Diagnostics.Stopwatch]::StartNew()

        python train/train.py --data $data --out $out `
            --n_layer $NLayer --n_head $NHead --n_embd $NEmbd --block_size 32 `
            --batch_size $BatchSize --steps $Steps --lr 1e-3 --warmup 200 `
            --eval_every 1000 --eval_limit 200 --log_every 500 --seed $seed `
            --device cuda

        if ($LASTEXITCODE -ne 0) {
            Write-Host "FAILED $split seed=$seed"
            continue
        }

        $sw.Stop()
        Write-Host ("done in {0:N1} min" -f $sw.Elapsed.TotalMinutes)
        Write-Host ""
    }
}

Write-Host "Grid finished. Results in runs/control_*"
