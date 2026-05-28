param(
    [int]$EvalPid = 33136
)

$ErrorActionPreference = "Stop"

$Python = "D:\anaconda3\python.exe"
$RunName = "lora_stage1_mix_rank64_balanced2500_24000steps"
$EvalRunName = "lora_stage1_mix_rank64_balanced2500_24000steps_fullval"
$Config = "configs/stage2/pretrain/lora_stage1_mix_rank64_balanced2500_24000steps.yaml"
$OutputDir = "output/stage2/pretrain/lora_rank_sweep/stage1_mix_balanced2500_rank64_24000steps"
$MetadataFull = "data_store/stage1/processed/stage1_building_mix/metadata.jsonl"
$CurveDir = "results/training_curves/$RunName"
$AssetDir = "docs/assets/stage1_lora_rank64_val1000_fullmetrics"
$ReportPath = "docs/experiments/lora_stage1_mix_rank64_val1000_fullmetrics.md"
$LogsDir = "logs/overnight"
$Log = "$LogsDir/${RunName}_finalize_report.log"

New-Item -ItemType Directory -Force -Path $LogsDir, $AssetDir | Out-Null

function Log-Line {
    param([string]$Text)
    "[$(Get-Date -Format s)] $Text" | Tee-Object -FilePath $Log -Append
}

Log-Line "START finalize watcher for $RunName"

$proc = Get-Process -Id $EvalPid -ErrorAction SilentlyContinue
if ($proc) {
    Log-Line "WAIT eval pid=$EvalPid"
    Wait-Process -Id $EvalPid
    Log-Line "DONE waiting eval pid=$EvalPid"
} else {
    Log-Line "eval pid=$EvalPid not running; continue with resumable eval"
}

Log-Line "ENSURE val1000 full metrics and convergence assets"
& $Python -u scripts/eval_lora_checkpoints_resumable.py `
    --run_name $EvalRunName `
    --run_root $OutputDir `
    --metadata_path $MetadataFull `
    --plot_dir $AssetDir `
    --max_samples 1000 `
    --include_final `
    --compute_lpips `
    --compute_fid_kid `
    --compute_cmmd `
    1>> "$LogsDir/${RunName}_val1000_fullmetrics.log" `
    2>> "$LogsDir/${RunName}_val1000_fullmetrics.err.log"
if ($LASTEXITCODE -ne 0) {
    Log-Line "FAILED resumable eval exit=$LASTEXITCODE"
    throw "resumable eval failed with exit code $LASTEXITCODE"
}

Log-Line "PLOT tensorboard scalars"
& $Python scripts/plot_tensorboard_scalars.py --log_dir "$OutputDir/logs" --tag loss --output_dir $CurveDir --name loss --smooth 50 | Tee-Object -FilePath $Log -Append
& $Python scripts/plot_tensorboard_scalars.py --log_dir "$OutputDir/logs" --tag lr --output_dir $CurveDir --name lr --smooth 1 | Tee-Object -FilePath $Log -Append

Log-Line "WRITE markdown report"
& $Python scripts/finalize_stage1_lora_val1000_report.py `
    --run_name $RunName `
    --config $Config `
    --output_dir $OutputDir `
    --curve_dir $CurveDir `
    --asset_dir $AssetDir `
    --eval_prefix $EvalRunName `
    --report_path $ReportPath | Tee-Object -FilePath $Log -Append
if ($LASTEXITCODE -ne 0) {
    Log-Line "FAILED report exit=$LASTEXITCODE"
    throw "report failed with exit code $LASTEXITCODE"
}

Log-Line "DONE report=$ReportPath"
