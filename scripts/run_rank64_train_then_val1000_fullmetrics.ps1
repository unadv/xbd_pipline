$ErrorActionPreference = "Stop"

$Python = "D:\anaconda3\python.exe"
$RunName = "lora_stage1_mix_rank64_balanced2500_24000steps"
$EvalRunName = "lora_stage1_mix_rank64_balanced2500_24000steps_fullval"
$Config = "configs/stage2/pretrain/lora_stage1_mix_rank64_balanced2500_24000steps.yaml"
$OutputDir = "output/stage2/pretrain/lora_rank_sweep/stage1_mix_balanced2500_rank64_24000steps"
$MetadataFull = "data_store/stage1/processed/stage1_building_mix/metadata.jsonl"
$CurveDir = "results/training_curves/$RunName"
$AssetDir = "docs/assets/stage1_lora_rank64_val1000_fullmetrics"
$LogsDir = "logs/overnight"
$MainLog = "$LogsDir/${RunName}_val1000_pipeline.log"
$TrainLog = "$LogsDir/${RunName}_train.log"
$PlotLog = "$LogsDir/${RunName}_plot.log"
$EvalLog = "$LogsDir/${RunName}_val1000_fullmetrics.log"
$EvalErrLog = "$LogsDir/${RunName}_val1000_fullmetrics.err.log"

New-Item -ItemType Directory -Force -Path $LogsDir, $CurveDir, $AssetDir | Out-Null

function Write-MainLog {
    param([string]$Text)
    "[$(Get-Date -Format s)] $Text" | Tee-Object -FilePath $MainLog -Append
}

function Run-Logged {
    param(
        [string]$Phase,
        [string]$LogFile,
        [scriptblock]$Block
    )
    Write-MainLog "START $Phase"
    "[$(Get-Date -Format s)] START $Phase" | Tee-Object -FilePath $LogFile -Append
    & $Block 2>&1 | Tee-Object -FilePath $LogFile -Append
    if ($LASTEXITCODE -ne 0) {
        Write-MainLog "FAILED $Phase exit=$LASTEXITCODE"
        "[$(Get-Date -Format s)] FAILED $Phase exit=$LASTEXITCODE" | Tee-Object -FilePath $LogFile -Append
        throw "$Phase failed with exit code $LASTEXITCODE"
    }
    Write-MainLog "DONE $Phase"
    "[$(Get-Date -Format s)] DONE $Phase" | Tee-Object -FilePath $LogFile -Append
}

if (Test-Path "$OutputDir/final/pytorch_lora_weights.safetensors") {
    throw "Final LoRA already exists at $OutputDir/final/pytorch_lora_weights.safetensors. Move it before rerunning."
}

Write-MainLog "PIPELINE $RunName"
Write-MainLog "config=$Config"
Write-MainLog "output=$OutputDir"
Write-MainLog "eval_metadata=$MetadataFull"

Run-Logged "train rank64" $TrainLog {
    & $Python -u scripts/run_stage2_train_from_config.py --config $Config
}

Run-Logged "plot tensorboard scalars" $PlotLog {
    & $Python scripts/plot_tensorboard_scalars.py --log_dir "$OutputDir/logs" --tag loss --output_dir $CurveDir --name loss --smooth 50
    & $Python scripts/plot_tensorboard_scalars.py --log_dir "$OutputDir/logs" --tag lr --output_dir $CurveDir --name lr --smooth 1
}

Write-MainLog "START eval val1000 full metrics"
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
    1> $EvalLog 2> $EvalErrLog
if ($LASTEXITCODE -ne 0) {
    Write-MainLog "FAILED eval val1000 full metrics exit=$LASTEXITCODE"
    throw "eval val1000 full metrics failed with exit code $LASTEXITCODE"
}
Write-MainLog "DONE eval val1000 full metrics"

Write-MainLog "ALL DONE $RunName"
