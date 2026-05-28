$ErrorActionPreference = "Stop"

$Python = "D:\anaconda3\python.exe"
$RunName = "lora_stage1_mix_rank64_balanced2500_24000steps"
$Config = "configs/stage2/pretrain/lora_stage1_mix_rank64_balanced2500_24000steps.yaml"
$OutputDir = "output/stage2/pretrain/lora_rank_sweep/stage1_mix_balanced2500_rank64_24000steps"
$CurveDir = "results/training_curves/$RunName"
$EvalDir = "results/evaluation/${RunName}_final_val300"
$AssetDir = "docs/assets/stage1_lora_rank64"
$VisualDir = "$AssetDir/visuals"
$ReportPath = "docs/experiments/${RunName}.md"
$LogsDir = "logs/overnight"
$MainLog = "$LogsDir/${RunName}_pipeline.log"
$TrainLog = "$LogsDir/${RunName}_train.log"
$PlotLog = "$LogsDir/${RunName}_plot.log"
$EvalLog = "$LogsDir/${RunName}_checkpoint_eval.log"
$WatchLog = "$LogsDir/${RunName}_watch_val300.log"
$WatchErrLog = "$LogsDir/${RunName}_watch_val300.err.log"
$ReportLog = "$LogsDir/${RunName}_report.log"

New-Item -ItemType Directory -Force -Path $LogsDir, $CurveDir, $AssetDir, $VisualDir | Out-Null

function Run-Logged {
    param(
        [string]$Phase,
        [string]$LogFile,
        [scriptblock]$Block
    )
    "[$(Get-Date -Format s)] START $Phase" | Tee-Object -FilePath $MainLog -Append | Tee-Object -FilePath $LogFile -Append
    & $Block 2>&1 | Tee-Object -FilePath $LogFile -Append
    if ($LASTEXITCODE -ne 0) {
        "[$(Get-Date -Format s)] FAILED $Phase exit=$LASTEXITCODE" | Tee-Object -FilePath $MainLog -Append | Tee-Object -FilePath $LogFile -Append
        throw "$Phase failed with exit code $LASTEXITCODE"
    }
    "[$(Get-Date -Format s)] DONE $Phase" | Tee-Object -FilePath $MainLog -Append | Tee-Object -FilePath $LogFile -Append
}

if (Test-Path "$OutputDir/final/pytorch_lora_weights.safetensors") {
    throw "Final LoRA already exists at $OutputDir/final/pytorch_lora_weights.safetensors. Move it before rerunning."
}

"[$(Get-Date -Format s)] START watcher val300" | Tee-Object -FilePath $MainLog -Append
$WatcherArgs = @(
    "scripts/watch_lora_checkpoint_eval.py",
    "--run_name", $RunName,
    "--run_root", $OutputDir,
    "--max_samples", "300",
    "--poll_seconds", "120",
    "--stop_step", "24000",
    "--include_final",
    "--compute_lpips",
    "--compute_fid_kid",
    "--compute_cmmd"
)
$Watcher = Start-Process -FilePath $Python -ArgumentList $WatcherArgs -WorkingDirectory (Get-Location) -WindowStyle Hidden -RedirectStandardOutput $WatchLog -RedirectStandardError $WatchErrLog -PassThru
"[$(Get-Date -Format s)] WATCHER PID=$($Watcher.Id)" | Tee-Object -FilePath $MainLog -Append

Run-Logged "train rank64" $TrainLog {
    & $Python scripts/run_stage2_train_from_config.py --config $Config
}

"[$(Get-Date -Format s)] WAIT watcher val300" | Tee-Object -FilePath $MainLog -Append
$Watcher.WaitForExit()
if ($Watcher.ExitCode -ne 0) {
    "[$(Get-Date -Format s)] FAILED watcher val300 exit=$($Watcher.ExitCode)" | Tee-Object -FilePath $MainLog -Append
    throw "watcher val300 failed with exit code $($Watcher.ExitCode)"
}
"[$(Get-Date -Format s)] DONE watcher val300" | Tee-Object -FilePath $MainLog -Append

Run-Logged "plot tensorboard scalars" $PlotLog {
    & $Python scripts/plot_tensorboard_scalars.py --log_dir "$OutputDir/logs" --tag loss --output_dir $CurveDir --name loss --smooth 50
    & $Python scripts/plot_tensorboard_scalars.py --log_dir "$OutputDir/logs" --tag lr --output_dir $CurveDir --name lr --smooth 1
}

Run-Logged "checkpoint sweep val300" $EvalLog {
    & $Python scripts/run_lora_checkpoint_sweep.py `
        --run_name $RunName `
        --run_root $OutputDir `
        --plot_dir $AssetDir `
        --include_final
}

Run-Logged "make readable visual sheets" $ReportLog {
    & $Python scripts/make_stage1_lora_dataset_contact_sheets.py `
        --eval_index "$EvalDir/eval_index.jsonl" `
        --output_dir $VisualDir `
        --samples_per_dataset 8 `
        --cell_width 260
}

Run-Logged "write markdown report" $ReportLog {
    & $Python scripts/write_stage1_lora_rerun_report.py `
        --run_name $RunName `
        --config $Config `
        --output_dir $OutputDir `
        --curve_dir $CurveDir `
        --eval_dir $EvalDir `
        --convergence_dir $AssetDir `
        --visual_dir $VisualDir `
        --report_path $ReportPath
}

"[$(Get-Date -Format s)] ALL DONE $RunName" | Tee-Object -FilePath $MainLog -Append
