$ErrorActionPreference = "Stop"

$Python = "D:\anaconda3\python.exe"
$LogsDir = "logs/overnight"
New-Item -ItemType Directory -Force -Path $LogsDir | Out-Null

function Run-OneLora {
    param(
        [string]$RunName,
        [string]$Config,
        [string]$OutputDir
    )

    $CurveDir = "results/training_curves/$RunName"
    $EvalDir = "results/evaluation/${RunName}_final_val300"
    $ReportPath = "docs/experiments/${RunName}.md"
    New-Item -ItemType Directory -Force -Path $CurveDir, $EvalDir, (Split-Path $ReportPath) | Out-Null

    $TrainLog = Join-Path $LogsDir "${RunName}_train.log"
    $EvalLog = Join-Path $LogsDir "${RunName}_eval.log"
    $PlotLog = Join-Path $LogsDir "${RunName}_plot.log"
    $ReportLog = Join-Path $LogsDir "${RunName}_report.log"

    "[$(Get-Date -Format s)] train start: $RunName" | Tee-Object -FilePath $TrainLog
    & $Python scripts/run_stage2_train_from_config.py --config $Config 2>&1 | Tee-Object -FilePath $TrainLog -Append
    if ($LASTEXITCODE -ne 0) {
        throw "training failed with exit code $LASTEXITCODE for $RunName"
    }

    "[$(Get-Date -Format s)] plot loss/lr: $RunName" | Tee-Object -FilePath $PlotLog
    & $Python scripts/plot_tensorboard_scalars.py --log_dir "$OutputDir/logs" --tag loss --output_dir $CurveDir --name loss --smooth 50 2>&1 | Tee-Object -FilePath $PlotLog -Append
    & $Python scripts/plot_tensorboard_scalars.py --log_dir "$OutputDir/logs" --tag lr --output_dir $CurveDir --name lr --smooth 1 2>&1 | Tee-Object -FilePath $PlotLog -Append

    "[$(Get-Date -Format s)] eval generation start: $RunName" | Tee-Object -FilePath $EvalLog
    & $Python scripts/generate_stage2_inpaint_eval_outputs.py `
        --base_model weights/base/stable-diffusion-inpainting `
        --stage2_lora_path "$OutputDir/final/pytorch_lora_weights.safetensors" `
        --data_root data_store/stage1/processed/stage1_building_mix `
        --metadata_path data_store/stage1/processed/stage1_building_mix/metadata_balanced2500.jsonl `
        --output_dir $EvalDir `
        --split val `
        --max_samples 300 `
        --seed 42 `
        --num_inference_steps 30 `
        --guidance_scale 1.0 `
        --strength 1.0 `
        --resolution 512 `
        --mixed_precision fp16 `
        --prompt "aerial satellite image of buildings" `
        --stratify_field dataset `
        --overwrite true 2>&1 | Tee-Object -FilePath $EvalLog -Append
    if ($LASTEXITCODE -ne 0) {
        throw "eval generation failed with exit code $LASTEXITCODE for $RunName"
    }

    & $Python scripts/eval_inpaint_outputs.py `
        --eval_index "$EvalDir/eval_index.jsonl" `
        --output_json "$EvalDir/metrics.json" `
        --device cuda 2>&1 | Tee-Object -FilePath $EvalLog -Append
    if ($LASTEXITCODE -ne 0) {
        throw "eval metrics failed with exit code $LASTEXITCODE for $RunName"
    }

    & $Python scripts/write_lora_experiment_report.py `
        --run_name $RunName `
        --config $Config `
        --output_dir $OutputDir `
        --curve_dir $CurveDir `
        --eval_dir $EvalDir `
        --report_path $ReportPath 2>&1 | Tee-Object -FilePath $ReportLog
    if ($LASTEXITCODE -ne 0) {
        throw "report failed with exit code $LASTEXITCODE for $RunName"
    }

    "[$(Get-Date -Format s)] done: $RunName" | Tee-Object -FilePath $EvalLog -Append
}

Run-OneLora `
    -RunName "lora_stage1_mix_rank32_balanced2500_24000steps" `
    -Config "configs/stage2/pretrain/lora_stage1_mix_rank32_balanced2500_24000steps.yaml" `
    -OutputDir "output/stage2/pretrain/lora_rank_sweep/stage1_mix_balanced2500_rank32_24000steps"

Run-OneLora `
    -RunName "lora_stage1_mix_rank64_balanced2500_24000steps" `
    -Config "configs/stage2/pretrain/lora_stage1_mix_rank64_balanced2500_24000steps.yaml" `
    -OutputDir "output/stage2/pretrain/lora_rank_sweep/stage1_mix_balanced2500_rank64_24000steps"
