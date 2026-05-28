$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location $Root

$Python = "D:\anaconda3\python.exe"
$RunId = "stage3_changeos_600_real_vs_synth_20260527"
$Route = "stage2_lora32_damage_prompt_512_20steps"
$BaseModel = "weights/base/stable-diffusion-inpainting"
$Stage2Lora = "output/stage2/finetune/xbd_ebd_balanced_min256_damage_prompt_stage1_lora_rank32_lr6e-7_12000steps/lora_checkpoints/checkpoint-4000/pytorch_lora_weights.safetensors"
$InitCkpt = "weights/changeos/changeos_r50_official_v0.2_state_dict.pth"

$ManifestRoot = "data_store/stage3/processed/xbd_current_600"
$TrainReal = "$ManifestRoot/train_real_smoke.jsonl"
$ValReal = "$ManifestRoot/val_real_smoke.jsonl"
$TestReal = "$ManifestRoot/test_real_smoke.jsonl"
$SynthRoot = "data_store/stage3/synthetic/$RunId"
$MixedTrain = "$ManifestRoot/train_real_synth_ratio1.jsonl"
$PackRoot = "data_store/stage3/xview2_packs/$RunId"
$OutputRoot = "output/stage3/changeos/$RunId"
$ResultRoot = "results/stage3/changeos/$RunId"
$LogRoot = "logs/stage3/changeos/$RunId"

New-Item -ItemType Directory -Force $SynthRoot, $PackRoot, $OutputRoot, $ResultRoot, $LogRoot | Out-Null

function Run-Step {
  param(
    [string]$Name,
    [string[]]$ArgsList
  )
  $log = Join-Path $LogRoot "$Name.log"
  "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] START $Name" | Tee-Object -FilePath $log -Append
  & $Python @ArgsList 2>&1 | Tee-Object -FilePath $log -Append
  if ($LASTEXITCODE -ne 0) {
    throw "$Name failed with exit code $LASTEXITCODE"
  }
  "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] DONE $Name" | Tee-Object -FilePath $log -Append
}

Run-Step "01_generate_synth" @(
  "scripts/generate_stage2_lora_synth_from_stage3_manifest.py",
  "--input_manifest", $TrainReal,
  "--output_root", $SynthRoot,
  "--base_model", $BaseModel,
  "--stage2_lora_path", $Stage2Lora,
  "--stage2_route", $Route,
  "--synth_seed", "1001",
  "--resolution", "512",
  "--num_inference_steps", "20",
  "--guidance_scale", "5.5",
  "--mixed_precision", "fp16",
  "--device", "auto"
)

Run-Step "02_build_mixed_manifest" @(
  "scripts/build_stage3_current_mix_manifest.py",
  "--train_real", $TrainReal,
  "--synthetic_index", "$SynthRoot/synthetic_index.jsonl",
  "--output", $MixedTrain,
  "--stage2_route", $Route,
  "--ratio", "1.0"
)

Run-Step "03_pack_real_only" @(
  "scripts/pack_stage3_xview2.py",
  "--train_manifest", $TrainReal,
  "--val_manifest", $ValReal,
  "--test_manifest", $TestReal,
  "--output_dir", "$PackRoot/real_only",
  "--link_mode", "hardlink",
  "--rebuild"
)

Run-Step "04_train_real_only" @(
  "stages/stage3_changeos/train.py",
  "--config_path", "configs/stage3/changeos_xview2_fewshot_r50.py",
  "--train_dataset_dir", "$PackRoot/real_only/train",
  "--val_dataset_dir", "$PackRoot/real_only/val",
  "--model_dir", "$OutputRoot/real_only",
  "--python_bin", $Python,
  "--trainer", "th_ddp",
  "--mixed_precision", "fp16",
  "--seed", "42",
  "--milestones", "1000,2000,3000,4000",
  "--batch_size", "4",
  "--num_workers", "0",
  "--eval_epoch_interval", "100000",
  "--init_source", "xbd_pretrained",
  "--init_checkpoint", $InitCkpt,
  "--skip_existing"
)

Run-Step "05_eval_real_only_val" @(
  "stages/stage3_changeos/eval_xview2.py",
  "--dataset_dir", "$PackRoot/real_only/val",
  "--model_dir", "$OutputRoot/real_only",
  "--candidate_steps", "1000,2000,3000,4000",
  "--split", "val",
  "--inference_mode", "object",
  "--output_json", "$ResultRoot/real_only/checkpoint_selection.json"
)

$BestReal = & $Python -c "import json;print(json.load(open(r'$ResultRoot/real_only/checkpoint_selection.json',encoding='utf-8'))['best']['checkpoint'])"
Run-Step "06_eval_real_only_test" @(
  "stages/stage3_changeos/eval_xview2.py",
  "--dataset_dir", "$PackRoot/real_only/test",
  "--checkpoint", $BestReal,
  "--split", "test",
  "--inference_mode", "object",
  "--experiment_id", "600_real_only",
  "--fewshot_level", "600",
  "--seed", "42",
  "--setting", "real_only",
  "--synth_ratio", "0.0",
  "--output_json", "$ResultRoot/real_only/metrics.json"
)

Run-Step "07_pack_real_synth" @(
  "scripts/pack_stage3_xview2.py",
  "--train_manifest", $MixedTrain,
  "--val_manifest", $ValReal,
  "--test_manifest", $TestReal,
  "--output_dir", "$PackRoot/real_synth",
  "--link_mode", "hardlink",
  "--rebuild"
)

Run-Step "08_train_real_synth" @(
  "stages/stage3_changeos/train.py",
  "--config_path", "configs/stage3/changeos_xview2_fewshot_r50.py",
  "--train_dataset_dir", "$PackRoot/real_synth/train",
  "--val_dataset_dir", "$PackRoot/real_synth/val",
  "--model_dir", "$OutputRoot/real_synth",
  "--python_bin", $Python,
  "--trainer", "th_ddp",
  "--mixed_precision", "fp16",
  "--seed", "42",
  "--milestones", "1000,2000,3000,4000",
  "--batch_size", "4",
  "--num_workers", "0",
  "--eval_epoch_interval", "100000",
  "--init_source", "xbd_pretrained",
  "--init_checkpoint", $InitCkpt,
  "--skip_existing"
)

Run-Step "09_eval_real_synth_val" @(
  "stages/stage3_changeos/eval_xview2.py",
  "--dataset_dir", "$PackRoot/real_synth/val",
  "--model_dir", "$OutputRoot/real_synth",
  "--candidate_steps", "1000,2000,3000,4000",
  "--split", "val",
  "--inference_mode", "object",
  "--output_json", "$ResultRoot/real_synth/checkpoint_selection.json"
)

$BestSynth = & $Python -c "import json;print(json.load(open(r'$ResultRoot/real_synth/checkpoint_selection.json',encoding='utf-8'))['best']['checkpoint'])"
Run-Step "10_eval_real_synth_test" @(
  "stages/stage3_changeos/eval_xview2.py",
  "--dataset_dir", "$PackRoot/real_synth/test",
  "--checkpoint", $BestSynth,
  "--split", "test",
  "--inference_mode", "object",
  "--experiment_id", "600_real_synth_ratio1",
  "--fewshot_level", "600",
  "--seed", "42",
  "--setting", "real_synth",
  "--synth_ratio", "1.0",
  "--output_json", "$ResultRoot/real_synth/metrics.json"
)

Run-Step "11_summarize" @(
  "scripts/summarize_stage3_results.py",
  "--results_root", $ResultRoot,
  "--output_json", "$ResultRoot/summary.json",
  "--output_md", "$ResultRoot/summary.md"
)

"[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] ALL DONE $RunId" | Tee-Object -FilePath (Join-Path $LogRoot "pipeline.log") -Append
