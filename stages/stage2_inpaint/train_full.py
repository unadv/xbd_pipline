import argparse
import math
import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.utils import ProjectConfiguration, set_seed
from diffusers import AutoencoderKL, DDPMScheduler, StableDiffusionInpaintPipeline, UNet2DConditionModel
from diffusers.optimization import get_scheduler
from peft import LoraConfig, get_peft_model_state_dict
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import CLIPTextModel, CLIPTokenizer

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.checkpointing import ensure_output_layout, to_final_dir
from common.datasets import Stage2InpaintDataset, collate_stage2
from common.inheritance import load_stage1_full_into_stage2, load_stage1_lora_into_unet, save_load_report

logger = get_logger(__name__)


def str2bool(v):
    if isinstance(v, bool):
        return v
    x = str(v).lower()
    if x in {"1", "true", "yes", "y"}:
        return True
    if x in {"0", "false", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError(f"invalid bool value: {v}")


def parse_args():
    p = argparse.ArgumentParser(description="Stage2 inpainting train")
    p.add_argument("--pretrained_model_name_or_path", type=str, required=True)
    p.add_argument("--data_root", type=str, required=True)
    p.add_argument("--metadata_path", type=str, required=True)
    p.add_argument("--output_dir", type=str, required=True)
    p.add_argument("--train_mode", type=str, choices=["lora", "full"], default="full")
    p.add_argument("--init_mode", type=str, choices=["base", "stage1_lora", "stage1_full", "stage2_full_unet"], default="base")
    p.add_argument("--stage1_weights_path", type=str, default=None)
    p.add_argument("--stage1_lora_path", type=str, default=None)
    p.add_argument("--stage2_full_unet_path", type=str, default=None)
    p.add_argument("--strict_load", type=str2bool, default=False)
    p.add_argument("--resolution", type=int, default=512)
    p.add_argument("--center_crop", action="store_true")
    p.add_argument("--train_batch_size", type=int, default=2)
    p.add_argument("--num_train_epochs", type=int, default=4)
    p.add_argument("--max_train_steps", type=int, default=None)
    p.add_argument("--gradient_accumulation_steps", type=int, default=1)
    p.add_argument("--learning_rate", type=float, default=1e-4)
    p.add_argument("--lr_scheduler", type=str, default="cosine")
    p.add_argument("--lr_warmup_steps", type=int, default=0)
    p.add_argument("--mixed_precision", type=str, default="fp16", choices=["no", "fp16", "bf16"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--noise_offset", type=float, default=0.0)
    p.add_argument("--checkpointing_steps", type=int, default=500)
    p.add_argument("--save_total_limit", type=int, default=3)
    p.add_argument("--save_accelerator_checkpoints", type=str2bool, default=True)
    p.add_argument("--save_lora_checkpoints", type=str2bool, default=False)
    p.add_argument("--save_final", type=str2bool, default=True)
    p.add_argument("--resume_from_checkpoint", type=str, default=None)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--gradient_checkpointing", type=str2bool, default=False)
    return p.parse_args()


def write_hparams(output_dir: str, args):
    p = Path(output_dir) / "hparams.yml"
    with p.open("w", encoding="utf-8") as f:
        for k, v in sorted(vars(args).items()):
            f.write(f"{k}: {v}\n")


def _build_and_load_init(args, unet, text_encoder):
    report = {"mode": "base", "status": "base_only"}
    if args.init_mode == "stage1_full":
        if not args.stage1_weights_path:
            raise ValueError("--stage1_weights_path is required for init_mode=stage1_full")
        report = load_stage1_full_into_stage2(unet, text_encoder, args.stage1_weights_path, args.strict_load)
    elif args.init_mode == "stage2_full_unet":
        if not args.stage2_full_unet_path:
            raise ValueError("--stage2_full_unet_path is required for init_mode=stage2_full_unet")
        path = Path(args.stage2_full_unet_path)
        state_path = path / "pytorch_model.bin" if path.is_dir() else path
        if state_path.name == "pytorch_model.bin" and state_path.exists():
            state = torch.load(str(state_path), map_location="cpu")
            missing, unexpected = unet.load_state_dict(state, strict=args.strict_load)
            report = {
                "mode": "stage2_full_unet",
                "status": "loaded_state_dict",
                "path": str(state_path),
                "missing": missing,
                "unexpected": unexpected,
            }
        else:
            loaded = UNet2DConditionModel.from_pretrained(str(path))
            missing, unexpected = unet.load_state_dict(loaded.state_dict(), strict=args.strict_load)
            report = {
                "mode": "stage2_full_unet",
                "status": "loaded_diffusers_unet",
                "path": str(path),
                "missing": missing,
                "unexpected": unexpected,
            }
    return report


def _prepare_lora(unet, rank: int):
    unet.requires_grad_(False)
    cfg = LoraConfig(
        r=rank,
        lora_alpha=rank,
        init_lora_weights="gaussian",
        target_modules=["to_k", "to_q", "to_v", "to_out.0"],
    )
    unet.add_adapter(cfg)
    for p in unet.parameters():
        if p.requires_grad:
            p.data = p.data.to(torch.float32)
    return [p for p in unet.parameters() if p.requires_grad]


def _prepare_full(unet):
    unet.requires_grad_(True)
    return [p for p in unet.parameters() if p.requires_grad]


def _save_lora_weights(unet, save_dir: Path):
    save_dir.mkdir(parents=True, exist_ok=True)
    state_dict = get_peft_model_state_dict(unet)
    state_dict = {k: v.detach().float().cpu() for k, v in state_dict.items()}
    StableDiffusionInpaintPipeline.save_lora_weights(
        save_directory=str(save_dir),
        unet_lora_layers=state_dict,
        safe_serialization=True,
    )


def train(args):
    if args.init_mode == "stage1_lora" and args.train_mode != "lora":
        raise ValueError("stage1_lora can only be used with train_mode=lora")

    checkpoints_dir, logs_dir, _ = ensure_output_layout(args.output_dir)
    project_config = ProjectConfiguration(
        project_dir=args.output_dir,
        logging_dir=logs_dir,
        total_limit=args.save_total_limit,
    )
    accelerator = Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        mixed_precision=args.mixed_precision,
        log_with="tensorboard",
        project_config=project_config,
    )

    if args.seed is not None:
        set_seed(args.seed)

    if accelerator.is_main_process:
        write_hparams(args.output_dir, args)

    tokenizer = CLIPTokenizer.from_pretrained(args.pretrained_model_name_or_path, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(args.pretrained_model_name_or_path, subfolder="text_encoder")
    vae = AutoencoderKL.from_pretrained(args.pretrained_model_name_or_path, subfolder="vae")
    unet = UNet2DConditionModel.from_pretrained(args.pretrained_model_name_or_path, subfolder="unet")
    noise_scheduler = DDPMScheduler.from_pretrained(args.pretrained_model_name_or_path, subfolder="scheduler")

    vae.requires_grad_(False)
    text_encoder.requires_grad_(False)
    if args.gradient_checkpointing:
        unet.enable_gradient_checkpointing()

    load_report = _build_and_load_init(args, unet, text_encoder)

    if args.train_mode == "lora":
        trainable_params = _prepare_lora(unet, args.rank)
        if args.init_mode == "stage1_lora":
            if not args.stage1_lora_path:
                raise ValueError("--stage1_lora_path is required for init_mode=stage1_lora")
            load_report = load_stage1_lora_into_unet(unet, args.stage1_lora_path)
    else:
        trainable_params = _prepare_full(unet)

    if accelerator.is_main_process:
        save_load_report(load_report, args.output_dir)

    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=args.learning_rate,
        betas=(0.9, 0.999),
        weight_decay=1e-2,
        eps=1e-8,
    )

    dataset = Stage2InpaintDataset(
        data_root=args.data_root,
        metadata_path=args.metadata_path,
        tokenizer=tokenizer,
        size=args.resolution,
        center_crop=args.center_crop,
    )
    dataloader = DataLoader(
        dataset,
        batch_size=args.train_batch_size,
        shuffle=True,
        collate_fn=collate_stage2,
        num_workers=args.num_workers,
    )

    num_update_steps_per_epoch = math.ceil(len(dataloader) / args.gradient_accumulation_steps)
    if args.max_train_steps is None:
        args.max_train_steps = args.num_train_epochs * num_update_steps_per_epoch
    else:
        args.num_train_epochs = math.ceil(args.max_train_steps / num_update_steps_per_epoch)

    lr_scheduler = get_scheduler(
        args.lr_scheduler,
        optimizer=optimizer,
        num_warmup_steps=args.lr_warmup_steps * accelerator.num_processes,
        num_training_steps=args.max_train_steps * accelerator.num_processes,
    )

    unet, optimizer, dataloader, lr_scheduler = accelerator.prepare(unet, optimizer, dataloader, lr_scheduler)

    weight_dtype = torch.float32
    if accelerator.mixed_precision == "fp16":
        weight_dtype = torch.float16
    elif accelerator.mixed_precision == "bf16":
        weight_dtype = torch.bfloat16

    text_encoder.to(accelerator.device, dtype=weight_dtype)
    vae.to(accelerator.device, dtype=weight_dtype)

    if accelerator.is_main_process:
        accelerator.init_trackers("stage2-inpaint", config=vars(args))

    global_step = 0
    first_epoch = 0
    if args.resume_from_checkpoint:
        if args.resume_from_checkpoint != "latest":
            path = os.path.basename(args.resume_from_checkpoint)
        else:
            dirs = [d for d in os.listdir(checkpoints_dir) if d.startswith("checkpoint-")]
            dirs = sorted(dirs, key=lambda x: int(x.split("-")[1]))
            path = dirs[-1] if dirs else None
        if path is not None:
            accelerator.load_state(str(checkpoints_dir / path))
            global_step = int(path.split("-")[1])
            first_epoch = global_step // num_update_steps_per_epoch

    logger.info(f"examples={len(dataset)} epochs={args.num_train_epochs} steps={args.max_train_steps}")
    progress_bar = tqdm(
        range(0, args.max_train_steps),
        initial=global_step,
        desc="Steps",
        disable=not accelerator.is_local_main_process,
    )

    for _ in range(first_epoch, args.num_train_epochs):
        unet.train()
        for batch in dataloader:
            with accelerator.accumulate(unet):
                latents = vae.encode(batch["pixel_values"].to(dtype=weight_dtype)).latent_dist.sample()
                latents = latents * vae.config.scaling_factor

                mask_image = batch["mask_values"].to(dtype=weight_dtype)
                masked_condition = batch["condition_values"].to(dtype=weight_dtype) * (1 - mask_image)
                condition_latents = vae.encode(masked_condition).latent_dist.sample()
                condition_latents = condition_latents * vae.config.scaling_factor
                mask = F.interpolate(mask_image, size=latents.shape[-2:], mode="nearest")

                noise = torch.randn_like(latents)
                if args.noise_offset > 0:
                    noise += args.noise_offset * torch.randn(
                        (latents.shape[0], latents.shape[1], 1, 1),
                        device=latents.device,
                    )

                bsz = latents.shape[0]
                timesteps = torch.randint(
                    0,
                    noise_scheduler.config.num_train_timesteps,
                    (bsz,),
                    device=latents.device,
                ).long()
                noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)
                encoder_hidden_states = text_encoder(batch["input_ids"])[0]
                model_input = torch.cat([noisy_latents, mask, condition_latents], dim=1)
                model_pred = unet(model_input, timesteps, encoder_hidden_states).sample

                if noise_scheduler.config.prediction_type == "epsilon":
                    target = noise
                elif noise_scheduler.config.prediction_type == "v_prediction":
                    target = noise_scheduler.get_velocity(latents, noise, timesteps)
                else:
                    raise ValueError(f"Unknown prediction type: {noise_scheduler.config.prediction_type}")

                loss = F.mse_loss(model_pred.float(), target.float(), reduction="mean")
                accelerator.backward(loss)

                if accelerator.sync_gradients and args.max_grad_norm > 0:
                    accelerator.clip_grad_norm_(trainable_params, args.max_grad_norm)

                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()

            if accelerator.sync_gradients:
                progress_bar.update(1)
                global_step += 1
                logs = {"loss": loss.detach().item(), "lr": lr_scheduler.get_last_lr()[0]}
                progress_bar.set_postfix(**logs)
                accelerator.log(logs, step=global_step)

                if global_step % args.checkpointing_steps == 0 and accelerator.is_main_process:
                    if args.save_accelerator_checkpoints:
                        accelerator.save_state(str(checkpoints_dir / f"checkpoint-{global_step}"), safe_serialization=False)
                    if args.train_mode == "lora" and args.save_lora_checkpoints:
                        lora_dir = Path(args.output_dir) / "lora_checkpoints" / f"checkpoint-{global_step}"
                        _save_lora_weights(accelerator.unwrap_model(unet), lora_dir)

            if global_step >= args.max_train_steps:
                break
        if global_step >= args.max_train_steps:
            break

    accelerator.wait_for_everyone()

    if accelerator.is_main_process and args.save_final:
        final_dir = to_final_dir(args.output_dir)
        unet_unwrapped = accelerator.unwrap_model(unet)
        if args.train_mode == "lora":
            _save_lora_weights(unet_unwrapped, final_dir)
        else:
            unet_unwrapped.to(torch.float32).save_pretrained(str(final_dir / "unet"))
            text_encoder.to(torch.float32).save_pretrained(str(final_dir / "text_encoder"))

    accelerator.end_training()


def main():
    args = parse_args()
    train(args)


if __name__ == "__main__":
    main()
