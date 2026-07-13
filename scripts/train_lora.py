from __future__ import annotations

import argparse
import math
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description="Minimal SD1.5 LoRA training script for DaiCut-LoRA++.")
    parser.add_argument("--pretrained-model", default="runwayml/stable-diffusion-v1-5")
    parser.add_argument("--train-dir", required=True, help="Images with optional same-name .txt captions")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation", type=int, default=4)
    parser.add_argument("--max-train-steps", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--default-caption", default="Dai paper-cut artwork")
    parser.add_argument("--mixed-precision", choices=["no", "fp16", "bf16"], default="fp16")
    parser.add_argument("--save-every", type=int, default=500)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        import torch
        import torch.nn.functional as F
        from accelerate import Accelerator
        from diffusers import DDPMScheduler, StableDiffusionPipeline
        from diffusers.optimization import get_scheduler
        from diffusers.utils import convert_state_dict_to_diffusers
        from peft import LoraConfig, get_peft_model_state_dict
        from torch.utils.data import DataLoader, Dataset
        from torchvision import transforms
        from PIL import Image
    except ImportError as exc:
        raise SystemExit("Install training dependencies with: pip install -e '.[training]'") from exc

    image_suffixes = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}

    class CaptionDataset(Dataset):
        def __init__(self, root: str | Path, tokenizer, resolution: int, default_caption: str):
            self.root = Path(root)
            self.paths = sorted(p for p in self.root.rglob("*") if p.suffix.lower() in image_suffixes)
            if not self.paths:
                raise ValueError(f"No training images found in {root}")
            self.tokenizer = tokenizer
            self.default_caption = default_caption
            self.transform = transforms.Compose(
                [
                    transforms.Resize(resolution, interpolation=transforms.InterpolationMode.BILINEAR),
                    transforms.CenterCrop(resolution),
                    transforms.RandomHorizontalFlip(p=0.5),
                    transforms.ToTensor(),
                    transforms.Normalize([0.5], [0.5]),
                ]
            )

        def __len__(self):
            return len(self.paths)

        def __getitem__(self, index):
            path = self.paths[index]
            with Image.open(path) as im:
                pixel_values = self.transform(im.convert("RGB"))
            caption_path = path.with_suffix(".txt")
            caption = caption_path.read_text(encoding="utf-8").strip() if caption_path.exists() else self.default_caption
            input_ids = self.tokenizer(
                caption,
                max_length=self.tokenizer.model_max_length,
                padding="max_length",
                truncation=True,
                return_tensors="pt",
            ).input_ids[0]
            return {"pixel_values": pixel_values, "input_ids": input_ids}

    accelerator = Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation,
        mixed_precision=args.mixed_precision,
    )
    torch.manual_seed(args.seed)

    pipe = StableDiffusionPipeline.from_pretrained(args.pretrained_model)
    tokenizer = pipe.tokenizer
    text_encoder = pipe.text_encoder
    vae = pipe.vae
    unet = pipe.unet
    noise_scheduler = DDPMScheduler.from_config(pipe.scheduler.config)

    vae.requires_grad_(False)
    text_encoder.requires_grad_(False)
    unet.requires_grad_(False)

    lora_config = LoraConfig(
        r=args.rank,
        lora_alpha=args.rank,
        init_lora_weights="gaussian",
        target_modules=["to_k", "to_q", "to_v", "to_out.0"],
    )
    unet.add_adapter(lora_config)
    trainable = [p for p in unet.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.learning_rate)

    dataset = CaptionDataset(args.train_dir, tokenizer, args.resolution, args.default_caption)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=0)
    lr_scheduler = get_scheduler(
        "constant",
        optimizer=optimizer,
        num_warmup_steps=0,
        num_training_steps=args.max_train_steps,
    )

    unet, optimizer, loader, lr_scheduler = accelerator.prepare(unet, optimizer, loader, lr_scheduler)
    vae.to(accelerator.device, dtype=torch.float32)
    text_encoder.to(accelerator.device, dtype=torch.float32)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    global_step = 0
    unet.train()

    while global_step < args.max_train_steps:
        for batch in loader:
            with accelerator.accumulate(unet):
                pixel_values = batch["pixel_values"].to(accelerator.device, dtype=torch.float32)
                with torch.no_grad():
                    latents = vae.encode(pixel_values).latent_dist.sample() * vae.config.scaling_factor
                    encoder_hidden_states = text_encoder(batch["input_ids"].to(accelerator.device))[0]
                noise = torch.randn_like(latents)
                timesteps = torch.randint(
                    0, noise_scheduler.config.num_train_timesteps, (latents.shape[0],), device=latents.device
                ).long()
                noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)
                prediction = unet(noisy_latents, timesteps, encoder_hidden_states).sample
                target = noise
                loss = F.mse_loss(prediction.float(), target.float(), reduction="mean")
                accelerator.backward(loss)
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            if accelerator.sync_gradients:
                global_step += 1
                if accelerator.is_main_process and (global_step % 50 == 0 or global_step == 1):
                    print(f"step={global_step} loss={loss.detach().item():.6f}")
                if accelerator.is_main_process and global_step % args.save_every == 0:
                    accelerator.save_state(output_dir / f"checkpoint-{global_step}")
            if global_step >= args.max_train_steps:
                break

    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        unwrapped = accelerator.unwrap_model(unet)
        state_dict = get_peft_model_state_dict(unwrapped)
        state_dict = convert_state_dict_to_diffusers(state_dict)
        StableDiffusionPipeline.save_lora_weights(output_dir, unet_lora_layers=state_dict)
        print(f"Saved LoRA weights to {output_dir}")


if __name__ == "__main__":
    main()
