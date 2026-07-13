from __future__ import annotations

from pathlib import Path


def generate_candidate_pool(
    base_model: str,
    lora_path: str | Path,
    prompts: dict[str, str],
    output_dir: str | Path,
    candidates_per_prompt: int = 16,
    negative_prompt: str = "",
    seed: int = 42,
    width: int = 512,
    height: int = 512,
    steps: int = 30,
    guidance_scale: float = 7.0,
    lora_scale: float = 0.8,
) -> None:
    """Generate a theme-organized candidate pool using Diffusers and a LoRA adapter."""
    try:
        import torch
        from diffusers import DPMSolverMultistepScheduler, StableDiffusionPipeline
    except ImportError as exc:
        raise RuntimeError(
            "Generation dependencies are missing. Install: pip install -e '.[training]'"
        ) from exc

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    pipe = StableDiffusionPipeline.from_pretrained(base_model, torch_dtype=dtype)
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
    pipe.load_lora_weights(str(lora_path))
    pipe = pipe.to("cuda" if torch.cuda.is_available() else "cpu")

    for theme, prompt in prompts.items():
        theme_dir = output_dir / theme
        theme_dir.mkdir(parents=True, exist_ok=True)
        for index in range(1, candidates_per_prompt + 1):
            generator = torch.Generator(device=pipe.device).manual_seed(seed + index - 1)
            image = pipe(
                prompt=prompt,
                negative_prompt=negative_prompt,
                width=width,
                height=height,
                num_inference_steps=steps,
                guidance_scale=guidance_scale,
                generator=generator,
                cross_attention_kwargs={"scale": lora_scale},
            ).images[0]
            image.save(theme_dir / f"{theme}_{index:03d}.png")
