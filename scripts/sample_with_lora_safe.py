# scripts/sample_with_lora_safe.py  — all-FP32, safety checker OFF
import os, torch
from diffusers import StableDiffusionPipeline, DDIMScheduler
from peft import PeftModel
from common import BASE_MODEL, prompt_from_score, seed_all

OUTDIR = "samples"; os.makedirs(OUTDIR, exist_ok=True)

def disable_safety(pipe):
    pipe.safety_checker = None
    pipe.requires_safety_checker = False
    if hasattr(pipe, "feature_extractor"):
        pipe.feature_extractor = None

def main():
    seed_all(123)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # All-FP32 to avoid dtype mismatches / NaNs on older diffusers
    pipe = StableDiffusionPipeline.from_pretrained(BASE_MODEL, torch_dtype=torch.float32)
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    disable_safety(pipe)
    pipe = pipe.to(device)

    # Memory helpers for 4GB cards
    pipe.enable_attention_slicing()
    pipe.enable_vae_tiling()

    # Attach LoRA (match pipeline dtype: fp32)
    pipe.unet = PeftModel.from_pretrained(pipe.unet, "ckpts/lora").to(device, dtype=torch.float32)

    scores = [0,1,2,3,4]   # adjust to your label range
    steps, cfg, H, W = 25, 3.5, 256, 256

    for s in scores:
        prompt = prompt_from_score(s)
        gen = torch.Generator(device=device).manual_seed(42 + s)
        img = pipe(prompt, num_inference_steps=steps, guidance_scale=cfg,
                   height=H, width=W, generator=gen, output_type="pil").images[0]
        img.save(os.path.join(OUTDIR, f"s{s}_safe.png"))
    print("Wrote samples to", OUTDIR)

if __name__ == "__main__":
    main()
