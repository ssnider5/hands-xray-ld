# scripts/sample_safe_debug.py
import torch
from diffusers import StableDiffusionPipeline, DDIMScheduler
from PIL import Image

BASE = "runwayml/stable-diffusion-v1-5"

def disable_safety(pipe):
    pipe.safety_checker = None
    pipe.requires_safety_checker = False
    # Some versions also need this:
    if hasattr(pipe, "feature_extractor"):
        pipe.feature_extractor = None

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pipe = StableDiffusionPipeline.from_pretrained(BASE, torch_dtype=torch.float32)  # <-- fp32 to avoid NaNs
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    disable_safety(pipe)
    pipe = pipe.to(device)

    # Make VAE decode in fp32 explicitly (important on low-VRAM cards)
    pipe.vae = pipe.vae.to(device, dtype=torch.float32)

    prompt = "x-ray of a human hand"  # simple prompt
    img = pipe(prompt, num_inference_steps=25, guidance_scale=3.5, height=256, width=256).images[0]
    img.save("samples/base_debug.png")
    print("Wrote samples/base_debug.png")

if __name__ == "__main__":
    main()
