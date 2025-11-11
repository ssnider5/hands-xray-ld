# scripts/sample_refine512_safe.py  — 256→512 refine with LoRA, safety off, FP32
import os, torch
from PIL import Image
from diffusers import StableDiffusionPipeline, StableDiffusionImg2ImgPipeline, DDIMScheduler
from peft import PeftModel
from common import BASE_MODEL, prompt_from_score, seed_all

OUTDIR = "samples_refine512"; os.makedirs(OUTDIR, exist_ok=True)

def disable_safety(pipe):
    pipe.safety_checker = None
    pipe.requires_safety_checker = False
    if hasattr(pipe, "feature_extractor"):
        pipe.feature_extractor = None

def build_txt2img(device):
    pipe = StableDiffusionPipeline.from_pretrained(BASE_MODEL, torch_dtype=torch.float32)
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    disable_safety(pipe); pipe = pipe.to(device)
    pipe.enable_attention_slicing(); pipe.enable_vae_tiling()
    pipe.unet = PeftModel.from_pretrained(pipe.unet, "ckpts/lora").to(device, dtype=torch.float32)
    return pipe

def build_img2img(device):
    pipe = StableDiffusionImg2ImgPipeline.from_pretrained(BASE_MODEL, torch_dtype=torch.float32)
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    disable_safety(pipe); pipe = pipe.to(device)
    pipe.enable_attention_slicing(); pipe.enable_vae_tiling()
    pipe.unet = PeftModel.from_pretrained(pipe.unet, "ckpts/lora").to(device, dtype=torch.float32)
    return pipe

def main():
    seed_all(123)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Stage 1: 256 base image
    t2i = build_txt2img(device)
    # Stage 2: 512 refine
    i2i = build_img2img(device)

    scores = [0,1,2,3,4]  # adjust to your scale
    base_steps, base_cfg = 25, 3.8     # 256 gen
    ref_steps, ref_strength = 15, 0.30 # 512 refine
    ld = 0.10                           # optional mild drift during stage 1

    def drift_cb(pipe, step, t, kw):
        if ld > 0:
            kw["latents"] = kw["latents"] + torch.randn_like(kw["latents"]) * ld
        return kw

    for s in scores:
        prompt = prompt_from_score(s)
        g = torch.Generator(device=device).manual_seed(42 + s)

        # 256 × 256 (fast)
        img256 = t2i(prompt, num_inference_steps=base_steps, guidance_scale=base_cfg,
                     height=256, width=256, generator=g,
                     callback_on_step_end=drift_cb, callback_on_step_end_tensor_inputs=["latents"]
                     ).images[0]

        # 512 refine (light denoise so content stays)
        img512in = img256.resize((512, 512), Image.LANCZOS)
        img512 = i2i(prompt="", image=img512in, num_inference_steps=ref_steps,
                     strength=ref_strength, guidance_scale=1.0,  # no CFG needed for slight polish
                     generator=g).images[0]

        img256.save(os.path.join(OUTDIR, f"s{s}_256.png"))
        img512.save(os.path.join(OUTDIR, f"s{s}_512ref.png"))

    print("Wrote refined images to", OUTDIR)

if __name__ == "__main__":
    main()
