# scripts/synth_from_real_img2img.py
import os, csv, torch
from PIL import Image, ImageOps
from tqdm import tqdm
from diffusers import StableDiffusionImg2ImgPipeline, DDIMScheduler
from peft import PeftModel
import pandas as pd

# ---- config you can tweak ----
BASE_MODEL = "runwayml/stable-diffusion-v1-5"
CSV_IN     = "data/metadata.csv"
SPLIT_IN   = "train"          # generate from this split
OUT_DIR    = "data/synth_from_real_256"
CSV_OUT    = "data/metadata_synth_from_real.csv"

PER_IMAGE  = 3                # how many variants per real image
STEPS      = 28               # 25–35 is fine
STRENGTH   = 0.28             # 0.20–0.35 keeps anatomy
GUIDANCE   = 3.5              # 3.0–4.5
LD         = 0.08             # 0.05–0.10; set 0 to disable
SIZE       = 256              # work at 256 on 4 GB, optional 512 refine later
SEED       = 123

# For your CSV: columns ["preproc_path","score","split"] are used.
def prompt_from_score(score):
    # Minimal prompt that keeps the “radiograph” vibe
    return (f"high-resolution x-ray radiograph of a human hand, PA view, "
            f"sharp bone edges, clear joint spaces, low noise, grayscale, "
            f"osteoarthritis severity score {score}")

def disable_safety(pipe):
    pipe.safety_checker = None
    pipe.requires_safety_checker = False
    if hasattr(pipe, "feature_extractor"):
        pipe.feature_extractor = None

def drift_cb_factory(ld):
    def _cb(pipe, step, t, kw):
        if ld > 0:
            kw["latents"] = kw["latents"] + torch.randn_like(kw["latents"]) * ld
        return kw
    return _cb

def to_grayscale(pil_img):
    # force grayscale (L) -> back to 3-channel RGB (many toolchains expect 3)
    g = ImageOps.grayscale(pil_img)
    return ImageOps.colorize(g, black="black", white="white").convert("RGB")

def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    df = pd.read_csv(CSV_IN)
    df = df[df["split"] == SPLIT_IN].reset_index(drop=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # All-FP32 for stability on 4 GB (still reasonable speed at 256)
    pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
        BASE_MODEL, torch_dtype=torch.float32
    )
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    disable_safety(pipe)
    pipe = pipe.to(device)
    pipe.enable_attention_slicing()
    pipe.enable_vae_tiling()

    # Attach your LoRA to the UNet (match pipeline dtype)
    pipe.unet = PeftModel.from_pretrained(pipe.unet, "ckpts/lora").to(device, dtype=torch.float32)

    cb = drift_cb_factory(LD)
    rows = []

    pbar = tqdm(total=len(df) * PER_IMAGE, desc="Synth variants")
    for idx, r in df.iterrows():
        src_path = r["preproc_path"]
        score    = r["score"]

        try:
            src = Image.open(src_path).convert("RGB").resize((SIZE, SIZE), Image.BICUBIC)
        except Exception as e:
            print(f"[skip] {src_path}: {e}")
            pbar.update(PER_IMAGE)
            continue

        prompt = prompt_from_score(score)
        for k in range(PER_IMAGE):
            g = torch.Generator(device=device).manual_seed(SEED + idx * 997 + k)

            out = pipe(
                prompt=prompt,
                image=src,                             # <-- anchor on real anatomy
                strength=STRENGTH,                     # small perturbation
                num_inference_steps=STEPS,
                guidance_scale=GUIDANCE,
                generator=g,
                callback_on_step_end=cb,
                callback_on_step_end_tensor_inputs=["latents"],
                output_type="pil",
            ).images[0]

            out = to_grayscale(out)  # enforce grayscale
            fname = f"synth_img{idx:05d}_{k:02d}.png"
            out.save(os.path.join(OUT_DIR, fname))

            rows.append(dict(
                preproc_path=os.path.join(OUT_DIR, fname),
                score=score,
                split="train_aug"
            ))
            pbar.update(1)

    pbar.close()
    with open(CSV_OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["preproc_path", "score", "split"])
        w.writeheader(); w.writerows(rows)

    print(f"[done] wrote {len(rows)} images to {OUT_DIR}")
    print(f"[csv ] {CSV_OUT}")

if __name__ == "__main__":
    main()
