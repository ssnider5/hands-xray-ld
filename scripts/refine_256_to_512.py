# scripts/refine_256_to_512.py
import os, glob, argparse, torch
from PIL import Image, ImageOps
from diffusers import StableDiffusionImg2ImgPipeline, DPMSolverMultistepScheduler
from peft import PeftModel

# Base SD model and LoRA path
BASE_MODEL = "runwayml/stable-diffusion-v1-5"
LORA_DIR   = "ckpts/lora"

def disable_safety(pipe):
    pipe.safety_checker = None
    pipe.requires_safety_checker = False
    if hasattr(pipe, "feature_extractor"):
        pipe.feature_extractor = None

def triptych(a, b, c):
    """Horizontally stack three PIL images of equal size."""
    w, h = a.size
    out = Image.new("RGB", (w * 3, h))
    out.paste(a, (0, 0))
    out.paste(b, (w, 0))
    out.paste(c, (2 * w, 0))
    return out

def collect_images(folder):
    exts = ("*.png", "*.jpg", "*.jpeg", "*.bmp", "*.webp")
    files = []
    for e in exts:
        files.extend(glob.glob(os.path.join(folder, e)))
    return sorted(files)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir",   type=str, default="data/synth_from_real_256",
                    help="Folder containing 256x256 images to upscale/refine")
    ap.add_argument("--out-dir",  type=str, default="data/synth_refined512",
                    help="Where to write outputs")
    ap.add_argument("--limit",    type=int, default=0,
                    help="Max images to process (0 = all)")
    ap.add_argument("--steps",    type=int, default=12,
                    help="Refine steps at 512 (10–15 is typical)")
    ap.add_argument("--strength", type=float, default=0.30,
                    help="Refine strength (0.25–0.35 balances sharpness vs drift)")
    ap.add_argument("--cfg",      type=float, default=1.5,
                    help="Low guidance for polish (1.0–2.0)")
    ap.add_argument("--seed",     type=int, default=123)
    ap.add_argument("--grayscale", action="store_true",
                    help="Force grayscale look for radiographs (still 3-channel RGB)")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Build img2img pipeline in FP32 (stable on 4 GB, avoids dtype clashes)
    pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
        BASE_MODEL, torch_dtype=torch.float32
    )
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
    disable_safety(pipe)
    pipe = pipe.to(device)
    pipe.enable_attention_slicing()
    pipe.enable_vae_tiling()

    # Attach LoRA to UNet (match pipeline dtype: fp32)
    pipe.unet = PeftModel.from_pretrained(pipe.unet, LORA_DIR).to(device, dtype=torch.float32)

    files = collect_images(args.in_dir)
    if args.limit and args.limit > 0:
        files = files[:args.limit]

    print(f"[info] refining {len(files)} images from {args.in_dir} -> {args.out_dir}")
    g = torch.Generator(device=device).manual_seed(args.seed)

    for fp in files:
        base = os.path.splitext(os.path.basename(fp))[0]
        try:
            im256 = Image.open(fp).convert("RGB")
        except Exception as e:
            print(f"[skip] {fp}: {e}")
            continue

        # Ensure input is 256x256 (some sources might differ)
        if im256.size != (256, 256):
            im256 = im256.resize((256, 256), Image.LANCZOS)

        # Plain bicubic upscale to 512 (baseline comparison)
        bic512 = im256.resize((512, 512), Image.LANCZOS)

        # Short, low-drift 512 polish
        out = pipe(
            prompt="",                      # empty prompt -> minimal semantic drift
            image=bic512,                   # start from bicubic 512
            strength=args.strength,         # how much to alter
            num_inference_steps=args.steps, # short pass
            guidance_scale=args.cfg,        # keep low
            generator=g,
            output_type="pil",
        ).images[0]

        if args.grayscale:
            gimg = ImageOps.grayscale(out)
            out  = ImageOps.colorize(gimg, black="black", white="white").convert("RGB")

        # Write outputs
        p256 = os.path.join(args.out_dir, f"{base}_256.png")
        pBic = os.path.join(args.out_dir, f"{base}_512_bicubic.png")
        pRef = os.path.join(args.out_dir, f"{base}_512_refined.png")
        pCmp = os.path.join(args.out_dir, f"{base}_compare.png")

        im256.save(p256)
        bic512.save(pBic)
        out.save(pRef)
        triptych(im256, bic512, out).save(pCmp)

    print("[done] wrote refined images and comparisons to", args.out_dir)

if __name__ == "__main__":
    main()
