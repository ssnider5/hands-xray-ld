# scripts/sample_with_lora.py
import os, argparse, math, torch
from PIL import Image
from diffusers import StableDiffusionPipeline, StableDiffusionImg2ImgPipeline, DDIMScheduler
from peft import PeftModel
from common import BASE_MODEL, prompt_from_score, seed_all

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--scores", type=str, default="0,1,2,3,4", help="comma-separated score list")
    p.add_argument("--per-score", type=int, default=4, help="images per score when not in --grid mode")
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--cfg", type=float, default=3.5)
    p.add_argument("--height", type=int, default=256)
    p.add_argument("--width", type=int, default=256)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--ld", type=float, default=0.10, help="latent drifting magnitude (ignored in --grid, use --ld-values)")
    p.add_argument("--ld-values", type=str, default="0.00,0.05,0.10,0.15", help="used only with --grid")
    p.add_argument("--grid", action="store_true", help="make a strip per score over LD values")
    p.add_argument("--outdir", type=str, default="samples")
    p.add_argument("--refine512", action="store_true", help="optional 256->512 img2img refine")
    p.add_argument("--refine-steps", type=int, default=12)
    p.add_argument("--refine-strength", type=float, default=0.35)
    return p.parse_args()

def disable_safety_checker(pipe):
    # Always return "not NSFW"; avoids false-positives on medical images
    def _dummy_safety_checker(images, clip_input): 
        return images, [False] * len(images)
    pipe.safety_checker = _dummy_safety_checker
    pipe.requires_safety_checker = False

def build_txt2img(device):
    pipe = StableDiffusionPipeline.from_pretrained(BASE_MODEL, torch_dtype=torch.float16)
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    disable_safety_checker(pipe)
    return pipe.to(device)

def build_img2img(device):
    # Only built if --refine512 is set
    pipe = StableDiffusionImg2ImgPipeline.from_pretrained(BASE_MODEL, torch_dtype=torch.float16)
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    disable_safety_checker(pipe)
    return pipe.to(device)

def attach_lora(pipe, lora_dir="ckpts/lora"):
    pipe.unet = PeftModel.from_pretrained(pipe.unet, lora_dir).to(pipe.device, dtype=torch.float16)

def drift_cb_factory(ld):
    # Returns a callback that adds small Gaussian drift to the latents each step
    def _cb(pipe, step, t, kw):
        if ld > 0:
            kw["latents"] = kw["latents"] + torch.randn_like(kw["latents"]) * ld
        return kw
    return _cb

def tile(images, cols=None):
    # Simple grid tiler for a list of PIL images
    if not images: return None
    w, h = images[0].size
    n = len(images)
    cols = cols or math.ceil(math.sqrt(n))
    rows = math.ceil(n / cols)
    grid = Image.new("RGB", (cols * w, rows * h))
    for i, im in enumerate(images):
        r, c = divmod(i, cols)
        grid.paste(im, (c * w, r * h))
    return grid

def refine_512(imgs, img2img, steps=12, strength=0.35, seed=123):
    out = []
    gen = torch.Generator(device=img2img.device).manual_seed(seed)
    for im in imgs:
        up = im.resize((512, 512), Image.LANCZOS)
        r = img2img(prompt="", image=up, num_inference_steps=steps, strength=strength,
                    guidance_scale=1.0, generator=gen)
        out.append(r.images[0])
    return out

def main():
    args = parse_args()
    seed_all(args.seed)
    os.makedirs(args.outdir, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    txt2img = build_txt2img(device)
    attach_lora(txt2img, "ckpts/lora")

    # Optional refine pipeline
    img2img = build_img2img(device) if args.refine512 else None
    if img2img: attach_lora(img2img, "ckpts/lora")

    scores = [int(s.strip()) for s in args.scores.split(",") if s.strip() != ""]
    print(f"[info] scores={scores} steps={args.steps} cfg={args.cfg} size={args.width}x{args.height}")

    if args.grid:
        ld_vals = [float(x) for x in args.ld_values.split(",")]
        print(f"[grid] LD sweep: {ld_vals}")
        for s in scores:
            prompt = prompt_from_score(s)
            row_imgs = []
            for ld in ld_vals:
                cb = drift_cb_factory(ld)
                g = torch.Generator(device=device).manual_seed(args.seed + s * 1000 + int(ld * 1000))
                out = txt2img(
                    prompt=prompt,
                    num_inference_steps=args.steps,
                    guidance_scale=args.cfg,
                    height=args.height, width=args.width,
                    generator=g,
                    callback_on_step_end=cb,
                    callback_on_step_end_tensor_inputs=["latents"],
                ).images[0]
                row_imgs.append(out)
            if args.refine512:
                row_imgs = refine_512(row_imgs, img2img, steps=args.refine_steps, strength=args.refine_strength, seed=args.seed+777)

            strip = tile(row_imgs, cols=len(row_imgs))
            strip.save(os.path.join(args.outdir, f"score{s}_ld_strip.png"))
        print("[done] grid strips written to", args.outdir)
        return

    # Non-grid: generate per-score N images with a single LD value
    cb = drift_cb_factory(args.ld)
    for s in scores:
        imgs = []
        prompt = prompt_from_score(s)
        for i in range(args.per_score):
            g = torch.Generator(device=device).manual_seed(args.seed + s * 1000 + i)
            img = txt2img(
                prompt=prompt,
                num_inference_steps=args.steps,
                guidance_scale=args.cfg,
                height=args.height, width=args.width,
                generator=g,
                callback_on_step_end=cb,
                callback_on_step_end_tensor_inputs=["latents"],
            ).images[0]
            imgs.append(img)

        if args.refine512:
            imgs = refine_512(imgs, img2img, steps=args.refine_steps, strength=args.refine_strength, seed=args.seed+555)

        # Save individuals and a grid
        paths = []
        for i, im in enumerate(imgs):
            fn = os.path.join(args.outdir, f"s{s}_ld{args.ld:.2f}_{i:03d}.png")
            im.save(fn); paths.append(fn)
        grid = tile(imgs, cols=min(4, len(imgs)))
        grid.save(os.path.join(args.outdir, f"s{s}_ld{args.ld:.2f}_grid.png"))
    print("[done] samples written to", args.outdir)

if __name__ == "__main__":
    main()
