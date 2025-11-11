# scripts/preencode_latents.py
import os, io, math, numpy as np, pandas as pd, torch
from tqdm import tqdm
from PIL import Image, UnidentifiedImageError
from diffusers import AutoencoderKL

CSV      = "data/metadata.csv"
OUT_DIR  = "data/latents"
MODEL_ID = "runwayml/stable-diffusion-v1-5"
SHARD_N  = 256     # how many images per .npz shard (tweak as you like)
IMG_SIDE = 256     # whatever you used in preprocess.py (must match)

os.makedirs(OUT_DIR, exist_ok=True)

def load_rgb_01(path):
    # robust loader; returns (3,H,W) float32 in [-1,1]
    with Image.open(path) as im:
        im = im.convert("RGB")
        im = im.resize((IMG_SIDE, IMG_SIDE), Image.BILINEAR)  # no-op if already 512
        arr = np.asarray(im, dtype=np.float32) / 127.5 - 1.0
        return np.transpose(arr, (2, 0, 1))  # (3,H,W)

def main():
    assert os.path.exists(CSV), f"Missing {CSV}"
    df = pd.read_csv(CSV)
    assert "preproc_path" in df.columns, "Run scripts/preprocess.py first (needs preproc_path)."

    # Load VAE in fp32 on GPU (use torch_dtype here)
    vae = AutoencoderKL.from_pretrained(
        MODEL_ID, subfolder="vae", torch_dtype=torch.float32
    ).to("cuda")
    vae.eval()

    for split in ["train", "val", "test"]:
        sub = df[df["split"] == split].reset_index(drop=True)
        if sub.empty:
            continue
        print(f"[{split}] {len(sub)} images")

        lat_buf, meta_buf = [], []
        shard_idx = 0

        with torch.no_grad():
            for i, r in tqdm(sub.iterrows(), total=len(sub), desc=split):
                p = r["preproc_path"]
                try:
                    x = load_rgb_01(p)                               # (3,H,W) float32 [-1,1]
                except (FileNotFoundError, UnidentifiedImageError, OSError) as e:
                    print(f"[WARN] Skipping unreadable image: {p} ({e})")
                    continue

                xt = torch.from_numpy(x).unsqueeze(0).to("cuda", dtype=torch.float32)  # (1,3,H,W)
                z  = vae.encode(xt).latent_dist.sample() * 0.18215                     # (1,4,H/8,W/8)
                z  = z.squeeze(0).to(dtype=torch.float16, device="cpu").numpy()        # store fp16 to save space

                lat_buf.append(z)
                meta_buf.append((p, float(r["score"])))

                # write a shard periodically
                if len(lat_buf) >= SHARD_N:
                    np.savez_compressed(
                        os.path.join(OUT_DIR, f"{split}_{shard_idx:04d}.npz"),
                        latents=np.stack(lat_buf, 0),   # [N,4,h,w] fp16
                        meta=np.array(meta_buf, dtype=object),
                    )
                    shard_idx += 1
                    lat_buf, meta_buf = [], []

            # flush remainder
            if lat_buf:
                np.savez_compressed(
                    os.path.join(OUT_DIR, f"{split}_{shard_idx:04d}.npz"),
                    latents=np.stack(lat_buf, 0),
                    meta=np.array(meta_buf, dtype=object),
                )

    print("Done. Latent shards in:", OUT_DIR)

if __name__ == "__main__":
    main()
