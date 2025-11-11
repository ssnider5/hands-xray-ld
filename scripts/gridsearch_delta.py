import os, math, pandas as pd, numpy as np
from PIL import Image
from tqdm import tqdm
import torch
from diffusers import StableDiffusionPipeline
from scripts.common import BASE_MODEL, prompt_from_score, seed_all
from scripts.utils_eval import score_pair

CSV = "data/metadata.csv"
LORA_DIR = "ckpts/lora"
OUT_ROOT = "synth/gridsearch_delta"
os.makedirs(OUT_ROOT, exist_ok=True)

def load_pipe():
    pipe = StableDiffusionPipeline.from_pretrained(
        BASE_MODEL, torch_dtype=torch.float16
    ).to("cuda")
    pipe.unet.load_attn_procs(LORA_DIR)
    pipe.set_progress_bar_config(disable=True)
    return pipe

@torch.no_grad()
def generate_one(pipe, prompt, delta, steps=30, guidance=5.0, seed=0):
    g = torch.Generator("cuda").manual_seed(seed)
    latents = torch.randn((1, pipe.unet.in_channels, 64, 64), generator=g, device="cuda", dtype=torch.float16)
    pipe.scheduler.set_timesteps(steps, device="cuda")
    cond = pipe._encode_prompt(prompt, device="cuda", num_images_per_prompt=1, do_classifier_free_guidance=(guidance>1))
    for t in pipe.scheduler.timesteps:
        noise_pred = pipe.unet(latents, t, encoder_hidden_states=cond).sample
        step = pipe.scheduler.step(noise_pred, t, latents)
        latents = step.prev_sample + delta  # <-- LD
    image = pipe.vae.decode(1/0.18215 * latents).sample
    image = pipe.image_processor.postprocess(image, output_type="pil")[0]
    return image

def main():
    seed_all(123)
    pipe = load_pipe()
    df = pd.read_csv(CSV)
    val = df[df["split"]=="val"].reset_index(drop=True)
    deltas = np.linspace(-0.2, 0.2, 11)

    # Use small subset for speed if you want
    val_small = val.sample(min(40, len(val)), random_state=123).reset_index(drop=True)

    best_delta, best_score = None, 1e9
    for delta in deltas:
        scores = []
        for i, r in tqdm(val_small.iterrows(), total=len(val_small), desc=f"δ={delta:+.2f}"):
            prompt = prompt_from_score(r["score"])
            img_gen = generate_one(pipe, prompt, delta, seed=i%7)
            img_real = Image.open(r["preproc_path"]).convert("RGB")

            scores.append(score_pair(np.array(img_gen), np.array(img_real)))
        mean_score = float(np.mean(scores))
        print(f"delta {delta:+.2f}  score {mean_score:.5f}")
        if mean_score < best_score:
            best_score, best_delta = mean_score, float(delta)

    with open(os.path.join(OUT_ROOT, "best_delta.txt"), "w") as f:
        f.write(str(best_delta))
    print("Best δ:", best_delta, "score:", best_score)

if __name__ == "__main__":
    main()
