# scripts/finetune_lora_latents.py  (TIMED, FIXED IMPORTS)
import os, time, glob, numpy as np, pandas as pd
from tqdm import tqdm
import torch
from torch.utils.data import Dataset, DataLoader
from accelerate import Accelerator
from transformers import AutoTokenizer, CLIPTextModel
from diffusers import UNet2DConditionModel, DDPMScheduler
from diffusers.optimization import get_cosine_schedule_with_warmup
from diffusers.utils.torch_utils import randn_tensor
from peft import LoraConfig, get_peft_model
from common import BASE_MODEL, prompt_from_score, seed_all

# ---- Speed knobs ----
torch.backends.cudnn.benchmark = True
torch.backends.cuda.matmul.allow_tf32 = True  # harmless if unsupported
# Prefer SDPA mem-efficient kernels (new API; ignore if not available)
try:
    from torch.nn.attention import sdpa_kernel
    sdpa_kernel(enable_flash=False, enable_mem_efficient=True, enable_math=False)
except Exception:
    pass

BATCH_SIZE  = int(os.getenv("BATCH_SIZE",  "8"))
TOTAL_STEPS = int(os.getenv("TOTAL_STEPS", "200"))  # smaller default to confirm progress

def t(): return time.perf_counter()

class LatentFileDataset(Dataset):
    def __init__(self, csv_path, split, lat_dir):
        df = pd.read_csv(csv_path)
        self.df = df[df["split"] == split].reset_index(drop=True)
        shards = sorted(glob.glob(os.path.join(lat_dir, f"{split}_*.npz")))
        assert shards, f"No latent shards in {lat_dir} for split={split}"
        self.latents, self.prompts = [], []
        for fn in shards:
            z = np.load(fn, allow_pickle=True)
            self.latents.append(torch.from_numpy(z["latents"]))   # CPU fp16 [N,4,h,w]
            self.prompts.extend([prompt_from_score(float(s)) for _, s in z["meta"]])
        self.latents = torch.cat(self.latents, dim=0)
        assert len(self.latents) == len(self.prompts)
        print(f"Loaded latents: {tuple(self.latents.shape)} for split={split}")
    def __len__(self): return len(self.prompts)
    def __getitem__(self, i): return self.latents[i], self.prompts[i]

def main():
    seed_all(42)
    accel  = Accelerator(gradient_accumulation_steps=1, mixed_precision="fp16")
    device = accel.device
    print("device:", device, "cuda:", torch.cuda.is_available())

    # ----- Text encoder (fp16) -----
    t0 = t()
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, subfolder="tokenizer", use_fast=False)
    text_encoder = CLIPTextModel.from_pretrained(
        BASE_MODEL, subfolder="text_encoder", torch_dtype=torch.float16
    ).to(device)
    print(f"[load] tokenizer+CLIP: {t()-t0:.2f}s")

    # ----- UNet (fp16) + PEFT LoRA -----
    t0 = t()
    unet = UNet2DConditionModel.from_pretrained(
        BASE_MODEL, subfolder="unet", torch_dtype=torch.float16
    ).to(device)
    unet.to(memory_format=torch.channels_last)
    try:
        unet.enable_xformers_memory_efficient_attention()
        print("xFormers: ON")
    except Exception:
        print("xFormers: OFF (using SDPA if available)")
    lora = LoraConfig(r=8, lora_alpha=8, init_lora_weights="gaussian",
                      target_modules=["to_k","to_q","to_v","to_out.0"])
    unet = get_peft_model(unet, lora)
    unet.print_trainable_parameters()
    print(f"[load] UNet+LoRA: {t()-t0:.2f}s")

    # ----- Optimizer / scheduler -----
    trainable = [p for p in unet.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=1e-4, weight_decay=1e-4)
    sched = DDPMScheduler.from_pretrained(BASE_MODEL, subfolder="scheduler")

    # ----- Data -----
    ds = LatentFileDataset("data/metadata.csv", "train", "data/latents")
    dl = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=False)

    total_steps = min(TOTAL_STEPS, len(dl)*20)
    warmup = int(0.05 * total_steps)
    lr_sched = get_cosine_schedule_with_warmup(opt, warmup, total_steps)

    # ----- Prepare -----
    text_encoder.requires_grad_(False)
    unet, opt, dl, text_encoder = accel.prepare(unet, opt, dl, text_encoder)
    text_encoder.to(device, dtype=torch.float16)

    # ---- Cache unique prompt embeddings (removes per-step CLIP cost)
    print("Caching text embeddings...")
    uniq = list(sorted(set(ds.prompts)))
    prompt2enc = {}
    with torch.inference_mode():
        for ptxt in uniq:
            toks = tokenizer([ptxt], padding="max_length", truncation=True,
                             max_length=tokenizer.model_max_length, return_tensors="pt").to(device)
            e = text_encoder(input_ids=toks["input_ids"], attention_mask=toks["attention_mask"])[0]  # (1,77,768)
            prompt2enc[ptxt] = e.squeeze(0).contiguous()
    print(f"Cached {len(prompt2enc)} prompts.")

    # ---- Warm-up: single forward to trigger kernel selection
    lat0, prom0 = next(iter(dl))
    with torch.no_grad():
        latW = lat0.to(device, dtype=torch.float16, memory_format=torch.channels_last)
        bsz = latW.shape[0]
        tt  = torch.randint(0, sched.config.num_train_timesteps, (bsz,), device=device).long()
        noi = randn_tensor(latW.shape, device=device, dtype=latW.dtype)
        nzy = sched.add_noise(latW, noi, tt)
        enc = torch.stack([prompt2enc[p] for p in prom0], 0).to(device=device, dtype=torch.float16)
        torch.cuda.synchronize(); t_w = t()
        _ = unet(nzy, tt, encoder_hidden_states=enc).sample
        torch.cuda.synchronize(); print(f"[warmup] UNet forward: {t()-t_w:.2f}s")

    # ---- Train
    step = 0
    pbar = tqdm(total=total_steps, disable=not accel.is_local_main_process)
    while step < total_steps:
        for lat, prompts in dl:
            step += 1
            t_step = t()
            with accel.accumulate(unet):
                lat = lat.to(device=device, dtype=torch.float16, memory_format=torch.channels_last)
                bsz = lat.shape[0]
                tt  = torch.randint(0, sched.config.num_train_timesteps, (bsz,), device=device).long()
                noi = randn_tensor(lat.shape, device=device, dtype=lat.dtype)
                nzy = sched.add_noise(lat, noi, tt)

                enc = torch.stack([prompt2enc[p] for p in prompts], 0).to(device=device, dtype=torch.float16)
                pred = unet(nzy, tt, encoder_hidden_states=enc).sample
                loss = torch.mean((pred - noi) ** 2)

                accel.backward(loss)
                opt.step(); lr_sched.step(); opt.zero_grad()

            if accel.is_local_main_process:
                if step <= 5:
                    torch.cuda.synchronize()
                    print(f"[step {step}] total {t()-t_step:.2f}s | loss {loss.item():.4f}")
                if step % 50 == 0:
                    pbar.set_description(f"step {step} | loss {loss.item():.4f}")
            pbar.update(1)
            if step >= total_steps:
                break

    if accel.is_local_main_process:
        accel.unwrap_model(unet).save_pretrained("ckpts/lora")
        print("Saved LoRA to ckpts/lora")

if __name__ == "__main__":
    main()
