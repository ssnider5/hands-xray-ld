# scripts/finetune_lora.py
import os
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

import torch
from torch.utils.data import Dataset, DataLoader
from accelerate import Accelerator

from transformers import AutoTokenizer, CLIPTextModel
from diffusers import AutoencoderKL, UNet2DConditionModel, DDPMScheduler
from diffusers.optimization import get_cosine_schedule_with_warmup
from diffusers.utils.torch_utils import randn_tensor
from peft import LoraConfig, get_peft_model

from common import BASE_MODEL, prompt_from_score, seed_all


# -----------------------
# Dataset
# -----------------------
class XRDataset(Dataset):
    def __init__(self, csv_path, split):
        df = pd.read_csv(csv_path)
        self.df = df[df["split"] == split].reset_index(drop=True)

    def __len__(self): return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        img = Image.open(r["preproc_path"]).convert("RGB")
        arr = (np.array(img).astype(np.float32) / 127.5) - 1.0  # [-1,1]
        x = torch.from_numpy(arr).permute(2, 0, 1)              # (3,H,W)
        prompt = prompt_from_score(r["score"])
        return x, prompt


def main():
    seed_all(42)

    out_dir = "ckpts/lora"
    os.makedirs(out_dir, exist_ok=True)

    accelerator = Accelerator(gradient_accumulation_steps=1, mixed_precision="fp16")
    device = accelerator.device

    print("device:", accelerator.device)
    print("cuda_is_available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("gpu_name:", torch.cuda.get_device_name(0))
        print("allocated_MB:", torch.cuda.memory_allocated()/1e6, "reserved_MB:", torch.cuda.memory_reserved()/1e6)


    # -----------------------
    # Load base components
    # -----------------------
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, subfolder="tokenizer", use_fast=False)

    # fp16 for text encoder & UNet
    text_encoder = CLIPTextModel.from_pretrained(
        BASE_MODEL, subfolder="text_encoder", torch_dtype=torch.float16
    ).to(device)

    unet = UNet2DConditionModel.from_pretrained(
        BASE_MODEL, subfolder="unet", torch_dtype=torch.float16
    ).to(device)

    # fp32 for VAE encode path
    vae = AutoencoderKL.from_pretrained(
        BASE_MODEL, subfolder="vae", torch_dtype=torch.float32
    ).to(device)

    # -----------------------
    # Attach LoRA using PEFT
    # -----------------------
    lora_config = LoraConfig(
        r=8,
        lora_alpha=8,
        init_lora_weights="gaussian",
        target_modules=["to_k", "to_q", "to_v", "to_out.0"],
    )
    
    unet = get_peft_model(unet, lora_config)
    unet.print_trainable_parameters()

    # -----------------------
    # Optimizer / scheduler
    # -----------------------
    # Only optimize LoRA parameters
    trainable_params = [p for p in unet.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable_params, lr=1e-4, weight_decay=1e-4)
    noise_scheduler = DDPMScheduler.from_pretrained(BASE_MODEL, subfolder="scheduler")

    # -----------------------
    # Data
    # -----------------------
    train_set = XRDataset("data/metadata.csv", split="train")
    dl = DataLoader(
        train_set,
        batch_size=4,
        shuffle=True,
        num_workers=0,          # <— set to 0 on Windows
        pin_memory=False,       # avoid that warning & no-op on CPU
        persistent_workers=False
    )


    total_steps = 2500
    warmup = int(0.05 * total_steps)
    lr_sched = get_cosine_schedule_with_warmup(opt, num_warmup_steps=warmup, num_training_steps=total_steps)

    # Freeze base weights
    vae.requires_grad_(False)
    text_encoder.requires_grad_(False)

    # Prepare with accelerate
    unet, opt, dl, text_encoder, vae = accelerator.prepare(
        unet, opt, dl, text_encoder, vae
    )

    # re-pin dtypes after prepare (safety)
    vae.to(device, dtype=torch.float32)
    text_encoder.to(device, dtype=torch.float16)

    step = 0
    pbar = tqdm(total=total_steps, disable=not accelerator.is_local_main_process)

    while step < total_steps:
        for x, prompts in dl:
            step += 1

            with accelerator.accumulate(unet):
                # ---- text encode (fp16) ----
                tokens = tokenizer(
                    list(prompts),
                    padding="max_length",
                    truncation=True,
                    max_length=tokenizer.model_max_length,
                    return_tensors="pt",
                ).to(device)

                enc = text_encoder(
                    input_ids=tokens["input_ids"],
                    attention_mask=tokens["attention_mask"],
                )[0].to(torch.float16)  # (B,77,768)

                # ---- VAE encode (fp32) -> latents fp16 ----
                x = x.to(device, dtype=torch.float32)
                with torch.autocast(device_type="cuda", enabled=False):
                    latents32 = vae.encode(x).latent_dist.sample()
                latents32 = latents32 * 0.18215
                latents = latents32.to(torch.float16)

                # ---- noise + timestep ----
                bsz = latents.shape[0]
                t = torch.randint(0, noise_scheduler.config.num_train_timesteps, (bsz,), device=device).long()
                noise = randn_tensor(latents.shape, device=device, dtype=latents.dtype)
                noisy_latents = noise_scheduler.add_noise(latents, noise, t)

                # ---- UNet prediction (fp16) ----
                pred = unet(noisy_latents, t, encoder_hidden_states=enc).sample
                loss = torch.mean((pred - noise) ** 2)

                accelerator.backward(loss)
                opt.step(); lr_sched.step(); opt.zero_grad()

            if accelerator.is_local_main_process and step % 100 == 0:
                pbar.set_description(f"step {step} | loss {loss.item():.4f}")
            pbar.update(1)
            if step >= total_steps:
                break

    if accelerator.is_local_main_process:
        # Save LoRA weights using PEFT
        unwrapped_unet = accelerator.unwrap_model(unet)
        unwrapped_unet.save_pretrained(out_dir)
        print("Saved LoRA to:", out_dir)


if __name__ == "__main__":
    main()