import torch

BASE_MODEL = "runwayml/stable-diffusion-v1-5"   # good starting point

def prompt_from_score(score: float):
    # Keep the phrasing fixed across training/generation
    return f"hand x-ray, PA view, arthritis score: {float(score):.1f}"

def seed_all(s: int):
    import random, numpy as np
    random.seed(s); np.random.seed(s)
    torch.manual_seed(s); torch.cuda.manual_seed_all(s)
