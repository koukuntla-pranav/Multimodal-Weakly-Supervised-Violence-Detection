"""
Compute CLIP text-encoder embeddings for our anomaly prompts ONCE
and save them as .npy so training doesn't need to load the text model.
Output: prompt_embeds.npz with arrays 'normal' (1,512) and 'anomaly' (N,512).
"""
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'
import torch
import numpy as np
from transformers import CLIPModel, CLIPProcessor

from model_v10_textprompt import PROMPT_NORMAL, PROMPT_ANOMALY

MODEL_ID = "openai/clip-vit-base-patch32"
OUT      = "prompt_embeds.npz"


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading {MODEL_ID} text encoder ...")
    model = CLIPModel.from_pretrained(MODEL_ID).to(device).eval()
    processor = CLIPProcessor.from_pretrained(MODEL_ID, use_fast=True)

    def encode(prompts):
        with torch.no_grad():
            inputs = processor(text=prompts, return_tensors="pt", padding=True).to(device)
            out = model.get_text_features(**inputs)
        return out.cpu().numpy().astype(np.float32)

    print("Encoding normal prompts:")
    for p in PROMPT_NORMAL:  print(f"  - {p!r}")
    e_normal = encode(PROMPT_NORMAL)

    print("Encoding anomaly prompts:")
    for p in PROMPT_ANOMALY: print(f"  - {p!r}")
    e_anomaly = encode(PROMPT_ANOMALY)

    np.savez(OUT, normal=e_normal, anomaly=e_anomaly)
    print(f"\nSaved -> {OUT}")
    print(f"  normal  shape={e_normal.shape}")
    print(f"  anomaly shape={e_anomaly.shape}")


if __name__ == "__main__":
    main()
