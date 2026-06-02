"""
generate_pseudo_labels.py — Use the v11+v12 ensemble as a teacher to
produce per-snippet pseudo-labels on the TRAINING set.

For each training video, we save a .npy of shape (T,) with values:
   1.0 = high-confidence pseudo-violent (teacher score >= HIGH_THR)
   0.0 = high-confidence pseudo-normal  (teacher score <= LOW_THR)
   -1.0 = uncertain (loss masks these out)

NOTE: For NORMAL training videos (`_label_A`), we never assign 1.0
(no violent frames possible). For VIOLENT videos, we keep both.

Output: pseudo_labels/<video_id>.npy
"""
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

import time
import torch
import numpy as np
from torch.utils.data import DataLoader

from dataset_clip import XDViolenceCLIPDataset, pad_collate_clip
from model_v9 import CLIP_ViTVAD_v9
from model_v10_textprompt import CLIP_TextPrompt_v10


CLIP_TRAIN  = "E:/MT24MCS022/New folder (2)/clip-features/train"
AUDIO_TRAIN = "E:/MT24MCS022/New folder (2)/vggish-features/train"
LABELS_JSON = "E:/MT24MCS022/New folder (2)/code/video_level_labels.json"
PROMPT_NPZ  = "prompt_embeds.npz"
OUT_DIR     = "pseudo_labels"

V11_CKPT    = "checkpoint_weights_v11/best_model.pth"
V12_CKPT    = "checkpoint_weights_v12/best_model.pth"

HIGH_THR    = 0.85       # >= this is pseudo-violent
LOW_THR     = 0.15       # <= this is pseudo-normal
W_V11       = 0.5        # ensemble weight v11
W_V12       = 0.5        # ensemble weight v12
CHUNK_T     = 2000       # split videos longer than this into chunks
                          # (model PE caps at max_len=10000; long videos also
                          #  blow up attention memory)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    os.makedirs(OUT_DIR, exist_ok=True)

    # Load both teachers
    print("Loading v11 (CLIP+RTFM)...")
    v11 = CLIP_ViTVAD_v9().to(device)
    sd = torch.load(V11_CKPT, map_location='cpu')
    sd = {k: v for k, v in sd.items() if 'pe' not in k}
    v11.load_state_dict(sd, strict=False); v11.eval()

    print("Loading v12 (CLIP+text-prompt)...")
    pe = np.load(PROMPT_NPZ)
    pn = torch.tensor(pe['normal'],  dtype=torch.float32)
    pa = torch.tensor(pe['anomaly'], dtype=torch.float32)
    v12 = CLIP_TextPrompt_v10(prompt_embeds_normal=pn,
                              prompt_embeds_anomaly=pa).to(device)
    sd = torch.load(V12_CKPT, map_location='cpu')
    sd = {k: v for k, v in sd.items() if 'pe' not in k}
    v12.load_state_dict(sd, strict=False); v12.eval()

    train_ids = [f.replace('.npy', '') for f in os.listdir(CLIP_TRAIN) if f.endswith('.npy')]
    print(f"Train videos: {len(train_ids)}")
    ds = XDViolenceCLIPDataset(clip_dir=CLIP_TRAIN, audio_dir=AUDIO_TRAIN,
                                video_ids=train_ids, labels_file=LABELS_JSON, mode='test')
    loader = DataLoader(ds, batch_size=32, shuffle=False, collate_fn=pad_collate_clip,
                        num_workers=0)

    def _ensemble_scores(vf, af):
        """Run both teachers, return (B, T) ensemble score."""
        s11 = v11(vf, af)[0]
        s12 = v12(vf, af)[0]
        return W_V11 * s11 + W_V12 * s12

    def _infer_one_long(video_tensor, audio_tensor):
        """Chunked inference for one video — supports any T."""
        T = video_tensor.shape[0]
        if T <= CHUNK_T:
            vf = video_tensor.unsqueeze(0).to(device)
            af = audio_tensor.unsqueeze(0).to(device)
            return _ensemble_scores(vf, af)[0].cpu().numpy()
        # Long-video path: process in CHUNK_T-snippet chunks, concat scores.
        out = np.empty(T, dtype=np.float32)
        for start in range(0, T, CHUNK_T):
            end = min(start + CHUNK_T, T)
            vf = video_tensor[start:end].unsqueeze(0).to(device)
            af = audio_tensor[start:end].unsqueeze(0).to(device)
            s = _ensemble_scores(vf, af)[0].cpu().numpy()
            out[start:end] = s
        return out

    t0 = time.time()
    n_done = 0; n_skipped = 0; n_long = 0
    total_violent_frames = 0
    total_normal_frames = 0
    total_unknown_frames = 0

    # Resume-friendly path: iterate file-by-file instead of via DataLoader so
    # we can skip already-saved files cheaply and handle long videos one at
    # a time (no padded batches blowing up memory).
    with torch.no_grad():
        for idx, vid in enumerate(train_ids):
            out_path = os.path.join(OUT_DIR, f"{vid}.npy")
            if os.path.exists(out_path):
                n_skipped += 1
                continue
            # Load via the dataset object so audio alignment etc. is consistent.
            item = ds[idx]
            video_tensor, audio_tensor, length_tensor, vid_id, label_tensor = item
            L = video_tensor.shape[0]
            if L == 0:
                continue
            if L > CHUNK_T:
                n_long += 1
                if n_long <= 5 or n_long % 5 == 0:
                    print(f"  [long video] {vid[:55]:<55}  T={L} -> chunked", flush=True)

            s = _infer_one_long(video_tensor, audio_tensor)
            is_violent_video = "_label_A" not in vid
            pseudo = np.full(L, -1.0, dtype=np.float32)
            pseudo[s <= LOW_THR] = 0.0
            if is_violent_video:
                pseudo[s >= HIGH_THR] = 1.0
            np.save(out_path, pseudo)

            total_violent_frames += (pseudo == 1.0).sum()
            total_normal_frames  += (pseudo == 0.0).sum()
            total_unknown_frames += (pseudo == -1.0).sum()
            n_done += 1
            if n_done <= 5 or n_done % 500 == 0:
                pct_lab = 100 * (1 - (pseudo == -1.0).sum() / max(L, 1))
                print(f"  [{n_done:4d}+{n_skipped}/{len(train_ids)}] "
                      f"{vid[:55]:<55}  L={L}  labeled={pct_lab:.0f}%", flush=True)

    dt = time.time() - t0
    total = total_violent_frames + total_normal_frames + total_unknown_frames
    print(f"\nDone in {dt:.0f}s. Wrote {n_done} new files, skipped {n_skipped}, "
          f"chunked {n_long} long videos.")
    if total > 0:
        print(f"Frame stats over NEWLY-WRITTEN videos:")
        print(f"  pseudo-violent:  {total_violent_frames:>10}  ({100*total_violent_frames/total:.2f}%)")
        print(f"  pseudo-normal:   {total_normal_frames:>10}  ({100*total_normal_frames/total:.2f}%)")
        print(f"  unknown (mask):  {total_unknown_frames:>10}  ({100*total_unknown_frames/total:.2f}%)")
        print(f"  TOTAL frames :   {total:>10}")
    print(f"\nTotal pseudo-label files on disk: "
          f"{len([f for f in os.listdir(OUT_DIR) if f.endswith('.npy')])}")


if __name__ == "__main__":
    main()
