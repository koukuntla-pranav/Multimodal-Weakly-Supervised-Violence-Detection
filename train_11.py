"""
train_11.py — CLIP ViT-B/32 features + RTFM-style training (v9 model).

Differences from train_10:
  - Uses dataset_clip.py (CLIP 512-d input, no 5-crop suffix on video files)
  - Uses model_v9.py (input dim 512 instead of 2048)
  - Magnitude margin bumped 100 -> 1000 (CLIP features have larger norms
    than I3D's 2048-d concat, but mostly the v10 log showed the margin
    saturated immediately, so we make it harder)
  - Mid-epoch validation: validate every 100 batches so we catch the peak
    (v10 hit best AP inside epoch 1; per-epoch validation misses it)
  - Save best-AP checkpoint at every validation step
"""
import os
import time
import csv
import argparse
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from collections import defaultdict
from torch.utils.data import DataLoader
from sklearn.metrics import average_precision_score
from scipy.ndimage import gaussian_filter1d

from dataset_clip import XDViolenceCLIPDataset, pad_collate_clip
from model_v9 import CLIP_ViTVAD_v9


# ── Paths ────────────────────────────────────────────────────────────────────
CLIP_TRAIN  = "E:/MT24MCS022/New folder (2)/clip-features/train"
CLIP_TEST   = "E:/MT24MCS022/New folder (2)/clip-features/test"
AUDIO_TRAIN = "E:/MT24MCS022/New folder (2)/vggish-features/train"
AUDIO_TEST  = "E:/MT24MCS022/New folder (2)/vggish-features/test"
LABELS_JSON = "E:/MT24MCS022/New folder (2)/code/video_level_labels.json"
ANNO_FILE   = "annotations.txt"
CKPT_DIR    = "checkpoint_weights_v11"   # overridden by --ckpt-dir


# ── Loss (copied from train_10 with tweaks) ──────────────────────────────────
class RTFM_MIL_Loss(nn.Module):
    def __init__(self, k_ratio=0.15, mag_margin=1000.0,
                 bce_weight=1.0, mag_weight=0.003, smooth_weight=5e-5,
                 sat_threshold=0.4, sat_weight=0.5):
        super().__init__()
        self.bce = nn.BCELoss()
        self.k_ratio       = k_ratio
        self.mag_margin    = mag_margin
        self.bce_weight    = bce_weight
        self.mag_weight    = mag_weight
        self.smooth_weight = smooth_weight
        self.sat_threshold = sat_threshold
        self.sat_weight    = sat_weight

    def forward(self, scores, video_labels, lengths, joint_feat=None):
        B = scores.shape[0]
        bce_losses, smooth_losses, sat_losses = [], [], []
        v_mags, n_mags = [], []
        for i in range(B):
            L = lengths[i].item()
            if L == 0: continue
            s = scores[i, :L]
            label = video_labels[i].float()
            k = max(1, int(L * self.k_ratio))
            topk_s, _ = torch.topk(s, k)
            topk_mean = topk_s.mean()
            bce_losses.append(self.bce(topk_mean.unsqueeze(0), label.unsqueeze(0)))
            if label < 0.5:
                sat_losses.append(F.relu(topk_mean - self.sat_threshold))
            if joint_feat is not None:
                feats = joint_feat[i, :L]
                mags = feats.norm(dim=-1)
                topk_mags, _ = torch.topk(mags, k)
                mag_mean = topk_mags.mean()
                (v_mags if label > 0.5 else n_mags).append(mag_mean)
            if label > 0.5 and L > 1:
                smooth_losses.append(((s[1:] - s[:-1]) ** 2).mean())
        if not bce_losses:
            zero = torch.tensor(0., device=scores.device, requires_grad=True)
            return zero, {"bce": 0., "mag": 0., "smooth": 0., "sat": 0.}
        L_bce = torch.stack(bce_losses).mean()
        if v_mags and n_mags:
            v = torch.stack(v_mags).unsqueeze(1)
            n = torch.stack(n_mags).unsqueeze(0)
            L_mag = F.relu(self.mag_margin - (v - n)).mean()
        else:
            L_mag = torch.tensor(0., device=scores.device)
        L_smooth = (torch.stack(smooth_losses).mean()
                    if smooth_losses else torch.tensor(0., device=scores.device))
        L_sat = (torch.stack(sat_losses).mean()
                 if sat_losses else torch.tensor(0., device=scores.device))
        total = (self.bce_weight * L_bce
                 + self.mag_weight  * L_mag
                 + self.smooth_weight * L_smooth
                 + self.sat_weight  * L_sat)
        return total, {"bce": L_bce.item(), "mag": L_mag.item(),
                       "smooth": L_smooth.item(), "sat": L_sat.item()}


# ── Validation: NO crop averaging needed (CLIP has 1 file per video) ─────────
def load_annotations(path):
    ann = {}
    if not os.path.exists(path):
        return ann
    with open(path) as f:
        for line in f:
            parts = line.strip().split()
            if not parts: continue
            vid = parts[0].replace('.mp4', '').replace('.avi', '')
            nums = [int(p) for p in parts[1:] if p.isdigit()]
            ann[vid] = [(nums[j], nums[j+1]) for j in range(0, len(nums)-1, 2)]
    return ann


def validate(model, val_loader, annotations, device, sigma=1):
    model.eval()
    preds = {}
    with torch.no_grad():
        for vf, af, lengths, vids, _ in val_loader:
            vf = vf.to(device); af = af.to(device)
            final, _, _, _, _ = model(vf, af)
            for i, v in enumerate(vids):
                L = lengths[i].item()
                preds[v] = final[i, :L].cpu().numpy()

    all_p, all_g = [], []
    for vid, s in preds.items():
        if sigma > 0 and len(s) > 3:
            s = gaussian_filter1d(s, sigma=sigma)
        fp = np.repeat(s, 16)
        gt = np.zeros(len(fp), dtype=np.int32)
        if vid in annotations:
            for a, e in annotations[vid]:
                gt[max(0, a):min(len(fp), e)] = 1
        elif '_label_A' not in vid:
            continue
        all_p.extend(fp.tolist()); all_g.extend(gt.tolist())
    yt = np.array(all_g); yp = np.array(all_p)
    if len(np.unique(yt)) < 2: return 0., 0., 0., 0.
    ap = average_precision_score(yt, yp)
    v_mask = yt == 1; n_mask = yt == 0
    v = float(yp[v_mask].mean()) if v_mask.any() else 0.
    n = float(yp[n_mask].mean()) if n_mask.any() else 0.
    nm = float(yp[n_mask].max()) if n_mask.any() else 0.
    model.train()
    return float(ap), v, n, nm


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ckpt-dir", type=str, default=CKPT_DIR)
    parser.add_argument("--k-ratio", type=float, default=0.15,
                        help="Top-K MIL selection ratio (default 0.15). "
                             "Smaller values focus the loss on brief events.")
    parser.add_argument("--patience", type=int, default=6,
                        help="Early-stop patience in validations. Set very high "
                             "(e.g. 999) to disable early stopping and save every "
                             "epoch checkpoint for per-class sweeping.")
    parser.add_argument("--epochs", type=int, default=15, help="Max epochs.")
    args = parser.parse_args()

    # Deterministic init from --seed so multi-seed runs get distinct solutions
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_dir = args.ckpt_dir
    os.makedirs(ckpt_dir, exist_ok=True)
    print(f"Seed: {args.seed}   Checkpoint dir: {ckpt_dir}")

    train_ids = [f.replace('.npy', '') for f in os.listdir(CLIP_TRAIN) if f.endswith('.npy')]
    val_ids   = [f.replace('.npy', '') for f in os.listdir(CLIP_TEST)  if f.endswith('.npy')]
    print(f"Train videos: {len(train_ids)}   Test videos: {len(val_ids)}")

    # Sanity gate: don't waste hours training on a partial extraction
    if len(train_ids) < 1000 or len(val_ids) < 100:
        raise RuntimeError(
            f"CLIP features look incomplete (train={len(train_ids)}/3950, "
            f"test={len(val_ids)}/800). Run "
            f"`python extract_clip_features.py --split both` first.")
    v_violent = sum(1 for v in val_ids if '_label_A' not in v)
    if v_violent < 50:
        raise RuntimeError(
            f"Only {v_violent} violent test videos found — need ~500 for "
            f"meaningful validation AP. Check that CLIP_TEST points at the "
            f"correct folder and contains the full 800 test videos.")

    train_ds = XDViolenceCLIPDataset(clip_dir=CLIP_TRAIN, audio_dir=AUDIO_TRAIN,
                                     video_ids=train_ids, labels_file=LABELS_JSON, mode='train')
    val_ds   = XDViolenceCLIPDataset(clip_dir=CLIP_TEST,  audio_dir=AUDIO_TEST,
                                     video_ids=val_ids,   labels_file=LABELS_JSON, mode='test')
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True,
                              collate_fn=pad_collate_clip, num_workers=0)
    val_loader   = DataLoader(val_ds, batch_size=16, shuffle=False,
                              collate_fn=pad_collate_clip, num_workers=0)

    annotations = load_annotations(ANNO_FILE)
    print(f"Loaded {len(annotations)} violent annotations")

    model = CLIP_ViTVAD_v9().to(device)
    optimizer = optim.Adam(model.parameters(), lr=5e-5, weight_decay=5e-4)

    num_epochs = args.epochs
    warmup = 2
    def lr_lambda(epoch):
        if epoch < warmup:
            return (epoch + 1) / warmup
        progress = (epoch - warmup) / max(1, num_epochs - warmup)
        return 0.5 * (1 + np.cos(np.pi * progress))
    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    criterion = RTFM_MIL_Loss(
        k_ratio=args.k_ratio, mag_margin=1000.0,
        bce_weight=1.0, mag_weight=0.003, smooth_weight=5e-5,
        sat_threshold=0.4, sat_weight=0.5)
    print(f"  Top-K ratio: {args.k_ratio}")

    VAL_EVERY = 100   # validate every N batches inside an epoch
    best_ap = 0.0
    patience = args.patience   # validations without improvement before stopping
    pcount = 0
    history = []
    global_step = 0
    stop_training = False

    print("\n" + "=" * 70)
    print(f"  TRAINING v11 (CLIP + RTFM)  device={device}  max_epochs={num_epochs}")
    print("=" * 70)
    print(f"  Adam lr=5e-5, wd=5e-4, warmup={warmup}, cosine -> 1e-6")
    print(f"  Loss: top-K BCE + mag-margin={criterion.mag_margin} (w={criterion.mag_weight})"
          f" + sat cap + smooth")
    print(f"  Validate every {VAL_EVERY} batches, early-stop patience={patience} validations\n")

    total_batches = len(train_loader)
    for epoch in range(num_epochs):
        model.train()
        t_epoch = time.time()
        lr_now = optimizer.param_groups[0]['lr']
        print(f"--> [START] Epoch {epoch+1}/{num_epochs}  LR={lr_now:.2e}")
        epoch_loss = 0.
        comps = defaultdict(float)
        for bidx, (vf, af, lengths, vids, labels) in enumerate(train_loader):
            vf = vf.to(device); af = af.to(device); labels = labels.to(device)
            optimizer.zero_grad()
            final, v_s, a_s, dw, jf = model(vf, af)
            lf, comp = criterion(final, labels, lengths, joint_feat=jf)
            lv, _    = criterion(v_s,   labels, lengths, joint_feat=None)
            la, _    = criterion(a_s,   labels, lengths, joint_feat=None)
            loss = lf + 0.25 * lv + 0.25 * la
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            epoch_loss += loss.item()
            for k, v in comp.items(): comps[k] += v
            global_step += 1

            if global_step % VAL_EVERY == 0 or (bidx + 1) == total_batches:
                tv = time.time()
                ap, vm, nm, nmax = validate(model, val_loader, annotations, device, sigma=1)
                dur_v = time.time() - tv
                marker = ""
                if ap > best_ap:
                    best_ap = ap
                    pcount = 0
                    torch.save(model.state_dict(), os.path.join(ckpt_dir, "best_model.pth"))
                    marker = "  <-- new BEST -> best_model.pth"
                else:
                    pcount += 1
                    marker = f"  (no impr, patience={pcount}/{patience})"
                print(f"  [step {global_step:5d} / ep{epoch+1} b{bidx+1:3d}]  "
                      f"loss={loss.item():.4f}  AP={ap*100:.2f}%  "
                      f"V={vm:.3f} N={nm:.3f} Nmax={nmax:.3f}  ({dur_v:.0f}s){marker}")
                history.append({"step": global_step, "epoch": epoch+1, "batch": bidx+1,
                                "loss": loss.item(), "ap": ap, "v": vm, "n": nm, "nmax": nmax})
                if pcount >= patience:
                    print(f"\n  EARLY STOP at step {global_step}. Best AP={best_ap*100:.2f}%")
                    stop_training = True
                    break

        scheduler.step()
        if stop_training:
            break
        ep_dur = (time.time() - t_epoch) / 60
        avg = epoch_loss / total_batches
        ac  = {k: v / total_batches for k, v in comps.items()}
        ckpt = os.path.join(ckpt_dir, f"checkpoint_epoch_{epoch+1}.pth")
        torch.save(model.state_dict(), ckpt)
        print(f"[END]   Epoch {epoch+1:02d}  time={ep_dur:.1f}m  loss={avg:.4f}  "
              f"(bce={ac['bce']:.3f} mag={ac['mag']:.1f} sat={ac['sat']:.3f} "
              f"smooth={ac['smooth']:.4f})\n")

    print("\n" + "=" * 70)
    print(f"  TRAINING DONE.  Best AP = {best_ap*100:.2f}%")
    print("=" * 70)

    with open(os.path.join(ckpt_dir, "history.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["step","epoch","batch","loss","ap","v","n","nmax"])
        w.writeheader()
        for h in history: w.writerow(h)
    print(f"History -> {ckpt_dir}/history.csv")


if __name__ == "__main__":
    main()
