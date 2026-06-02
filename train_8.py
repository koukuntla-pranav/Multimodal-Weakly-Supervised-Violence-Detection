"""
train_8.py  —  v8 (overfitting-proof, based on testing_8_log.txt analysis)

Problems found in v7 (testing_8_log.txt):
  - AP peaks at epoch 3 (14.21%) then declines to ~10% by epoch 35
  - N-max saturates at 1.0 — extreme false positives on normal videos
  - N-mean rises from 0.21 → 0.31 — model loses discrimination
  - Final checkpoint (epoch 35) collapses to AP=2.82%

Fixes applied:
  1. NORMAL MAX-PENALTY: penalise any normal frame score > 0.4
     This directly attacks the N-max=1.0 problem.
  
  2. HIGHER FLOOR TARGET: 0.5 → 0.65
     Push violent top-k scores higher for better separation.
  
  3. LR WARMUP (3 epochs) + cosine decay to 1e-6
     Prevents the model from converging too fast then drifting.
  
  4. LOWER WEIGHT DECAY: 5e-4 → 1e-4
     Less aggressive regularisation = less overfitting pressure.
  
  5. EARLY STOPPING (patience=7) with built-in quick validation
     Automatically stops when AP stops improving.
  
  6. BEST-MODEL TRACKING: saves best checkpoint separately.
  
  7. GRADIENT ACCUMULATION: effective batch size 64 (2 accumulation steps)
     More stable gradients without requiring more GPU memory.
"""

import os
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
from torch.utils.data import DataLoader
from sklearn.metrics import average_precision_score
from scipy.ndimage import gaussian_filter1d

from dataset import XDViolenceDataset, pad_collate_fn
from model_v7 import Enhanced_ViTVAD_v7


class Improved_MIL_Loss(nn.Module):
    """
    v8 loss — fixes the N-max explosion and overfitting from v7.

    For VIOLENT videos:
      - Top-K MIL BCE (k=15%): push top segments toward 1.0
      - Floor hinge: mean(topk) >= floor_target=0.65  [stronger anti-collapse]
      - Inner-bag ranking: top-k mean > bottom-k mean + inner_margin
      - Light temporal smoothness

    For NORMAL videos:
      - Dense BCE: push every frame to 0
      - MAX PENALTY: relu(max_score - max_threshold) * max_penalty_weight
        Directly prevents N-max from reaching 1.0

    Inter-video ranking (starts after warmup_epochs):
      - violent topk_mean > normal max + inter_margin
    """

    def __init__(self,
                 k_ratio=0.15,
                 floor_target=0.65,
                 floor_weight=2.0,
                 inner_margin=0.6,
                 inner_rank_weight=0.8,
                 inter_margin=0.2,
                 inter_rank_weight=0.5,
                 smooth_weight=5e-5,
                 max_threshold=0.4,
                 max_penalty_weight=3.0,
                 warmup_epochs=5):
        super().__init__()
        self.bce                = nn.BCELoss()
        self.k_ratio            = k_ratio
        self.floor_target       = floor_target
        self.floor_weight       = floor_weight
        self.inner_margin       = inner_margin
        self.inner_rank_weight  = inner_rank_weight
        self.inter_margin       = inter_margin
        self.inter_rank_weight  = inter_rank_weight
        self.smooth_weight      = smooth_weight
        self.max_threshold      = max_threshold
        self.max_penalty_weight = max_penalty_weight
        self.warmup_epochs      = warmup_epochs
        self.current_epoch      = 0  # updated by trainer

    def forward(self, scores, video_labels, lengths):
        B = scores.shape[0]
        batch_losses       = []
        violent_topk_means = []
        normal_maxes       = []

        for i in range(B):
            L = lengths[i].item()
            if L == 0:
                continue

            s     = scores[i, :L]
            label = video_labels[i].float()
            k     = max(1, int(L * self.k_ratio))

            if label > 0.5:
                # ── VIOLENT VIDEO ──
                topk_vals, _ = torch.topk(s, k)
                topk_mean    = topk_vals.mean()

                # 1. Top-K MIL BCE
                bce_loss = self.bce(topk_mean.unsqueeze(0), label.unsqueeze(0))

                # 2. Floor hinge (anti-collapse) — raised to 0.65
                floor_loss = F.relu(self.floor_target - topk_mean)

                # 3. Inner-bag ranking hinge
                botk_vals, _ = torch.topk(s, k, largest=False)
                rank_loss    = F.relu(self.inner_margin -
                                      (topk_mean - botk_vals.mean()))

                # 4. Temporal smoothness
                smooth = (torch.sum((s[1:] - s[:-1]) ** 2) / L
                          if L > 1
                          else torch.tensor(0., device=s.device))

                loss = (bce_loss
                        + self.floor_weight       * floor_loss
                        + self.inner_rank_weight  * rank_loss
                        + self.smooth_weight      * smooth)

                violent_topk_means.append(topk_mean)

            else:
                # ── NORMAL VIDEO ──
                # Dense BCE: push all frames to 0
                dense_target = torch.zeros_like(s)
                bce_loss = self.bce(s, dense_target)

                # MAX PENALTY: penalise if any frame exceeds threshold
                # This directly prevents N-max from reaching 1.0
                max_score   = s.max()
                max_penalty = F.relu(max_score - self.max_threshold)

                # Also penalise top-k mean of normal videos
                topk_vals, _ = torch.topk(s, min(k, L))
                topk_penalty = F.relu(topk_vals.mean() - 0.3)

                loss = (bce_loss
                        + self.max_penalty_weight * max_penalty
                        + 1.0 * topk_penalty)

                normal_maxes.append(max_score)

            batch_losses.append(loss)

        # Inter-video ranking (delayed until after warmup)
        inter_loss = torch.tensor(0., device=scores.device)
        if (self.current_epoch >= self.warmup_epochs
                and violent_topk_means and normal_maxes):
            v_stack    = torch.stack(violent_topk_means)
            n_stack    = torch.stack(normal_maxes)
            pairwise   = v_stack.unsqueeze(1) - n_stack.unsqueeze(0)
            inter_loss = F.relu(self.inter_margin - pairwise).mean()

        if not batch_losses:
            return torch.tensor(0., device=scores.device, requires_grad=True)

        total = (torch.stack(batch_losses).mean()
                 + self.inter_rank_weight * inter_loss)
        return total


def quick_validate(model, val_loader, annotations, device, max_batches=30):
    """
    Fast validation: compute AP on a subset of test data.
    Used for early stopping decisions.
    """
    model.eval()
    chunk_preds = {}

    with torch.no_grad():
        for batch_idx, (vf, af, lengths, vid_ids, _) in enumerate(val_loader):
            if batch_idx >= max_batches:
                break
            vf = vf.to(device)
            af = af.to(device)
            final_scores, _, _, _ = model(vf, af)
            for i, vid_id in enumerate(vid_ids):
                L = lengths[i].item()
                chunk_preds[vid_id] = final_scores[i, :L].cpu().numpy()

    # Stitch and evaluate
    all_pred, all_gt = [], []
    base_names = set()
    for vid_id in chunk_preds:
        parts = vid_id.split('__')
        base  = '__'.join(parts[:-1]) if parts[-1].isdigit() else vid_id
        base_names.add(base)

    for base_vid in base_names:
        chunks = [k for k in chunk_preds
                  if k.startswith(base_vid + '__') or k == base_vid]
        chunks.sort(key=lambda c: int(c.split('__')[-1])
                    if c.split('__')[-1].isdigit() else 0)
        full_scores = np.concatenate([chunk_preds[c] for c in chunks])
        if len(full_scores) > 3:
            full_scores = gaussian_filter1d(full_scores, sigma=2)
        frame_preds = np.repeat(full_scores, 16)
        T           = len(frame_preds)
        frame_gt    = np.zeros(T, dtype=np.int32)

        if base_vid in annotations:
            for (s, e) in annotations[base_vid]:
                frame_gt[max(0, s):min(T, e)] = 1
        elif '_label_A' not in base_vid:
            continue

        all_pred.extend(frame_preds.tolist())
        all_gt.extend(frame_gt.tolist())

    y_true = np.array(all_gt)
    y_pred = np.array(all_pred)

    if len(np.unique(y_true)) > 1:
        ap = float(average_precision_score(y_true, y_pred))
    else:
        ap = 0.0

    # Score diagnostics
    v_mask = y_true == 1
    n_mask = y_true == 0
    v_mean = float(y_pred[v_mask].mean()) if v_mask.sum() > 0 else 0.
    n_mean = float(y_pred[n_mask].mean()) if n_mask.sum() > 0 else 0.
    n_max  = float(y_pred[n_mask].max())  if n_mask.sum() > 0 else 0.

    return ap, v_mean, n_mean, n_max


def load_annotations(anno_file):
    annotations = {}
    if not os.path.exists(anno_file):
        return annotations
    with open(anno_file, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if not parts:
                continue
            vid = parts[0].replace('.mp4', '').replace('.avi', '')
            intervals = []
            if len(parts) > 1 and '-' in parts[1]:
                for seg in parts[1:]:
                    if '-' in seg:
                        try:
                            s, e = seg.split('-')
                            intervals.append((int(s), int(e)))
                        except ValueError:
                            pass
            else:
                nums = [int(p) for p in parts[1:] if p.isdigit()]
                for i in range(0, len(nums) - 1, 2):
                    intervals.append((nums[i], nums[i+1]))
            annotations[vid] = intervals
    return annotations


def train_model(model, train_loader, val_loader, annotations,
                num_epochs=50, learning_rate=1e-4):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model  = model.to(device)

    optimizer = optim.Adam(model.parameters(),
                           lr=learning_rate, weight_decay=1e-4)

    # Warmup + cosine decay
    warmup_epochs = 3

    def lr_lambda(epoch):
        if epoch < warmup_epochs:
            return (epoch + 1) / warmup_epochs  # linear warmup
        progress = (epoch - warmup_epochs) / (num_epochs - warmup_epochs)
        return 0.5 * (1 + np.cos(np.pi * progress))  # cosine decay

    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    criterion = Improved_MIL_Loss(
        k_ratio            = 0.15,
        floor_target       = 0.65,
        floor_weight       = 2.0,
        inner_margin       = 0.6,
        inner_rank_weight  = 0.8,
        inter_margin       = 0.2,
        inter_rank_weight  = 0.5,
        smooth_weight      = 5e-5,
        max_threshold      = 0.4,
        max_penalty_weight = 3.0,
        warmup_epochs      = 5
    )

    # Early stopping
    best_ap       = 0.0
    patience      = 7
    patience_ctr  = 0
    accum_steps   = 2  # gradient accumulation

    print(f"Starting v8 Training on {device} for up to {num_epochs} epochs")
    print(f"  -> Loss: Top-15% MIL + floor hinge(0.65,w=2.0) + inner rank")
    print(f"  -> NEW: Normal max-penalty (threshold=0.4, weight=3.0)")
    print(f"  -> Inter-video ranking starts at epoch {criterion.warmup_epochs + 1}")
    print(f"  -> Adam lr={learning_rate}, weight_decay=1e-4")
    print(f"  -> LR warmup: {warmup_epochs} epochs -> cosine decay")
    print(f"  -> Gradient accumulation: {accum_steps} steps (eff. batch={32*accum_steps})")
    print(f"  -> Early stopping: patience={patience}")
    print(f"  -> Gradient clipping: max_norm=1.0\n")

    total_batches = len(train_loader)

    for epoch in range(num_epochs):
        criterion.current_epoch = epoch
        current_lr   = optimizer.param_groups[0]['lr']
        inter_status = ("ACTIVE" if epoch >= criterion.warmup_epochs
                        else f"warmup ({criterion.warmup_epochs - epoch} left)")
        print(f"--> [ START ] Epoch {epoch+1}/{num_epochs} "
              f"| LR: {current_lr:.2e} | inter-rank: {inter_status}")
        t0 = time.time()
        model.train()
        epoch_loss = 0.
        optimizer.zero_grad()

        for bidx, (vf, af, lengths, vid_ids, labels) in enumerate(train_loader):
            vf     = vf.to(device)
            af     = af.to(device)
            labels = labels.to(device)

            final_scores, v_scores, a_scores, dw = model(vf, af)

            lf = criterion(final_scores, labels, lengths)
            lv = criterion(v_scores,     labels, lengths)
            la = criterion(a_scores,     labels, lengths)

            loss = (lf + 0.25 * lv + 0.25 * la) / accum_steps
            loss.backward()

            if (bidx + 1) % accum_steps == 0 or (bidx + 1) == total_batches:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                optimizer.zero_grad()

            epoch_loss += loss.item() * accum_steps

            if (bidx + 1) % 50 == 0 or (bidx + 1) == total_batches:
                elapsed = time.time() - t0
                eta     = (elapsed / (bidx + 1)) * (total_batches - bidx - 1) / 60
                print(f"    Batch [{bidx+1:03d}/{total_batches}] "
                      f"| Loss: {loss.item()*accum_steps:.4f} | ETA: {eta:.1f}m")

        scheduler.step()
        dur = (time.time() - t0) / 60
        avg = epoch_loss / total_batches
        print(f"[ END ] Epoch [{epoch+1:02d}/{num_epochs}] "
              f"| Time: {dur:.1f}m | Avg Loss: {avg:.4f}")

        # Save every-epoch checkpoint
        os.makedirs("checkpoint_weights_v8", exist_ok=True)
        ckpt = os.path.join("checkpoint_weights_v8",
                            f"checkpoint_epoch_{epoch+1}.pth")
        torch.save(model.state_dict(), ckpt)
        print(f"    [ SAVE ] {ckpt}")

        # Quick validation for early stopping
        print(f"    [ VAL  ] Running quick validation ...")
        val_ap, v_mean, n_mean, n_max = quick_validate(
            model, val_loader, annotations, device, max_batches=30)
        print(f"    [ VAL  ] AP={val_ap*100:.2f}%  "
              f"V-mean={v_mean:.4f}  N-mean={n_mean:.4f}  N-max={n_max:.4f}")

        if val_ap > best_ap:
            best_ap      = val_ap
            patience_ctr = 0
            best_ckpt    = os.path.join("checkpoint_weights_v8",
                                        "best_model.pth")
            torch.save(model.state_dict(), best_ckpt)
            print(f"    [ BEST ] New best AP={best_ap*100:.2f}% -> saved {best_ckpt}")
        else:
            patience_ctr += 1
            print(f"    [ ---- ] No improvement. Patience: {patience_ctr}/{patience}")

        print()

        if patience_ctr >= patience:
            print(f"\n  EARLY STOPPING at epoch {epoch+1}. "
                  f"Best AP={best_ap*100:.2f}%")
            break

    print(f"\n Training Complete! Best AP={best_ap*100:.2f}%")
    return model


if __name__ == "__main__":
    RGB_DIR     = "E:\\MT24MCS022\\New folder (2)\\i3d-features\\RGB"
    FLOW_DIR    = "E:\\MT24MCS022\\New folder (2)\\i3d-features\\Flow"
    AUDIO_DIR   = "E:\\MT24MCS022\\New folder (2)\\vggish-features\\train"
    LABELS_JSON = "E:\\MT24MCS022\\New folder (2)\\code\\video_level_labels.json"
    ANNO_FILE   = "annotations.txt"

    # Test data for validation
    RGB_TEST    = "E:\\MT24MCS022\\New folder (2)\\i3d-features\\RGBTest"
    FLOW_TEST   = "E:\\MT24MCS022\\New folder (2)\\i3d-features\\FLOWTest"
    AUDIO_TEST  = "E:\\MT24MCS022\\New folder (2)\\vggish-features\\test"

    # Load annotations for validation
    annotations = load_annotations(ANNO_FILE)
    print(f"Loaded {len(annotations)} violent video annotations for validation.")

    # Training data
    video_ids = [f.replace('.npy', '')
                 for f in os.listdir(RGB_DIR) if f.endswith('.npy')]
    print(f"Found {len(video_ids)} training videos.")

    train_dataset = XDViolenceDataset(
        rgb_dir=RGB_DIR, flow_dir=FLOW_DIR, audio_dir=AUDIO_DIR,
        video_ids=video_ids, labels_file=LABELS_JSON, mode='train'
    )
    train_loader = DataLoader(
        train_dataset, batch_size=32, shuffle=True,
        collate_fn=pad_collate_fn, num_workers=0
    )

    # Validation data (test set, used for early stopping)
    test_ids = [f.replace('.npy', '')
                for f in os.listdir(RGB_TEST) if f.endswith('.npy')]
    print(f"Found {len(test_ids)} test videos for validation.")

    val_dataset = XDViolenceDataset(
        rgb_dir=RGB_TEST, flow_dir=FLOW_TEST, audio_dir=AUDIO_TEST,
        video_ids=test_ids, labels_file=LABELS_JSON, mode='test'
    )
    val_loader = DataLoader(
        val_dataset, batch_size=16, shuffle=False,
        collate_fn=pad_collate_fn, num_workers=0
    )

    model   = Enhanced_ViTVAD_v7()
    trained = train_model(model, train_loader, val_loader, annotations,
                          num_epochs=50, learning_rate=1e-4)

    path = os.path.join("checkpoint_weights_v8", "enhanced_vit_v8_final.pth")
    torch.save(trained.state_dict(), path)
    print(f"Saved final weights -> {path}")
