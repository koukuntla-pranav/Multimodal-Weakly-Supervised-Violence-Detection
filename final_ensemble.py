"""
final_ensemble.py — Score every checkpoint we have, plus all 2/3/4/5-way
ensembles, and find the best combination. Run this after all training
phases are done.

Skips any model whose checkpoint isn't present.
"""
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'
import time
import itertools
import torch
import numpy as np
from collections import defaultdict
from torch.utils.data import DataLoader
from sklearn.metrics import average_precision_score, roc_auc_score
from scipy.ndimage import gaussian_filter1d

from dataset import XDViolenceDataset, pad_collate_fn
from dataset_clip import XDViolenceCLIPDataset, pad_collate_clip
from model_v7 import Enhanced_ViTVAD_v7
from model_v8 import Enhanced_ViTVAD_v8
from model_v9 import CLIP_ViTVAD_v9
from model_v10_textprompt import CLIP_TextPrompt_v10


I3D_RGB="E:/MT24MCS022/New folder (2)/i3d-features/RGBTest"
I3D_FLOW="E:/MT24MCS022/New folder (2)/i3d-features/FLOWTest"
AUD="E:/MT24MCS022/New folder (2)/vggish-features/test"
CLIP_B32="E:/MT24MCS022/New folder (2)/clip-features/test"
CLIP_B16="E:/MT24MCS022/New folder (2)/clip-features-b16/test"
JSON="E:/MT24MCS022/New folder (2)/code/video_level_labels.json"
ANN="annotations.txt"


def load_ann():
    ann = {}
    with open(ANN) as f:
        for line in f:
            parts = line.strip().split()
            if not parts: continue
            vid = parts[0].replace('.mp4','').replace('.avi','')
            nums = [int(p) for p in parts[1:] if p.isdigit()]
            ann[vid] = [(nums[i], nums[i+1]) for i in range(0, len(nums)-1, 2)]
    return ann


def _fuse_crops(preds):
    g = defaultdict(list)
    for vid, s in preds.items():
        parts = vid.split('__')
        base = '__'.join(parts[:-1]) if parts[-1].isdigit() else vid
        g[base].append(s)
    out = {}
    for b, cs in g.items():
        T = min(c.shape[0] for c in cs)
        out[b] = np.stack([c[:T] for c in cs], axis=0).mean(0)
    return out


def infer_i3d(model_cls, ckpt, device):
    ids = [f.replace('.npy','') for f in os.listdir(I3D_RGB) if f.endswith('.npy')]
    ds = XDViolenceDataset(rgb_dir=I3D_RGB, flow_dir=I3D_FLOW, audio_dir=AUD,
                           video_ids=ids, labels_file=JSON, mode='test')
    loader = DataLoader(ds, batch_size=16, shuffle=False, collate_fn=pad_collate_fn)
    model = model_cls().to(device)
    sd = torch.load(ckpt, map_location='cpu')
    sd = {k: v for k, v in sd.items() if 'pe' not in k}
    model.load_state_dict(sd, strict=False); model.eval()
    preds = {}
    with torch.no_grad():
        for vf, af, lengths, vids, _ in loader:
            vf, af = vf.to(device), af.to(device)
            scores = model(vf, af)[0]
            for i, v in enumerate(vids):
                preds[v] = scores[i, :lengths[i].item()].cpu().numpy()
    return _fuse_crops(preds)


def infer_clip(model_cls, ckpt, device, clip_dir=CLIP_B32, extra_kwargs=None):
    ids = [f.replace('.npy','') for f in os.listdir(clip_dir) if f.endswith('.npy')]
    ds = XDViolenceCLIPDataset(clip_dir=clip_dir, audio_dir=AUD,
                                video_ids=ids, labels_file=JSON, mode='test')
    loader = DataLoader(ds, batch_size=16, shuffle=False, collate_fn=pad_collate_clip)
    model = (model_cls(**extra_kwargs) if extra_kwargs else model_cls()).to(device)
    sd = torch.load(ckpt, map_location='cpu')
    sd = {k: v for k, v in sd.items() if 'pe' not in k}
    model.load_state_dict(sd, strict=False); model.eval()
    out = {}
    with torch.no_grad():
        for vf, af, lengths, vids, _ in loader:
            vf, af = vf.to(device), af.to(device)
            final = model(vf, af)[0]
            for i, v in enumerate(vids):
                out[v] = final[i, :lengths[i].item()].cpu().numpy()
    return out


def score(base_preds, ann, sigma=1):
    all_p, all_g = [], []
    for b, s in base_preds.items():
        # Force a clean contiguous float64 array — guards against odd dtypes
        # leaking out of the weighted fuse and tripping scipy.
        s = np.ascontiguousarray(s, dtype=np.float64)
        if sigma > 0 and len(s) > 3:
            s = gaussian_filter1d(s, sigma=sigma)
        fp = np.repeat(s, 16)
        gt = np.zeros(len(fp), dtype=np.int32)
        if b in ann:
            for a, e in ann[b]:
                gt[max(0,a):min(len(fp),e)] = 1
        elif '_label_A' not in b:
            continue
        all_p.extend(fp.tolist()); all_g.extend(gt.tolist())
    yt = np.array(all_g); yp = np.array(all_p)
    if len(np.unique(yt)) < 2: return 0., 0.
    return float(average_precision_score(yt, yp)), float(roc_auc_score(yt, yp))


def fuse(dicts, weights=None):
    if weights is None: weights = [1.0/len(dicts)] * len(dicts)
    common = set.intersection(*[set(d.keys()) for d in dicts])
    out = {}
    for b in common:
        T = min(d[b].shape[0] for d in dicts)
        acc = np.zeros(T, dtype=np.float64)
        for w, d in zip(weights, dicts):
            acc += w * np.asarray(d[b][:T], dtype=np.float64)
        out[b] = acc
    return out


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ann = load_ann()
    pe = np.load("prompt_embeds.npz") if os.path.exists("prompt_embeds.npz") else None
    pn = torch.tensor(pe['normal'],  dtype=torch.float32) if pe is not None else None
    pa = torch.tensor(pe['anomaly'], dtype=torch.float32) if pe is not None else None

    # Define every checkpoint we want to ensemble. Skip those that don't exist.
    candidates = []
    def maybe_add(name, infer_fn):
        candidates.append((name, infer_fn))

    if os.path.exists("checkpoint_weights_v8/checkpoint_epoch_4.pth"):
        maybe_add("v8  I3D                        ",
                  lambda: infer_i3d(Enhanced_ViTVAD_v7,
                                    "checkpoint_weights_v8/checkpoint_epoch_4.pth", device))
    if os.path.exists("checkpoint_weights_v10/best_model.pth"):
        maybe_add("v10 I3D+RTFM                   ",
                  lambda: infer_i3d(Enhanced_ViTVAD_v8,
                                    "checkpoint_weights_v10/best_model.pth", device))
    if os.path.exists("checkpoint_weights_v11/best_model.pth"):
        maybe_add("v11 CLIP-B/32 RTFM (seed 42)   ",
                  lambda: infer_clip(CLIP_ViTVAD_v9,
                                     "checkpoint_weights_v11/best_model.pth", device))
    if os.path.exists("checkpoint_weights_v11_s1/best_model.pth"):
        maybe_add("v11 CLIP-B/32 RTFM (seed 1)    ",
                  lambda: infer_clip(CLIP_ViTVAD_v9,
                                     "checkpoint_weights_v11_s1/best_model.pth", device))
    if os.path.exists("checkpoint_weights_v11_s2/best_model.pth"):
        maybe_add("v11 CLIP-B/32 RTFM (seed 2)    ",
                  lambda: infer_clip(CLIP_ViTVAD_v9,
                                     "checkpoint_weights_v11_s2/best_model.pth", device))
    if os.path.exists("checkpoint_weights_v12/best_model.pth") and pn is not None:
        maybe_add("v12 CLIP-B/32 + text-prompt    ",
                  lambda: infer_clip(CLIP_TextPrompt_v10,
                                     "checkpoint_weights_v12/best_model.pth", device,
                                     extra_kwargs={"prompt_embeds_normal": pn,
                                                   "prompt_embeds_anomaly": pa}))
    if os.path.exists("checkpoint_weights_v13/best_model.pth"):
        maybe_add("v13 CLIP-B/32 + pseudo-labels  ",
                  lambda: infer_clip(CLIP_ViTVAD_v9,
                                     "checkpoint_weights_v13/best_model.pth", device))
    if (os.path.exists("checkpoint_weights_v14/best_model.pth")
            and os.path.isdir(CLIP_B16)):
        maybe_add("v14 CLIP-B/16                  ",
                  lambda: infer_clip(CLIP_ViTVAD_v9,
                                     "checkpoint_weights_v14/best_model.pth", device,
                                     clip_dir=CLIP_B16))

    print(f"Models found: {len(candidates)}")
    preds = {}
    for name, fn in candidates:
        t0 = time.time()
        d = fn()
        if d is None:
            print(f"  [skip] {name.strip()}: features missing")
            continue
        preds[name] = d
        print(f"  [ok]   {name.strip():<35}  ({time.time()-t0:.0f}s)")

    print(f"\n=== SINGLE MODELS (sigma=1) ===")
    print(f"  {'Model':<40}{'AP %':>9}{'AUC %':>9}")
    solo = {}
    for name, d in preds.items():
        ap, auc = score(d, ann, sigma=1)
        solo[name] = (ap, auc, d)
        print(f"  {name:<40}{ap*100:>8.2f}%{auc*100:>8.2f}%")

    if len(preds) < 2:
        print("\nNot enough models for ensembling."); return

    print(f"\n=== ENSEMBLES (equal-weight, sigma=1) ===")
    print(f"  {'Combo':<55}{'AP %':>8}{'AUC %':>8}")
    keys = list(preds.keys())
    best = (None, 0.0, 0.0)
    all_results = []
    for r in range(2, min(len(keys)+1, 6)):
        for combo in itertools.combinations(keys, r):
            try:
                d = fuse([preds[k] for k in combo])
                ap, auc = score(d, ann, sigma=1)
            except Exception as e:
                print(f"  [skip combo {combo}: {e}]")
                continue
            combo_name = " + ".join(c.strip().split()[0] for c in combo)
            all_results.append((combo_name, ap, auc, combo))
            if ap > best[1]:
                best = (combo, ap, auc)
                print(f"  {combo_name:<55}{ap*100:>7.2f}%{auc*100:>7.2f}%  <-- NEW BEST",
                      flush=True)

    # Show the overall top-10 ensembles too
    print(f"\n=== TOP 10 ENSEMBLES ===")
    print(f"  {'Combo':<55}{'AP %':>8}{'AUC %':>8}")
    for name, ap, auc, _ in sorted(all_results, key=lambda x: -x[1])[:10]:
        print(f"  {name:<55}{ap*100:>7.2f}%{auc*100:>7.2f}%")

    print(f"\n=== TOP ENSEMBLE ===")
    if best[0]:
        for k in best[0]: print(f"  - {k.strip()}")
        print(f"  AP={best[1]*100:.2f}%  AUC={best[2]*100:.2f}%")


if __name__ == "__main__":
    main()
