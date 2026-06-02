"""
make_per_class_and_curves.py - run the final 4-way ensemble (v8+v11+v13+v14)
with the optimal weights from FINAL_RESULTS.txt, then produce:

  1. per-class AP/AUC for XD-Violence's 6 anomaly classes
  2. precision-recall curve of the ensemble
  3. ROC curve of the ensemble
  4. a horizontal bar chart of per-class AP

Outputs are written into thesis/figures/ so they can be \\includegraphics'd directly.
"""
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'
import re
import json
import time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from collections import defaultdict
from sklearn.metrics import (
    average_precision_score, roc_auc_score,
    precision_recall_curve, roc_curve,
)
from scipy.ndimage import gaussian_filter1d
import torch

from final_ensemble import (
    load_ann, infer_i3d, infer_clip, fuse,
    Enhanced_ViTVAD_v7,                 # v8 model
    CLIP_ViTVAD_v9,                     # v11 / v13 / v14 model
    CLIP_B16,
)

# XD-Violence class codes -> human-readable
CLASS_NAMES = {
    'B1': 'Fighting',
    'B2': 'Shooting',
    'B4': 'Riot',
    'B5': 'Abuse',
    'B6': 'Car accident',
    'G':  'Explosion',
}

# Optimal weights from FINAL_RESULTS.txt
ENSEMBLE_WEIGHTS = {
    'v8':  0.05,
    'v11': 0.40,
    'v13': 0.10,
    'v14': 0.45,
}

FIG_DIR = os.path.join('thesis', 'figures')
os.makedirs(FIG_DIR, exist_ok=True)


def class_code_of(vid_base):
    """Extract the XD-Violence class code (e.g. 'B4', 'G') from an annotation key.
    Examples:
        v=S-7rRLrxnVQ__#1_label_B4-0-0          -> 'B4'
        Bad.Boys.1995__#01-11-55..._label_G-B2  -> 'G' (first / primary code)
    Returns None if no _label_X tag is found.
    """
    m = re.search(r'_label_([A-Z]\d?)', vid_base)
    return m.group(1) if m else None


def per_class_metrics(base_preds, ann, sigma=1):
    """Compute frame-level AP and AUC per anomaly class, plus the overall metric.
    Returns a dict: code -> (AP, AUC, n_videos).
    """
    # Group frames by class
    buckets = defaultdict(lambda: ([], []))   # code -> (preds, gts)
    overall_p, overall_g = [], []

    for b, s in base_preds.items():
        code = class_code_of(b)
        s = np.ascontiguousarray(s, dtype=np.float64)
        if sigma > 0 and len(s) > 3:
            s = gaussian_filter1d(s, sigma=sigma)
        fp = np.repeat(s, 16)
        gt = np.zeros(len(fp), dtype=np.int32)
        if b in ann:
            for a, e in ann[b]:
                gt[max(0, a):min(len(fp), e)] = 1
        elif '_label_A' not in b:
            continue   # skip videos with no annotation that aren't normals
        overall_p.extend(fp.tolist()); overall_g.extend(gt.tolist())

        # Per-class: bundle anomaly videos under their class code, and ALSO
        # put every normal (A) into every class's bucket so AP is computed
        # against the same negative population.
        if code is None: continue
        if code == 'A':
            for k in CLASS_NAMES:
                buckets[k][0].extend(fp.tolist())
                buckets[k][1].extend(gt.tolist())
        elif code in CLASS_NAMES:
            buckets[code][0].extend(fp.tolist())
            buckets[code][1].extend(gt.tolist())

    out = {}
    for code, (ps, gs) in buckets.items():
        yt, yp = np.array(gs), np.array(ps)
        if len(np.unique(yt)) < 2:
            out[code] = (0., 0., 0); continue
        ap = float(average_precision_score(yt, yp))
        auc = float(roc_auc_score(yt, yp))
        # count anomaly videos in this class
        n_vids = sum(1 for b in base_preds
                     if class_code_of(b) == code)
        out[code] = (ap, auc, n_vids)

    # Overall
    yt, yp = np.array(overall_g), np.array(overall_p)
    overall = (float(average_precision_score(yt, yp)),
               float(roc_auc_score(yt, yp)), len(base_preds))
    return out, overall, (yt, yp)


def plot_per_class_bar(per_class, overall, out_path):
    """Horizontal bar chart of per-class AP, with overall ensemble shown."""
    codes_sorted = sorted(per_class.keys(),
                         key=lambda c: per_class[c][0], reverse=True)
    labels = [f"{CLASS_NAMES[c]} ({c})" for c in codes_sorted]
    aps   = [per_class[c][0] * 100 for c in codes_sorted]
    aucs  = [per_class[c][1] * 100 for c in codes_sorted]
    ns    = [per_class[c][2]       for c in codes_sorted]

    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    y = np.arange(len(labels))
    bars = ax.barh(y, aps, height=0.6, color='#3a78b8', edgecolor='#1f3a5f')
    ax.set_yticks(y); ax.set_yticklabels(labels)
    ax.set_xlabel('Frame-level Average Precision (%)')
    ax.set_xlim(0, 100)
    ax.invert_yaxis()
    ax.axvline(overall[0] * 100, color='red', linestyle='--', linewidth=1.2,
               label=f'Overall ensemble: {overall[0]*100:.2f}% AP')
    ax.legend(loc='lower right', fontsize=9)
    for bi, (bar, ap, auc, n) in enumerate(zip(bars, aps, aucs, ns)):
        ax.text(ap + 1.0, bi,
                f'{ap:.1f}% AP / {auc:.1f}% AUC  (n={n})',
                va='center', fontsize=8)
    ax.set_title('XD-Violence per-class frame-level AP (final ensemble, $\\sigma=1$)')
    ax.grid(axis='x', linestyle=':', alpha=0.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches='tight')
    plt.close(fig)


def plot_pr_roc(yt, yp, ap, auc, pr_path, roc_path):
    """Save PR and ROC curves as two separate PNGs."""
    # PR
    precision, recall, _ = precision_recall_curve(yt, yp)
    fig, ax = plt.subplots(figsize=(5.0, 4.2))
    ax.plot(recall, precision, color='#1f3a5f', linewidth=1.6)
    ax.fill_between(recall, precision, alpha=0.15, color='#3a78b8')
    ax.set_xlabel('Recall'); ax.set_ylabel('Precision')
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
    ax.set_title(f'Precision-Recall curve\n(AP = {ap*100:.2f}%)')
    ax.grid(linestyle=':', alpha=0.5)
    fig.tight_layout()
    fig.savefig(pr_path, dpi=160, bbox_inches='tight'); plt.close(fig)

    # ROC
    fpr, tpr, _ = roc_curve(yt, yp)
    fig, ax = plt.subplots(figsize=(5.0, 4.2))
    ax.plot(fpr, tpr, color='#1f3a5f', linewidth=1.6)
    ax.plot([0, 1], [0, 1], color='gray', linestyle='--', linewidth=0.8)
    ax.fill_between(fpr, tpr, alpha=0.15, color='#3a78b8')
    ax.set_xlabel('False Positive Rate'); ax.set_ylabel('True Positive Rate')
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
    ax.set_title(f'ROC curve\n(AUC = {auc*100:.2f}%)')
    ax.grid(linestyle=':', alpha=0.5)
    fig.tight_layout()
    fig.savefig(roc_path, dpi=160, bbox_inches='tight'); plt.close(fig)


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    ann = load_ann()
    print(f"Annotations: {len(ann)} videos")

    print("\n=== running inference ===")
    t0 = time.time()
    print("  v8  I3D + late fusion ...")
    d_v8  = infer_i3d(Enhanced_ViTVAD_v7,
                       'checkpoint_weights_v8/checkpoint_epoch_4.pth', device)
    print(f"  v8  done  ({len(d_v8)} videos, {time.time()-t0:.0f}s)")

    t0 = time.time()
    print("  v11 CLIP-B/32 + RTFM ...")
    d_v11 = infer_clip(CLIP_ViTVAD_v9,
                        'checkpoint_weights_v11/best_model.pth', device)
    print(f"  v11 done  ({len(d_v11)} videos, {time.time()-t0:.0f}s)")

    t0 = time.time()
    print("  v13 CLIP-B/32 + pseudo-labels ...")
    d_v13 = infer_clip(CLIP_ViTVAD_v9,
                        'checkpoint_weights_v13/best_model.pth', device)
    print(f"  v13 done  ({len(d_v13)} videos, {time.time()-t0:.0f}s)")

    t0 = time.time()
    print("  v14 CLIP-B/16 ...")
    d_v14 = infer_clip(CLIP_ViTVAD_v9,
                        'checkpoint_weights_v14/best_model.pth', device,
                        clip_dir=CLIP_B16)
    print(f"  v14 done  ({len(d_v14)} videos, {time.time()-t0:.0f}s)")

    print("\n=== weighted ensemble ===")
    w = ENSEMBLE_WEIGHTS
    ens = fuse([d_v8, d_v11, d_v13, d_v14],
               weights=[w['v8'], w['v11'], w['v13'], w['v14']])
    print(f"  ensemble has {len(ens)} videos")

    print("\n=== per-class metrics ===")
    per_class, overall, (yt, yp) = per_class_metrics(ens, ann, sigma=1)
    print(f"\n  Overall: AP = {overall[0]*100:.2f}%   AUC = {overall[1]*100:.2f}%")
    print(f"  {'Class':<20}{'AP %':>8}{'AUC %':>8}{'n vid':>8}")
    for code in sorted(per_class.keys(),
                       key=lambda c: per_class[c][0], reverse=True):
        ap, auc, n = per_class[code]
        print(f"  {CLASS_NAMES[code]+ ' ('+code+')':<20}"
              f"{ap*100:>7.2f}%{auc*100:>7.2f}%{n:>8d}")

    # Save raw numbers as JSON (for the LaTeX table)
    summary = {
        'overall': {'AP': overall[0], 'AUC': overall[1]},
        'per_class': {
            code: {'name': CLASS_NAMES[code],
                   'AP': per_class[code][0],
                   'AUC': per_class[code][1],
                   'n_videos': per_class[code][2]}
            for code in per_class
        },
        'weights': ENSEMBLE_WEIGHTS,
    }
    with open(os.path.join(FIG_DIR, 'per_class_summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"\nWrote {FIG_DIR}/per_class_summary.json")

    # Plots
    print("\n=== plotting ===")
    bar_path  = os.path.join(FIG_DIR, 'xd_per_class_ap.png')
    pr_path   = os.path.join(FIG_DIR, 'xd_pr_curve.png')
    roc_path  = os.path.join(FIG_DIR, 'xd_roc_curve.png')
    plot_per_class_bar(per_class, overall, bar_path)
    plot_pr_roc(yt, yp, overall[0], overall[1], pr_path, roc_path)
    print(f"  wrote {bar_path}")
    print(f"  wrote {pr_path}")
    print(f"  wrote {roc_path}")


if __name__ == '__main__':
    main()
