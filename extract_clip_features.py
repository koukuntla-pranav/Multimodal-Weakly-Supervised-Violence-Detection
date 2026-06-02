"""
extract_clip_features.py — Extract CLIP ViT-B/32 features for XD-Violence
videos at the SAME temporal grid as the existing I3D features (stride 16,
1 sampled frame per 16-frame snippet).

Output:
  clip-features/train/<video_name>.npy   shape (T, 512)
  clip-features/test/<video_name>.npy    shape (T, 512)

Difference from the existing I3D features:
  - Single center crop (no 5-crop split). One .npy per video, not 5.
  - 512-dim CLIP image embedding (vs 2048 I3D RGB+Flow).
  - Same temporal resolution: each snippet still represents ~16 video frames.
"""
import os
import sys
import time
import argparse
import traceback
import torch
import numpy as np
import cv2
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

# Silence OpenCV/ffmpeg H.264 decoder spam — it floods the log and adds nothing
os.environ["OPENCV_LOG_LEVEL"] = "SILENT"
os.environ["OPENCV_FFMPEG_LOGLEVEL"] = "-8"
try:
    cv2.setLogLevel(0)
except Exception:
    pass


TRAIN_VID_DIR = "E:/MT24MCS022/New folder (2)/training_videos"
TEST_VID_DIR  = "E:/MT24MCS022/New folder (2)/videos/videos"
OUT_TRAIN     = "E:/MT24MCS022/New folder (2)/clip-features/train"
OUT_TEST      = "E:/MT24MCS022/New folder (2)/clip-features/test"

MODEL_ID      = "openai/clip-vit-base-patch32"
STRIDE        = 16        # snippets every 16 frames (matches I3D)
BATCH_SIZE    = 64        # CLIP forward batch (smaller -> less GPU pressure)
SAMPLE_LIMIT  = None      # set to int N for quick test on N videos


def extract_one(video_path, model, processor, device, batch_size=BATCH_SIZE):
    """Return (T, 512) array of CLIP features at stride=STRIDE.
    Hardened: catches every exception, skips garbled frames, never raises."""
    try:
        cap = cv2.VideoCapture(video_path)
    except Exception as e:
        return None, f"VideoCapture ctor failed: {e}"
    if not cap.isOpened():
        return None, "could not open"
    try:
        n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if n_frames < STRIDE:
            cap.release()
            return None, f"too few frames ({n_frames})"

        # Indices of frames to sample (center of each stride-16 window)
        n_snips    = n_frames // STRIDE
        frame_idxs = (np.arange(n_snips) * STRIDE + STRIDE // 2).astype(int)

        frames = []
        next_target_pos = 0
        cur = 0
        target = frame_idxs[0]
        bad_frames = 0
        while cur < n_frames and next_target_pos < len(frame_idxs):
            try:
                ret, frame = cap.read()
            except Exception:
                bad_frames += 1
                ret, frame = False, None
            if not ret or frame is None or frame.size == 0:
                # Decoder hiccup: advance the cursor but don't append.
                cur += 1
                continue
            if cur == target:
                try:
                    # Reject malformed frames before they reach PIL.
                    if frame.ndim != 3 or frame.shape[2] != 3:
                        raise ValueError(f"bad frame shape {frame.shape}")
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    # Use np.ascontiguousarray to make sure the buffer is sane
                    # (some H.264 errors leave non-contiguous garbage).
                    img = Image.fromarray(np.ascontiguousarray(frame_rgb))
                    img.load()       # force decode now so a bad frame fails here
                    frames.append(img)
                except Exception:
                    bad_frames += 1
                next_target_pos += 1
                if next_target_pos < len(frame_idxs):
                    target = frame_idxs[next_target_pos]
            cur += 1
    finally:
        try:
            cap.release()
        except Exception:
            pass

    if not frames:
        return None, f"no readable frames (bad={bad_frames})"

    # Batched CLIP inference — also wrapped so a single bad batch doesn't kill the job.
    embeds = []
    with torch.no_grad():
        for i in range(0, len(frames), batch_size):
            batch_pil = frames[i:i+batch_size]
            try:
                inputs = processor(images=batch_pil, return_tensors="pt").to(device)
                feat = model.get_image_features(**inputs)
                embeds.append(feat.cpu().numpy())
            except Exception as e:
                # Salvage what we can: substitute zeros for this batch.
                embeds.append(np.zeros((len(batch_pil), 512), dtype=np.float32))
                print(f"    [WARN] CLIP batch failed ({e}); zero-filled {len(batch_pil)} snippets")
    feats = np.concatenate(embeds, axis=0).astype(np.float32)
    return feats, (None if bad_frames == 0 else f"ok (bad_frames={bad_frames})")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["train", "test", "both", "sample"],
                        default="sample",
                        help="sample=run on 3 train + 3 test files to validate.")
    parser.add_argument("--overwrite", action="store_true",
                        help="redo videos even if a .npy already exists")
    parser.add_argument("--limit", type=int, default=None,
                        help="for sample/train/test: cap at N videos")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}", flush=True)
    print(f"Loading CLIP {MODEL_ID} ...", flush=True)
    model = CLIPModel.from_pretrained(MODEL_ID).to(device).eval()
    # use_fast=True -> faster, avoids the slow image_transforms.py path that
    # produced the SystemError "unknown opcode" bytecode glitch earlier.
    try:
        processor = CLIPProcessor.from_pretrained(MODEL_ID, use_fast=True)
    except Exception:
        processor = CLIPProcessor.from_pretrained(MODEL_ID)
    print(f"  model params: {sum(p.numel() for p in model.parameters())/1e6:.1f}M",
          flush=True)

    jobs = []
    if args.split == "sample":
        train_files = sorted(os.listdir(TRAIN_VID_DIR))[:3]
        test_files  = sorted(os.listdir(TEST_VID_DIR))[:3]
        for f in train_files:
            jobs.append((os.path.join(TRAIN_VID_DIR, f), OUT_TRAIN, f))
        for f in test_files:
            jobs.append((os.path.join(TEST_VID_DIR, f), OUT_TEST, f))
    else:
        splits = [args.split] if args.split != "both" else ["train", "test"]
        for split in splits:
            src = TRAIN_VID_DIR if split == "train" else TEST_VID_DIR
            dst = OUT_TRAIN if split == "train" else OUT_TEST
            for f in sorted(os.listdir(src)):
                if f.lower().endswith((".mp4", ".avi", ".mkv", ".mov")):
                    jobs.append((os.path.join(src, f), dst, f))
        if args.limit:
            jobs = jobs[:args.limit]

    print(f"Jobs: {len(jobs)} videos")
    for _, dst, _ in jobs:
        os.makedirs(dst, exist_ok=True)

    t_start = time.time()
    done = 0; skipped = 0; errors = 0
    err_log_path = "clip_extract_failures.log"
    err_log = open(err_log_path, "a")
    err_log.write(f"\n==== run started {time.strftime('%Y-%m-%d %H:%M:%S')} ====\n")
    err_log.flush()

    # Heartbeat file — last successfully processed video. Updated every
    # iteration so even if the OS kills the process we know exactly where.
    heartbeat_path = "clip_extract_heartbeat.txt"

    for job_idx, (src_path, dst_dir, fname) in enumerate(jobs):
        base = os.path.splitext(fname)[0]
        out_npy = os.path.join(dst_dir, f"{base}.npy")
        if os.path.exists(out_npy) and not args.overwrite:
            skipped += 1
            continue

        # Heartbeat BEFORE work — written at every iteration. If the OS kills
        # us mid-video we'll see which video was in progress.
        try:
            with open(heartbeat_path, "w") as hb:
                hb.write(f"job_idx={job_idx}/{len(jobs)}  fname={fname}  "
                         f"time={time.strftime('%H:%M:%S')}\n")
        except Exception:
            pass

        t0 = time.time()
        feats, err = None, None
        try:
            feats, err = extract_one(src_path, model, processor, device)
        except Exception:
            err = "uncaught exception"
            err_log.write(f"{fname}\n{traceback.format_exc()}\n")
            err_log.flush()

        # Free GPU cache every video. Cheap operation, prevents slow VRAM
        # accumulation that can OOM-kill the process on long runs.
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass

        if feats is None:
            print(f"  [ERR] {fname}: {err}", flush=True)
            err_log.write(f"{fname}: {err}\n"); err_log.flush()
            errors += 1
            continue
        if err:    # "ok (bad_frames=N)" — partial success
            err_log.write(f"{fname}: {err}\n"); err_log.flush()

        try:
            np.save(out_npy, feats)
        except Exception as e:
            print(f"  [ERR] {fname}: np.save failed: {e}", flush=True)
            err_log.write(f"{fname}: np.save failed: {e}\n"); err_log.flush()
            errors += 1
            continue
        done += 1
        # Heartbeat AFTER save — confirms we got past this video.
        try:
            with open(heartbeat_path, "w") as hb:
                hb.write(f"job_idx={job_idx+1}/{len(jobs)}  fname={fname}  "
                         f"shape={feats.shape}  done={done}  "
                         f"time={time.strftime('%H:%M:%S')}\n")
        except Exception:
            pass

        # Print every 10 videos so we always know progress, but not too noisy.
        if done <= 5 or done % 10 == 0:
            elapsed = time.time() - t_start
            rate = done / max(elapsed, 1e-6)
            eta  = (len(jobs) - done - skipped - errors) / max(rate, 1e-6) / 60
            print(f"  [{done:5d}/{len(jobs)}] {fname[:55]:<55s}  "
                  f"shape={feats.shape}  ({time.time()-t0:.1f}s, ETA {eta:.0f}m)",
                  flush=True)

    err_log.write(f"==== run ended  done={done} skipped={skipped} errors={errors} ====\n")
    err_log.close()
    print(f"\nDone. Saved {done}, skipped {skipped}, errors {errors}", flush=True)
    print(f"Failures logged to: {err_log_path}", flush=True)
    print(f"Total time: {(time.time()-t_start)/60:.1f}m", flush=True)


if __name__ == "__main__":
    main()
