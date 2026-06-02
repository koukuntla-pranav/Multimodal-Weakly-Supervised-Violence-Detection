"""
dataset_clip.py — Dataset for CLIP-based XD-Violence training/testing.

Differences from dataset.py:
  - CLIP features have NO 5-crop suffix. Each video is one .npy file.
  - CLIP dim = 512 (single tensor), no flow concatenation.
  - Audio is shared per-video as before; vid_id does NOT have a __N suffix
    so we look up audio directly.
"""
import os
import json
import numpy as np
import torch
from torch.utils.data import Dataset


class XDViolenceCLIPDataset(Dataset):
    def __init__(self, clip_dir, audio_dir, video_ids, labels_file, mode='train'):
        self.clip_dir  = clip_dir
        self.audio_dir = audio_dir
        self.video_ids = video_ids
        self.mode      = mode
        with open(labels_file, 'r') as f:
            self.labels_dict = json.load(f)

    def __len__(self):
        return len(self.video_ids)

    def __getitem__(self, idx):
        vid_id = self.video_ids[idx]

        # 1. Video CLIP features
        clip_path = os.path.join(self.clip_dir, f"{vid_id}.npy")
        try:
            video_feat = np.load(clip_path)
        except FileNotFoundError:
            return torch.empty(0), torch.empty(0), torch.tensor([0]), vid_id, torch.tensor(-1)

        video_tensor = torch.tensor(video_feat, dtype=torch.float32)

        # Cap length during training (same as old dataset)
        MAX_SEQ_LEN = 1000
        if self.mode == 'train' and video_tensor.shape[0] > MAX_SEQ_LEN:
            idxs = torch.linspace(0, video_tensor.shape[0] - 1, MAX_SEQ_LEN).long()
            video_tensor = video_tensor[idxs]

        T = video_tensor.shape[0]

        # 2. Audio (VGGish) — keyed by base video name, same as old pipeline.
        audio_path = os.path.join(self.audio_dir, f"{vid_id}__vggish.npy")
        if os.path.exists(audio_path):
            audio_feat = np.load(audio_path)
            audio_tensor = torch.tensor(audio_feat, dtype=torch.float32)
            if audio_tensor.shape[0] == 0:
                audio_tensor = torch.zeros((T, 128), dtype=torch.float32)
            elif audio_tensor.shape[0] != T:
                idxs = torch.linspace(0, audio_tensor.shape[0] - 1, T).long()
                audio_tensor = audio_tensor[idxs]
        else:
            audio_tensor = torch.zeros((T, 128), dtype=torch.float32)

        # 3. Label from filename (the JSON labels are unreliable per train_3 fix).
        label = 0 if '_label_A' in vid_id else 1
        label_tensor = torch.tensor(label, dtype=torch.float32)

        return video_tensor, audio_tensor, torch.tensor([T]), vid_id, label_tensor


def pad_collate_clip(batch):
    batch = [b for b in batch if b[0].shape[0] > 0]
    if not batch:
        return torch.empty(0), torch.empty(0), torch.empty(0), [], torch.empty(0)
    v_list, a_list, l_list, vids, lab_list = zip(*batch)
    v_pad = torch.nn.utils.rnn.pad_sequence(v_list, batch_first=True)
    a_pad = torch.nn.utils.rnn.pad_sequence(a_list, batch_first=True)
    labels = torch.stack(lab_list)
    lengths = torch.tensor([l.item() for l in l_list])
    return v_pad, a_pad, lengths, list(vids), labels
