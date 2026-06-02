"""
Like dataset_clip.py but ALSO loads per-snippet pseudo-labels (T,)
from pseudo_labels/<vid>.npy. Values:
   1.0 = pseudo-violent
   0.0 = pseudo-normal
  -1.0 = uncertain (mask out in loss)
"""
import os
import json
import numpy as np
import torch
from torch.utils.data import Dataset


class XDViolenceCLIPPseudoDataset(Dataset):
    def __init__(self, clip_dir, audio_dir, pseudo_dir, video_ids,
                 labels_file, mode='train'):
        self.clip_dir = clip_dir
        self.audio_dir = audio_dir
        self.pseudo_dir = pseudo_dir
        self.video_ids = video_ids
        self.mode = mode
        with open(labels_file, 'r') as f:
            self.labels_dict = json.load(f)

    def __len__(self):
        return len(self.video_ids)

    def __getitem__(self, idx):
        vid_id = self.video_ids[idx]

        # 1. CLIP video features
        clip_path = os.path.join(self.clip_dir, f"{vid_id}.npy")
        try:
            video_feat = np.load(clip_path)
        except FileNotFoundError:
            return (torch.empty(0), torch.empty(0), torch.tensor([0]),
                    vid_id, torch.tensor(-1), torch.empty(0))

        video_tensor = torch.tensor(video_feat, dtype=torch.float32)
        T_orig = video_tensor.shape[0]

        MAX_SEQ_LEN = 1000
        if self.mode == 'train' and T_orig > MAX_SEQ_LEN:
            idxs = torch.linspace(0, T_orig - 1, MAX_SEQ_LEN).long()
            video_tensor = video_tensor[idxs]
        T = video_tensor.shape[0]

        # 2. Audio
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

        # 3. Video-level label from filename
        label = 0 if '_label_A' in vid_id else 1
        label_tensor = torch.tensor(label, dtype=torch.float32)

        # 4. Pseudo labels per snippet — match the subsampling we did to video.
        pseudo_path = os.path.join(self.pseudo_dir, f"{vid_id}.npy")
        if os.path.exists(pseudo_path):
            pseudo = np.load(pseudo_path).astype(np.float32)
            if self.mode == 'train' and T_orig > MAX_SEQ_LEN:
                # same subsample idxs as the video
                idxs = np.linspace(0, T_orig - 1, MAX_SEQ_LEN).astype(int)
                pseudo = pseudo[idxs]
            pseudo_tensor = torch.tensor(pseudo, dtype=torch.float32)
        else:
            pseudo_tensor = torch.full((T,), -1.0, dtype=torch.float32)

        # Safety: trim/pad pseudo to current T
        if pseudo_tensor.shape[0] != T:
            if pseudo_tensor.shape[0] > T:
                pseudo_tensor = pseudo_tensor[:T]
            else:
                pad = torch.full((T - pseudo_tensor.shape[0],), -1.0)
                pseudo_tensor = torch.cat([pseudo_tensor, pad])

        return (video_tensor, audio_tensor, torch.tensor([T]),
                vid_id, label_tensor, pseudo_tensor)


def pad_collate_clip_pseudo(batch):
    batch = [b for b in batch if b[0].shape[0] > 0]
    if not batch:
        return (torch.empty(0), torch.empty(0), torch.empty(0),
                [], torch.empty(0), torch.empty(0))
    v_list, a_list, l_list, vids, lab_list, ps_list = zip(*batch)
    v_pad  = torch.nn.utils.rnn.pad_sequence(v_list,  batch_first=True)
    a_pad  = torch.nn.utils.rnn.pad_sequence(a_list,  batch_first=True)
    # pad pseudo with -1 (mask value) so padding is always ignored
    max_T = max(p.shape[0] for p in ps_list)
    ps_pad = torch.full((len(ps_list), max_T), -1.0)
    for i, p in enumerate(ps_list):
        ps_pad[i, :p.shape[0]] = p
    labels = torch.stack(lab_list)
    lengths = torch.tensor([l.item() for l in l_list])
    return v_pad, a_pad, lengths, list(vids), labels, ps_pad
