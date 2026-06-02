import os
import json
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

class XDViolenceDataset(Dataset):
    def __init__(self, rgb_dir, flow_dir, audio_dir, video_ids, labels_file, mode='train'):
        self.rgb_dir = rgb_dir
        self.flow_dir = flow_dir
        self.audio_dir = audio_dir
        self.video_ids = video_ids
        self.mode = mode 
        
        with open(labels_file, 'r') as f:
            self.labels_dict = json.load(f)

    def __len__(self):
        return len(self.video_ids)

    def __getitem__(self, idx):
        vid_id = self.video_ids[idx]
        
        # ==========================================
        # 1. LOAD VIDEO
        # ==========================================
        try:
            rgb_path = os.path.join(self.rgb_dir, f"{vid_id}.npy")
            flow_path = os.path.join(self.flow_dir, f"{vid_id}.npy")
            rgb_feat = np.load(rgb_path)
            flow_feat = np.load(flow_path)
        except FileNotFoundError:
            return torch.empty(0), torch.empty(0), torch.tensor([0]), vid_id, torch.tensor(-1)

        video_feat = np.concatenate((rgb_feat, flow_feat), axis=1)
        video_tensor = torch.tensor(video_feat, dtype=torch.float32)

        MAX_SEQ_LEN = 1000  
        if self.mode == 'train' and video_tensor.shape[0] > MAX_SEQ_LEN:
            indices = torch.linspace(0, video_tensor.shape[0] - 1, MAX_SEQ_LEN).long()
            video_tensor = video_tensor[indices]
            
        target_length = video_tensor.shape[0]

        # ==========================================
        # 2. LOAD AUDIO (__vggish Fix)
        # ==========================================
        parts = vid_id.split('__')
        base_vid_id = "__".join(parts[:-1]) if parts[-1].isdigit() else vid_id
        audio_path = os.path.join(self.audio_dir, f"{base_vid_id}__vggish.npy")
        
        if os.path.exists(audio_path):
            audio_feat = np.load(audio_path)
            audio_tensor = torch.tensor(audio_feat, dtype=torch.float32)
            
            # Align audio strictly to video length (Nearest-Neighbor Scaling for both up/down)
            if audio_tensor.shape[0] == 0:
                audio_tensor = torch.zeros((target_length, 128), dtype=torch.float32)
            elif audio_tensor.shape[0] != target_length:
                indices = torch.linspace(0, audio_tensor.shape[0] - 1, target_length).long()
                audio_tensor = audio_tensor[indices]
        else:
            audio_tensor = torch.zeros((target_length, 128), dtype=torch.float32)

        # ==========================================
        # 3. FETCH BINARY LABEL (Inversion Fix)
        # ==========================================
        # The provided JSON labels_file heavily misclassifies violent chunks as 0. 
        # Relying strictly on the filename nomenclature is 100% accurate for XD-Violence.
        # Normal = 0. Violence = 1.
        label = 0 if '_label_A' in vid_id else 1
                
        # Must be float32 for BCELoss
        label_tensor = torch.tensor(label, dtype=torch.float32) 

        return video_tensor, audio_tensor, torch.tensor([target_length]), vid_id, label_tensor


def pad_collate_fn(batch):
    batch = [b for b in batch if b[0].shape[0] > 0]
    if len(batch) == 0:
        return torch.empty(0), torch.empty(0), torch.empty(0), [], torch.empty(0)
    
    video_list, audio_list, lengths_list, vid_ids, labels_list = zip(*batch)
    
    video_padded = torch.nn.utils.rnn.pad_sequence(video_list, batch_first=True)
    audio_padded = torch.nn.utils.rnn.pad_sequence(audio_list, batch_first=True)
    labels_batched = torch.stack(labels_list)
    lengths = torch.tensor([l.item() for l in lengths_list])
    
    return video_padded, audio_padded, lengths, vid_ids, labels_batched