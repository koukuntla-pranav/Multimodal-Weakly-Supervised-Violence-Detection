"""
model_v9.py — Same architecture as model_v8 but accepts CLIP ViT-B/32
input features (512-d) instead of concatenated I3D RGB+Flow (2048-d).

Audio input is still 128-d VGGish. Joint head and cross-modal attention
unchanged. Forward returns (final_scores, v_scores, a_scores, dynamic_w,
joint_feat) just like model_v8, so train_10/train_11 can use the same
RTFM-style magnitude loss.
"""
import math
import torch
import torch.nn as nn


class PositionalEncoding1D(nn.Module):
    def __init__(self, d_model, max_len=10000):
        super().__init__()
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(1, max_len, d_model)
        pe[0, :, 0::2] = torch.sin(position * div_term)
        pe[0, :, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe, persistent=False)

    def forward(self, x):
        return x + self.pe[:, :x.size(1), :]


class TemporalConvBlock(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        bd = d_model // 3
        self.conv3  = nn.Conv1d(d_model, bd, 3,  padding=1,  bias=False)
        self.conv7  = nn.Conv1d(d_model, bd, 7,  padding=3,  bias=False)
        self.conv15 = nn.Conv1d(d_model, bd, 15, padding=7,  bias=False)
        self.fuse = nn.Conv1d(bd * 3, d_model, 1, bias=False)
        self.norm = nn.LayerNorm(d_model)
        self.act  = nn.GELU()

    def forward(self, x):
        xt = x.permute(0, 2, 1)
        b3, b7, b15 = self.act(self.conv3(xt)), self.act(self.conv7(xt)), self.act(self.conv15(xt))
        out = self.fuse(torch.cat([b3, b7, b15], dim=1)).permute(0, 2, 1)
        return self.norm(out + x)


class CrossModalAttention(nn.Module):
    def __init__(self, v_dim, a_dim, num_heads=4):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim  = v_dim // num_heads
        assert v_dim % num_heads == 0
        self.q_v = nn.Linear(v_dim, v_dim, bias=False)
        self.k_a = nn.Linear(a_dim, v_dim, bias=False)
        self.v_a = nn.Linear(a_dim, v_dim, bias=False)
        self.out = nn.Linear(v_dim, v_dim, bias=False)
        self.norm = nn.LayerNorm(v_dim)
        self.scale = math.sqrt(self.head_dim)

    def forward(self, v, a):
        B, T, _ = v.shape
        H, D = self.num_heads, self.head_dim
        Q = self.q_v(v).view(B, T, H, D).transpose(1, 2)
        K = self.k_a(a).view(B, T, H, D).transpose(1, 2)
        V = self.v_a(a).view(B, T, H, D).transpose(1, 2)
        attn = torch.softmax((Q @ K.transpose(-2, -1)) / self.scale, dim=-1)
        out  = (attn @ V).transpose(1, 2).reshape(B, T, -1)
        return self.norm(v + self.out(out))


class ModalityBranch(nn.Module):
    def __init__(self, in_dim, proj_dim, nhead, num_layers, dropout=0.3):
        super().__init__()
        self.norm  = nn.LayerNorm(in_dim)
        self.proj  = nn.Linear(in_dim, proj_dim)
        self.pos   = PositionalEncoding1D(proj_dim)
        self.tconv = TemporalConvBlock(proj_dim)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=proj_dim, nhead=nhead, dim_feedforward=proj_dim * 4,
            dropout=dropout, batch_first=True, norm_first=True)
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.score_head = nn.Sequential(
            nn.Linear(proj_dim, proj_dim // 2), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(proj_dim // 2, 1))

    def forward(self, x):
        x = self.proj(self.norm(x))
        x = self.tconv(self.pos(x))
        feat = self.transformer(x)
        scores = torch.sigmoid(self.score_head(feat)).squeeze(-1)
        return scores, feat


class DynamicFusionGate(nn.Module):
    def __init__(self, v_dim, a_dim):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(v_dim + a_dim, 128), nn.GELU(), nn.Dropout(0.2),
            nn.Linear(128, 1), nn.Sigmoid())

    def forward(self, v_feat, a_feat):
        return self.gate(torch.cat([v_feat, a_feat], dim=-1)).squeeze(-1)


class CLIP_ViTVAD_v9(nn.Module):
    """
    CLIP (512) video features + VGGish (128) audio features  ->
    multimodal temporal transformer with multi-scale temporal conv,
    cross-modal attention, and joint transformer head.
    Returns the joint pre-classifier features so the RTFM-style
    magnitude loss in train_11 can use them.
    """
    def __init__(self, v_dim=512, a_dim=128, v_proj=256, a_proj=128,
                 num_layers=4, dropout=0.3):
        super().__init__()
        self.video_branch = ModalityBranch(v_dim, v_proj, nhead=8,
                                           num_layers=num_layers, dropout=dropout)
        self.audio_branch = ModalityBranch(a_dim, a_proj, nhead=4,
                                           num_layers=num_layers, dropout=dropout)
        self.cross_attn = CrossModalAttention(v_proj, a_proj, num_heads=4)
        joint_dim = v_proj + a_proj
        self.joint_tconv = TemporalConvBlock(joint_dim)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=joint_dim, nhead=6, dim_feedforward=joint_dim * 4,
            dropout=dropout, batch_first=True, norm_first=True)
        self.joint_transformer = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.joint_score_head = nn.Sequential(
            nn.Linear(joint_dim, 128), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(128, 32), nn.GELU(),
            nn.Linear(32, 1))
        self.fusion_gate = DynamicFusionGate(v_proj, a_proj)

    def forward(self, video_features, audio_features):
        v_scores, v_feat = self.video_branch(video_features)
        a_scores, a_feat = self.audio_branch(audio_features)
        v_enriched = self.cross_attn(v_feat, a_feat)
        dynamic_w = self.fusion_gate(v_feat, a_feat)
        joint = torch.cat([v_enriched, a_feat], dim=-1)
        joint = self.joint_tconv(joint)
        joint_feat = self.joint_transformer(joint)
        final_scores = torch.sigmoid(self.joint_score_head(joint_feat)).squeeze(-1)
        return final_scores, v_scores, a_scores, dynamic_w, joint_feat
