import torch
import torch.nn as nn
import torch.nn.functional as F
import math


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
    """
    Multi-scale temporal convolution: captures short (k=3), medium (k=7), and
    long (k=15) temporal patterns in parallel, then fuses them.
    This is the key to capturing violence events of varying duration.
    """
    def __init__(self, d_model):
        super().__init__()
        branch_dim = d_model // 3

        self.conv3  = nn.Conv1d(d_model, branch_dim, kernel_size=3,  padding=1,  bias=False)
        self.conv7  = nn.Conv1d(d_model, branch_dim, kernel_size=7,  padding=3,  bias=False)
        self.conv15 = nn.Conv1d(d_model, branch_dim, kernel_size=15, padding=7,  bias=False)

        self.fuse = nn.Conv1d(branch_dim * 3, d_model, kernel_size=1, bias=False)
        self.norm = nn.LayerNorm(d_model)
        self.act  = nn.GELU()

    def forward(self, x):
        # x: (B, T, C)
        xt = x.permute(0, 2, 1)  # (B, C, T)
        b3  = self.act(self.conv3(xt))
        b7  = self.act(self.conv7(xt))
        b15 = self.act(self.conv15(xt))
        out = self.fuse(torch.cat([b3, b7, b15], dim=1))  # (B, C, T)
        out = out.permute(0, 2, 1)                        # (B, T, C)
        return self.norm(out + x)                         # residual


class CrossModalAttention(nn.Module):
    """
    Video attends to audio and vice-versa. This allows the model to detect
    cases where silence accompanies violent motion, or screaming accompanies
    normal-looking video — the cross-modal discrepancy itself is informative.
    """
    def __init__(self, v_dim, a_dim, num_heads=4):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim  = v_dim // num_heads
        assert v_dim % num_heads == 0

        self.q_v = nn.Linear(v_dim, v_dim, bias=False)
        self.k_a = nn.Linear(a_dim, v_dim, bias=False)
        self.v_a = nn.Linear(a_dim, v_dim, bias=False)
        self.out  = nn.Linear(v_dim, v_dim, bias=False)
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
    """
    Per-modality encoder: project → positional encoding → multi-scale conv
    → transformer → score head.
    """
    def __init__(self, in_dim, proj_dim, nhead, num_layers, dropout=0.3):
        super().__init__()
        self.norm  = nn.LayerNorm(in_dim)
        self.proj  = nn.Linear(in_dim, proj_dim)
        self.pos   = PositionalEncoding1D(proj_dim)
        self.tconv = TemporalConvBlock(proj_dim)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=proj_dim, nhead=nhead,
            dim_feedforward=proj_dim * 4,
            dropout=dropout, batch_first=True,
            norm_first=True          # Pre-LN: more stable training
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=num_layers)

        self.score_head = nn.Sequential(
            nn.Linear(proj_dim, proj_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(proj_dim // 2, 1)
        )

    def forward(self, x):
        x = self.norm(x)
        x = self.proj(x)
        x = self.pos(x)
        x = self.tconv(x)
        feat = self.transformer(x)
        scores = torch.sigmoid(self.score_head(feat)).squeeze(-1)
        return scores, feat


class DynamicFusionGate(nn.Module):
    """
    Frame-level adaptive fusion. Learns WHEN to trust video vs audio.
    """
    def __init__(self, v_dim, a_dim):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(v_dim + a_dim, 128),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(128, 1),
            nn.Sigmoid()
        )

    def forward(self, v_feat, a_feat):
        return self.gate(torch.cat([v_feat, a_feat], dim=-1)).squeeze(-1)


class Enhanced_ViTVAD_v7(nn.Module):
    """
    v7: Stronger temporal modeling + cross-modal attention.

    Key changes vs v6:
      1. Multi-scale temporal conv (k=3,7,15) replaces single k=3 conv
      2. Cross-modal attention: video attends to audio for discrepancy cues
      3. Joint transformer runs on CONCATENATED features (not just concat+conv)
      4. Pre-LayerNorm transformers for more stable training
      5. Score head outputs raw logits → sigmoid ONCE (no double-sigmoid bug)
    """
    def __init__(self, v_dim=2048, a_dim=128, v_proj=256, a_proj=128,
                 num_layers=4, dropout=0.3):
        super().__init__()

        self.video_branch = ModalityBranch(v_dim, v_proj, nhead=8,
                                           num_layers=num_layers, dropout=dropout)
        self.audio_branch = ModalityBranch(a_dim, a_proj, nhead=4,
                                           num_layers=num_layers, dropout=dropout)

        # Cross-modal attention: enrich video features with audio context
        self.cross_attn = CrossModalAttention(v_proj, a_proj, num_heads=4)

        # Joint branch: fuse enriched v + a features
        joint_dim = v_proj + a_proj

        self.joint_tconv = TemporalConvBlock(joint_dim)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=joint_dim, nhead=6,
            dim_feedforward=joint_dim * 4,
            dropout=dropout, batch_first=True,
            norm_first=True
        )
        self.joint_transformer = nn.TransformerEncoder(enc_layer, num_layers=num_layers)

        self.joint_score_head = nn.Sequential(
            nn.Linear(joint_dim, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 32),
            nn.GELU(),
            nn.Linear(32, 1)
        )

        self.fusion_gate = DynamicFusionGate(v_proj, a_proj)

    def forward(self, video_features, audio_features):
        v_scores, v_feat = self.video_branch(video_features)
        a_scores, a_feat = self.audio_branch(audio_features)

        # Enrich video features with audio context
        v_enriched = self.cross_attn(v_feat, a_feat)

        # Dynamic gate (frame-level)
        dynamic_w = self.fusion_gate(v_feat, a_feat)

        # Joint branch
        joint = torch.cat([v_enriched, a_feat], dim=-1)
        joint = self.joint_tconv(joint)
        joint_out = self.joint_transformer(joint)
        final_scores = torch.sigmoid(self.joint_score_head(joint_out)).squeeze(-1)

        return final_scores, v_scores, a_scores, dynamic_w
