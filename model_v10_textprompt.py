"""
model_v10_textprompt.py — VadCLIP-style text-prompt model.

Architecture:
  1. CLIP video features (T, 512)   [pre-extracted, frozen]
  2. CLIP text encoder              [loaded once, frozen]
       Encodes N anomaly category prompts -> (N, 512) embeddings
  3. Video features cross-attend to prompt embeddings:
       Q = video, K = V = prompt_embeds
  4. Cosine-similarity scores between each video snippet and the
     "abnormal" prompts feed an auxiliary head; the learned cross-attn
     branch feeds the main joint head.
  5. VGGish audio branch retained (same as model_v9)

Score = sigmoid( joint_head( cross_attended_video + audio ) )
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# Prompts used by VadCLIP-style methods on XD-Violence. Mix of negative anchor
# and several anomaly types. The CLIP text encoder embeds these into the same
# space as the image features, so cosine similarity is meaningful.
PROMPT_NORMAL  = ["a video of normal everyday activity"]
PROMPT_ANOMALY = [
    "a video of a fight or assault",
    "a video of an explosion",
    "a video of a shooting",
    "a video of abuse or violence",
    "a video of a riot",
    "a video of a car accident or crash",
]


# ── Building blocks reused from earlier models ───────────────────────────────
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


class ModalityBranch(nn.Module):
    def __init__(self, in_dim, proj_dim, nhead, num_layers, dropout=0.3):
        super().__init__()
        self.norm  = nn.LayerNorm(in_dim)
        self.proj  = nn.Linear(in_dim, proj_dim)
        self.pos   = PositionalEncoding1D(proj_dim)
        self.tconv = TemporalConvBlock(proj_dim)
        enc = nn.TransformerEncoderLayer(d_model=proj_dim, nhead=nhead,
            dim_feedforward=proj_dim * 4, dropout=dropout,
            batch_first=True, norm_first=True)
        self.transformer = nn.TransformerEncoder(enc, num_layers=num_layers)
        self.score_head = nn.Sequential(
            nn.Linear(proj_dim, proj_dim // 2), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(proj_dim // 2, 1))
    def forward(self, x):
        x = self.proj(self.norm(x))
        x = self.tconv(self.pos(x))
        feat = self.transformer(x)
        scores = torch.sigmoid(self.score_head(feat)).squeeze(-1)
        return scores, feat


# ── Text-prompt cross-attention ──────────────────────────────────────────────
class TextPromptCrossAttn(nn.Module):
    """
    Video snippets attend to anomaly-category prompt embeddings.
    Q from video (proj_dim), K/V from prompts (clip_dim -> proj_dim).
    """
    def __init__(self, v_dim, t_dim, num_heads=4, dropout=0.1):
        super().__init__()
        assert v_dim % num_heads == 0
        self.h = num_heads
        self.d = v_dim // num_heads
        self.q = nn.Linear(v_dim, v_dim, bias=False)
        self.k = nn.Linear(t_dim, v_dim, bias=False)
        self.v = nn.Linear(t_dim, v_dim, bias=False)
        self.out = nn.Linear(v_dim, v_dim, bias=False)
        self.norm = nn.LayerNorm(v_dim)
        self.drop = nn.Dropout(dropout)
        self.scale = math.sqrt(self.d)

    def forward(self, video_feat, prompt_emb):
        # video_feat: (B, T, V),  prompt_emb: (N, T_dim)
        B, T, _ = video_feat.shape
        N = prompt_emb.shape[0]
        Q = self.q(video_feat).view(B, T, self.h, self.d).transpose(1, 2)        # (B,h,T,d)
        # broadcast prompts across batch
        K = self.k(prompt_emb).view(N, self.h, self.d).permute(1, 0, 2)          # (h,N,d)
        V = self.v(prompt_emb).view(N, self.h, self.d).permute(1, 0, 2)          # (h,N,d)
        K = K.unsqueeze(0).expand(B, -1, -1, -1)                                  # (B,h,N,d)
        V = V.unsqueeze(0).expand(B, -1, -1, -1)
        attn = torch.softmax((Q @ K.transpose(-2, -1)) / self.scale, dim=-1)     # (B,h,T,N)
        out  = (attn @ V).transpose(1, 2).reshape(B, T, -1)                       # (B,T,V)
        return self.norm(video_feat + self.drop(self.out(out)))


# ── Main model ───────────────────────────────────────────────────────────────
class CLIP_TextPrompt_v10(nn.Module):
    """
    Inputs (per snippet):
       video CLIP feature (512)
       audio VGGish feature (128)
       + pre-computed CLIP text-encoder prompt embeddings (N, 512) — frozen.

    Outputs:
       final_scores (B,T) — joint-head sigmoid score
       v_scores     (B,T) — video-branch sigmoid score
       a_scores     (B,T) — audio-branch sigmoid score
       text_scores  (B,T) — softmax(violent_prompt_similarity / temperature)
       joint_feat   (B,T,joint_dim) — for RTFM magnitude loss
    """
    def __init__(self, v_dim=512, a_dim=128, t_dim=512,
                 v_proj=256, a_proj=128, num_layers=4, dropout=0.3,
                 prompt_embeds_normal=None, prompt_embeds_anomaly=None,
                 text_temperature=0.07):
        super().__init__()
        self.video_branch = ModalityBranch(v_dim, v_proj, 8, num_layers, dropout)
        self.audio_branch = ModalityBranch(a_dim, a_proj, 4, num_layers, dropout)

        # Register the frozen prompt embeddings as buffers (saved with state_dict).
        if prompt_embeds_normal is None:
            prompt_embeds_normal = torch.zeros(1, t_dim)
        if prompt_embeds_anomaly is None:
            prompt_embeds_anomaly = torch.zeros(6, t_dim)
        self.register_buffer("prompt_normal",  prompt_embeds_normal,  persistent=True)
        self.register_buffer("prompt_anomaly", prompt_embeds_anomaly, persistent=True)
        self.text_temperature = text_temperature

        self.text_xattn = TextPromptCrossAttn(v_proj, t_dim, num_heads=4, dropout=dropout)

        joint_dim = v_proj + a_proj
        self.joint_tconv = TemporalConvBlock(joint_dim)
        enc = nn.TransformerEncoderLayer(d_model=joint_dim, nhead=6,
            dim_feedforward=joint_dim * 4, dropout=dropout,
            batch_first=True, norm_first=True)
        self.joint_transformer = nn.TransformerEncoder(enc, num_layers=num_layers)
        self.joint_score_head = nn.Sequential(
            nn.Linear(joint_dim, 128), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(128, 32), nn.GELU(),
            nn.Linear(32, 1))

    def _text_similarity_score(self, raw_video_feat):
        """
        Cosine similarity between raw CLIP video features (512) and the
        anomaly prompt embeddings.  We pool max-similarity across all
        anomaly prompts versus the single normal prompt, softmax-normalize,
        and return P(violent | snippet) ∈ (0, 1).
        """
        # L2-normalise both sides for cosine.
        v = F.normalize(raw_video_feat, dim=-1)                          # (B,T,512)
        p_n = F.normalize(self.prompt_normal,  dim=-1)                    # (1,512)
        p_a = F.normalize(self.prompt_anomaly, dim=-1)                    # (N,512)
        sim_n = (v @ p_n.T).max(dim=-1).values                            # (B,T)
        sim_a = (v @ p_a.T).max(dim=-1).values                            # (B,T)
        logits = torch.stack([sim_n, sim_a], dim=-1) / self.text_temperature
        prob = torch.softmax(logits, dim=-1)                              # (B,T,2)
        return prob[..., 1]                                               # P(violent)

    def forward(self, video_features, audio_features):
        v_scores, v_feat = self.video_branch(video_features)              # (B,T,v_proj)
        a_scores, a_feat = self.audio_branch(audio_features)

        # Text-prompt cross-attention on the projected video features.
        v_enriched = self.text_xattn(v_feat, torch.cat([self.prompt_normal,
                                                         self.prompt_anomaly], dim=0))

        joint = torch.cat([v_enriched, a_feat], dim=-1)
        joint = self.joint_tconv(joint)
        joint_feat = self.joint_transformer(joint)
        final_scores = torch.sigmoid(self.joint_score_head(joint_feat)).squeeze(-1)

        text_scores = self._text_similarity_score(video_features)

        return final_scores, v_scores, a_scores, text_scores, joint_feat
