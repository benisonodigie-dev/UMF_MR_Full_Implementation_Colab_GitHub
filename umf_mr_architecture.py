"""
UMF-MR: Unified Multimodal Framework for Multi-Round Understanding and Generation
Full PyTorch Reference Implementation (Sections III-A to III-E, Eq. 1-5, Algorithm 1)
Authors: Benison Blessing Odigie & Susan Konyeha (University of Benin)
"""

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class UMFMRConfig:
    d_v: int = 1152          # SigLIP-SO400M/14 hidden dim
    d_a: int = 1280          # Whisper-Large-v3 hidden dim
    d_h: int = 3584          # Qwen2.5-7B hidden dim (5120 for 14B)
    num_layers: int = 28     # 28 for 7B, 48 for 14B
    num_kv_heads: int = 4    # GQA KV heads (8 for 14B)
    head_dim: int = 128
    k_global: int = 64       # K=64 global semantic tokens
    m_local: int = 32        # M=32 spatial-anchor tokens
    l_mem: int = 128         # L_mem=128 Episodic Memory slots
    l_txt: int = 512         # Bounded sliding text window
    ema_alpha: float = 0.35  # Eq. 1 EMA update rate
    tau_nce: float = 0.07    # Eq. 3 InfoNCE temperature
    n_neg: int = 16          # Eq. 3 hard negative distractors
    tau_safe: float = 0.80   # Eq. 5 MR-Guard threshold
    guard_weights: Tuple[float, float, float] = (0.40, 0.35, 0.25)
    loss_weights: Tuple[float, float, float, float] = (1.0, 0.5, 0.25, 0.8)
    lora_r_attn: int = 32
    lora_alpha_attn: int = 64
    lora_r_ffn: int = 16
    lora_alpha_ffn: int = 32
    ode_steps: int = 25
    latent_queries: int = 64


class Box2DPositionalEncoder(nn.Module):
    """Encodes normalized 2D bounding boxes [x1, y1, x2, y2, w, h] into d_h embeddings."""
    def __init__(self, d_h: int):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(6, d_h // 4),
            nn.GELU(),
            nn.Linear(d_h // 4, d_h),
            nn.LayerNorm(d_h),
        )

    def forward(self, boxes: torch.Tensor) -> torch.Tensor:
        # boxes: [B, M, 4] in [0, 1]
        x1, y1, x2, y2 = boxes.unbind(dim=-1)
        w = (x2 - x1).clamp(min=0.0)
        h = (y2 - y1).clamp(min=0.0)
        feats = torch.stack([x1, y1, x2, y2, w, h], dim=-1)
        return self.mlp(feats)


class HierarchicalQFormerLayer(nn.Module):
    def __init__(self, d_h: int, nhead: int = 16, dropout: float = 0.1):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_h, nhead, dropout=dropout, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(d_h, nhead, dropout=dropout, batch_first=True)
        self.ffn = nn.Sequential(
            nn.Linear(d_h, d_h * 4),
            nn.GELU(),
            nn.Linear(d_h * 4, d_h),
        )
        self.norm1 = nn.LayerNorm(d_h)
        self.norm2 = nn.LayerNorm(d_h)
        self.norm3 = nn.LayerNorm(d_h)

    def forward(self, queries: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        q = self.norm1(queries)
        queries = queries + self.self_attn(q, q, q)[0]
        q = self.norm2(queries)
        queries = queries + self.cross_attn(q, context, context)[0]
        queries = queries + self.ffn(self.norm3(queries))
        return queries


class HierarchicalCrossModalQFormer(nn.Module):
    """6-layer Hierarchical Q-Former compressing visual/audio inputs into K=64 global + M=32 local tokens."""
    def __init__(self, cfg: UMFMRConfig, num_layers: int = 6):
        super().__init__()
        self.cfg = cfg
        self.vis_proj = nn.Linear(cfg.d_v, cfg.d_h)
        self.aud_proj = nn.Linear(cfg.d_a, cfg.d_h)
        self.box_enc = Box2DPositionalEncoder(cfg.d_h)
        self.global_queries = nn.Parameter(torch.randn(1, cfg.k_global, cfg.d_h) * 0.02)
        self.local_queries = nn.Parameter(torch.randn(1, cfg.m_local, cfg.d_h) * 0.02)
        self.layers = nn.ModuleList([HierarchicalQFormerLayer(cfg.d_h) for _ in range(num_layers)])

    def forward(
        self,
        f_v: torch.Tensor,
        m_prev: torch.Tensor,
        x_t_emb: torch.Tensor,
        boxes_t: Optional[torch.Tensor] = None,
        f_a: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        B = f_v.size(0)
        vis_h = self.vis_proj(f_v)
        ctx_parts = [vis_h, m_prev, x_t_emb]
        z_aud = None
        if f_a is not None:
            z_aud = self.aud_proj(f_a)
            ctx_parts.append(z_aud)
        context = torch.cat(ctx_parts, dim=1)

        q_glob = self.global_queries.expand(B, -1, -1)
        q_loc = self.local_queries.expand(B, -1, -1)
        if boxes_t is not None:
            q_loc = q_loc + self.box_enc(boxes_t)

        queries = torch.cat([q_glob, q_loc], dim=1)
        for layer in self.layers:
            queries = layer(queries, context)

        z_glob = queries[:, : self.cfg.k_global, :]
        z_loc = queries[:, self.cfg.k_global :, :]
        return z_glob, z_loc, z_aud


class SlotRoutedEpisodicMemoryBank(nn.Module):
    """
    Constant O(L_mem) Episodic Memory Bank implementing Eq. (1):
    M_t = Normalize( A_t [ alpha * D_t^{-1} S_t (G_t * Z_t^{loc}) + (1 - alpha) * M_{t-1} ] + (I - A_t) M_{t-1} )
    """
    def __init__(self, cfg: UMFMRConfig):
        super().__init__()
        self.cfg = cfg
        self.w_q = nn.Linear(cfg.d_h, cfg.d_h, bias=False)
        self.w_k = nn.Linear(cfg.d_h, cfg.d_h, bias=False)
        self.salience_gate = nn.Sequential(
            nn.Linear(cfg.d_h * 2, cfg.d_h // 4),
            nn.GELU(),
            nn.Linear(cfg.d_h // 4, 1),
            nn.Sigmoid(),
        )
        self.init_slots = nn.Parameter(F.normalize(torch.randn(1, cfg.l_mem, cfg.d_h), dim=-1))

    def init_memory(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return self.init_slots.expand(batch_size, -1, -1).to(device)

    def forward(
        self,
        m_prev: torch.Tensor,
        z_loc: torch.Tensor,
        h_ent: torch.Tensor,
        freeze: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if freeze:
            return m_prev, torch.zeros(m_prev.size(0), self.cfg.l_mem, self.cfg.m_local, device=m_prev.device)

        B, L_mem, d_h = m_prev.shape
        M = z_loc.size(1)

        # Scaled dot-product routing affinity [B, L_mem, M]
        q_slots = self.w_q(m_prev)
        k_toks = self.w_k(z_loc)
        logits = torch.matmul(q_slots, k_toks.transpose(1, 2)) / math.sqrt(d_h)

        # Hard top-1 slot assignment per local token with straight-through gradient
        top_idx = logits.argmax(dim=1)  # [B, M]
        s_hard = F.one_hot(top_idx, num_classes=L_mem).transpose(1, 2).float()  # [B, L_mem, M]
        s_soft = F.softmax(logits, dim=1)
        s_t = s_hard - s_soft.detach() + s_soft

        # Row-normalization D_t^{-1} S_t where D_t = diag(max(S_t 1_M, 1))
        slot_counts = s_hard.sum(dim=-1, keepdim=True)  # [B, L_mem, 1]
        active_mask = (slot_counts > 0).float()         # A_t diagonal [B, L_mem, 1]
        d_inv = 1.0 / slot_counts.clamp(min=1.0)

        # Per-token salience gate G_t in [0, 1]^{M x 1}
        g_t = self.salience_gate(torch.cat([z_loc, h_ent], dim=-1))  # [B, M, 1]
        routed_updates = torch.bmm(d_inv * s_t, g_t * z_loc)         # [B, L_mem, d_h]

        alpha = self.cfg.ema_alpha
        updated_active = alpha * routed_updates + (1.0 - alpha) * m_prev
        m_tilde = active_mask * updated_active + (1.0 - active_mask) * m_prev
        m_t = F.normalize(m_tilde, p=2, dim=-1, eps=1e-6)
        return m_t, s_hard


class MultiRoundContrastiveLoss(nn.Module):
    """Multi-Round Contrastive Entity Alignment (MR-CEA, Eq. 3)."""
    def __init__(self, tau: float = 0.07):
        super().__init__()
        self.tau = tau

    def forward(self, h_anchor: torch.Tensor, h_pos: torch.Tensor, h_negs: torch.Tensor) -> torch.Tensor:
        # h_anchor: [P, d_h], h_pos: [P, d_h], h_negs: [P, N_neg, d_h]
        h_a = F.normalize(h_anchor, dim=-1)
        h_p = F.normalize(h_pos, dim=-1)
        h_n = F.normalize(h_negs, dim=-1)

        pos_sim = (h_a * h_p).sum(dim=-1, keepdim=True) / self.tau        # [P, 1]
        neg_sim = torch.bmm(h_n, h_a.unsqueeze(-1)).squeeze(-1) / self.tau # [P, N_neg]
        logits = torch.cat([pos_sim, neg_sim], dim=-1)
        labels = torch.zeros(h_a.size(0), dtype=torch.long, device=h_a.device)
        return F.cross_entropy(logits, labels)


class BoxHead(nn.Module):
    """Spatial coordinate regression head predicting normalized [x1, y1, x2, y2] + GIoU loss."""
    def __init__(self, d_h: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_h, d_h // 2),
            nn.GELU(),
            nn.Linear(d_h // 2, 4),
            nn.Sigmoid(),
        )

    def forward(self, h_ground: torch.Tensor) -> torch.Tensor:
        raw = self.net(h_ground)
        x1 = torch.min(raw[..., 0], raw[..., 2])
        y1 = torch.min(raw[..., 1], raw[..., 3])
        x2 = torch.max(raw[..., 0], raw[..., 2])
        y2 = torch.max(raw[..., 1], raw[..., 3])
        return torch.stack([x1, y1, x2, y2], dim=-1)

    @staticmethod
    def generalized_iou_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        inter_x1 = torch.max(pred[..., 0], target[..., 0])
        inter_y1 = torch.max(pred[..., 1], target[..., 1])
        inter_x2 = torch.min(pred[..., 2], target[..., 2])
        inter_y2 = torch.min(pred[..., 3], target[..., 3])
        inter_area = (inter_x2 - inter_x1).clamp(min=0) * (inter_y2 - inter_y1).clamp(min=0)

        area_p = (pred[..., 2] - pred[..., 0]).clamp(min=0) * (pred[..., 3] - pred[..., 1]).clamp(min=0)
        area_t = (target[..., 2] - target[..., 0]).clamp(min=0) * (target[..., 3] - target[..., 1]).clamp(min=0)
        union = (area_p + area_t - inter_area).clamp(min=1e-6)
        iou = inter_area / union

        enc_x1 = torch.min(pred[..., 0], target[..., 0])
        enc_y1 = torch.min(pred[..., 1], target[..., 1])
        enc_x2 = torch.max(pred[..., 2], target[..., 2])
        enc_y2 = torch.max(pred[..., 3], target[..., 3])
        enc_area = ((enc_x2 - enc_x1).clamp(min=0) * (enc_y2 - enc_y1).clamp(min=0)).clamp(min=1e-6)
        giou = iou - (enc_area - union) / enc_area
        return F.l1_loss(pred, target) + (1.0 - giou).mean()


class MemoryConditionedRectifiedFlowHead(nn.Module):
    """
    Rectified Flow velocity predictor v_theta conditioned on U_t (64 queries) and M_{t-1} (128 slots),
    executing straight-line 25-step Euler ODE synthesis (Eq. 2).
    """
    def __init__(self, cfg: UMFMRConfig, latent_channels: int = 4, latent_hw: int = 64):
        super().__init__()
        self.cfg = cfg
        self.latent_channels = latent_channels
        self.latent_hw = latent_hw
        self.cond_proj = nn.Linear(cfg.d_h, 512)
        self.time_mlp = nn.Sequential(nn.Linear(1, 512), nn.SiLU(), nn.Linear(512, 512))
        self.in_conv = nn.Conv2d(latent_channels, 512, kernel_size=3, padding=1)
        self.cross_attn = nn.MultiheadAttention(512, num_heads=8, batch_first=True)
        self.out_conv = nn.Conv2d(512, latent_channels, kernel_size=3, padding=1)

    def predict_velocity(
        self, x_tf: torch.Tensor, t_f: torch.Tensor, u_t: torch.Tensor, m_prev: torch.Tensor
    ) -> torch.Tensor:
        B, C, H, W = x_tf.shape
        cond = self.cond_proj(torch.cat([u_t, m_prev], dim=1))  # [B, 192, 512]
        t_emb = self.time_mlp(t_f.view(B, 1)).unsqueeze(1)      # [B, 1, 512]
        h = self.in_conv(x_tf).flatten(2).transpose(1, 2) + t_emb
        h = h + self.cross_attn(h, cond, cond)[0]
        h = h.transpose(1, 2).view(B, 512, H, W)
        return self.out_conv(h)

    def rf_loss(self, x_1: torch.Tensor, u_t: torch.Tensor, m_prev: torch.Tensor) -> torch.Tensor:
        B = x_1.size(0)
        x_0 = torch.randn_like(x_1)
        t_f = torch.rand(B, device=x_1.device)
        t_view = t_f.view(B, 1, 1, 1)
        x_tf = (1.0 - t_view) * x_0 + t_view * x_1
        v_pred = self.predict_velocity(x_tf, t_f, u_t, m_prev)
        return F.mse_loss(v_pred, x_1 - x_0)

    @torch.no_grad()
    def sample_euler(self, u_t: torch.Tensor, m_prev: torch.Tensor, steps: int = 25) -> torch.Tensor:
        B = u_t.size(0)
        x = torch.randn(B, self.latent_channels, self.latent_hw, self.latent_hw, device=u_t.device)
        dt = 1.0 / steps
        for s in range(steps):
            t_f = torch.full((B,), s * dt, device=u_t.device)
            v = self.predict_velocity(x, t_f, u_t, m_prev)
            x = x + dt * v
        return x


class MRGuardGate(nn.Module):
    """
    Closed-Loop Online Multi-Round Safety Gate (Section III-E, Eq. 5, Algorithm 1 lines 13-17):
    S_t = 0.40 * TTCS_hat_t + 0.35 * GRR_hat_t + 0.25 * (1 - SHI_hat_t) >= tau_safe (0.80)
    """
    def __init__(self, cfg: UMFMRConfig):
        super().__init__()
        self.cfg = cfg

    def evaluate(
        self,
        ttcs_hat: float,
        grr_hat: float,
        shi_hat: float,
    ) -> Tuple[float, bool]:
        w1, w2, w3 = self.cfg.guard_weights
        s_t = w1 * ttcs_hat + w2 * grr_hat + w3 * (1.0 - shi_hat)
        passed = s_t >= self.cfg.tau_safe
        return s_t, passed


def compute_analytic_kv_cache_gb(cfg: UMFMRConfig, num_visual_tokens: int, dtype_bytes: int = 2) -> float:
    """Exact GQA visual KV-cache calculation from Section III-F (bytes / 1e9)."""
    bytes_per_token = 2 * cfg.num_layers * (cfg.num_kv_heads * cfg.head_dim) * dtype_bytes
    return (num_visual_tokens * bytes_per_token) / 1e9
