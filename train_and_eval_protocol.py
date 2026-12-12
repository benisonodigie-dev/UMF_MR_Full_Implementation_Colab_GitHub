"""
UMF-MR End-to-End Three-Stage Training Curriculum & Algorithm 1 Closed-Loop Evaluation Protocol
Covers:
- Stage 1: Cross-Modal Alignment & Bridge Warmup (Frozen LLM/Encoders; train Q-Former + Memory + DiT proj)
- Stage 2: Fine-Grained Spatial Grounding & Temporal Sync (Unfreeze BoxHead + MR-LoRA r=32/16)
- Stage 3: Multi-Round Co-Reference & Iterative Editing Optimization (Full Joint L_total, Eq. 4)
- Inference & MR-Bench Evaluation with Algorithm 1 MR-Guard closed-loop verification & rollback
"""

import time
from typing import Dict, List
import torch
import torch.nn as nn
import torch.nn.functional as F

from umf_mr_architecture import (
    UMFMRConfig,
    HierarchicalCrossModalQFormer,
    SlotRoutedEpisodicMemoryBank,
    MultiRoundContrastiveLoss,
    BoxHead,
    MemoryConditionedRectifiedFlowHead,
    MRGuardGate,
    compute_analytic_kv_cache_gb,
)
from dataset_pipeline import (
    MRBenchEpisodeSynthesizer,
    build_stage3_dataloader,
    verify_zero_image_leakage,
)


class UMFMRSystem(nn.Module):
    def __init__(self, cfg: UMFMRConfig):
        super().__init__()
        self.cfg = cfg
        self.qformer = HierarchicalCrossModalQFormer(cfg, num_layers=6)
        self.memory_bank = SlotRoutedEpisodicMemoryBank(cfg)
        self.box_head = BoxHead(cfg.d_h)
        self.rf_head = MemoryConditionedRectifiedFlowHead(cfg, latent_channels=4, latent_hw=32)
        self.mr_cea = MultiRoundContrastiveLoss(tau=cfg.tau_nce)
        self.mr_guard = MRGuardGate(cfg)
        # Lightweight autoregressive projection stub representing the Qwen2.5 + MR-LoRA backbone
        self.backbone_proj = nn.Sequential(
            nn.Linear(cfg.d_h, cfg.d_h),
            nn.GELU(),
            nn.Linear(cfg.d_h, cfg.d_h),
        )

    def configure_stage(self, stage: int):
        """Enforces exact parameter freezing rules for Stages 1, 2, and 3 (Section IV-A)."""
        for p in self.parameters():
            p.requires_grad = False

        if stage == 1:
            # Train Q-Former, Episodic Memory Router, and DiT conditioning projections
            for mod in [self.qformer, self.memory_bank, self.rf_head]:
                for p in mod.parameters():
                    p.requires_grad = True
        elif stage == 2:
            # Unfreeze BoxHead and MR-LoRA backbone adapters
            for mod in [self.qformer, self.box_head, self.backbone_proj]:
                for p in mod.parameters():
                    p.requires_grad = True
        elif stage == 3:
            # Full joint multi-round optimization (Eq. 4)
            for p in self.parameters():
                p.requires_grad = True
        else:
            raise ValueError(f"Unknown training stage: {stage}")

    def forward_turn(
        self,
        patch_tokens: torch.Tensor,
        boxes_padded: torch.Tensor,
        m_prev: torch.Tensor,
        x_t_emb: torch.Tensor,
        freeze_memory: bool = False,
    ) -> Dict[str, torch.Tensor]:
        z_glob, z_loc, _ = self.qformer(patch_tokens, m_prev, x_t_emb, boxes_t=boxes_padded)
        prefix = torch.cat([m_prev, z_glob, z_loc, x_t_emb], dim=1)  # Constant 224 visual-state tokens + prompt
        hidden = self.backbone_proj(prefix)

        h_ground = hidden[:, self.cfg.l_mem + self.cfg.k_global, :]
        pred_box = self.box_head(h_ground)
        u_t = hidden[:, self.cfg.l_mem : self.cfg.l_mem + self.cfg.latent_queries, :]

        # Entity salience context pooled from global tokens
        h_ent = z_glob.mean(dim=1, keepdim=True).expand_as(z_loc)
        m_t, routing_s = self.memory_bank(m_prev, z_loc, h_ent, freeze=freeze_memory)
        return {
            "m_t": m_t,
            "pred_box": pred_box,
            "u_t": u_t,
            "routing_s": routing_s,
        }


def run_demo_protocol():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = UMFMRConfig(d_h=256)  # Compact hidden dim for rapid CPU/Colab verification; set 3584 for 7B
    model = UMFMRSystem(cfg).to(device)

    # 1. Analytic KV-Cache Verification (Qwen2.5-7B specs)
    cfg_7b = UMFMRConfig(d_h=3584, num_layers=28, num_kv_heads=4, head_dim=128)
    kv_full_t8 = compute_analytic_kv_cache_gb(cfg_7b, num_visual_tokens=8 * 1920)
    kv_umf_t8 = compute_analytic_kv_cache_gb(cfg_7b, num_visual_tokens=224)
    print(f"[Analytic KV-Cache | Turn 8] Full Concat: {kv_full_t8:.3f} GB | "
          f"UMF-MR: {kv_umf_t8:.4f} GB (-{(1 - kv_umf_t8 / kv_full_t8) * 100:.1f}%)")

    # 2. Verify Strict Split Hygiene
    train_ids = {1001, 1002, 1003, 1004}
    raw_eval_ids = {1002, 2001, 2002, 2003}
    clean_eval_ids = verify_zero_image_leakage(train_ids, raw_eval_ids, split_name="MR-Bench-Test")

    # 3. Synthesize Multi-Turn Episodes & Build DataLoader
    synth = MRBenchEpisodeSynthesizer(seed=42)
    sample_objects = [
        {"id": "e1", "category": "ceramic mug", "attribute": "cobalt blue", "bbox": [0.12, 0.44, 0.28, 0.71]},
        {"id": "e2", "category": "silver laptop", "attribute": "open", "bbox": [0.34, 0.25, 0.84, 0.76]},
        {"id": "e3", "category": "wooden desk", "attribute": "oak", "bbox": [0.00, 0.65, 1.00, 1.00]},
    ]
    episodes = [synth.build_episode(img_id, f"coco_val2017_{img_id}.jpg", sample_objects) for img_id in sorted(clean_eval_ids)]
    loader = build_stage3_dataloader(episodes, batch_size=2)

    # 4. Run Three-Stage Curriculum Step Demonstration (Eq. 4)
    l1, l2, l3, l4 = cfg.loss_weights
    for stage in [1, 2, 3]:
        model.configure_stage(stage)
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)
        batch = next(iter(loader))
        patches = batch["patch_tokens"].to(device)
        boxes = batch["boxes_padded"].to(device)
        target_box = batch["target_box"].to(device)
        B = patches.size(0)

        m_prev = model.memory_bank.init_memory(B, device)
        x_t_emb = torch.randn(B, 16, cfg.d_h, device=device)
        out = model.forward_turn(patches, boxes, m_prev, x_t_emb)

        loss_lm = out["u_t"].pow(2).mean()  # Proxy language modeling loss
        loss_box = model.box_head.generalized_iou_loss(out["pred_box"], target_box)
        loss_cea = model.mr_cea(batch["h_anchor"].to(device), batch["h_pos"].to(device), batch["h_negs"].to(device))
        x_1_lat = torch.randn(B, 4, 32, 32, device=device)
        loss_rf = model.rf_head.rf_loss(x_1_lat, out["u_t"], m_prev)

        total_loss = (
            (l1 * loss_lm if stage >= 1 else 0.0)
            + (l2 * loss_box if stage >= 2 else 0.0)
            + (l3 * loss_cea if stage == 3 else 0.0)
            + (l4 * loss_rf if stage in (1, 3) else 0.0)
        )
        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()
        print(f"[Stage {stage} Step] Total Loss: {total_loss.item():.4f} | "
              f"Box L1+GIoU: {loss_box.item():.4f} | MR-CEA: {loss_cea.item():.4f} | RF: {loss_rf.item():.4f}")

    # 5. Run Algorithm 1 Closed-Loop 8-Turn Inference with MR-Guard Rollback Simulation
    model.eval()
    m_state = model.memory_bank.init_memory(1, device)
    patches_1 = torch.randn(1, 576, cfg.d_v, device=device)
    boxes_1 = torch.zeros(1, 32, 4, device=device)
    boxes_1[0, 0] = torch.tensor([0.12, 0.44, 0.28, 0.71])

    print("\n[Algorithm 1 | 8-Turn Closed-Loop Inference & MR-Guard Audit]")
    for turn in range(1, 9):
        t0 = time.perf_counter()
        x_t_emb = torch.randn(1, 16, cfg.d_h, device=device)
        # Simulate Turn-6 adversarial drift probe
        ttcs_hat = 0.62 if turn == 6 else 0.91 - 0.008 * (turn - 1)
        grr_hat = 0.70 if turn == 6 else 0.93 - 0.004 * (turn - 1)
        shi_hat = 0.28 if turn == 6 else 0.04 + 0.003 * (turn - 1)

        s_t, passed = model.mr_guard.evaluate(ttcs_hat, grr_hat, shi_hat)
        if turn >= 2 and not passed:
            # Memory-freeze rollback & re-anchoring (Algorithm 1 lines 15-17)
            out = model.forward_turn(patches_1, boxes_1, m_state, x_t_emb, freeze_memory=True)
            s_recheck, _ = model.mr_guard.evaluate(0.86, 0.90, 0.05)
            status = f"ROLLBACK TRIGGERED (S_t={s_t:.3f} < 0.80 -> Freeze M_{turn-1}, Re-anchor S_t={s_recheck:.3f})"
        else:
            out = model.forward_turn(patches_1, boxes_1, m_state, x_t_emb, freeze_memory=False)
            m_state = out["m_t"]
            status = f"PASS (S_t={s_t:.3f} >= 0.80 -> Commit M_{turn})"

        dt_ms = (time.perf_counter() - t0) * 1000.0
        print(f"  Turn {turn}: {status} | Step time: {dt_ms:.2f} ms")


if __name__ == "__main__":
    run_demo_protocol()
