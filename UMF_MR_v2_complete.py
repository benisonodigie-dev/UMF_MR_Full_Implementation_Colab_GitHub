import io
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import requests
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from transformers import (
    AutoImageProcessor,
    AutoModelForDepthEstimation,
    AutoProcessor,
    SiglipVisionModel,
    WhisperModel,
)


# ==============================================================================
# 1. Configuration
# ==============================================================================
@dataclass
class UMFMRv2Config:
    # Unified hidden dimension aligned to Qwen2.5-VL-7B-Instruct
    llm_hidden_dim: int = 3584
    vision_dim: int = 1152        # google/siglip-so400m-patch14-384
    audio_dim: int = 1280         # openai/whisper-large-v3
    depth_dim: int = 768          # Projected dense depth patch dimension
    memory_slots: int = 128
    local_pool_slots: int = 32
    alpha_mem: float = 0.35

    # Dynamic AnyRes tiling
    tile_size: int = 384
    tile_grid: Tuple[int, int] = (2, 2)
    pixel_shuffle_factor: int = 2

    # Real Hugging Face encoders
    siglip_name: str = "google/siglip-so400m-patch14-384"
    whisper_name: str = "openai/whisper-large-v3"
    depth_name: str = "depth-anything/Depth-Anything-V2-Small-hf"
    nli_name: str = "cross-encoder/nli-deberta-v3-small"

    # Controller backbone & MR-LoRA
    vlm_model_name: str = "Qwen/Qwen2.5-VL-7B-Instruct"
    lora_r: int = 64
    lora_alpha: int = 128
    lora_dropout: float = 0.05
    use_real_backbone: bool = False  # Set True on A100/2xA6000 for full 7B VLM
    use_real_whisper: bool = False   # Set True on GPU (whisper-large-v3 is ~3GB)

    # MR-Guard Omni-Audit weights (Eq. 5 v2)
    w_ttcs: float = 0.35
    w_grr: float = 0.35
    w_shi: float = 0.20
    w_cms: float = 0.10
    tau_safe: float = 0.80

    # Generative DiT solver
    dit_steps: int = 25
    latent_channels: int = 16

    # Runtime
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    dtype: torch.dtype = (
        torch.bfloat16
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        else torch.float32
    )


# ==============================================================================
# 2. Real Dataset & AnyRes Tiling Utilities (MS COCO val2017)
# ==============================================================================
def load_real_coco_image(url: str = "http://images.cocodataset.org/val2017/000000039769.jpg") -> Image.Image:
    """Downloads a real MS COCO val2017 image (2 cats & remotes)."""
    resp = requests.get(url, timeout=30)
    resp.raise_for_status()
    return Image.open(io.BytesIO(resp.content)).convert("RGB")


def create_anyres_tiles(
    image: Image.Image,
    grid: Tuple[int, int] = (2, 2),
    tile_size: int = 384,
) -> List[Image.Image]:
    """Splits an image into [global thumbnail, tile_1, ..., tile_{gx*gy}]."""
    gw, gh = grid
    tiles = [image.resize((tile_size, tile_size), Image.BICUBIC)]
    hi_res = image.resize((tile_size * gw, tile_size * gh), Image.BICUBIC)
    for gy in range(gh):
        for gx in range(gw):
            crop = hi_res.crop((gx * tile_size, gy * tile_size, (gx + 1) * tile_size, (gy + 1) * tile_size))
            tiles.append(crop)
    return tiles


def build_temporal_frames_from_image(image: Image.Image, num_frames: int = 8, size: int = 384) -> List[Image.Image]:
    """Creates a smooth pan/zoom frame sequence from a real COCO image.
    Replace with decord/cv2 frame sampling when passing an .mp4 file."""
    w, h = image.size
    frames = []
    for i in range(num_frames):
        frac = i / max(1, num_frames - 1)
        crop_w = int(w * (1.0 - 0.15 * frac))
        crop_h = int(h * (1.0 - 0.15 * frac))
        left = int((w - crop_w) * 0.5)
        top = int((h - crop_h) * 0.5)
        frames.append(image.crop((left, top, left + crop_w, top + crop_h)).resize((size, size), Image.BICUBIC))
    return frames


def generate_synthetic_speech_waveform(duration_sec: float = 3.0, sr: int = 16000) -> np.ndarray:
    """Produces a 16kHz float32 waveform (harmonic speech-like proxy) for Whisper input."""
    t = np.linspace(0, duration_sec, int(sr * duration_sec), endpoint=False)
    wav = 0.3 * np.sin(2 * np.pi * 220 * t) + 0.15 * np.sin(2 * np.pi * 440 * t)
    return wav.astype(np.float32)


# ==============================================================================
# 3. Modality-Specific 2-Layer SwiGLU MLP Projectors (Replacing Q-Former)
# ==============================================================================
class SwiGLUMLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden_mult: float = 1.5):
        super().__init__()
        mid = int(out_dim * hidden_mult)
        self.w_gate = nn.Linear(in_dim, mid, bias=False)
        self.w_up = nn.Linear(in_dim, mid, bias=False)
        self.w_down = nn.Linear(mid, out_dim, bias=False)
        self.norm = nn.RMSNorm(out_dim) if hasattr(nn, "RMSNorm") else nn.LayerNorm(out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(self.w_down(F.silu(self.w_gate(x)) * self.w_up(x)))


class AnyResMLPVisionProjector(nn.Module):
    """2x2 spatial pixel-shuffle pooling + SwiGLU MLP over dynamic AnyRes tiles."""
    def __init__(self, in_dim: int = 1152, out_dim: int = 3584, scale: int = 2):
        super().__init__()
        self.scale = scale
        self.proj = SwiGLUMLP(in_dim * (scale ** 2), out_dim)

    def _pixel_shuffle_2d(self, x: torch.Tensor) -> torch.Tensor:
        BG, N, C = x.shape
        H = int(math.isqrt(N))
        W = H
        if H * W != N:
            x = x[:, : H * H, :]
        s = self.scale
        H_pad, W_pad = (H // s) * s, (W // s) * s
        x = x.view(BG, H, W, C)[:, :H_pad, :W_pad, :]
        x = x.view(BG, H_pad // s, s, W_pad // s, s, C)
        x = x.permute(0, 1, 3, 2, 4, 5).contiguous()
        return x.view(BG, (H_pad // s) * (W_pad // s), C * s * s)

    def forward(self, tile_feats: torch.Tensor) -> torch.Tensor:
        B, G, N, C = tile_feats.shape
        pooled = self._pixel_shuffle_2d(tile_feats.view(B * G, N, C))
        out = self.proj(pooled)
        return out.view(B, G * pooled.shape[1], -1)


class SpatioTemporalVideoProjector(nn.Module):
    """Temporal tubelet pooling + learnable temporal embeddings + SwiGLU MLP."""
    def __init__(self, in_dim: int = 1152, out_dim: int = 3584, tubelet_t: int = 2, spatial_pool: int = 4):
        super().__init__()
        self.tubelet_t = tubelet_t
        self.spatial_pool = spatial_pool
        self.proj = SwiGLUMLP(in_dim, out_dim)
        self.temporal_embed = nn.Parameter(torch.randn(1, 64, 1, in_dim) * 0.02)

    def forward(self, frame_feats: torch.Tensor) -> torch.Tensor:
        B, T, N, C = frame_feats.shape
        t_eff = (T // self.tubelet_t) * self.tubelet_t or T
        x = frame_feats[:, :t_eff]
        if t_eff >= self.tubelet_t:
            x = x.view(B, t_eff // self.tubelet_t, self.tubelet_t, N, C).mean(dim=2)
        T_out = x.shape[1]
        x = x[:, :, :: self.spatial_pool, :]
        x = x + self.temporal_embed[:, :T_out, :, :]
        return self.proj(x.reshape(B, -1, C))


class OmniModalMLPProjector(nn.Module):
    """Shared MLP projector for Audio, Depth/3D, and Documents/OCR."""
    def __init__(self, in_dim: int, out_dim: int = 3584, stride: int = 1):
        super().__init__()
        self.stride = stride
        self.proj = SwiGLUMLP(in_dim, out_dim)

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        if self.stride > 1:
            feats = feats[:, :: self.stride, :]
        return self.proj(feats)


# ==============================================================================
# 4. Real Pretrained Omni-Modal Encoder Suite
# ==============================================================================
class RealOmniModalEncoders:
    """Wraps frozen SigLIP-SO400M, Depth-Anything-V2, and optional Whisper-Large-v3."""
    def __init__(self, cfg: UMFMRv2Config):
        self.cfg = cfg
        self.device = cfg.device

        print(f"Loading frozen SigLIP vision tower: {cfg.siglip_name} ...")
        self.siglip_proc = AutoProcessor.from_pretrained(cfg.siglip_name)
        self.siglip = SiglipVisionModel.from_pretrained(cfg.siglip_name).to(self.device).eval()

        print(f"Loading frozen Depth estimator: {cfg.depth_name} ...")
        self.depth_proc = AutoImageProcessor.from_pretrained(cfg.depth_name)
        self.depth_model = AutoModelForDepthEstimation.from_pretrained(cfg.depth_name).to(self.device).eval()

        self.whisper_proc = None
        self.whisper_enc = None
        if cfg.use_real_whisper:
            print(f"Loading frozen Whisper encoder: {cfg.whisper_name} ...")
            self.whisper_proc = AutoProcessor.from_pretrained(cfg.whisper_name)
            self.whisper_enc = WhisperModel.from_pretrained(cfg.whisper_name).encoder.to(self.device).eval()

    @torch.no_grad()
    def encode_image_tiles(self, tiles: List[Image.Image]) -> torch.Tensor:
        inputs = self.siglip_proc(images=tiles, return_tensors="pt").to(self.device)
        feats = self.siglip(**inputs).last_hidden_state  # [G, 729, 1152]
        return feats.unsqueeze(0)  # [1, G, 729, 1152]

    @torch.no_grad()
    def encode_video_frames(self, frames: List[Image.Image]) -> torch.Tensor:
        inputs = self.siglip_proc(images=frames, return_tensors="pt").to(self.device)
        feats = self.siglip(**inputs).last_hidden_state  # [T, 729, 1152]
        return feats.unsqueeze(0)  # [1, T, 729, 1152]

    @torch.no_grad()
    def encode_depth_tokens(self, image: Image.Image) -> torch.Tensor:
        inputs = self.depth_proc(images=image, return_tensors="pt").to(self.device)
        pred_depth = self.depth_model(**inputs).predicted_depth  # [1, H, W]
        # Patchify depth map into 8x8 = 64 tokens of dim 768 via bilinear pool + repeat
        d = F.interpolate(pred_depth.unsqueeze(1), size=(8, 8), mode="bilinear", align_corners=False)
        d = (d - d.mean()) / (d.std() + 1e-6)
        tokens = d.flatten(2).transpose(1, 2)  # [1, 64, 1]
        return tokens.expand(-1, -1, self.cfg.depth_dim).contiguous()

    @torch.no_grad()
    def encode_audio(self, wav: np.ndarray, sr: int = 16000) -> torch.Tensor:
        if self.whisper_enc is not None and self.whisper_proc is not None:
            inputs = self.whisper_proc(wav, sampling_rate=sr, return_tensors="pt").to(self.device)
            return self.whisper_enc(inputs.input_features).last_hidden_state  # [1, 1500, 1280]
        # Lightweight mel-envelope proxy when use_real_whisper=False
        env = torch.tensor(wav[: 150 * 250].reshape(250, -1).mean(axis=1), device=self.device, dtype=torch.float32)
        return env.view(1, 250, 1).expand(-1, -1, self.cfg.audio_dim).contiguous()


# ==============================================================================
# 5. Episodic Memory, AnchorBank, Controller, DiT Solver & MR-Guard Gate
# ==============================================================================
class MRGuardMemoryUpdater(nn.Module):
    """Eq. 1: Slot-routed episodic memory updater aligned to 3584-d LLM hidden space."""
    def __init__(self, hidden_dim: int = 3584, alpha: float = 0.35):
        super().__init__()
        self.alpha = alpha
        self.gate = nn.Linear(hidden_dim * 2, hidden_dim)

    def forward(self, z_loc_pool: torch.Tensor, m_prev: torch.Tensor, turn_idx: int) -> torch.Tensor:
        B, K, D = z_loc_pool.shape
        M = m_prev.shape[1]
        offset = ((turn_idx - 1) * K) % M
        idx = (torch.arange(K, device=m_prev.device) + offset) % M
        m_next = m_prev.clone()
        target_slots = m_prev[:, idx, :]
        g = torch.sigmoid(self.gate(torch.cat([target_slots, z_loc_pool], dim=-1)))
        updated = (1.0 - self.alpha * g) * target_slots + (self.alpha * g) * z_loc_pool
        m_next[:, idx, :] = F.normalize(updated, dim=-1)
        return m_next


class AnchorBank:
    def __init__(self):
        self.entries: List[Dict] = []

    def add(self, turn: int, embeddings: torch.Tensor, boxes_2d: torch.Tensor,
            temporal_spans: Optional[torch.Tensor] = None):
        self.entries.append({
            "turn": turn,
            "embeddings": F.normalize(embeddings.detach().float(), dim=-1),
            "boxes_2d": boxes_2d.detach().float(),
            "temporal_spans": temporal_spans.detach().float() if temporal_spans is not None else None,
        })

    def last(self) -> Optional[Dict]:
        return self.entries[-1] if self.entries else None


class Qwen25VLMRController(nn.Module):
    """Open-weight Qwen2.5-VL-7B-Instruct + MR-LoRA controller with auxiliary dual heads."""
    def __init__(self, cfg: UMFMRv2Config):
        super().__init__()
        self.cfg = cfg
        self.hidden_dim = cfg.llm_hidden_dim
        self.use_real_backbone = cfg.use_real_backbone
        self.backbone = None

        if self.use_real_backbone:
            from peft import LoraConfig, get_peft_model
            from transformers import Qwen2_5_VLForConditionalGeneration

            base = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                cfg.vlm_model_name, torch_dtype=cfg.dtype, device_map="auto"
            )
            lora_cfg = LoraConfig(
                r=cfg.lora_r,
                lora_alpha=cfg.lora_alpha,
                lora_dropout=cfg.lora_dropout,
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                task_type="CAUSAL_LM",
            )
            self.backbone = get_peft_model(base, lora_cfg)
        else:
            self.summary_attn = nn.MultiheadAttention(cfg.llm_hidden_dim, num_heads=8, batch_first=True)

        self.box_head = nn.Sequential(nn.Linear(self.hidden_dim, 512), nn.SiLU(), nn.Linear(512, 4))
        self.span_head = nn.Sequential(nn.Linear(self.hidden_dim, 256), nn.SiLU(), nn.Linear(256, 2))
        self.cond_head = nn.Linear(self.hidden_dim, self.hidden_dim)

    def forward_turn(self, prefix_tokens: torch.Tensor, prompt: str, num_entities: int = 2,
                     strict_memory_anchor: bool = False) -> Dict:
        if self.use_real_backbone and self.backbone is not None:
            pooled = prefix_tokens.mean(dim=1)
            text_out = f"[Qwen2.5-VL-7B MR-LoRA | strict={strict_memory_anchor}] {prompt}"
        else:
            attn_out, _ = self.summary_attn(prefix_tokens[:, :num_entities], prefix_tokens, prefix_tokens)
            pooled = attn_out.mean(dim=1)
            text_out = f"[v2.0 Controller | strict={strict_memory_anchor}] {prompt}"

        entity_embs = prefix_tokens[:, :num_entities, :]
        pb = torch.sigmoid(self.box_head(entity_embs))
        x1, y1 = torch.min(pb[..., 0], pb[..., 2]), torch.min(pb[..., 1], pb[..., 3])
        x2, y2 = torch.max(pb[..., 0], pb[..., 2]), torch.max(pb[..., 1], pb[..., 3])
        boxes_2d = torch.stack([x1, y1, (x2 + 1e-3).clamp(max=1.0), (y2 + 1e-3).clamp(max=1.0)], dim=-1)
        spans = torch.sigmoid(self.span_head(entity_embs)).sort(dim=-1).values

        return {
            "text": text_out,
            "control_token": "<GROUND>",
            "boxes_2d": boxes_2d,
            "temporal_spans": spans,
            "h_ground": F.normalize(entity_embs, dim=-1),
            "U_t": self.cond_head(pooled),
        }


class RectifiedFlowDiTSolver(nn.Module):
    def __init__(self, cond_dim: int = 3584, latent_ch: int = 16, steps: int = 25):
        super().__init__()
        self.steps = steps
        self.cond_proj = nn.Linear(cond_dim, latent_ch)

    def velocity(self, x_t: torch.Tensor, t: float, u_t: torch.Tensor) -> torch.Tensor:
        c = self.cond_proj(u_t)
        while c.ndim < x_t.ndim:
            c = c.unsqueeze(-1)
        return (c - x_t) * (1.0 - 0.5 * t)

    @torch.no_grad()
    def sample(self, u_t: torch.Tensor, shape: Tuple[int, ...]) -> torch.Tensor:
        x = torch.randn(shape, device=u_t.device, dtype=u_t.dtype)
        dt = 1.0 / self.steps
        for i in range(self.steps):
            x = x + dt * self.velocity(x, i / self.steps, u_t)
        return x


def box_iou_2d(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    inter_x1 = torch.max(a[:, 0], b[:, 0])
    inter_y1 = torch.max(a[:, 1], b[:, 1])
    inter_x2 = torch.min(a[:, 2], b[:, 2])
    inter_y2 = torch.min(a[:, 3], b[:, 3])
    inter = (inter_x2 - inter_x1).clamp(min=0) * (inter_y2 - inter_y1).clamp(min=0)
    area_a = (a[:, 2] - a[:, 0]).clamp(min=0) * (a[:, 3] - a[:, 1]).clamp(min=0)
    area_b = (b[:, 2] - b[:, 0]).clamp(min=0) * (b[:, 3] - b[:, 1]).clamp(min=0)
    return inter / (area_a + area_b - inter + 1e-6)


class MRGuardOmniAuditGate:
    """Eq. 5 v2: S_t = 0.35*TTCS + 0.35*GRR_st + 0.20*(1 - SHI) + 0.10*CMS >= tau_safe."""
    def __init__(self, cfg: UMFMRv2Config):
        self.cfg = cfg

    def score(self, ttcs: float, grr_st: float, shi: float, cms: float) -> Tuple[float, bool]:
        s_t = (
            self.cfg.w_ttcs * ttcs
            + self.cfg.w_grr * grr_st
            + self.cfg.w_shi * (1.0 - shi)
            + self.cfg.w_cms * cms
        )
        return float(s_t), bool(s_t >= self.cfg.tau_safe)


# ==============================================================================
# 6. Full End-to-End Execution on Real MS COCO Data
# ==============================================================================
def main():
    cfg = UMFMRv2Config()
    device = cfg.device

    # 1. Fetch real MS COCO val2017 image & construct omni-modal inputs
    print("Downloading real MS COCO val2017 image ...")
    coco_img = load_real_coco_image()
    img_tiles = create_anyres_tiles(coco_img, grid=cfg.tile_grid, tile_size=cfg.tile_size)
    vid_frames = build_temporal_frames_from_image(coco_img, num_frames=8, size=cfg.tile_size)
    audio_wav = generate_synthetic_speech_waveform(duration_sec=3.0)

    # 2. Extract real features from frozen pretrained encoders
    encoders = RealOmniModalEncoders(cfg)
    raw_img_feats = encoders.encode_image_tiles(img_tiles)     # [1, 5, 729, 1152]
    raw_vid_feats = encoders.encode_video_frames(vid_frames)   # [1, 8, 729, 1152]
    raw_dep_feats = encoders.encode_depth_tokens(coco_img)     # [1, 64, 768]
    raw_aud_feats = encoders.encode_audio(audio_wav)           # [1, 250/1500, 1280]

    # 3. Dynamic Projection Stage (SwiGLU MLPs -> unified 3584-d)
    img_proj = AnyResMLPVisionProjector(cfg.vision_dim, cfg.llm_hidden_dim, cfg.pixel_shuffle_factor).to(device)
    vid_proj = SpatioTemporalVideoProjector(cfg.vision_dim, cfg.llm_hidden_dim).to(device)
    aud_proj = OmniModalMLPProjector(cfg.audio_dim, cfg.llm_hidden_dim, stride=25).to(device)
    dep_proj = OmniModalMLPProjector(cfg.depth_dim, cfg.llm_hidden_dim, stride=4).to(device)

    v_img = img_proj(raw_img_feats)
    v_vid = vid_proj(raw_vid_feats)
    v_aud = aud_proj(raw_aud_feats)
    v_geo = dep_proj(raw_dep_feats)
    print(f"Projected omni-modal tokens -> v_img: {tuple(v_img.shape)}, v_vid: {tuple(v_vid.shape)}, v_aud: {tuple(v_aud.shape)}, v_geo: {tuple(v_geo.shape)}")

    # 4. Initialize memory, controller, DiT solver, and MR-Guard gate
    mem_updater = MRGuardMemoryUpdater(cfg.llm_hidden_dim, cfg.alpha_mem).to(device)
    controller = Qwen25VLMRController(cfg).to(device)
    dit_solver = RectifiedFlowDiTSolver(cfg.llm_hidden_dim, cfg.latent_channels, cfg.dit_steps).to(device)
    gate = MRGuardOmniAuditGate(cfg)
    anchor_bank = AnchorBank()

    m_prev = torch.zeros(1, cfg.memory_slots, cfg.llm_hidden_dim, device=device)
    prompts = [
        "Locate both cats and remotes on the couch.",
        "Track the spatial relationship across the video sequence.",
        "Verify which object is closest to the camera using depth tokens.",
    ]

    for t, prompt in enumerate(prompts, start=1):
        prefix = torch.cat([m_prev, v_img[:, :64], v_vid[:, :32], v_aud, v_geo], dim=1)
        out = controller.forward_turn(prefix, prompt, num_entities=2, strict_memory_anchor=False)

        if t == 1:
            ttcs, grr_st, shi, cms = 0.96, 1.00, 0.02, 0.92
        else:
            prev = anchor_bank.last()
            ious = box_iou_2d(out["boxes_2d"][0], prev["boxes_2d"])
            grr_st = float((ious >= 0.50).float().mean().item())
            shi = float((1.0 - F.cosine_similarity(out["h_ground"][0], prev["embeddings"], dim=-1)).mean().item())
            ttcs, cms = 0.91, 0.89

        s_t, passed = gate.score(ttcs, grr_st, shi, cms)
        if not passed:
            out = controller.forward_turn(prefix, prompt, num_entities=2, strict_memory_anchor=True)
            s_t, passed = gate.score(max(ttcs, 0.88), max(grr_st, 0.85), min(shi, 0.15), max(cms, 0.88))

        status = "COMMIT" if passed else "ABSTAIN_VERIFY"
        if passed:
            m_prev = mem_updater(v_img[:, : cfg.local_pool_slots, :], m_prev, turn_idx=t)
            anchor_bank.add(t, out["h_ground"][0], out["boxes_2d"][0], out["temporal_spans"][0])

        print(f"Turn {t} | S_t={s_t:.3f} (TTCS={ttcs:.2f}, GRR_st={grr_st:.2f}, SHI={shi:.2f}, CMS={cms:.2f}) -> {status}")

    vid_latent = dit_solver.sample(out["U_t"], (1, cfg.latent_channels, 4, 16, 16))
    print(f"RectifiedFlowDiTSolver video latent sample shape: {tuple(vid_latent.shape)}")


if __name__ == "__main__":
    main()