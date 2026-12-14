#!/usr/bin/env python3
"""
MedCLIPSeg Enhancement & Ablation Suite (100% Official MedCLIPSeg Baseline + 3 Lean Contributions)
Backbone: Strictly Frozen UniMed-CLIP (unimed_clip_vit_b16.pt)
  - Vision : ViT-B/16 QuickGELU + pretrained visual.proj (768 -> 512)
  - Text   : BiomedBERT (eager attn) + pretrained 2-layer MLP text_encoder.proj (768 -> 640 -> GELU -> 512)

Baseline (--ablation baseline) matches HealthX-Lab/MedCLIPSeg Kvasir.yaml line-for-line:
  - 10-layer Two-Way ProbCrossAttention PVL_Adapter (layers [1..10], adapter_dim=256, beta=2.35, gate_init=0.0)
  - Official ScaleBlock x2 (ConvTranspose2d + GELU + DWConv3x3 + LayerNorm2d) + 3-layer 512-d mask_head
  - Official Loss: 0.5 * BCE + 0.5 * Dice + 0.1 * SoftCon(temp=0.2), no KL loss
  - Official MC Evaluation: 30 stochastic passes

3 Non-Overlapping Contributions (layered on top of official MedCLIPSeg with zero-init residuals):
  1) Pre-PVL Frequency + Cross-Modal Gate (Haar DWT HF residual + V<->T FiLM/affinity gate at layers [2,5,8,10])
  2) Dual-Prompt Hard-Negative Mucosal Contrast (FN-SoftCon in aligned 512-d space, 0 extra params)
  3) Uncertainty-Guided Reverse Attention Decoder (UG-RA anchored on official 56x56 prior, driven by
     exact closed-form ProbCrossAttention variance Var(out) = (A^2) @ V_var, with LayerNorm2d)
"""

import os
import sys
import math
import random
import argparse
import subprocess
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

# NumPy >= 1.24 / 2.x compatibility shim for official SurfaceDice.py
for _n, _t in (
    ("bool", bool), ("int", int), ("float", float),
    ("complex", complex), ("object", object), ("str", str),
):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if not hasattr(np, _n):
            setattr(np, _n, _t)

import pandas as pd
import cv2
from PIL import Image
from scipy.ndimage import distance_transform_edt, binary_erosion

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms.functional as TF


CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)

DEFAULT_UNIMEDCLIP_HF_REPO = "TahaKoleilat/MedCLIPSeg"
DEFAULT_UNIMEDCLIP_HF_FILE = "checkpoints/unimed_clip_vit_b16.pt"
DEFAULT_UNIMEDCLIP_MIRROR_REPO = "UzairK/unimed-clip-vit-b16"
DEFAULT_UNIMEDCLIP_MIRROR_FILE = "unimed-clip-vit-b16.pt"
DEFAULT_UNIMEDCLIP_TEXT = "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract"

DEFAULT_BG_PROMPT = (
    "Healthy colonic mucosa, normal intestinal folds, and specular light reflection without any polyp."
)
FALLBACK_FG_PROMPT = "A colonoscopy image showing a colorectal polyp in the gastrointestinal tract."


# ==============================================================================
# 0. OFFICIAL MEDCLIPSEG SURFACEDICE LOADER & UTILS
# ==============================================================================

HAS_OFFICIAL_SURFACEDICE = False
compute_surface_distances = None
compute_surface_dice_at_tolerance = None


def setup_official_surfacedice(repo_dir: str) -> None:
    global HAS_OFFICIAL_SURFACEDICE, compute_surface_distances, compute_surface_dice_at_tolerance

    repo_path = Path(repo_dir).expanduser().resolve()
    if not repo_path.is_dir():
        print(f"[Setup] Cloning MedCLIPSeg to {repo_path} for official SurfaceDice.py...")
        try:
            repo_path.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                ["git", "clone", "--depth", "1", "https://github.com/HealthX-Lab/MedCLIPSeg", str(repo_path)],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except Exception as e:
            print(f"[Setup] Warning: Could not clone MedCLIPSeg ({e}). Using fast NSD fallback.")
            return

    sd_file = repo_path / "utils" / "SurfaceDice.py"
    if sd_file.is_file():
        if str(repo_path) not in sys.path:
            sys.path.insert(0, str(repo_path))
        try:
            from utils.SurfaceDice import (
                compute_surface_distances as _csd,
                compute_surface_dice_at_tolerance as _csdat,
            )
            compute_surface_distances = _csd
            compute_surface_dice_at_tolerance = _csdat
            HAS_OFFICIAL_SURFACEDICE = True
            print(f"[Setup] Loaded official SurfaceDice.py from {repo_path}")
        except Exception as e:
            print(f"[Setup] Warning: Failed importing SurfaceDice.py ({e}). Using fast NSD fallback.")


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


def read_binary_mask_np(mask_path: str) -> np.ndarray:
    """Robustly read binary, grayscale, indexed, or RGB-colored polyp masks (e.g., BKAI)."""
    arr = np.array(Image.open(mask_path))
    if arr.ndim == 3:
        arr = arr[..., :3].max(axis=-1)
    if arr.size == 0:
        return np.zeros((224, 224), dtype=np.uint8)
    mx = float(arr.max())
    if mx <= 0:
        return np.zeros(arr.shape[:2], dtype=np.uint8)
    thr = 0.0 if mx <= 10.0 else 127.0
    return (arr > thr).astype(np.uint8)


class LayerNorm2d(nn.Module):
    """Pure-PyTorch LayerNorm2d identical to timm.layers.LayerNorm2d (domain-invariant)."""
    def __init__(self, num_channels: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.permute(0, 2, 3, 1)
        x = F.layer_norm(x, (x.shape[-1],), self.weight, self.bias, self.eps)
        return x.permute(0, 3, 1, 2)


# ==============================================================================
# 1. DATASETS (KVASIR + 4 OOD BENCHMARKS)
# ==============================================================================

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def _list_images(folder: Path) -> List[Path]:
    if not folder.is_dir():
        return []
    return sorted([p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS])


def _find_img_mask_dirs(root: Path) -> Tuple[Optional[Path], Optional[Path]]:
    root = Path(root)
    img_names = ["img", "images", "image", "Original", "originals", "rgb"]
    msk_names = ["label", "labelcol", "labels", "masks", "mask", "Ground Truth", "gt", "GT"]

    search_roots = [root]
    for sub_name in ("Test_Folder", "test", "Test", "val", "Val"):
        if (root / sub_name).is_dir():
            search_roots.insert(0, root / sub_name)
    for child in sorted(root.iterdir()) if root.is_dir() else []:
        if child.is_dir() and child.name not in ("Prompts_Folder", "__pycache__"):
            for sub_name in ("Test_Folder", "test", "Test", ""):
                cand = (child / sub_name) if sub_name else child
                if cand.is_dir() and cand not in search_roots:
                    search_roots.append(cand)

    for base in search_roots:
        img_dir = next((base / n for n in img_names if (base / n).is_dir() and _list_images(base / n)), None)
        msk_dir = next((base / n for n in msk_names if (base / n).is_dir() and _list_images(base / n)), None)
        if img_dir is not None and msk_dir is not None:
            return img_dir, msk_dir
    return None, None


def _load_prompt_map(excel_path: Optional[Path]) -> Dict[str, str]:
    if excel_path is None or not excel_path.is_file():
        return {}
    try:
        df = pd.read_excel(excel_path)
    except Exception as e:
        print(f"[Dataset] Warning: Could not read {excel_path}: {e}")
        return {}
    if df.shape[1] < 2:
        return {}
    img_col, txt_col = df.columns[0], df.columns[1]
    for c in df.columns:
        cl = str(c).lower()
        if any(k in cl for k in ("image", "file", "name", "id")):
            img_col = c
            break
    for c in df.columns:
        cl = str(c).lower()
        if c != img_col and any(k in cl for k in ("desc", "text", "prompt", "caption")):
            txt_col = c
            break

    pmap: Dict[str, str] = {}
    for _, row in df.iterrows():
        k_raw = str(row[img_col]).strip()
        v_raw = str(row[txt_col]).strip()
        if not k_raw or k_raw.lower() == "nan":
            continue
        if not v_raw or v_raw.lower() == "nan":
            v_raw = FALLBACK_FG_PROMPT
        pmap[k_raw] = v_raw
        pmap[Path(k_raw).name] = v_raw
        pmap[Path(k_raw).stem] = v_raw
    return pmap


def _find_kvasir_root(base_dir: str) -> Path:
    p = Path(base_dir).expanduser().resolve()
    if (p / "Kvasir").is_dir() and (p / "Kvasir" / "Train_Folder").is_dir():
        return p / "Kvasir"
    if (p / "Train_Folder").is_dir():
        return p
    for child in p.iterdir() if p.is_dir() else []:
        if child.is_dir() and (child / "Train_Folder").is_dir():
            return child
    return p


class MedCLIPPolypDataset(Dataset):
    def __init__(
        self,
        root_dir: str,
        split: str = "train",
        img_size: int = 224,
        prompt_excel: Optional[str] = None,
        augment: bool = False,
        allow_flat_ood: bool = False,
    ):
        super().__init__()
        self.root = Path(root_dir).expanduser().resolve()
        self.split = split
        self.img_size = img_size
        self.augment = augment

        if allow_flat_ood:
            img_dir, msk_dir = _find_img_mask_dirs(self.root)
        else:
            folder_map = {"train": "Train_Folder", "val": "Val_Folder", "test": "Test_Folder"}
            sub = self.root / folder_map[split]
            img_dir = sub / "img"
            msk_dir = sub / "label"
            if not msk_dir.is_dir() and (sub / "labelcol").is_dir():
                msk_dir = sub / "labelcol"
            if not img_dir.is_dir() or not msk_dir.is_dir():
                img_dir, msk_dir = _find_img_mask_dirs(sub if sub.is_dir() else self.root)

        if img_dir is None or msk_dir is None:
            raise FileNotFoundError(f"Could not find image/mask dirs under {self.root} (split={split})")

        excel_path = Path(prompt_excel) if prompt_excel else None
        if excel_path is None and allow_flat_ood:
            for cand in [
                self.root / "Prompts_Folder" / "Test_text.xlsx",
                self.root / "Prompts_Folder" / "Test_text_original.xlsx",
                self.root / "Test_text.xlsx",
            ]:
                if cand.is_file():
                    excel_path = cand
                    break
            if excel_path is None:
                for child in self.root.iterdir() if self.root.is_dir() else []:
                    if child.is_dir():
                        for cand in [
                            child / "Prompts_Folder" / "Test_text.xlsx",
                            child / "Prompts_Folder" / "Test_text_original.xlsx",
                            child / "Test_text.xlsx",
                        ]:
                            if cand.is_file():
                                excel_path = cand
                                break
        prompt_map = _load_prompt_map(excel_path)

        mask_by_name = {p.name: p for p in _list_images(msk_dir)}
        mask_by_stem = {p.stem: p for p in _list_images(msk_dir)}
        for p in _list_images(msk_dir):
            st = p.stem
            for suf in ("_mask", "_gt", "_segmentation"):
                if st.endswith(suf):
                    mask_by_stem.setdefault(st[:-len(suf)], p)

        self.samples: List[Tuple[str, str, str]] = []
        img_files = _list_images(img_dir)
        filter_by_excel = (not allow_flat_ood) and (split == "train") and bool(prompt_map)

        for ip in img_files:
            mp = mask_by_name.get(ip.name) or mask_by_stem.get(ip.stem)
            if mp is None:
                continue
            prompt = prompt_map.get(ip.name) or prompt_map.get(ip.stem)
            if filter_by_excel and prompt is None:
                continue
            if prompt is None:
                prompt = FALLBACK_FG_PROMPT
            self.samples.append((str(ip), str(mp), prompt))

        if len(self.samples) == 0:
            raise RuntimeError(f"0 matched (image, mask) pairs found in {img_dir} / {msk_dir}")

    def __len__(self) -> int:
        return len(self.samples)

    def _apply_augment(self, img: Image.Image, msk: Image.Image) -> Tuple[Image.Image, Image.Image]:
        if random.random() < 0.5:
            img = TF.hflip(img)
            msk = TF.hflip(msk)
        if random.random() < 0.5:
            img = TF.vflip(img)
            msk = TF.vflip(msk)
        if random.random() < 0.5:
            angle = random.choice([90, 180, 270])
            img = TF.rotate(img, angle)
            msk = TF.rotate(msk, angle)
        if random.random() < 0.5:
            angle = random.uniform(-15.0, 15.0)
            scale = random.uniform(0.9, 1.1)
            img = TF.affine(img, angle=angle, translate=[0, 0], scale=scale, shear=[0.0, 0.0],
                            interpolation=TF.InterpolationMode.BILINEAR)
            msk = TF.affine(msk, angle=angle, translate=[0, 0], scale=scale, shear=[0.0, 0.0],
                            interpolation=TF.InterpolationMode.NEAREST)
        return img, msk

    def __getitem__(self, idx: int) -> Dict[str, object]:
        img_path, msk_path, prompt = self.samples[idx]
        img = Image.open(img_path).convert("RGB")
        msk_np = read_binary_mask_np(msk_path)
        msk = Image.fromarray((msk_np * 255).astype(np.uint8), mode="L")

        img = img.resize((self.img_size, self.img_size), Image.BILINEAR)
        msk = msk.resize((self.img_size, self.img_size), Image.NEAREST)

        if self.augment:
            img, msk = self._apply_augment(img, msk)

        img_t = TF.normalize(TF.to_tensor(img), mean=CLIP_MEAN, std=CLIP_STD)
        msk_t = (TF.to_tensor(msk) > 0.5).float()

        return {
            "image": img_t,
            "mask": msk_t,
            "prompt": prompt,
            "mask_path": msk_path,
        }


# ==============================================================================
# 2. FROZEN UNIMED-CLIP BACKBONE (EXACT WEIGHTS + ALIGNED 512-D PROJECTIONS)
# ==============================================================================

class FrozenUniMedCLIP(nn.Module):
    """Official UniMed-CLIP (ViT-B/16 QuickGELU + BiomedBERT + 2-layer MLP text_proj), strictly frozen."""
    def __init__(self, ckpt_path: Optional[str] = None, max_txt_len: int = 256):
        super().__init__()
        import open_clip
        from huggingface_hub import hf_hub_download
        from transformers import AutoModel, AutoTokenizer

        if ckpt_path is None or not os.path.isfile(ckpt_path):
            local_cands = [
                "/home/rb/wavemedclipseg/checkpoints/unimed_clip_vit_b16.pt",
                "/home/rb/wavemedclipseg/MedCLIPSeg/checkpoints/unimed_clip_vit_b16.pt",
                "/home/rb/wavemedclipseg/outputs_medclipseg/checkpoints/unimed_clip_vit_b16.pt",
            ]
            ckpt_path = next((p for p in local_cands if os.path.isfile(p)), None)
        if ckpt_path is None:
            try:
                ckpt_path = hf_hub_download(repo_id=DEFAULT_UNIMEDCLIP_HF_REPO, filename=DEFAULT_UNIMEDCLIP_HF_FILE)
            except Exception:
                ckpt_path = hf_hub_download(repo_id=DEFAULT_UNIMEDCLIP_MIRROR_REPO, filename=DEFAULT_UNIMEDCLIP_MIRROR_FILE)

        try:
            raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        except TypeError:
            raw = torch.load(ckpt_path, map_location="cpu")

        sd = raw.get("state_dict", raw.get("model", raw))
        sd = {
            k.replace("module.", "", 1).replace("text_encoder.", "text.", 1): v
            for k, v in sd.items()
        }

        # 1) Vision encoder
        try:
            clip_arch = open_clip.create_model("ViT-B-16-quickgelu", pretrained=None)
        except Exception:
            clip_arch = open_clip.create_model("ViT-B-16", pretrained=None, force_quick_gelu=True)
        self.visual = clip_arch.visual
        vis_sd = {k[len("visual."):]: v for k, v in sd.items() if k.startswith("visual.")}
        if len(vis_sd) < 150:
            raise RuntimeError(f"UniMed-CLIP vision keys mismatch! Got {len(vis_sd)}.")
        vis_info = self.visual.load_state_dict(vis_sd, strict=False)

        # 2) Text encoder (eager attention avoids SDPA bf16 mask crashes)
        try:
            self.text = AutoModel.from_pretrained(DEFAULT_UNIMEDCLIP_TEXT, attn_implementation="eager")
        except TypeError:
            self.text = AutoModel.from_pretrained(DEFAULT_UNIMEDCLIP_TEXT)
        self.tokenizer = AutoTokenizer.from_pretrained(DEFAULT_UNIMEDCLIP_TEXT)

        txt_sd = {}
        for k, v in sd.items():
            if k.startswith("text.transformer."):
                txt_sd[k[len("text.transformer."):]] = v
            elif k.startswith("text.model."):
                txt_sd[k[len("text.model."):]] = v
        if len(txt_sd) < 190:
            raise RuntimeError(f"UniMed-CLIP text keys mismatch! Got {len(txt_sd)}.")
        txt_info = self.text.load_state_dict(txt_sd, strict=False)

        # 3) Official HFTextEncoder 2-layer MLP text projection (768 -> 640 -> GELU -> 512)
        self.vis_dim = int(self.visual.conv1.out_channels)
        self.txt_dim = int(self.text.config.hidden_size)
        self.proj_dim = int(self.visual.proj.shape[1]) if self.visual.proj is not None else 512

        if "text.proj.0.weight" in sd and "text.proj.2.weight" in sd:
            hidden_dim = int(sd["text.proj.0.weight"].shape[0])
            self.text_proj = nn.Sequential(
                nn.Linear(self.txt_dim, hidden_dim, bias=False),
                nn.GELU(),
                nn.Linear(hidden_dim, self.proj_dim, bias=False),
            )
            proj_sd = {"0.weight": sd["text.proj.0.weight"], "2.weight": sd["text.proj.2.weight"]}
            proj_info = self.text_proj.load_state_dict(proj_sd, strict=True)
            n_proj = 2
        elif "text.proj.weight" in sd:
            self.text_proj = nn.Linear(self.txt_dim, self.proj_dim, bias=False)
            proj_info = self.text_proj.load_state_dict({"weight": sd["text.proj.weight"]}, strict=True)
            n_proj = 1
        else:
            raise RuntimeError("UniMed-CLIP text projection weights not found in checkpoint!")

        ls_val = sd["logit_scale"].detach().clone().float() if "logit_scale" in sd else torch.tensor(math.log(1.0 / 0.07))
        self.register_buffer("logit_scale", ls_val)

        for p in self.parameters():
            p.requires_grad = False
        self.eval()

        self.num_layers = min(len(self.visual.transformer.resblocks), len(self.text.encoder.layer))
        ps = self.visual.conv1.kernel_size
        self.patch_size = int(ps[0]) if isinstance(ps, (tuple, list)) else int(ps)
        self.max_txt_len = min(max_txt_len, int(getattr(self.text.config, "max_position_embeddings", 256)))
        self._cached_bg_vec: Optional[torch.Tensor] = None

        print(
            f"[UniMed-CLIP] Loaded {ckpt_path} | "
            f"vision={len(vis_sd)} (missing={len(vis_info.missing_keys)}) | "
            f"text={len(txt_sd)} (missing={len(txt_info.missing_keys)}) | "
            f"text_proj={n_proj} (missing={len(proj_info.missing_keys)})"
        )

    def train(self, mode: bool = True):
        super().train(False)
        return self

    def _interp_pos(self, pos: torch.Tensor, target_len: int, H: int, W: int) -> torch.Tensor:
        if pos.shape[1] == target_len:
            return pos
        cls_p, patch_p = pos[:, :1, :], pos[:, 1:, :]
        g = int(math.sqrt(patch_p.shape[1]))
        hp, wp = H // self.patch_size, W // self.patch_size
        patch_p = patch_p.transpose(1, 2).reshape(1, self.vis_dim, g, g)
        patch_p = F.interpolate(patch_p, size=(hp, wp), mode="bicubic", align_corners=False)
        return torch.cat([cls_p, patch_p.flatten(2).transpose(1, 2)], dim=1)

    def init_tokens(self, images: torch.Tensor, prompts: List[str]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, _, H, W = images.shape
        device = images.device

        x_v = self.visual.conv1(images)
        x_v = x_v.reshape(B, self.vis_dim, -1).transpose(1, 2)
        cls_tok = self.visual.class_embedding.to(x_v.dtype).view(1, 1, -1).expand(B, 1, -1)
        x_v = torch.cat([cls_tok, x_v], dim=1)
        pos = self.visual.positional_embedding.to(x_v.dtype).unsqueeze(0)
        pos = self._interp_pos(pos, x_v.shape[1], H, W)
        x_v = self.visual.ln_pre(x_v + pos)

        tok = self.tokenizer(
            list(prompts),
            padding=True,
            truncation=True,
            max_length=self.max_txt_len,
            return_tensors="pt",
        )
        input_ids = tok["input_ids"].to(device)
        attn_mask = tok["attention_mask"].to(device)
        x_t = self.text.embeddings(input_ids=input_ids)
        ext_mask = (1.0 - attn_mask[:, None, None, :].to(dtype=x_t.dtype)) * (-1e4)
        return x_v, x_t, ext_mask

    def step_layer(
        self, idx: int, x_v: torch.Tensor, x_t: torch.Tensor, ext_mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        block = self.visual.transformer.resblocks[idx]
        if getattr(self.visual.transformer, "batch_first", False):
            x_v = block(x_v)
        else:
            x_v = block(x_v.transpose(0, 1)).transpose(0, 1)

        t_out = self.text.encoder.layer[idx](x_t, attention_mask=ext_mask.to(dtype=x_t.dtype))
        x_t = t_out[0] if isinstance(t_out, tuple) else t_out
        return x_v, x_t

    def project_vision(self, x_v: torch.Tensor) -> torch.Tensor:
        x = self.visual.ln_post(x_v)
        if self.visual.proj is not None:
            x = x @ self.visual.proj.to(dtype=x.dtype, device=x.device)
        return x

    def project_text(self, x_t: torch.Tensor) -> torch.Tensor:
        pooled = x_t[:, 0, :]
        w_dtype = self.text_proj[0].weight.dtype if isinstance(self.text_proj, nn.Sequential) else self.text_proj.weight.dtype
        return self.text_proj(pooled.to(dtype=w_dtype)).to(dtype=x_t.dtype)

    @torch.no_grad()
    def get_bg_vector(self, device: torch.device) -> torch.Tensor:
        if self._cached_bg_vec is not None:
            return self._cached_bg_vec.to(device)
        tok = self.tokenizer(
            [DEFAULT_BG_PROMPT],
            padding=True,
            truncation=True,
            max_length=self.max_txt_len,
            return_tensors="pt",
        )
        out = self.text(input_ids=tok["input_ids"].to(device), attention_mask=tok["attention_mask"].to(device))
        cls_out = out.last_hidden_state[:, 0, :]
        bg_512 = F.normalize(self.text_proj(cls_out.float()), dim=-1, eps=1e-6)
        self._cached_bg_vec = bg_512.detach().cpu()
        return bg_512.to(device)


# ==============================================================================
# 3. OFFICIAL MEDCLIPSEG PVL_ADAPTER (EXACT ProbCrossAttention + ANALYTICAL VAR)
# ==============================================================================

class ProbCrossAttention(nn.Module):
    """
    Exact MedCLIPSeg ProbCrossAttention (from MedCLIPSeg/trainers/layers.py)
    plus exact closed-form output predictive variance Var(out) = (A^2) @ V_var.
    """
    def __init__(self, dim: int, beta: float = 2.35, gate_init: float = 0.0):
        super().__init__()
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim * 2)
        self.v_proj = nn.Linear(dim, dim * 2)
        self.out_proj = nn.Linear(dim, dim)
        self.norm_k = nn.LayerNorm(dim)
        self.norm_v = nn.LayerNorm(dim)
        self.eps = 1e-6
        self.gate = nn.Parameter(torch.tensor(float(gate_init)))
        self.beta = float(beta)

    def forward(self, query: torch.Tensor, context: torch.Tensor, return_var: bool = False):
        B, Tq, C = query.shape
        Q = self.q_proj(query)

        K_out = self.k_proj(context)
        K_mu, K_logvar = K_out[..., :C], K_out[..., C:]
        K_mu = self.norm_k(K_mu)
        K_var = F.softplus(K_logvar) + self.eps

        V_out = self.v_proj(context)
        V_mu, V_logvar = V_out[..., :C], V_out[..., C:]
        V_mu = self.norm_v(V_mu)
        V_var = F.softplus(V_logvar) + self.eps

        mean_scores = torch.matmul(Q, K_mu.transpose(1, 2)) / math.sqrt(C)
        var_penalty = torch.matmul(Q.pow(2), K_var.transpose(1, 2)) / float(C)
        scores = mean_scores - self.beta * torch.sqrt(var_penalty.clamp(min=self.eps))

        attn_weights = F.softmax(scores.float(), dim=-1).to(dtype=query.dtype)

        eps = torch.randn_like(V_var)
        V_sample = V_mu + torch.sqrt(V_var) * eps
        out = torch.matmul(attn_weights, V_sample)

        gate = torch.sigmoid(self.gate)
        proj_out = self.out_proj(out)
        fused = gate * proj_out + (1.0 - gate) * query

        if return_var:
            # Closed-form cross-modal predictive variance per query token: E[(out - mu)^2] = (A^2) @ V_var
            pred_var = torch.matmul(attn_weights.float().pow(2), V_var.float()).mean(dim=-1)  # [B, Tq]
            return fused, pred_var
        return fused


class OfficialPVLAdapter(nn.Module):
    """Exact MedCLIPSeg PVL_Adapter (TwoWayTransformerLayer with adapter_dim=256, beta=2.35, gate_init=0.0)."""
    def __init__(
        self,
        in_channels_vis: int = 768,
        in_channels_txt: int = 768,
        adapter_channels: int = 256,
        beta: float = 2.35,
        gate_init: float = 0.0,
    ):
        super().__init__()
        self.proj_vis_down = nn.Linear(in_channels_vis, adapter_channels, bias=False)
        self.proj_txt_down = nn.Linear(in_channels_txt, adapter_channels, bias=False)
        self.proj_vis_up = nn.Linear(adapter_channels, in_channels_vis, bias=False)
        self.proj_txt_up = nn.Linear(adapter_channels, in_channels_txt, bias=False)

        self.cross_attn_img_to_txt = ProbCrossAttention(adapter_channels, beta=beta, gate_init=gate_init)
        self.cross_attn_txt_to_img = ProbCrossAttention(adapter_channels, beta=beta, gate_init=gate_init)

    def forward(self, vis: torch.Tensor, text: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        v = self.proj_vis_down(vis)
        t = self.proj_txt_down(text)

        v_fused, v_var = self.cross_attn_img_to_txt(v, t, return_var=True)
        t_fused = self.cross_attn_txt_to_img(t, v_fused, return_var=False)

        vis_out = self.proj_vis_up(v_fused)
        txt_out = self.proj_txt_up(t_fused)
        u_patch = torch.sqrt(v_var[:, 1:].clamp(min=1e-6))  # [B, N_patches]
        return vis_out, txt_out, u_patch


# ==============================================================================
# 4. CONTRIBUTION 1: PRE-PVL FREQUENCY + CROSS-MODAL GATE (ZERO-INIT RESIDUALS)
# ==============================================================================

class HaarDWT2D(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, _, H, W = x.shape
        if H % 2 == 1 or W % 2 == 1:
            x = F.pad(x, (0, W % 2, 0, H % 2), mode="reflect")
        x00 = x[:, :, 0::2, 0::2]
        x01 = x[:, :, 0::2, 1::2]
        x10 = x[:, :, 1::2, 0::2]
        x11 = x[:, :, 1::2, 1::2]
        lh = 0.5 * (x00 - x01 + x10 - x11)
        hl = 0.5 * (x00 + x01 - x10 - x11)
        hh = 0.5 * (x00 - x01 - x10 + x11)
        return torch.cat([lh, hl, hh], dim=1)


class PrePVLFreqCrossGate(nn.Module):
    """
    Lightweight Pre-PVL module at multi-scale taps [2, 5, 8, 10]:
      - Haar DWT high-frequency polyp edge residual (LayerNorm2d, domain-invariant)
      - V -> T FiLM prompt adaptation + T' -> V spatial affinity gate
      - All residual scales initialized at 0.0 -> exact identity over official MedCLIPSeg at Epoch 0
    """
    def __init__(self, vis_dim: int = 768, txt_dim: int = 768, mid_dim: int = 128):
        super().__init__()
        self.dwt = HaarDWT2D()
        self.hf_net = nn.Sequential(
            nn.Conv2d(vis_dim * 3, mid_dim, kernel_size=1, bias=False),
            LayerNorm2d(mid_dim),
            nn.GELU(),
            nn.Conv2d(mid_dim, mid_dim, kernel_size=3, padding=1, groups=mid_dim, bias=False),
            LayerNorm2d(mid_dim),
            nn.GELU(),
            nn.Conv2d(mid_dim, vis_dim, kernel_size=1, bias=False),
        )
        self.v_norm = nn.LayerNorm(vis_dim)
        self.t_norm = nn.LayerNorm(txt_dim)

        self.v2t_film = nn.Sequential(
            nn.Linear(vis_dim, mid_dim),
            nn.GELU(),
            nn.Linear(mid_dim, txt_dim * 2),
        )
        self.t2v_vis = nn.Linear(vis_dim, mid_dim, bias=False)
        self.t2v_txt = nn.Linear(txt_dim, mid_dim, bias=False)

        self.alpha_hf = nn.Parameter(torch.zeros(1))
        self.alpha_t = nn.Parameter(torch.zeros(1))
        self.alpha_v = nn.Parameter(torch.zeros(1))

    def forward(self, x_v: torch.Tensor, x_t: torch.Tensor, hp: int, wp: int) -> Tuple[torch.Tensor, torch.Tensor]:
        B, _, C = x_v.shape
        cls_v, patches = x_v[:, :1, :], x_v[:, 1:, :]

        v_2d = self.v_norm(patches).transpose(1, 2).reshape(B, C, hp, wp)
        hf = self.hf_net(self.dwt(v_2d))
        hf = F.interpolate(hf, size=(hp, wp), mode="bilinear", align_corners=False)
        patches = patches + self.alpha_hf * hf.flatten(2).transpose(1, 2)

        v_pool = self.v_norm(patches).mean(dim=1)
        gamma, beta = self.v2t_film(v_pool).chunk(2, dim=-1)
        t_n = self.t_norm(x_t)
        x_t_out = x_t + self.alpha_t * (t_n * torch.tanh(gamma.unsqueeze(1)) + beta.unsqueeze(1))

        t_cls = self.t_norm(x_t_out[:, 0, :])
        vp = F.normalize(self.t2v_vis(self.v_norm(patches)), dim=-1, eps=1e-6)
        tp = F.normalize(self.t2v_txt(t_cls), dim=-1, eps=1e-6)
        aff = torch.einsum("bnd,bd->bn", vp, tp).unsqueeze(-1)
        patches = patches + self.alpha_v * (patches * torch.sigmoid(aff * 4.0))

        return torch.cat([cls_v, patches], dim=1), x_t_out


# ==============================================================================
# 5. OFFICIAL MEDCLIPSEG DECODER + CONTRIBUTION 3 (UG-RA DECODER)
# ==============================================================================

class OfficialScaleBlock(nn.Module):
    """Exact MedCLIPSeg ScaleBlock (from MedCLIPSeg/trainers/scale_block.py)."""
    def __init__(self, embed_dim: int = 512):
        super().__init__()
        self.conv1 = nn.ConvTranspose2d(embed_dim, embed_dim, kernel_size=2, stride=2)
        self.act = nn.GELU()
        self.conv2 = nn.Conv2d(embed_dim, embed_dim, kernel_size=3, padding=1, groups=embed_dim, bias=False)
        self.norm = LayerNorm2d(embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(self.conv2(self.act(self.conv1(x))))


class OfficialMedCLIPSegDecoder(nn.Module):
    """Exact MedCLIPSeg baseline decoder (3-layer 512-d mask_head + 2x ScaleBlock)."""
    def __init__(self, proj_dim: int = 512, num_upscale: int = 2):
        super().__init__()
        self.proj_dim = proj_dim
        self.mask_head = nn.Sequential(
            nn.Linear(proj_dim, proj_dim),
            nn.GELU(),
            nn.Linear(proj_dim, proj_dim),
            nn.GELU(),
            nn.Linear(proj_dim, proj_dim),
        )
        self.upscale = nn.Sequential(*[OfficialScaleBlock(proj_dim) for _ in range(num_upscale)])

    def forward_base(
        self, patch_512: torch.Tensor, text_512: torch.Tensor, hp: int, wp: int
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B = patch_512.shape[0]
        t_norm = F.normalize(text_512, dim=-1, eps=1e-6)
        v_norm = F.normalize(patch_512, dim=-1, eps=1e-6).transpose(1, 2).reshape(B, self.proj_dim, hp, wp)
        v_up = self.upscale(v_norm)  # [B, 512, 56, 56]
        q = self.mask_head(t_norm)   # [B, 512]
        logits_56 = torch.einsum("bc,bchw->bhw", q, v_up).unsqueeze(1)  # [B, 1, 56, 56]
        return logits_56, v_up, t_norm

    def forward(
        self, patch_512: torch.Tensor, text_512: torch.Tensor, hp: int, wp: int, out_hw: Tuple[int, int]
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        logits_56, _, _ = self.forward_base(patch_512, text_512, hp, wp)
        logits = F.interpolate(logits_56, size=out_hw, mode="bilinear", align_corners=False)
        return logits, []


class ConvLNAct(nn.Module):
    """Domain-invariant Conv + LayerNorm2d + GELU (zero BatchNorm shift on OOD clinics)."""
    def __init__(self, in_ch: int, out_ch: int, k: int = 3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=k, padding=k // 2, bias=False),
            LayerNorm2d(out_ch),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class UGRADecoder(nn.Module):
    """
    Contribution 3: Uncertainty-Guided Reverse Attention Decoder anchored directly on
    official MedCLIPSeg's 56x56 prediction P_base.
      A_l = (1 - sigmoid(P)) + softplus(gamma_l) * U_norm   (if use_uncertainty=True)
      A_l = (1 - sigmoid(P))                                (if use_uncertainty=False)
    Zero-init residual delta heads + LayerNorm2d ensure strong OOD generalization.
    """
    def __init__(self, vit_dim: int = 768, proj_dim: int = 512, dec_dim: int = 128, use_uncertainty: bool = True):
        super().__init__()
        self.use_uncertainty = use_uncertainty
        self.base_decoder = OfficialMedCLIPSegDecoder(proj_dim=proj_dim, num_upscale=2)

        # Multi-scale ViT skip pyramid (from layers [2, 5, 8, 10]) -> 56x56
        self.skip_proj = ConvLNAct(vit_dim * 4, dec_dim, k=1)
        self.skip_up = nn.Sequential(
            nn.ConvTranspose2d(dec_dim, dec_dim, kernel_size=2, stride=2, bias=False),
            LayerNorm2d(dec_dim),
            nn.GELU(),
            nn.ConvTranspose2d(dec_dim, dec_dim, kernel_size=2, stride=2, bias=False),
            LayerNorm2d(dec_dim),
            nn.GELU(),
        )
        self.base_feat_proj = ConvLNAct(proj_dim, dec_dim, k=1)
        self.txt_film = nn.Linear(proj_dim, dec_dim * 2)

        # Stage 1: 56x56 UG-RA refinement
        self.gamma_56 = nn.Parameter(torch.tensor(-0.5)) if use_uncertainty else None
        self.refine_56 = nn.Sequential(
            ConvLNAct(dec_dim * 2, dec_dim, k=3),
            ConvLNAct(dec_dim, dec_dim, k=3),
        )
        self.head_56 = nn.Conv2d(dec_dim, 1, kernel_size=1)
        nn.init.zeros_(self.head_56.weight)
        nn.init.zeros_(self.head_56.bias)

        # Stage 2: 112x112 UG-RA boundary sharpening
        self.gamma_112 = nn.Parameter(torch.tensor(-0.5)) if use_uncertainty else None
        self.up_112 = nn.Sequential(
            nn.ConvTranspose2d(dec_dim, dec_dim // 2, kernel_size=2, stride=2, bias=False),
            LayerNorm2d(dec_dim // 2),
            nn.GELU(),
        )
        self.refine_112 = ConvLNAct(dec_dim // 2, dec_dim // 2, k=3)
        self.head_112 = nn.Conv2d(dec_dim // 2, 1, kernel_size=1)
        nn.init.zeros_(self.head_112.weight)
        nn.init.zeros_(self.head_112.bias)

    def forward(
        self,
        patch_512: torch.Tensor,
        text_512: torch.Tensor,
        stage_feats: List[torch.Tensor],
        u_map: torch.Tensor,
        hp: int,
        wp: int,
        out_hw: Tuple[int, int],
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        # Exact official MedCLIPSeg 56x56 base prediction
        p_base, v_56, t_norm = self.base_decoder.forward_base(patch_512, text_512, hp, wp)

        # Per-image min-max normalized PVL uncertainty in [0, 1]
        u = u_map.detach().float()
        u_min = u.amin(dim=(2, 3), keepdim=True)
        u_max = u.amax(dim=(2, 3), keepdim=True)
        u_norm = ((u - u_min) / (u_max - u_min + 1e-6)).to(dtype=p_base.dtype)

        # Multi-scale ViT skip features at 56x56
        skip_56 = self.skip_up(self.skip_proj(torch.cat(stage_feats, dim=1)))
        f_base = self.base_feat_proj(v_56)

        # Stage 1: 56x56 UG-RA
        u_56 = F.interpolate(u_norm, size=p_base.shape[-2:], mode="bilinear", align_corners=False)
        attn_56 = 1.0 - torch.sigmoid(p_base)
        if self.use_uncertainty and self.gamma_56 is not None:
            attn_56 = attn_56 + F.softplus(self.gamma_56) * u_56

        h_56 = self.refine_56(torch.cat([skip_56 * attn_56, f_base], dim=1))
        g, b = self.txt_film(t_norm).chunk(2, dim=-1)
        h_56 = h_56 * (1.0 + 0.5 * torch.tanh(g[:, :, None, None])) + 0.5 * b[:, :, None, None]
        p_56 = p_base + self.head_56(h_56)

        # Stage 2: 112x112 UG-RA boundary sharpening
        f_112 = self.up_112(h_56)
        p_up = F.interpolate(p_56, size=f_112.shape[-2:], mode="bilinear", align_corners=False)
        u_112 = F.interpolate(u_norm, size=f_112.shape[-2:], mode="bilinear", align_corners=False)
        attn_112 = 1.0 - torch.sigmoid(p_up)
        if self.use_uncertainty and self.gamma_112 is not None:
            attn_112 = attn_112 + F.softplus(self.gamma_112) * u_112

        h_112 = self.refine_112(f_112 * attn_112)
        p_112 = p_up + self.head_112(h_112)

        logits = F.interpolate(p_112, size=out_hw, mode="bilinear", align_corners=False)
        aux = [
            F.interpolate(p_base, size=out_hw, mode="bilinear", align_corners=False),
            F.interpolate(p_56, size=out_hw, mode="bilinear", align_corners=False),
        ]
        return logits, aux


# ==============================================================================
# 6. UNIFIED ABLATION MODEL
# ==============================================================================

class MedCLIPSegAblationModel(nn.Module):
    def __init__(
        self,
        backbone: FrozenUniMedCLIP,
        use_pre_pvl: bool = True,
        use_dual_prompt: bool = True,
        use_ugra_dec: bool = True,
        use_uncertainty: bool = True,
        pvl_layers: Tuple[int, ...] = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10),
        tap_layers: Tuple[int, ...] = (2, 5, 8, 10),
        adapter_dim: int = 256,
        beta: float = 2.35,
        gate_init: float = 0.0,
    ):
        super().__init__()
        self.backbone = backbone
        self.use_pre_pvl = use_pre_pvl
        self.use_dual_prompt = use_dual_prompt
        self.use_ugra_dec = use_ugra_dec
        self.use_uncertainty = use_uncertainty

        self.pvl_layers = tuple(i for i in pvl_layers if i < backbone.num_layers)
        self.pvl_idx_map = {layer_i: k for k, layer_i in enumerate(self.pvl_layers)}

        self.tap_layers = tuple(i for i in tap_layers if i < backbone.num_layers)
        self.tap_idx_map = {layer_i: k for k, layer_i in enumerate(self.tap_layers)}

        vd, td, pd_dim = backbone.vis_dim, backbone.txt_dim, backbone.proj_dim

        # Contribution 1: Pre-PVL Frequency + Cross-Modal Gate at multi-scale taps [2, 5, 8, 10]
        if use_pre_pvl:
            self.pre_pvl = nn.ModuleList([
                PrePVLFreqCrossGate(vis_dim=vd, txt_dim=td, mid_dim=128)
                for _ in self.tap_layers
            ])
        else:
            self.pre_pvl = None

        # Exact official 10-layer PVL_Adapter
        self.pvl_adapters = nn.ModuleList([
            OfficialPVLAdapter(
                in_channels_vis=vd,
                in_channels_txt=td,
                adapter_channels=adapter_dim,
                beta=beta,
                gate_init=gate_init,
            )
            for _ in self.pvl_layers
        ])

        # Decoder: Official MedCLIPSeg vs UG-RA anchored on Official MedCLIPSeg
        if use_ugra_dec:
            self.decoder = UGRADecoder(
                vit_dim=vd, proj_dim=pd_dim, dec_dim=128, use_uncertainty=use_uncertainty
            )
        else:
            self.decoder = OfficialMedCLIPSegDecoder(proj_dim=pd_dim, num_upscale=2)

    def forward_single(self, images: torch.Tensor, prompts: List[str]) -> Dict[str, object]:
        B, _, H, W = images.shape
        hp, wp = H // self.backbone.patch_size, W // self.backbone.patch_size

        with torch.no_grad():
            x_v, x_t, ext_mask = self.backbone.init_tokens(images, prompts)

        u_maps: List[torch.Tensor] = []
        stage_feats: List[torch.Tensor] = []

        for i in range(self.backbone.num_layers):
            if self.pre_pvl is not None and i in self.tap_idx_map:
                x_v, x_t = self.pre_pvl[self.tap_idx_map[i]](x_v, x_t, hp, wp)

            if i in self.pvl_idx_map:
                vis_pvl, txt_pvl, u_patch = self.pvl_adapters[self.pvl_idx_map[i]](x_v, x_t)
                x_v = x_v + vis_pvl
                x_t = x_t + txt_pvl
                u_maps.append(u_patch.reshape(B, 1, hp, wp))

            x_v, x_t = self.backbone.step_layer(i, x_v, x_t, ext_mask)

            if i in self.tap_idx_map:
                stage_feats.append(x_v[:, 1:, :].transpose(1, 2).reshape(B, self.backbone.vis_dim, hp, wp))

        u_mean = torch.stack(u_maps, dim=0).mean(dim=0)  # [B, 1, 14, 14]

        vis_512 = self.backbone.project_vision(x_v)
        patch_512 = vis_512[:, 1:, :]
        txt_512 = self.backbone.project_text(x_t)

        if self.use_ugra_dec:
            logits, aux = self.decoder(patch_512, txt_512, stage_feats, u_mean, hp, wp, (H, W))
        else:
            logits, aux = self.decoder(patch_512, txt_512, hp, wp, (H, W))

        return {
            "logits": logits,
            "aux_logits": aux,
            "patch_512": patch_512,
            "txt_512": txt_512,
            "u_map": u_mean,
        }

    def forward(self, images: torch.Tensor, prompts: List[str], mc_samples: int = 1) -> Dict[str, object]:
        if self.training or mc_samples <= 1:
            out = self.forward_single(images, prompts)
            out["probs"] = torch.sigmoid(out["logits"].float())
            return out

        prob_sum = None
        for _ in range(mc_samples):
            out = self.forward_single(images, prompts)
            p = torch.sigmoid(out["logits"].float())
            prob_sum = p if prob_sum is None else (prob_sum + p)
        return {"probs": prob_sum / float(mc_samples)}


# ==============================================================================
# 7. LOSSES (OFFICIAL MEDCLIPSEG vs. BOUNDARY STRUCTURE + FN-SOFTCON)
# ==============================================================================

def official_seg_loss(logits: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
    """Official MedCLIPSeg Kvasir.yaml loss: 0.5 * BCE + 0.5 * Dice."""
    logits = logits.float()
    masks = masks.float()
    bce = F.binary_cross_entropy_with_logits(logits, masks)
    probs = torch.sigmoid(logits)
    inter = (probs * masks).sum(dim=(2, 3))
    denom = probs.sum(dim=(2, 3)) + masks.sum(dim=(2, 3))
    dice = 1.0 - (2.0 * inter + 1.0) / (denom + 1.0)
    return 0.5 * bce + 0.5 * dice.mean()


def structure_loss(logits: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
    """Boundary-weighted BCE + Weighted IoU (0.5/0.5 scale-matched to official_seg_loss)."""
    logits = logits.float()
    masks = masks.float()
    weit = 1.0 + 5.0 * torch.abs(F.avg_pool2d(masks, kernel_size=31, stride=1, padding=15) - masks)
    wbce = F.binary_cross_entropy_with_logits(logits, masks, reduction="none")
    wbce = (weit * wbce).sum(dim=(2, 3)) / weit.sum(dim=(2, 3)).clamp(min=1e-6)

    probs = torch.sigmoid(logits)
    inter = ((probs * masks) * weit).sum(dim=(2, 3))
    union = ((probs + masks) * weit).sum(dim=(2, 3))
    wiou = 1.0 - (inter + 1.0) / (union - inter + 1.0)
    return 0.5 * wbce.mean() + 0.5 * wiou.mean()


def soft_cross_entropy(pred_logits: torch.Tensor, soft_targets: torch.Tensor) -> torch.Tensor:
    return -(soft_targets * F.log_softmax(pred_logits, dim=-1)).sum(dim=-1).mean()


def compute_softcon_loss(
    patch_512: torch.Tensor,
    txt_512: torch.Tensor,
    masks: torch.Tensor,
    use_dual_prompt: bool = False,
    bg_vec: Optional[torch.Tensor] = None,
    temperature: float = 0.2,
) -> torch.Tensor:
    """Exact official MedCLIPSeg SoftCon (temp=0.2) + optional Contribution 2 (FN-SoftCon)."""
    t_fg = F.normalize(txt_512.float(), dim=-1, eps=1e-6)
    p_norm = F.normalize(patch_512.float(), dim=-1, eps=1e-6)
    patch_mean = p_norm.mean(dim=1)  # Official MedCLIPSeg line 221

    logits_i2t = (patch_mean @ t_fg.T) / temperature
    logits_t2i = (t_fg @ patch_mean.T) / temperature

    with torch.no_grad():
        text_sim = (t_fg @ t_fg.T) / temperature
        text_sim = text_sim / text_sim.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        soft_targets = F.softmax(text_sim, dim=-1)

    loss_sc = 0.5 * (
        soft_cross_entropy(logits_i2t, soft_targets)
        + soft_cross_entropy(logits_t2i, soft_targets.T)
    )

    if not use_dual_prompt or bg_vec is None:
        return loss_sc

    # Contribution 2: Hard-Negative Mucosal Contrast in aligned 512-d space
    B, N, _ = p_norm.shape
    g = int(math.sqrt(N))
    m_fg = F.interpolate(masks.float(), size=(g, g), mode="area").reshape(B, N, 1)
    m_bg = 1.0 - m_fg

    fg_area = m_fg.sum(dim=1)
    bg_area = m_bg.sum(dim=1)
    valid_fg = fg_area.squeeze(-1) > 0.5
    valid_bg = bg_area.squeeze(-1) > 0.5

    t_bg = F.normalize(bg_vec.float().to(t_fg.device), dim=-1, eps=1e-6).expand(B, -1)
    fn_scale = 1.0 / temperature  # 5.0 (matches SoftCon temperature cleanly)

    loss_fn = t_fg.new_zeros(())
    n_terms = 0
    if valid_fg.any():
        v_fg = F.normalize((p_norm * m_fg).sum(dim=1) / fg_area.clamp(min=1e-4), dim=-1, eps=1e-6)
        logits_fg = torch.stack([(v_fg * t_fg).sum(-1), (v_fg * t_bg).sum(-1)], dim=-1)[valid_fg] * fn_scale
        loss_fn = loss_fn + F.cross_entropy(logits_fg, torch.zeros(logits_fg.shape[0], dtype=torch.long, device=t_fg.device))
        n_terms += 1
    if valid_bg.any():
        v_bg = F.normalize((p_norm * m_bg).sum(dim=1) / bg_area.clamp(min=1e-4), dim=-1, eps=1e-6)
        logits_bg = torch.stack([(v_bg * t_fg).sum(-1), (v_bg * t_bg).sum(-1)], dim=-1)[valid_bg] * fn_scale
        loss_fn = loss_fn + F.cross_entropy(logits_bg, torch.ones(logits_bg.shape[0], dtype=torch.long, device=t_fg.device))
        n_terms += 1

    if n_terms > 0:
        loss_fn = loss_fn / float(n_terms)
    return loss_sc + 0.5 * loss_fn


# ==============================================================================
# 8. METRICS (DSC, mIoU, OFFICIAL NSD, BF1, ECE)
# ==============================================================================

def _nsd_fast(pred_bin: np.ndarray, gt_bin: np.ndarray, tol: float = 2.0) -> float:
    scores = []
    for p, g in zip(pred_bin, gt_bin):
        p, g = p.astype(bool), g.astype(bool)
        if not p.any() and not g.any():
            scores.append(1.0)
            continue
        if not p.any() or not g.any():
            scores.append(0.0)
            continue
        pb = p ^ binary_erosion(p)
        gb = g ^ binary_erosion(g)
        n_p, n_g = int(pb.sum()), int(gb.sum())
        if n_p + n_g == 0:
            scores.append(1.0)
            continue
        ok_p = int((distance_transform_edt(~gb)[pb] <= tol).sum())
        ok_g = int((distance_transform_edt(~pb)[gb] <= tol).sum())
        scores.append((ok_p + ok_g) / float(n_p + n_g))
    return float(np.mean(scores)) if scores else 0.0


def _nsd_official(probs_np: np.ndarray, gt_np: np.ndarray, mask_paths: Optional[List[str]]) -> float:
    if not HAS_OFFICIAL_SURFACEDICE:
        return _nsd_fast((probs_np > 0.5), (gt_np > 0.5))
    scores = []
    for idx in range(probs_np.shape[0]):
        if mask_paths is not None:
            gb = read_binary_mask_np(mask_paths[idx]).astype(bool)
            H_o, W_o = gb.shape
            pb = (cv2.resize(probs_np[idx].astype(np.float32), (W_o, H_o), interpolation=cv2.INTER_LINEAR) > 0.5)
        else:
            gb = gt_np[idx] > 0.5
            pb = probs_np[idx] > 0.5
        if not pb.any() and not gb.any():
            scores.append(1.0)
            continue
        if not pb.any() or not gb.any():
            scores.append(0.0)
            continue
        sd = compute_surface_distances(gb[..., None], pb[..., None], [1, 1, 1])
        scores.append(float(compute_surface_dice_at_tolerance(sd, 2)))
    return float(np.mean(scores)) if scores else 0.0


def _boundary_f1(pred_bin: np.ndarray, gt_bin: np.ndarray, tol: float = 2.0) -> float:
    scores = []
    for p, g in zip(pred_bin, gt_bin):
        p, g = p.astype(bool), g.astype(bool)
        if not p.any() and not g.any():
            scores.append(1.0)
            continue
        if not p.any() or not g.any():
            scores.append(0.0)
            continue
        pb = p ^ binary_erosion(p)
        gb = g ^ binary_erosion(g)
        n_p, n_g = int(pb.sum()), int(gb.sum())
        if n_p == 0 or n_g == 0:
            scores.append(0.0)
            continue
        prec = float((distance_transform_edt(~gb)[pb] <= tol).sum()) / float(n_p)
        rec = float((distance_transform_edt(~pb)[gb] <= tol).sum()) / float(n_g)
        scores.append(0.0 if (prec + rec) == 0 else (2.0 * prec * rec / (prec + rec)))
    return float(np.mean(scores)) if scores else 0.0


def _ece_binary(probs_np: np.ndarray, gt_np: np.ndarray, n_bins: int = 10) -> float:
    p = probs_np.reshape(-1)
    y = (gt_np.reshape(-1) > 0.5).astype(np.float32)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(p.size)
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        cnt = int(m.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(y[m].mean()) - float(p[m].mean()))
    return float(ece)


def compute_metrics(
    probs_t: torch.Tensor,
    masks_t: torch.Tensor,
    compute_nsd: bool = True,
    official_nsd: bool = False,
    mask_paths: Optional[List[str]] = None,
) -> Dict[str, float]:
    probs = probs_t.detach().float().cpu().numpy()[:, 0]
    gt = masks_t.detach().float().cpu().numpy()[:, 0]
    pred = (probs > 0.5).astype(np.float32)
    gt_b = (gt > 0.5).astype(np.float32)

    dscs, ious = [], []
    for p, g in zip(pred, gt_b):
        inter = float((p * g).sum())
        p_sum, g_sum = float(p.sum()), float(g.sum())
        if p_sum + g_sum == 0:
            dscs.append(1.0)
            ious.append(1.0)
        else:
            dscs.append((2.0 * inter) / (p_sum + g_sum))
            ious.append(inter / (p_sum + g_sum - inter + 1e-8))

    nsd = 0.0 if not compute_nsd else (_nsd_official(probs, gt_b, mask_paths) if official_nsd else _nsd_fast(pred, gt_b))
    return {
        "dsc": float(np.mean(dscs)) * 100.0,
        "miou": float(np.mean(ious)) * 100.0,
        "nsd": nsd * 100.0,
        "bf1": _boundary_f1(pred, gt_b) * 100.0,
        "ece": _ece_binary(probs, gt_b),
    }


@torch.no_grad()
def evaluate(
    model: MedCLIPSegAblationModel,
    loader: DataLoader,
    device: torch.device,
    amp_dtype: torch.dtype,
    mc_samples: int = 30,
    official_nsd: bool = False,
) -> Dict[str, float]:
    model.eval()
    totals = {"dsc": 0.0, "miou": 0.0, "nsd": 0.0, "bf1": 0.0, "ece": 0.0}
    n_imgs = 0

    for batch in loader:
        imgs = batch["image"].to(device, non_blocking=True)
        msks = batch["mask"].to(device, non_blocking=True)
        prompts = list(batch["prompt"])
        mpaths = list(batch["mask_path"])
        bs = imgs.shape[0]

        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
            out = model(imgs, prompts, mc_samples=mc_samples)

        m = compute_metrics(out["probs"], msks, compute_nsd=True, official_nsd=official_nsd, mask_paths=mpaths)
        for k in totals:
            totals[k] += m[k] * bs
        n_imgs += bs

    return {k: v / max(n_imgs, 1) for k, v in totals.items()}


# ==============================================================================
# 9. ABLATION PRESETS & MAIN TRAINING / EVALUATION PIPELINE
# ==============================================================================

ABLATION_CONFIGS = {
    "baseline": {
        "use_pre_pvl": False,
        "use_dual_prompt": False,
        "use_ugra_dec": False,
        "use_uncertainty": False,
        "use_struct_loss": False,
    },
    "pre_pvl": {
        "use_pre_pvl": True,
        "use_dual_prompt": False,
        "use_ugra_dec": False,
        "use_uncertainty": False,
        "use_struct_loss": False,
    },
    "dual_prompt": {
        "use_pre_pvl": True,
        "use_dual_prompt": True,
        "use_ugra_dec": False,
        "use_uncertainty": False,
        "use_struct_loss": False,
    },
    "ra_no_u": {
        "use_pre_pvl": True,
        "use_dual_prompt": True,
        "use_ugra_dec": True,
        "use_uncertainty": False,
        "use_struct_loss": False,
    },
    "full": {
        "use_pre_pvl": True,
        "use_dual_prompt": True,
        "use_ugra_dec": True,
        "use_uncertainty": True,
        "use_struct_loss": True,
    },
}


def run(args: argparse.Namespace) -> None:
    seed_everything(args.seed)
    setup_official_surfacedice(args.medclipseg_repo)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    use_scaler = (device.type == "cuda" and amp_dtype == torch.float16)

    flags = ABLATION_CONFIGS[args.ablation]
    kvasir_root = _find_kvasir_root(args.kvasir_dir)
    prompts_dir = kvasir_root / "Prompts_Folder"

    run_tag = f"official_{args.ablation}_unimedclip_frac{args.data_fraction}_ep{args.epochs}_seed{args.seed}"
    ckpt_dir = Path(args.ckpt_dir)
    out_dir = Path(args.out_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt = ckpt_dir / f"{run_tag}_best.pt"
    latest_ckpt = ckpt_dir / f"{run_tag}_latest.pt"
    out_csv = out_dir / f"results_{run_tag}.csv"

    print("\n" + "=" * 72)
    print(f"[Run] Mode     : {args.ablation} | Flags: {flags}")
    print(f"[Run] Backbone : Official Frozen UniMed-CLIP + 10-Layer ProbCrossAttn PVL (dim=256, beta=2.35)")
    print(f"[Run] Config   : AMP={amp_dtype} | Batch={args.batch_size} | LR={args.lr} | MC={args.mc_samples}")
    print(f"[Run] Dataset  : {kvasir_root} (frac={args.data_fraction}%)")
    print("=" * 72)

    train_excel = prompts_dir / ("Train_text.xlsx" if args.data_fraction == 100 else f"Train_text_{args.data_fraction}.xlsx")
    val_excel = prompts_dir / "Val_text.xlsx"

    train_ds = MedCLIPPolypDataset(
        str(kvasir_root), split="train", img_size=args.img_size,
        prompt_excel=str(train_excel) if train_excel.is_file() else None, augment=True,
    )
    val_ds = MedCLIPPolypDataset(
        str(kvasir_root), split="val", img_size=args.img_size,
        prompt_excel=str(val_excel) if val_excel.is_file() else None, augment=False,
    )
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=True, drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True,
    )

    backbone = FrozenUniMedCLIP(ckpt_path=args.unimed_ckpt, max_txt_len=256)
    model = MedCLIPSegAblationModel(
        backbone=backbone,
        use_pre_pvl=flags["use_pre_pvl"],
        use_dual_prompt=flags["use_dual_prompt"],
        use_ugra_dec=flags["use_ugra_dec"],
        use_uncertainty=flags["use_uncertainty"],
        pvl_layers=(1, 2, 3, 4, 5, 6, 7, 8, 9, 10),
        tap_layers=(2, 5, 8, 10),
        adapter_dim=256,
        beta=2.35,
        gate_init=0.0,
    ).to(device)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    print(f"[Model] Trainable params: {sum(p.numel() for p in trainable_params):,}")

    bg_vec = backbone.get_bg_vector(device) if flags["use_dual_prompt"] else None

    should_train = not args.eval_only
    eval_target = latest_ckpt if args.use_latest else best_ckpt
    if should_train and args.skip_existing and eval_target.is_file():
        print(f"[Train] Found existing checkpoint {eval_target} (--skip_existing). Skipping training.")
        should_train = False

    if should_train:
        optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
        scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

        best_dsc = -1.0
        best_ep = 0

        for ep in range(1, args.epochs + 1):
            model.train()
            model.backbone.eval()

            ep_loss = 0.0
            tr_dsc_sum = 0.0
            n_tr = 0

            for batch in train_loader:
                imgs = batch["image"].to(device, non_blocking=True)
                msks = batch["mask"].to(device, non_blocking=True)
                prompts = list(batch["prompt"])
                bs = imgs.shape[0]

                optimizer.zero_grad(set_to_none=True)

                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                    out = model(imgs, prompts, mc_samples=1)

                with torch.amp.autocast("cuda", enabled=False):
                    seg_fn = structure_loss if flags["use_struct_loss"] else official_seg_loss
                    loss_seg = seg_fn(out["logits"], msks)

                    aux_list = out.get("aux_logits", [])
                    if aux_list:
                        aux_w = [0.3, 0.3][:len(aux_list)]
                        loss_aux = sum(w * seg_fn(al, msks) for w, al in zip(aux_w, aux_list))
                    else:
                        loss_aux = loss_seg.new_zeros(())

                    loss_sc = compute_softcon_loss(
                        patch_512=out["patch_512"],
                        txt_512=out["txt_512"],
                        masks=msks,
                        use_dual_prompt=flags["use_dual_prompt"],
                        bg_vec=bg_vec,
                        temperature=0.2,
                    )
                    # Official Kvasir.yaml CLIP_WEIGHT = 0.1
                    loss = loss_seg + loss_aux + 0.1 * loss_sc

                if use_scaler:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                    optimizer.step()

                ep_loss += float(loss.item()) * bs
                with torch.no_grad():
                    p_tr = (torch.sigmoid(out["logits"].float()) > 0.5).float()
                    inter = (p_tr * msks).sum(dim=(2, 3))
                    denom = p_tr.sum(dim=(2, 3)) + msks.sum(dim=(2, 3))
                    tr_dsc_sum += float(((2.0 * inter + 1e-6) / (denom + 1e-6)).sum().item()) * 100.0
                n_tr += bs

            scheduler.step()
            val_m = evaluate(model, val_loader, device, amp_dtype, mc_samples=args.val_mc_samples, official_nsd=False)

            if val_m["dsc"] > best_dsc:
                best_dsc = val_m["dsc"]
                best_ep = ep
                train_sd = {k: v.detach().cpu() for k, v in model.state_dict().items() if not k.startswith("backbone.")}
                torch.save({"epoch": ep, "val_dsc": best_dsc, "flags": flags, "state_dict": train_sd}, best_ckpt)

            if ep == args.epochs:
                train_sd = {k: v.detach().cpu() for k, v in model.state_dict().items() if not k.startswith("backbone.")}
                torch.save({"epoch": ep, "val_dsc": val_m["dsc"], "flags": flags, "state_dict": train_sd}, latest_ckpt)

            print(
                f"Ep [{ep:03d}/{args.epochs:03d}] Loss: {ep_loss / max(n_tr, 1):.4f} | "
                f"Tr DSC: {tr_dsc_sum / max(n_tr, 1):.2f}% | "
                f"Val DSC: {val_m['dsc']:.2f}% mIoU: {val_m['miou']:.2f}% "
                f"NSD: {val_m['nsd']:.2f}% BF1: {val_m['bf1']:.2f}% ECE: {val_m['ece']:.4f} "
                f"(Best DSC: {best_dsc:.2f}% @ Ep {best_ep})"
            )

    eval_ckpt = latest_ckpt if args.use_latest else best_ckpt
    if not eval_ckpt.is_file():
        raise FileNotFoundError(f"Checkpoint not found for evaluation: {eval_ckpt}")
    try:
        ck = torch.load(eval_ckpt, map_location="cpu", weights_only=False)
    except TypeError:
        ck = torch.load(eval_ckpt, map_location="cpu")
    model.load_state_dict(ck["state_dict"], strict=False)
    print(f"\n[Eval] Loaded checkpoint: {eval_ckpt} (Val DSC: {ck.get('val_dsc', 0.0):.2f}% @ Ep {ck.get('epoch', '?')})")

    rows: List[Dict[str, object]] = []
    prompt_styles = ["original", "missing_location", "overdescriptive", "contradictory", "underdescriptive"]
    kvasir_style_metrics: List[Dict[str, float]] = []

    for style in prompt_styles:
        p_xlsx = prompts_dir / f"Test_text_{style}.xlsx"
        if style == "original" and not p_xlsx.is_file() and (prompts_dir / "Test_text.xlsx").is_file():
            p_xlsx = prompts_dir / "Test_text.xlsx"
        te_ds = MedCLIPPolypDataset(
            str(kvasir_root), split="test", img_size=args.img_size,
            prompt_excel=str(p_xlsx) if p_xlsx.is_file() else None, augment=False,
        )
        te_loader = DataLoader(te_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)
        res = evaluate(model, te_loader, device, amp_dtype, mc_samples=args.mc_samples, official_nsd=True)
        kvasir_style_metrics.append(res)
        rows.append({"dataset": "kvasir", "split": style, "n": len(te_ds), **res})
        print(
            f"  [SEEN] kvasir ({style:<16s}) | DSC: {res['dsc']:.2f}% | mIoU: {res['miou']:.2f}% | "
            f"NSD: {res['nsd']:.2f}% | BF1: {res['bf1']:.2f}% | ECE: {res['ece']:.4f}"
        )

    if kvasir_style_metrics:
        mean_k = {k: float(np.mean([m[k] for m in kvasir_style_metrics])) for k in kvasir_style_metrics[0]}
        rows.append({"dataset": "kvasir", "split": "MEAN_5_PROMPTS", "n": len(te_ds), **mean_k})
        print(
            f"  [SEEN] kvasir ({'MEAN (All 5)':<16s}) | DSC: {mean_k['dsc']:.2f}% | mIoU: {mean_k['miou']:.2f}% | "
            f"NSD: {mean_k['nsd']:.2f}% | BF1: {mean_k['bf1']:.2f}% | ECE: {mean_k['ece']:.4f}"
        )

    ood_dirs = {
        "clinicdb": args.clinicdb_dir,
        "colondb": args.colondb_dir,
        "cvc300": args.cvc300_dir,
        "bkai": args.bkai_dir,
    }
    ood_metrics: List[Dict[str, float]] = []
    for ood_name, ood_path in ood_dirs.items():
        if not ood_path or not os.path.isdir(ood_path):
            print(f"  [OOD]  {ood_name:<10s} | SKIPPED (dir not found: {ood_path})")
            continue
        try:
            ood_ds = MedCLIPPolypDataset(
                ood_path, split="test", img_size=args.img_size, augment=False, allow_flat_ood=True
            )
            ood_loader = DataLoader(ood_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)
            res = evaluate(model, ood_loader, device, amp_dtype, mc_samples=args.mc_samples, official_nsd=True)
            ood_metrics.append(res)
            rows.append({"dataset": ood_name, "split": "ood_zeroshot", "n": len(ood_ds), **res})
            print(
                f"  [OOD]  {ood_name:<10s} (N={len(ood_ds):<4d}) | DSC: {res['dsc']:.2f}% | mIoU: {res['miou']:.2f}% | "
                f"NSD: {res['nsd']:.2f}% | BF1: {res['bf1']:.2f}% | ECE: {res['ece']:.4f}"
            )
        except Exception as e:
            print(f"  [OOD]  {ood_name:<10s} | ERROR: {e}")

    if ood_metrics:
        mean_o = {k: float(np.mean([m[k] for m in ood_metrics])) for k in ood_metrics[0]}
        rows.append({"dataset": "OOD_MEAN", "split": "4_datasets", "n": 0, **mean_o})
        print(
            f"  [OOD]  {'MEAN (4)':<10s}          | DSC: {mean_o['dsc']:.2f}% | mIoU: {mean_o['miou']:.2f}% | "
            f"NSD: {mean_o['nsd']:.2f}% | BF1: {mean_o['bf1']:.2f}% | ECE: {mean_o['ece']:.4f}"
        )

    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"\n[Saved] {out_csv}\n")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Official MedCLIPSeg + Lean 3-Contribution Ablation Suite")
    p.add_argument("--ablation", type=str, default="full", choices=list(ABLATION_CONFIGS.keys()))
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch_size", type=int, default=24)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--img_size", type=int, default=224)
    p.add_argument("--data_fraction", type=int, default=100, choices=[10, 25, 50, 100])
    p.add_argument("--mc_samples", type=int, default=30)
    p.add_argument("--val_mc_samples", type=int, default=5)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--use_latest", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--eval_only", action="store_true")
    p.add_argument("--skip_existing", action=argparse.BooleanOptionalAction, default=True)

    p.add_argument("--unimed_ckpt", type=str, default=None)
    p.add_argument("--medclipseg_repo", type=str, default="/home/rb/wavemedclipseg/MedCLIPSeg")
    p.add_argument("--kvasir_dir", type=str, default="/home/rb/wavemedclipseg/data/kvasir")
    p.add_argument("--clinicdb_dir", type=str, default="/home/rb/wavemedclipseg/data/clinicdb")
    p.add_argument("--colondb_dir", type=str, default="/home/rb/wavemedclipseg/data/colondb")
    p.add_argument("--cvc300_dir", type=str, default="/home/rb/wavemedclipseg/data/cvc300")
    p.add_argument("--bkai_dir", type=str, default="/home/rb/wavemedclipseg/data/bkai")
    p.add_argument("--ckpt_dir", type=str, default="/home/rb/wavemedclipseg/checkpoints")
    p.add_argument("--out_dir", type=str, default="/home/rb/wavemedclipseg/outputs")
    return p.parse_args()


if __name__ == "__main__":
    run(parse_args())