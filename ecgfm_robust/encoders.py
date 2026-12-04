"""Frozen encoders: x12 (12, 5000) at 500 Hz in mV -> embedding vector.

Each adapter = official preprocessing (preprocess.py) + official model code
from the cloned repository + a fixed pooling rule. Weight files must be
downloaded by hand (links in README). Before the corrupted conditions
were run, the clean PTB-XL linear-probe AUROC of each adapter was compared
with the value reported by the original authors.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from . import preprocess as P


class Encoder:
    name = "base"
    dim = None
    setting = "P"

    def prep(self, x):
        """Model-input array for one record (used for embedding and for the
        effective-SNR diagnostic)."""
        return P.model_input(self.name, x, self.setting)

    def embed_batch(self, xs: list[np.ndarray]) -> np.ndarray:
        raise NotImplementedError


class ToyEncoder(Encoder):
    """Hand-crafted features (band powers + amplitude stats per lead) used
    only for the smoke test. It is not used in the reported experiments."""
    name = "toy"

    def __init__(self, setting="P", **_):
        self.setting = setting

    def prep(self, x):
        return P.common_frontend(x) if self.setting == "R" else x

    def embed_batch(self, xs):
        from scipy.signal import welch
        out = []
        for x in xs:
            x = self.prep(x)
            y = P.prep_baseline(x)
            f, p = welch(y, fs=500, nperseg=512, axis=1)
            bands = [(0.5, 3), (3, 8), (8, 15), (15, 25), (25, 40)]
            bp = np.stack([p[:, (f >= a) & (f < b)].mean(1) for a, b in bands], 1)
            feats = np.concatenate([np.log(bp + 1e-8).ravel(), np.ptp(x, 1), x.std(1)])
            out.append(feats)
        return np.asarray(out, dtype=np.float32)


def _add_repo(repo_dir: str):
    repo_dir = str(Path(repo_dir).resolve())
    if repo_dir not in sys.path:
        sys.path.insert(0, repo_dir)


def load_checkpoint(path):
    """torch>=2.6 loads with weights_only=True by default. The official ECGFounder
    checkpoint also stores numpy scalars (e.g. a metric), which that mode refuses.
    Try the safe mode first; fall back to the full unpickler with a visible note.
    Use the fallback only for checkpoints downloaded from the authors' official repos."""
    import torch
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except Exception as e:  # pickle.UnpicklingError for non-tensor globals
        print(f"[load_checkpoint] weights_only=True refused {Path(path).name} "
              f"({type(e).__name__}); retrying with weights_only=False (trusted official checkpoint)")
        return torch.load(path, map_location="cpu", weights_only=False)


def _strip_prefix(sd, prefix="module."):
    return {k[len(prefix):] if k.startswith(prefix) else k: v for k, v in sd.items()}


class ECGFounderEncoder(Encoder):
    """github.com/PKUDigitalHealth/ECGFounder, checkpoint 12_lead_ECGFounder.pth.
    Embedding = Net1D deep_features (global average pool of last stage, 1024-d)."""
    name, dim = "ecgfounder", 1024

    def __init__(self, repo_dir, ckpt=None, device="cuda", setting="P"):
        import torch
        _add_repo(repo_dir)
        from net1d import Net1D
        self.torch, self.device, self.setting = torch, device, setting
        self.model = Net1D(in_channels=12, base_filters=64, ratio=1,
                           filter_list=[64, 160, 160, 400, 400, 1024, 1024],
                           m_blocks_list=[2, 2, 2, 3, 3, 4, 4], kernel_size=16, stride=2,
                           groups_width=16, verbose=False, use_bn=False, use_do=False,
                           n_classes=150, return_features=True)
        if ckpt:
            ck = load_checkpoint(ckpt)
            sd = _strip_prefix(ck["state_dict"] if isinstance(ck, dict) and "state_dict" in ck else ck)
            missing, unexpected = self.model.load_state_dict(sd, strict=False)
            if missing:      # the official script uses strict=False; do not let it hide errors
                raise RuntimeError(f"missing keys ({len(missing)}): {missing[:5]}...")
            print(f"[ecgfounder] loaded {len(sd) - len(unexpected)} tensors, "
                  f"missing 0, unexpected {len(unexpected)} {unexpected[:3]}")
        self.model.to(device).eval()

    def embed_batch(self, xs):
        x = np.stack([self.prep(v) for v in xs])
        with self.torch.no_grad():
            _, feats = self.model(self.torch.from_numpy(x).to(self.device))
        return feats.cpu().numpy()


class JEPAEncoder(Encoder):
    """github.com/sehunfromdaegu/ECG_JEPA, multiblock checkpoint
    (multiblock_epoch100.pth). Embedding = encoder.representation (768-d)."""
    name, dim = "jepa", 768

    def __init__(self, repo_dir, ckpt=None, device="cuda", leads=None, setting="P"):
        import torch
        _add_repo(repo_dir)
        self.torch, self.device, self.setting = torch, device, setting
        # Same architecture and parameters as models.load_encoder() in the official repo.
        # We load the checkpoint ourselves because that function calls torch.load without
        # map_location / weights_only, which breaks on torch>=2.6 for pickled extras.
        from ecg_jepa import ecg_jepa
        self.model = ecg_jepa(encoder_embed_dim=768, encoder_depth=12, encoder_num_heads=16,
                              predictor_embed_dim=384, predictor_depth=6,
                              predictor_num_heads=12, c=8, pos_type="sincos",
                              mask_scale=(0, 0), leads=leads or list(range(8))).encoder
        if ckpt:
            ck = load_checkpoint(ckpt)
            self.model.load_state_dict(_strip_prefix(ck["encoder"]))   # strict=True
            print(f"[jepa] loaded encoder weights ({len(ck['encoder'])} tensors, strict)")
        self.model.to(device).eval()

    def embed_batch(self, xs):
        x = np.stack([self.prep(v) for v in xs])
        with self.torch.no_grad():
            z = self.model.representation(self.torch.from_numpy(x).to(self.device))
        return z.cpu().numpy()


class HuBERTEncoder(Encoder):
    """github.com/Edoar-do/HuBERT-ECG, SSL checkpoint 'Edoardo-BS/hubert-ecg-base'
    (NOT a PTB-XL fine-tuned one: that would leak test labels).
    Embedding = mean over time of one transformer layer (default: last_hidden_state),
    averaged over the two 5-s crops. The authors define no frozen embedding (their paper
    only fine-tunes), so the layer is a choice; scripts/probe_layers.py selects it on fold 9."""
    name, dim = "hubert", 768

    def __init__(self, hf_id_or_dir=None, device="cuda", config=None, setting="P", layer=None):
        import torch
        import hubert_ecg  # noqa: F401  registers the model type
        from transformers import AutoModel
        self.torch, self.device, self.setting, self.layer = torch, device, setting, layer
        if hf_id_or_dir:
            self.model = AutoModel.from_pretrained(hf_id_or_dir)
        else:
            from hubert_ecg import HuBERTECG, HuBERTECGConfig
            self.model = HuBERTECG(config or HuBERTECGConfig())
        self.model.to(device).eval()

    def all_layers(self, xs):
        """-> (n_layers + 1, B, 768): time-mean of every hidden state (index 0 = input
        to the first transformer block, last index = last_hidden_state)."""
        x = np.stack([self.prep(v) for v in xs])              # (B, 2, 6000)
        B = x.shape[0]
        flat = self.torch.from_numpy(x.reshape(B * 2, -1)).to(self.device)
        with self.torch.no_grad():
            hs = self.model(input_values=flat, output_hidden_states=True).hidden_states
        return np.stack([h.mean(1).reshape(B, 2, -1).mean(1).float().cpu().numpy() for h in hs])

    def embed_batch(self, xs):
        if self.layer is None:
            x = np.stack([self.prep(v) for v in xs])          # (B, 2, 6000)
            B = x.shape[0]
            flat = self.torch.from_numpy(x.reshape(B * 2, -1)).to(self.device)
            with self.torch.no_grad():
                h = self.model(input_values=flat).last_hidden_state.mean(1)
            return h.reshape(B, 2, -1).mean(1).cpu().numpy()
        return self.all_layers(xs)[self.layer]


REGISTRY = {"toy": ToyEncoder, "ecgfounder": ECGFounderEncoder,
            "jepa": JEPAEncoder, "hubert": HuBERTEncoder}
