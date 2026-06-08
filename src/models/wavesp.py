"""WaveSP-Net model for deepfake detection.

Wraps the upstream ``WaveSP_Net`` architecture (cloned under ``models/wavesp/``),
which combines a frozen XLSR (wav2vec2-xls-r-300m) front-end with learnable
wavelet-domain sparse prompts and a BiMamba encoder.

Per the official ``models/wavesp/demo/demo.ipynb``: input is mono 16 kHz audio
padded/truncated to 64000 samples; the model returns ``(embedding, logits)`` with
two classes, and ``softmax(logits)[:, 1]`` is the **fake** probability. That
already matches this project's convention (higher = more likely fake), so the
wrapper returns it directly.

Requires: mamba-ssm + causal-conv1d (BiMamba, CUDA kernels), pytorch_wavelets,
the XLSR front-end (auto-downloaded), and the trained checkpoint.
"""

import importlib
import sys
from pathlib import Path

import numpy as np
import torch

from .base import BaseModel

_CODE_DIR = "models/wavesp"
_CKPT_LOCAL = "checkpoints/wavesp/WaveSP-Net.pt"
_HF_REPO = "xxuan-speech/WaveSP-Net"
_CKPT_FILENAME = "WaveSP-Net.pt"
_XLSR_ID = "facebook/wav2vec2-xls-r-300m"
_TARGET_SR = 16000
_MAX_LEN = 64000  # 4 s @ 16 kHz, matching the upstream demo


class WaveSPNetModel(BaseModel):
    """WaveSP-Net deepfake detection model (XLSR + wavelet prompts + BiMamba)."""

    def __init__(self, checkpoint_path=None, code_dir=None, xlsr_dir=None,
                 device="cuda"):
        super().__init__(device)
        self.model_name = "WaveSP-Net"
        self.checkpoint_path = checkpoint_path or _CKPT_LOCAL
        self.code_dir = code_dir or _CODE_DIR
        self.xlsr_dir = xlsr_dir  # None -> resolve via snapshot_download
        self.model = None
        self._loaded = False

    def _load_architecture(self):
        """Put the upstream code on sys.path and import ``WaveSP_Net``."""
        code_dir = Path(self.code_dir).resolve()
        if not (code_dir / "model.py").exists():
            raise RuntimeError(
                f"{self.model_name} source not found at '{code_dir}/model.py'. "
                f"Clone the upstream repo into '{self.code_dir}'."
            )
        if str(code_dir) not in sys.path:
            sys.path.insert(0, str(code_dir))

        try:
            import mamba_ssm  # noqa: F401
            import causal_conv1d  # noqa: F401
        except ImportError as e:
            raise RuntimeError(
                f"{self.model_name} requires mamba-ssm and causal-conv1d (BiMamba "
                f"encoder, CUDA kernels). Install them in this environment. "
                f"Original error: {type(e).__name__}: {e}"
            ) from e

        try:
            model_mod = importlib.import_module("model")
        except ImportError as e:
            raise RuntimeError(
                f"Failed to import the {self.model_name} architecture from "
                f"'{code_dir}/model.py'. It needs transformers and "
                f"pytorch_wavelets. Original error: {type(e).__name__}: {e}"
            ) from e
        return model_mod.WaveSP_Net

    def _resolve_xlsr(self):
        """Return a local dir holding the wav2vec2-xls-r-300m front-end."""
        if self.xlsr_dir and (Path(self.xlsr_dir) / "config.json").exists():
            return str(self.xlsr_dir)
        try:
            from huggingface_hub import snapshot_download
            return snapshot_download(
                _XLSR_ID,
                allow_patterns=["*.json", "*.bin", "*.txt", "*.model",
                                "vocab*", "preprocessor*"],
            )
        except Exception as e:
            raise RuntimeError(
                f"Could not obtain the XLSR front-end '{_XLSR_ID}' for "
                f"{self.model_name}. Provide a local copy via xlsr_dir. "
                f"Original error: {type(e).__name__}: {e}"
            ) from e

    def _resolve_checkpoint(self):
        """Return a local checkpoint path, downloading from HF if necessary."""
        p = Path(self.checkpoint_path)
        if p.exists():
            return str(p)
        try:
            from huggingface_hub import hf_hub_download
            from configs.constants import get_hf_token
            return hf_hub_download(_HF_REPO, _CKPT_FILENAME, token=get_hf_token())
        except Exception as e:
            raise RuntimeError(
                f"{self.model_name} checkpoint not found at '{p}' and could not "
                f"be downloaded from the gated HF repo '{_HF_REPO}'. Request "
                f"access at https://huggingface.co/{_HF_REPO}, then either let it "
                f"download (with HF_TOKEN set) or place 'WaveSP-Net.pt' at '{p}'. "
                f"Original error: {type(e).__name__}: {e}"
            ) from e

    def load_model(self):
        """Build the architecture, load XLSR + checkpoint, set eval mode."""
        if self._loaded:
            return

        print(f"Loading {self.model_name}...")
        WaveSP_Net = self._load_architecture()
        ckpt_path = self._resolve_checkpoint()  # fails loudly if unavailable
        xlsr_dir = self._resolve_xlsr()

        try:
            model = WaveSP_Net(model_dir=xlsr_dir, device=self.device)
        except Exception as e:
            raise RuntimeError(
                f"Failed to instantiate {self.model_name}. "
                f"Original error: {type(e).__name__}: {e}"
            ) from e

        state = torch.load(ckpt_path, map_location="cpu")
        if isinstance(state, dict):
            for key in ("state_dict", "model_state_dict", "model"):
                if key in state and isinstance(state[key], dict):
                    state = state[key]
                    break
        if all(k.startswith("module.") for k in state):
            state = {k[len("module."):]: v for k, v in state.items()}

        model_keys = set(model.state_dict().keys())
        matched = {k: v for k, v in state.items() if k in model_keys}
        if not matched:
            raise RuntimeError(
                f"No checkpoint keys matched the {self.model_name} architecture "
                f"(checkpoint {len(state)} keys, model {len(model_keys)} keys). "
                f"The checkpoint may not match the WaveSP_Net definition."
            )
        result = model.load_state_dict(matched, strict=False)
        # The XLSR front-end is loaded from pretrained weights, so many of its
        # keys are legitimately absent from the fine-tuned checkpoint. Surface
        # any *non-XLSR* missing keys, which would indicate a real mismatch.
        head_missing = [k for k in getattr(result, "missing_keys", [])
                        if not k.startswith("wav2vec2_with_prompt.model.")]
        if head_missing:
            print(f"  {self.model_name}: {len(head_missing)} non-XLSR params not "
                  f"found in checkpoint (e.g. {head_missing[:3]})")
        unexpected = set(state) - model_keys
        if unexpected:
            print(f"  {self.model_name}: {len(unexpected)} checkpoint keys unused "
                  f"(e.g. {sorted(unexpected)[:3]})")

        self.model = model.to(self.device)
        self.model.eval()
        self._loaded = True

    def preprocess(self, audio, sr):
        """Return a (1, 64000) mono 16 kHz float32 waveform tensor on CPU.

        The model's XLSR feature extractor runs on numpy/CPU input and relocates
        to the model device internally, so the waveform is kept on CPU here.
        """
        audio = np.asarray(audio, dtype=np.float32)
        if audio.ndim > 1:
            audio = audio.mean(axis=1)  # downmix to mono

        if sr != _TARGET_SR:
            import librosa
            audio = librosa.resample(audio, orig_sr=sr, target_sr=_TARGET_SR)

        if len(audio) >= _MAX_LEN:
            audio = audio[:_MAX_LEN]
        else:
            audio = np.pad(audio, (0, _MAX_LEN - len(audio)))

        return torch.from_numpy(np.ascontiguousarray(audio)).float().unsqueeze(0)

    def predict(self, audio, sr):
        """Return the fake probability in [0, 1] (higher = more fake)."""
        if not self._loaded:
            self.load_model()

        x = self.preprocess(audio, sr)
        with torch.no_grad():
            out = self.model(x)
        logits = out[1] if isinstance(out, (tuple, list)) else out

        probs = torch.softmax(logits, dim=1)
        score = float(probs[0, 1].item())  # class index 1 = fake (per demo)
        if not np.isfinite(score):
            raise ValueError(f"{self.model_name} produced a non-finite score: {score}")
        return score
