"""Nes2Net model for deepfake detection.

Wraps the upstream ``WavLM_Nes2Net_X`` architecture (cloned under
``models/nes2net/``) together with the released checkpoint
``checkpoints/nes2net/WavLM_Nes2Net_X.pt``.

The upstream model emits a single unbounded anti-spoofing score where, per the
upstream README, *higher means more likely real/bonafide* (e.g. >0.8 ≈ real,
<0 ≈ fake). This project's convention is the opposite: a higher score means
"more likely fake". We therefore map the raw score with ``sigmoid(-raw)`` which
is monotonic (rank-preserving for EER/AUC) and bounded to [0, 1].
"""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from .base import BaseModel

# Defaults matching the released ``WavLM_Nes2Net_X`` checkpoint (see
# models/nes2net/easy_inference_demo.py argparse defaults).
_DEFAULT_CODE_DIR = "models/nes2net"
_DEFAULT_CHECKPOINT = "checkpoints/nes2net/WavLM_Nes2Net_X.pt"
_MODEL_ARGS = dict(agg="SEA", dilation=1, pool_func="mean",
                   SE_ratio=[1], Nes_ratio=[8, 8])
_TARGET_SR = 16000
_TARGET_LEN = 64000  # 4 s @ 16 kHz


def _patch_torchaudio_compat():
    """Shim APIs removed in newer torchaudio so legacy s3prl imports succeed.

    ``from s3prl import hub`` eagerly imports every upstream, some of which call
    ``torchaudio.set_audio_backend`` (removed in torchaudio >= 2.1). We restore
    these as no-ops; the WavLM upstream we actually use does not need them.
    """
    try:
        import torchaudio
    except ImportError:
        return
    if not hasattr(torchaudio, "set_audio_backend"):
        torchaudio.set_audio_backend = lambda *a, **k: None
    if not hasattr(torchaudio, "get_audio_backend"):
        torchaudio.get_audio_backend = lambda *a, **k: None
    if not hasattr(torchaudio, "list_audio_backends"):
        torchaudio.list_audio_backends = lambda *a, **k: []


def _install_s3prl_hub_shim():
    """Provide a minimal ``s3prl.hub`` exposing only ``wavlm_large``.

    The upstream architecture does ``from s3prl import hub``. In s3prl 0.4.x that
    eagerly imports every upstream, several of which break on newer torchaudio
    (missing ``sox_effects`` / ``set_audio_backend``). We only need the WavLM
    encoder, so we import it directly and register a stand-in ``s3prl.hub`` in
    ``sys.modules`` to avoid the broken eager imports.
    """
    import sys
    import types

    if "s3prl.hub" in sys.modules:
        return
    from s3prl.upstream.wavlm.hubconf import wavlm_large
    hub = types.ModuleType("s3prl.hub")
    hub.wavlm_large = wavlm_large
    sys.modules["s3prl.hub"] = hub


def _tile_pad(x, max_len):
    """Pad by tiling (repeat) to ``max_len`` or truncate, matching upstream."""
    x_len = x.shape[0]
    if x_len >= max_len:
        return x[:max_len]
    num_repeats = int(max_len / x_len) + 1
    return np.tile(x, num_repeats)[:max_len]


class Nes2NetModel(BaseModel):
    """Nes2Net deepfake detection model using a WavLM encoder."""

    def __init__(self, checkpoint_path=None, code_dir=None, device="cuda"):
        super().__init__(device)
        self.model_name = "Nes2Net"
        self.checkpoint_path = checkpoint_path or _DEFAULT_CHECKPOINT
        self.code_dir = code_dir or _DEFAULT_CODE_DIR
        self.model = None
        self._loaded = False

    def _load_architecture(self):
        """Import ``WavLM_Nes2Net_noRes_w_allT`` from the upstream code dir."""
        code_file = Path(self.code_dir) / "models" / "WavLM_Nes2Net_X.py"
        if not code_file.exists():
            raise RuntimeError(
                f"{self.model_name} source not found at '{code_file}'. Clone the "
                f"upstream repo into '{self.code_dir}'."
            )
        _patch_torchaudio_compat()
        try:
            _install_s3prl_hub_shim()
        except ImportError as e:
            raise RuntimeError(
                f"Failed to import the {self.model_name} WavLM encoder from "
                f"'s3prl'. Install it with `pip install s3prl`. "
                f"Original error: {type(e).__name__}: {e}"
            ) from e
        try:
            spec = importlib.util.spec_from_file_location(
                "nes2net_wavlm_nes2net_x", str(code_file))
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
        except ImportError as e:
            raise RuntimeError(
                f"Failed to import the {self.model_name} architecture. It depends "
                f"on 's3prl' for the WavLM encoder; install it with "
                f"`pip install s3prl`. Original error: {type(e).__name__}: {e}"
            ) from e
        return module.WavLM_Nes2Net_noRes_w_allT

    def _load_state_dict(self, model):
        """Robustly match checkpoint keys to the model and report mismatches."""
        ckpt_path = Path(self.checkpoint_path)
        if not ckpt_path.exists():
            raise RuntimeError(
                f"{self.model_name} checkpoint not found at '{ckpt_path}'."
            )

        ckpt = torch.load(str(ckpt_path), map_location=self.device)
        # Unwrap common container formats.
        if isinstance(ckpt, dict):
            for key in ("state_dict", "model_state_dict", "model"):
                if key in ckpt and isinstance(ckpt[key], dict):
                    ckpt = ckpt[key]
                    break
        # Strip a DataParallel "module." prefix if present.
        if all(k.startswith("module.") for k in ckpt):
            ckpt = {k[len("module."):]: v for k, v in ckpt.items()}

        model_keys = set(model.state_dict().keys())
        matched = {k: v for k, v in ckpt.items() if k in model_keys}
        missing = model_keys - set(matched)
        unexpected = set(ckpt) - model_keys

        if not matched:
            raise RuntimeError(
                f"No checkpoint keys matched the {self.model_name} architecture "
                f"(checkpoint has {len(ckpt)} keys, model has {len(model_keys)}). "
                f"The checkpoint may not match WavLM_Nes2Net_X."
            )

        result = model.load_state_dict(matched, strict=False)
        if missing:
            print(f"  {self.model_name}: {len(missing)} model params not in "
                  f"checkpoint (e.g. {sorted(missing)[:3]})")
        if unexpected:
            print(f"  {self.model_name}: {len(unexpected)} checkpoint keys unused "
                  f"(e.g. {sorted(unexpected)[:3]})")
        # `result.missing_keys` should be empty given we filtered, but surface any.
        if getattr(result, "missing_keys", None):
            print(f"  {self.model_name}: load_state_dict missing "
                  f"{len(result.missing_keys)} keys")

    def load_model(self):
        """Build the architecture, load the checkpoint, set eval mode."""
        if self._loaded:
            return

        print(f"Loading {self.model_name}...")
        Model = self._load_architecture()
        args = SimpleNamespace(**_MODEL_ARGS)

        try:
            self.model = Model(args, self.device)
        except Exception as e:
            raise RuntimeError(
                f"Failed to instantiate {self.model_name} (this downloads the "
                f"WavLM-Large encoder via s3prl on first run). "
                f"Original error: {type(e).__name__}: {e}"
            ) from e

        self._load_state_dict(self.model)
        self.model = self.model.to(self.device)
        self.model.eval()
        self._loaded = True

    def preprocess(self, audio, sr):
        """Return a (1, T) waveform tensor: mono, 16 kHz, padded to 4 s."""
        audio = np.asarray(audio, dtype=np.float32)
        if audio.ndim > 1:
            audio = audio.mean(axis=1)  # downmix to mono

        if sr != _TARGET_SR:
            import librosa
            audio = librosa.resample(audio, orig_sr=sr, target_sr=_TARGET_SR)

        audio = _tile_pad(audio, _TARGET_LEN)
        tensor = torch.from_numpy(np.ascontiguousarray(audio)).float()
        return tensor.unsqueeze(0).to(self.device)  # add batch dimension

    def predict(self, audio, sr):
        """Return the spoof/fake probability in [0, 1] (higher = more fake)."""
        return self.predict_batch([audio], [sr])[0]

    def predict_batch(self, audio_batch, sr_batch):
        """Return spoof/fake probabilities for a batch of waveforms."""
        if not self._loaded:
            self.load_model()

        input_tensor = torch.cat([
            self.preprocess(audio, sr)
            for audio, sr in zip(audio_batch, sr_batch)
        ], dim=0)

        with torch.no_grad():
            raw = self.model(input_tensor).reshape(-1).detach().cpu().numpy()

        # Upstream: higher raw => more real. Flip so higher => more fake.
        scores = 1.0 / (1.0 + np.exp(raw))  # sigmoid(-raw)
        if not np.all(np.isfinite(scores)):
            raise ValueError(f"{self.model_name} produced non-finite scores: {scores}")
        return [float(score) for score in scores]
