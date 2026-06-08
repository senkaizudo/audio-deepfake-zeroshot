"""DF-Arena model for deepfake detection.

Wraps the Hugging Face model ``Speech-Arena-2025/DF_Arena_1B_V_1`` which ships a
custom ``antispoofing`` pipeline (loaded via ``trust_remote_code``). The model
outputs per-class probabilities for ``{spoof, bonafide}``; we return the
``spoof`` probability so that a higher score means "more likely fake".
"""

import numpy as np

from .base import BaseModel


class DFArenaModel(BaseModel):
    """DF-Arena deepfake detection model."""

    def __init__(self, device="cuda", hf_id="Speech-Arena-2025/DF_Arena_1B_V_1",
                 trust_remote_code=True, target_sr=16000):
        super().__init__(device)
        self.model_name = "DF-Arena"
        self.hf_id = hf_id
        self.trust_remote_code = trust_remote_code
        self.target_sr = target_sr
        self.pipe = None
        self._loaded = False

    def load_model(self):
        """Load the DF-Arena Hugging Face pipeline and set it to eval mode."""
        if self._loaded:
            return

        print(f"Loading {self.model_name} from '{self.hf_id}'...")
        try:
            from transformers import pipeline
        except ImportError as e:
            raise RuntimeError(
                "Could not import transformers.pipeline for DF-Arena. Ensure "
                "transformers is installed and its dependencies are consistent "
                "(a broken/mismatched torchvision install is a common cause; "
                "either align it to the torch build or uninstall it, since it is "
                f"unused for audio). Original error: {type(e).__name__}: {e}"
            ) from e

        try:
            self.pipe = pipeline(
                "antispoofing",
                model=self.hf_id,
                trust_remote_code=self.trust_remote_code,
                device=self.device,
            )
        except Exception as e:
            raise RuntimeError(
                f"Failed to load {self.model_name} from '{self.hf_id}' on "
                f"device '{self.device}'. Check network/HF access and that the "
                f"custom pipeline loads with trust_remote_code=True. "
                f"Original error: {type(e).__name__}: {e}"
            ) from e

        # Expose the underlying nn.Module so BaseModel.eval()/.to() work.
        self.model = self.pipe.model
        self.model.eval()
        self._loaded = True

    def preprocess(self, audio, sr):
        """Return a mono float32 waveform resampled to the model sample rate.

        The DF-Arena feature extractor handles padding/truncation internally, so
        here we only normalise channels, dtype, and sample rate.
        """
        audio = np.asarray(audio, dtype=np.float32)
        if audio.ndim > 1:
            audio = audio.mean(axis=1)  # downmix to mono

        if sr != self.target_sr:
            import librosa
            audio = librosa.resample(audio, orig_sr=sr, target_sr=self.target_sr)

        return np.ascontiguousarray(audio, dtype=np.float32)

    def predict(self, audio, sr):
        """Return the spoof/fake probability in [0, 1] (higher = more fake)."""
        if not self._loaded:
            self.load_model()

        audio = self.preprocess(audio, sr)
        result = self.pipe(audio)

        all_scores = result.get("all_scores", {})
        if "spoof" not in all_scores:
            raise RuntimeError(
                f"{self.model_name} returned no 'spoof' score; got: {result}"
            )

        score = float(all_scores["spoof"])
        if not np.isfinite(score):
            raise ValueError(f"{self.model_name} produced a non-finite score: {score}")
        return score
