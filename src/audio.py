"""Audio processing utilities."""

import soundfile as sf
import numpy as np
import librosa


def load_audio(file_path, target_sr=16000, target_len_s=4.0):
    """Load and resample audio to target format.
    
    Args:
        file_path: Path to audio file
        target_sr: Target sample rate (default 16000 Hz)
        target_len_s: Target duration in seconds (default 4.0 s)
    
    Returns:
        Tuple of (audio_waveform, sample_rate)
    """
    audio, sr = sf.read(file_path, dtype="float32")
    
    # Resample if needed
    if sr != target_sr:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=target_sr)
        sr = target_sr
    
    # Pad or truncate to target length
    target_samples = int(target_len_s * target_sr)
    if len(audio) < target_samples:
        audio = np.pad(audio, (0, target_samples - len(audio)), mode='constant')
    else:
        audio = audio[:target_samples]
    
    return audio, sr


def normalize_audio(audio):
    """Normalize audio to [-1, 1] range."""
    max_val = np.max(np.abs(audio))
    if max_val > 0:
        audio = audio / max_val
    return audio
