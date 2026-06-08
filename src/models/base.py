"""Base model class for deepfake detection."""

from abc import ABC, abstractmethod
import torch


class BaseModel(ABC):
    """Abstract base class for deepfake detection models."""
    
    def __init__(self, device="cuda" if torch.cuda.is_available() else "cpu"):
        self.device = device
        self.model = None
    
    @abstractmethod
    def load_model(self):
        """Load model weights."""
        pass
    
    @abstractmethod
    def preprocess(self, audio, sr):
        """Preprocess audio for model input.
        
        Args:
            audio: Audio waveform
            sr: Sample rate
        
        Returns:
            Model input tensor
        """
        pass
    
    @abstractmethod
    def predict(self, audio, sr):
        """Predict deepfake score.
        
        Args:
            audio: Audio waveform
            sr: Sample rate
        
        Returns:
            Score between 0 and 1 (higher = more likely fake)
        """
        pass
    
    def to(self, device):
        """Move model to device."""
        if self.model is not None:
            self.model = self.model.to(device)
        self.device = device
        return self
    
    def eval(self):
        """Set model to evaluation mode."""
        if self.model is not None:
            self.model.eval()
        return self
