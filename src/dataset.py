"""Dataset registry and management."""

import yaml
from pathlib import Path
from dataclasses import dataclass
from typing import List, Dict, Optional
import pandas as pd
from configs.constants import get_hf_token


@dataclass
class DatasetConfig:
    """Dataset configuration."""
    name: str
    type: str  # "hf", "local", "manifest"
    display_name: str
    hf_repo: Optional[str] = None
    hf_split: Optional[str] = None
    label_map: Optional[Dict] = None
    local_dir: Optional[str] = None
    manifest_path: Optional[str] = None
    target_sr: int = 16000
    target_len_s: float = 4.0


class DatasetRegistry:
    """Registry for all available datasets."""
    
    def __init__(self, config_dir="configs/datasets"):
        self.config_dir = Path(config_dir)
        self._cache = {}
        self._load_configs()
    
    def _load_configs(self):
        """Load all YAML configs from datasets directory."""
        if not self.config_dir.exists():
            return
        
        for yaml_file in self.config_dir.glob("*.yaml"):
            if yaml_file.name == "template.yaml":
                continue
            try:
                with open(yaml_file) as f:
                    cfg_dict = yaml.safe_load(f)
                cfg = DatasetConfig(**cfg_dict)
                self._cache[cfg.name] = cfg
            except Exception as e:
                print(f"Warning: Failed to load {yaml_file}: {e}")
    
    def list(self) -> List[str]:
        """List all registered dataset names."""
        return sorted(self._cache.keys())
    
    def info(self, name: str) -> DatasetConfig:
        """Get dataset config by name."""
        if name not in self._cache:
            raise ValueError(f"Unknown dataset: {name}")
        return self._cache[name]
    
    def load(self, name: str, data_root="data", force=False) -> List[Dict]:
        """Load dataset manifest.
        
        Args:
            name: Dataset name
            data_root: Root directory for data
            force: Force re-download if applicable
        
        Returns:
            List of dicts with 'file_path' and 'label' keys
        """
        cfg = self.info(name)
        manifest_dir = Path(data_root) / "manifests"
        manifest_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = manifest_dir / f"{name}.csv"
        
        # If manifest exists, load it
        if manifest_path.exists() and not force:
            df = pd.read_csv(manifest_path)
            return df.to_dict('records')
        
        # Load from config type
        if cfg.type == "hf":
            return self._load_hf(cfg, manifest_path)
        elif cfg.type == "local":
            return self._load_local(cfg, manifest_path)
        elif cfg.type == "manifest":
            return self._load_manifest(cfg)
        else:
            raise ValueError(f"Unknown dataset type: {cfg.type}")
    
    def _load_hf(self, cfg: DatasetConfig, manifest_path: Path) -> List[Dict]:
        """Load from HuggingFace."""
        try:
            from datasets import load_dataset
            
            ds = load_dataset(cfg.hf_repo, split=cfg.hf_split or "train", token=get_hf_token())
            rows = []
            
            for sample in ds:
                file_path = None
                audio = sample.get("audio")
                if isinstance(audio, dict):
                    file_path = audio.get("path")
                if not file_path:
                    for key in ("file_path", "filepath", "path", "audio_path"):
                        if sample.get(key):
                            file_path = sample[key]
                            break

                if file_path and cfg.local_dir and not Path(str(file_path)).is_absolute():
                    file_path = str(Path(cfg.local_dir) / str(file_path))

                label_key = cfg.label_map.get("label_key", "label") if cfg.label_map else "label"
                label = sample.get(label_key)

                if file_path and label is not None:
                    rows.append({"file_path": file_path, "label": str(label)})

            if not rows:
                available = sorted(ds.column_names) if hasattr(ds, "column_names") else []
                raise ValueError(
                    f"Loaded {len(ds)} HF rows from {cfg.hf_repo}, but could not build a manifest. "
                    f"Available columns: {available}. Expected an audio/path column and a label column."
                )

            df = pd.DataFrame(rows)
            df.to_csv(manifest_path, index=False)
            return rows
        except Exception as e:
            print(f"Error loading HF dataset: {e}")
            return []
    
    def _load_local(self, cfg: DatasetConfig, manifest_path: Path) -> List[Dict]:
        """Load from local directory."""
        if cfg.manifest_path:
            return self._load_manifest(cfg)
        
        local_path = Path(cfg.local_dir)
        rows = []
        
        # Scan for audio files
        for audio_file in local_path.rglob("*"):
            if audio_file.suffix in [".wav", ".mp3", ".flac"]:
                # Try to infer label from directory or filename
                label = audio_file.parent.name
                rows.append({"file_path": str(audio_file), "label": label})
        
        df = pd.DataFrame(rows)
        df.to_csv(manifest_path, index=False)
        return rows
    
    def _load_manifest(self, cfg: DatasetConfig) -> List[Dict]:
        """Load from existing manifest file."""
        df = pd.read_csv(cfg.manifest_path)
        return df.to_dict('records')
