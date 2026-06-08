#!/usr/bin/env python3
"""Create a clean zip package for sharing or server deployment."""

import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

DEFAULT_EXCLUDES = {
    ".git", ".env", ".venv", ".venv_audio", "venv", "env",
    "__pycache__", ".ipynb_checkpoints", ".pytest_cache", ".mypy_cache",
    ".ruff_cache", ".cache", "logs", ".idea", ".vscode",
}
ALWAYS_EXCLUDE_SUFFIXES = {".pyc", ".pyo", ".deb", ".log"}
DATA_PREFIXES = ("data/raw", "data/processed")
CHECKPOINT_PREFIXES = ("checkpoints",)
MODEL_REPO_PREFIXES = ("models/nes2net", "models/wavesp")
RESULT_PREFIXES = ("results",)


def should_include(rel: Path, args) -> bool:
    parts = set(rel.parts)
    rel_posix = rel.as_posix()

    if parts & DEFAULT_EXCLUDES:
        return False
    if rel.name == ".env" or rel.name.startswith(".env."):
        return rel.name == ".env.example"
    if rel.suffix in ALWAYS_EXCLUDE_SUFFIXES:
        return False
    if any(rel_posix == prefix or rel_posix.startswith(prefix + "/") for prefix in DATA_PREFIXES):
        return args.include_data
    if any(rel_posix == prefix or rel_posix.startswith(prefix + "/") for prefix in CHECKPOINT_PREFIXES):
        return args.include_checkpoints
    if any(rel_posix == prefix or rel_posix.startswith(prefix + "/") for prefix in MODEL_REPO_PREFIXES):
        return args.include_model_repos
    if any(rel_posix == prefix or rel_posix.startswith(prefix + "/") for prefix in RESULT_PREFIXES):
        return args.include_results
    if rel.suffix in {".pt", ".pth", ".ckpt", ".safetensors"}:
        return args.include_checkpoints
    if rel.suffix in {".wav", ".flac", ".mp3"}:
        return args.include_data
    return True


def build_zip(root: Path, output: Path, args):
    output.parent.mkdir(parents=True, exist_ok=True)
    output_abs = output.resolve()
    count = 0
    total_bytes = 0

    with ZipFile(output, "w", ZIP_DEFLATED) as zf:
        for path in sorted(root.rglob("*")):
            if path.is_dir():
                continue
            if path.resolve() == output_abs:
                continue
            rel = path.relative_to(root)
            if not should_include(rel, args):
                continue
            zf.write(path, rel.as_posix())
            count += 1
            total_bytes += path.stat().st_size

    return count, total_bytes


def main():
    parser = argparse.ArgumentParser(description="Package this project as a clean zip file")
    parser.add_argument("--output", default="dist/audio_deepfake_zeroshot_source.zip")
    parser.add_argument("--include-results", action="store_true", help="Include lightweight results/ outputs")
    parser.add_argument("--include-data", action="store_true", help="Include data/raw and data/processed audio payloads")
    parser.add_argument("--include-checkpoints", action="store_true", help="Include model checkpoints")
    parser.add_argument("--include-model-repos", action="store_true", help="Include cloned upstream model repos")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    output = Path(args.output)
    if not output.is_absolute():
        output = root / output

    count, total_bytes = build_zip(root, output, args)
    print(f"Wrote {output}")
    print(f"Included {count} files ({total_bytes / (1024 * 1024):.2f} MiB before compression)")
    print("Excluded secrets, venvs, caches, logs, and .git by default.")


if __name__ == "__main__":
    main()
