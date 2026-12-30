"""Shared project paths independent of the current working directory."""

from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_DIR / "models"
