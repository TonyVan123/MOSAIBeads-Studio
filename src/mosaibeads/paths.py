"""Locate resources in a source checkout or a PyInstaller bundle."""

import sys
from pathlib import Path


def get_project_root() -> Path:
    """Return the root that contains the application's bundled resources."""
    bundle_root = getattr(sys, "_MEIPASS", None)
    if bundle_root is not None:
        return Path(bundle_root)
    return Path(__file__).resolve().parents[2]


def get_data_dir() -> Path:
    return get_project_root() / "data"


def get_palettes_dir() -> Path:
    return get_data_dir() / "palettes"


def get_models_dir() -> Path:
    return get_data_dir() / "models"


def get_frontend_dist_dir() -> Path:
    return get_project_root() / "frontend" / "dist"


def get_samples_dir() -> Path:
    return get_project_root() / "assets" / "samples"


def get_parser_samples_dir() -> Path:
    return get_project_root() / "assets" / "parser"
