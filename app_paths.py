"""Shared path helpers for both source execution and PyInstaller .exe builds."""

from pathlib import Path
import sys


def get_resource_roots() -> list[Path]:
    """Return candidate directories where bundled Models/ and assets may live."""
    roots: list[Path] = []
    if getattr(sys, "frozen", False):
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            roots.append(Path(meipass))
        exe_dir = Path(sys.executable).resolve().parent
        roots.append(exe_dir)
        roots.append(exe_dir.parent)
    else:
        here = Path(__file__).resolve().parent
        roots.append(here)
    return roots


def get_default_workspace_dir() -> Path:
    """Return the writable project/output base directory."""
    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        # If running from <project>\dist\App.exe, prefer <project> when Dataset/Models live there.
        if exe_dir.name.lower() == "dist" and (exe_dir.parent / "Dataset").exists():
            return exe_dir.parent
        if (exe_dir.parent.parent / "Dataset").exists():
            return exe_dir.parent.parent
        return exe_dir
    return Path(__file__).resolve().parent


def resolve_model_path(filename: str) -> Path:
    """Locate a model file inside Models/ across source and frozen bundles."""
    for root in get_resource_roots():
        candidate = root / "Models" / filename
        if candidate.exists():
            return candidate
    # Fallback to default workspace Models directory
    return get_default_workspace_dir() / "Models" / filename


def get_default_dataset_dir() -> Path:
    """Return the Dataset output directory, creating it if needed."""
    d = get_default_workspace_dir() / "Dataset"
    d.mkdir(parents=True, exist_ok=True)
    return d
