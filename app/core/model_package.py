"""Export / import / list voice models as portable .vcm files (zip archives)."""
from __future__ import annotations

import json
import re
import shutil
import zipfile
from pathlib import Path

from app import config

REQUIRED = "model.pth"
MEMBERS = ("model.pth", "model.index", "meta.json")


def list_models() -> list[dict]:
    models = []
    for d in sorted(config.MODELS_DIR.iterdir()) if config.MODELS_DIR.exists() else []:
        if d.is_dir() and (d / REQUIRED).exists():
            models.append(load_meta(d))
    return models


def load_meta(model_dir: Path) -> dict:
    meta = {"name": model_dir.name}
    mf = model_dir / "meta.json"
    if mf.exists():
        try:
            meta.update(json.loads(mf.read_text(encoding="utf-8")))
        except json.JSONDecodeError:
            pass
    meta["name"] = model_dir.name
    meta["path"] = str(model_dir)
    meta["has_index"] = (model_dir / "model.index").exists()
    return meta


def model_dir(name: str) -> Path:
    return config.MODELS_DIR / name


def export_vcm(name: str, dest: str | Path) -> Path:
    src = model_dir(name)
    if not (src / REQUIRED).exists():
        raise FileNotFoundError(f"Model '{name}' not found")
    dest = Path(dest)
    if dest.suffix.lower() != config.MODEL_EXT:
        dest = dest.with_suffix(config.MODEL_EXT)
    with zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for m in MEMBERS:
            if (src / m).exists():
                zf.write(src / m, arcname=m)
    return dest


def _unique_name(base: str) -> str:
    base = re.sub(r"[^A-Za-z0-9_\-]", "_", base)[:40] or "model"
    name, i = base, 2
    while model_dir(name).exists():
        name, i = f"{base}_{i}", i + 1
    return name


def import_vcm(src: str | Path, overwrite: bool = False) -> str:
    """Install a .vcm file. Returns the installed model name."""
    src = Path(src)
    with zipfile.ZipFile(src) as zf:
        names = set(zf.namelist())
        if REQUIRED not in names:
            raise ValueError("Not a valid voice model file (model.pth missing).")
        meta = {}
        if "meta.json" in names:
            try:
                meta = json.loads(zf.read("meta.json").decode("utf-8"))
            except (json.JSONDecodeError, UnicodeDecodeError):
                meta = {}
        base = str(meta.get("name") or src.stem)
        if overwrite:
            name = re.sub(r"[^A-Za-z0-9_\-]", "_", base)[:40] or "model"
            shutil.rmtree(model_dir(name), ignore_errors=True)
        else:
            name = _unique_name(base)
        out = model_dir(name)
        out.mkdir(parents=True)
        # extract only known members (never trust arbitrary paths inside the archive)
        for m in MEMBERS:
            if m in names:
                (out / m).write_bytes(zf.read(m))
    if meta.get("name") != name:
        meta["name"] = name
        (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return name


def delete_model(name: str):
    shutil.rmtree(model_dir(name), ignore_errors=True)


def rename_model(old: str, new: str) -> str:
    if not re.match(r"^[A-Za-z0-9_\-]{1,48}$", new):
        raise ValueError("Name may only contain letters, numbers, _ and -")
    if model_dir(new).exists():
        raise ValueError(f"A model named '{new}' already exists")
    model_dir(old).rename(model_dir(new))
    mf = model_dir(new) / "meta.json"
    meta = json.loads(mf.read_text(encoding="utf-8")) if mf.exists() else {}
    meta["name"] = new
    mf.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return new
