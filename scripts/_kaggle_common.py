"""Utilidades compartidas por los scripts de automatización de Kaggle."""
from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_env() -> None:
    try:
        from dotenv import load_dotenv

        load_dotenv(ROOT / ".env")
    except Exception:
        pass


def kaggle_user() -> str:
    u = os.environ.get("KAGGLE_USERNAME")
    if not u:
        raise SystemExit(
            "Falta KAGGLE_USERNAME. Configúralo en .env o como variable de entorno "
            "(junto con KAGGLE_KEY)."
        )
    return u


def slug(exp_id: str) -> str:
    return "planifica-" + re.sub(r"[^a-z0-9-]", "-", exp_id.lower())


def kernel_ref(exp_id: str) -> str:
    return f"{kaggle_user()}/{slug(exp_id)}"


def run(cmd: list[str]) -> subprocess.CompletedProcess:
    print("+", " ".join(cmd), flush=True)
    return subprocess.run(cmd, text=True)
