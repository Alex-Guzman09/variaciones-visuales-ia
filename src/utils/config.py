"""Configuración central: variables de entorno y selección de dispositivo GPU-safe."""
from __future__ import annotations

import os


def load_env(dotenv_path: str | None = None) -> None:
    """Carga variables desde `.env` si python-dotenv está disponible (no falla si no)."""
    try:
        from dotenv import load_dotenv

        load_dotenv(dotenv_path)
    except Exception:
        pass


def get_env(key: str, default: str | None = None) -> str | None:
    return os.environ.get(key, default)


def device_settings() -> dict:
    """Dispositivo y ajustes GPU-safe.

    - float16 en GPU (nunca bfloat16), float32 en CPU.
    - slicing=True en GPU: usar attention/vae slicing en lugar de
      xformers/flash-attention, que evitamos por portabilidad entre GPUs.

    No falla si torch no está instalado (devuelve configuración de CPU).
    """
    try:
        import torch
    except Exception:
        return {"device": "cpu", "dtype": None, "slicing": False, "gpu_name": None}

    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        return {
            "device": "cuda",
            "dtype": torch.float16,
            "slicing": True,
            "gpu_name": name,
        }
    return {"device": "cpu", "dtype": torch.float32, "slicing": False, "gpu_name": None}
