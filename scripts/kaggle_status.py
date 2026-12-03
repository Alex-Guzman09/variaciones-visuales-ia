"""Muestra el estado de un experimento en Kaggle.

Uso:  python scripts/kaggle_status.py exp_001
"""
from __future__ import annotations

import sys

from _kaggle_common import kernel_ref, load_env, run

if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("uso: python scripts/kaggle_status.py <exp_id>")
    load_env()
    run(["kaggle", "kernels", "status", kernel_ref(sys.argv[1])])
