"""Descarga las salidas de un experimento de Kaggle a experiments/results/<exp_id>/.

Uso:  python scripts/kaggle_fetch.py exp_001
"""
from __future__ import annotations

import sys

from _kaggle_common import ROOT, kernel_ref, load_env, run

if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("uso: python scripts/kaggle_fetch.py <exp_id>")
    load_env()
    exp = sys.argv[1]
    out = ROOT / "experiments" / "results" / exp
    out.mkdir(parents=True, exist_ok=True)
    run(["kaggle", "kernels", "output", kernel_ref(exp), "-p", str(out)])
    print(f"\nResultados en {out}\nAnaliza con: python scripts/analyze_results.py")
