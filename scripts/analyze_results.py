"""Compara los resultados de todos los experimentos y recomienda la mejor config.

Lee experiments/results/*/results.json y arma una tabla (diversidad vs. identidad).
Criterio de recomendación: **máxima diversidad** manteniendo **identidad >= umbral**.

Uso:  python scripts/analyze_results.py
"""
from __future__ import annotations

import json

from _kaggle_common import ROOT

IDENTITY_THRESHOLD = 0.60  # CLIP-I mínimo para considerar que se preserva la identidad


def load_all() -> list[dict]:
    rows = []
    for rj in sorted((ROOT / "experiments" / "results").glob("*/results.json")):
        data = json.loads(rj.read_text(encoding="utf-8"))
        exp = data.get("experiment_id", rj.parent.name)
        for vs in data.get("variant_sets", []):
            agg = vs.get("aggregate", {})
            rows.append({
                "exp": exp,
                "variant_set": vs.get("name", "?"),
                "diversity": agg.get("mean_diversity_lpips"),
                "identity": agg.get("mean_identity_clip_i"),
            })
    return rows


def main() -> None:
    rows = load_all()
    if not rows:
        print("Aún no hay resultados. Envía y trae un experimento primero "
              "(scripts/kaggle_submit.py → kaggle_fetch.py).")
        return

    print(f"{'exp':12} {'variant_set':16} {'diversidad':>11} {'identidad':>10}")
    print("-" * 52)
    for r in rows:
        print(f"{r['exp']:12} {r['variant_set']:16} "
              f"{str(r['diversity']):>11} {str(r['identity']):>10}")

    scored = [r for r in rows if r["diversity"] is not None]
    if not scored:
        print("\nSin métricas numéricas para recomendar.")
        return
    ok = [r for r in scored if (r["identity"] or 0) >= IDENTITY_THRESHOLD]
    pool = ok or scored
    best = max(pool, key=lambda r: r["diversity"])
    note = "" if ok else "  (ninguna supera el umbral de identidad; se elige por diversidad)"
    print(f"\nRecomendado (máx diversidad con identidad>={IDENTITY_THRESHOLD}): "
          f"{best['exp']} / {best['variant_set']} "
          f"(div={best['diversity']}, id={best['identity']}){note}")


if __name__ == "__main__":
    main()
