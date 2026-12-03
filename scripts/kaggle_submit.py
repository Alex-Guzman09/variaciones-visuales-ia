"""Inyecta la config de un experimento y lo envía a Kaggle (GPU T4 por defecto).

Uso:  python scripts/kaggle_submit.py exp_001
"""
from __future__ import annotations

import json
import sys

import yaml

from _kaggle_common import ROOT, kaggle_user, kernel_ref, load_env, run, slug


def build_and_push(exp_id: str) -> None:
    load_env()
    kaggle_user()  # valida credenciales temprano

    cfg_path = ROOT / "experiments" / "configs" / f"{exp_id}.yaml"
    if not cfg_path.exists():
        raise SystemExit(f"No existe la config: {cfg_path}")
    config = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    config.setdefault("experiment_id", exp_id)

    # Inyecta CONFIG en una copia del script (los kernels 'script' suben 1 archivo).
    template = (ROOT / "kaggle" / "run_experiment.py").read_text(encoding="utf-8")
    marker = "CONFIG = {}  # <CONFIG_INJECTED_BY_SUBMIT>"
    if marker not in template:
        raise SystemExit("No se encontró el marcador de inyección en run_experiment.py")
    # repr() genera literales Python válidos (True/False/None), a diferencia de json.dumps
    # que produciría true/false/null y rompería el script inyectado.
    injected = template.replace(marker, "CONFIG = " + repr(config))

    build = ROOT / "kaggle" / "build"
    build.mkdir(parents=True, exist_ok=True)
    (build / "run_experiment.py").write_text(injected, encoding="utf-8")

    meta = json.loads((ROOT / "kaggle" / "kernel-metadata.json").read_text(encoding="utf-8"))
    meta["id"] = kernel_ref(exp_id)
    meta["title"] = slug(exp_id)
    ds = (config.get("dataset") or {}).get("kaggle_source")
    if ds:
        meta["dataset_sources"] = [ds]
    # GPU: NvidiaTeslaT4 por defecto (P100 falla con el torch de la imagen nueva de Kaggle)
    meta["machine_shape"] = config.get("accelerator", "NvidiaTeslaT4")
    (build / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(f"Enviando {kernel_ref(exp_id)} a Kaggle ...")
    run(["kaggle", "kernels", "push", "-p", str(build)])
    print(f"\nMonitorea con:  python scripts/kaggle_status.py {exp_id}")
    print(f"Trae resultados: python scripts/kaggle_fetch.py {exp_id}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("uso: python scripts/kaggle_submit.py <exp_id>  (p.ej. exp_001)")
    build_and_push(sys.argv[1])
