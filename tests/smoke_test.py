"""Smoke test del pipeline completo en modo dry-run + mock (sin GPU ni credenciales).

Verifica la integración: generación (5 variaciones) → registro → decisiones →
agente (mock) → evaluación (diversidad + fidelidad del resumen).

Ejecutar desde la raíz del repo:  python tests/smoke_test.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PIL import Image  # noqa: E402

from src.agent import Explainer  # noqa: E402
from src.evaluation import simple_diversity, summary_faithfulness  # noqa: E402
from src.generation import Generator  # noqa: E402
from src.interface.app import finalize_session, generate_session  # noqa: E402


def main() -> None:
    out_dir = "outputs_test"

    # 1) Imagen sintética de entrada (un degradado, para que las variaciones difieran)
    img = Image.new("RGB", (256, 256))
    px = img.load()
    for y in range(256):
        for x in range(256):
            px[x, y] = (x % 256, (x + y) % 256, y % 256)

    # 2) Generación: exactamente 5 variaciones (dry-run, sin GPU)
    gen = Generator(dry_run=True)
    images, log = generate_session(img, gen, output_dir=out_dir)
    assert len(images) == 5, f"deben ser 5 variaciones, hay {len(images)}"
    assert len(log.variations) == 5, "el log debe tener 5 variaciones"
    print(f"[OK] generación: {len(images)} variaciones")

    # 3) Diversidad (proxy sin deps pesadas)
    div = simple_diversity(images)
    print(f"[OK] diversidad proxy (RMS par a par): {div:.4f}")
    assert div > 0, "las variaciones no deberían ser idénticas"

    # 4) Decisiones del usuario + agente (mock) + guardado
    decisions = ["Aceptar", "Rechazar", "Aceptar", "Rechazar", "Aceptar"]
    summary, log_dict = finalize_session(log, decisions, provider="mock", output_dir=out_dir)
    print("[OK] resumen del agente (mock):")
    print("   " + summary.replace("\n", "\n   "))

    # 5) Coherencia del resumen vs. el log real
    faith = summary_faithfulness(log_dict, summary)
    print(f"[OK] fidelidad del resumen: {faith}")
    assert faith["faithful"], "el resumen debe citar correctamente aceptadas/rechazadas"

    # 6) Validación del contrato del registro
    log.validate()
    assert os.path.exists(os.path.join(out_dir, log.session_id, "decisions.json"))
    print(f"[OK] registro guardado en {out_dir}/{log.session_id}/decisions.json")

    # 7) Agente vía wrapper directo (debe degradar a mock sin credenciales)
    txt = Explainer(provider="gemini").generate_summary(log)
    assert txt, "el agente debe devolver texto (con fallback mock si no hay API key)"
    print("[OK] wrapper del agente degrada con elegancia sin credenciales")

    print("\n✅ SMOKE TEST OK: el pipeline dry-run + mock funciona end-to-end.")


if __name__ == "__main__":
    main()
