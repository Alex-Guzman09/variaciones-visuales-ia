"""Interfaz Gradio: interacción humano-IA.

Flujo: subir imagen → generar 5 variaciones → aceptar/rechazar → resumen del agente.

La lógica está separada de la UI (`generate_session`, `finalize_session`) para poder
probarla sin Gradio ni GPU (modo dry-run). Ejecutar la app:  `python -m src.interface.app`
"""
from __future__ import annotations

import os
import uuid
from pathlib import Path

from ..agent import Explainer
from ..agent.explainer import _estilo
from ..evaluation import simple_diversity
from ..generation import Generator
from ..logging import DecisionLog, Variation

OUTPUT_DIR = Path(os.environ.get("OUTPUT_DIR", "outputs"))


def _default_dry_run() -> bool:
    """Usa dry-run salvo que haya GPU disponible."""
    try:
        import torch

        return not torch.cuda.is_available()
    except Exception:
        return True


def _norm_decision(d: str) -> str:
    d = (d or "").strip().lower()
    return "accepted" if d in ("aceptar", "accepted", "acepto", "sí", "si") else "rejected"


# --------------------------------------------------------------- lógica core
def generate_session(image, generator: Generator | None = None, output_dir: Path = OUTPUT_DIR):
    """Genera 5 variaciones, las guarda y devuelve (lista_imagenes, DecisionLog)."""
    generator = generator or Generator(dry_run=_default_dry_run())
    sess = str(uuid.uuid4())[:8]
    out = Path(output_dir) / sess
    out.mkdir(parents=True, exist_ok=True)

    pairs = generator.generate_variations(image, n=5)
    variations, images = [], []
    for i, (img, params) in enumerate(pairs, start=1):
        path = out / f"var_{i}.png"
        img.save(path)
        variations.append(Variation(id=i, params=params, image_path=str(path)))
        images.append(img)

    if hasattr(image, "save"):
        try:
            image.save(out / "input.png")
        except Exception:
            pass

    log = DecisionLog(input_image=str(out / "input.png"), variations=variations, session_id=sess)
    return images, log


def finalize_session(log: DecisionLog, decisions: list[str], reasons: list[str] | None = None,
                     provider: str | None = None, output_dir: Path = OUTPUT_DIR):
    """Aplica decisiones y motivos, valida, genera el resumen y guarda.

    `reasons` es opcional y paralelo a `decisions` (uno por variación, puede ir vacío).
    Devuelve (resumen, log_dict).
    """
    reasons = reasons or [""] * len(log.variations)
    for v, d, r in zip(log.variations, decisions, reasons):
        log.set_decision(v.id, _norm_decision(d))
        v.reason = (r or "").strip()
    log.validate()
    log.summary = Explainer(provider=provider).generate_summary(log)
    out = Path(output_dir) / log.session_id
    out.mkdir(parents=True, exist_ok=True)
    log.save(out / "decisions.json")
    return log.summary, log.to_dict()


# --------------------------------------------------------------------- UI
def build_demo():
    import gradio as gr

    generator = Generator(dry_run=_default_dry_run())

    with gr.Blocks(title="Variaciones Visuales con Feedback Humano") as demo:
        gr.Markdown(
            "# Sistema Generativo Interactivo\n"
            "Sube un rostro, genera 5 variaciones, acepta o rechaza cada una "
            "(y opcionalmente escribe por qué), y obtén un resumen del agente.\n\n"
            "_Uso responsable: solo imágenes propias o con consentimiento (ver ética)._"
        )
        log_state = gr.State()

        with gr.Row():
            inp = gr.Image(type="pil", label="Imagen de entrada")
            gallery = gr.Gallery(label="5 variaciones", columns=5, height=220)

        gen_btn = gr.Button("Generar 5 variaciones", variant="primary")
        div_box = gr.Textbox(label="Diversidad (proxy RMS, ↑ = más diversas)", interactive=False)

        radios, reasons = [], []
        for i in range(5):
            with gr.Row():
                radios.append(
                    gr.Radio(["Aceptar", "Rechazar"], value="Rechazar",
                             label=f"Variación {i + 1}", scale=1)
                )
                reasons.append(
                    gr.Textbox(label="Motivo (opcional)",
                               placeholder="¿Por qué la aceptas o rechazas? (opcional)", scale=2)
                )
        fin_btn = gr.Button("Finalizar y explicar", variant="primary")
        summary = gr.Textbox(label="Resumen del agente", lines=6)
        json_out = gr.JSON(label="Registro estructurado de decisiones")

        def _on_generate(image):
            if image is None:
                raise gr.Error("Sube una imagen primero.")
            images, log = generate_session(image, generator)
            div = round(simple_diversity(images), 4)
            captioned = [
                (im, f"Variación {v.id}: {_estilo(v.params)}")
                for im, v in zip(images, log.variations)
            ]
            return captioned, log, f"{div}"

        gen_btn.click(_on_generate, inputs=inp, outputs=[gallery, log_state, div_box])

        def _on_finalize(log, *vals):
            if log is None:
                raise gr.Error("Genera las variaciones primero.")
            decisions, motivos = list(vals[:5]), list(vals[5:10])
            summ, d = finalize_session(log, decisions, motivos)
            return summ, d

        fin_btn.click(_on_finalize, inputs=[log_state, *radios, *reasons],
                      outputs=[summary, json_out])

    return demo


def main():
    from ..utils.config import load_env

    load_env()
    demo = build_demo()
    demo.launch(share=bool(os.environ.get("GRADIO_SHARE")))


if __name__ == "__main__":
    main()
