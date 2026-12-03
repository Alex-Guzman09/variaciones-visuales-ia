"""Agente de explicación: resume el log de decisiones con un LLM.

Diseño agnóstico de proveedor (Gemini principal, Groq de respaldo) + modo `mock`
determinista para pruebas sin credenciales. Ante cualquier error de proveedor,
degrada con elegancia al resumen mock (el sistema nunca se rompe).

Privacidad: solo se envían metadatos de decisiones (ids, params, accepted/rejected),
NUNCA imágenes ni datos personales.
"""
from __future__ import annotations

import os

SYSTEM_INSTRUCTION = (
    "Eres un asistente que resume las decisiones de una persona sobre cinco variaciones "
    "de una imagen. Reglas estrictas:\n"
    "- Usa ÚNICAMENTE los datos que se te dan (número, estilo, decisión y motivo de cada "
    "variación). No agregues nada que no esté ahí.\n"
    "- No inventes motivos. Si una variación no tiene motivo, no le atribuyas ninguno; "
    "puedes decir que la persona no indicó motivo.\n"
    "- No describas el contenido de las imágenes: no las ves.\n"
    "- Indica de forma explícita qué variaciones fueron ACEPTADAS y cuáles RECHAZADAS, "
    "por número.\n"
    "- Escribe en español, claro y breve."
)

# Etiquetas de estilo legibles (mismas que los presets del generador).
ESTILO_ES = {
    "foto": "foto natural", "cine": "tono cine", "byn": "blanco y negro",
    "acuarela": "acuarela", "sunset": "atardecer",
}


def _estilo(params: dict) -> str:
    return ESTILO_ES.get(params.get("preset"), params.get("prompt") or "variación")


def _build_user_prompt(log_dict: dict) -> str:
    es = {"accepted": "aceptada", "rejected": "rechazada", "pending": "sin decidir"}
    lines = ["Datos de las 5 variaciones (úsalos tal cual, no agregues nada):"]
    for v in log_dict.get("variations", []):
        estilo = _estilo(v.get("params", {}))
        motivo = (v.get("reason") or "").strip() or "no indicado"
        lines.append(
            f"- Variación {v['id']} (estilo: {estilo}): "
            f"{es.get(v['decision'], v['decision'])}. Motivo: {motivo}"
        )
    lines.append(
        "\nEscribe 2 o 3 frases naturales que resuman qué eligió la persona, refiriéndote a "
        "las variaciones por su número y estilo y mencionando solo los motivos indicados "
        "arriba (sin inventar; si dice 'no indicado', no le pongas motivo). Luego añade dos "
        "líneas exactas: 'Aceptadas:' y 'Rechazadas:', cada una con los números. No "
        "menciones parámetros técnicos."
    )
    return "\n".join(lines)


def mock_summary(log_dict: dict) -> str:
    """Resumen determinista (sin LLM). Fiel al log por construcción: solo usa las
    decisiones y los motivos realmente indicados (no inventa nada)."""
    variations = log_dict.get("variations", [])
    acc = [v["id"] for v in variations if v["decision"] == "accepted"]
    rej = [v["id"] for v in variations if v["decision"] == "rejected"]
    motivos = [
        f"variación {v['id']}: {v['reason'].strip()}"
        for v in variations
        if (v.get("reason") or "").strip()
    ]
    out = [
        f"La persona evaluó {len(variations)} variaciones: aceptó {len(acc)} y rechazó {len(rej)}.",
        f"Aceptadas: {acc if acc else 'ninguna'}",
        f"Rechazadas: {rej if rej else 'ninguna'}",
    ]
    if motivos:
        out.append("Motivos indicados — " + "; ".join(motivos) + ".")
    return "\n".join(out)


class Explainer:
    """Genera el resumen textual de las decisiones.

    provider: "gemini" | "groq" | "mock"  (default: env AGENT_PROVIDER o "gemini")
    """

    def __init__(self, provider: str | None = None, model: str | None = None):
        self.provider = (provider or os.environ.get("AGENT_PROVIDER", "gemini")).lower()
        self.model = model

    def generate_summary(self, log) -> str:
        log_dict = log.to_dict() if hasattr(log, "to_dict") else dict(log)
        if self.provider == "mock":
            return mock_summary(log_dict)
        try:
            if self.provider == "gemini":
                return self._gemini(log_dict)
            if self.provider == "groq":
                return self._groq(log_dict)
        except Exception as e:  # degradación elegante
            return mock_summary(log_dict) + f"\n\n[aviso: fallback mock por error del proveedor: {e}]"
        return mock_summary(log_dict)

    # --- proveedores ------------------------------------------------------
    def _gemini(self, log_dict: dict) -> str:
        key = os.environ.get("GEMINI_API_KEY")
        if not key:
            raise RuntimeError("falta GEMINI_API_KEY")
        import google.generativeai as genai

        genai.configure(api_key=key)
        model = genai.GenerativeModel(
            self.model or os.environ.get("GEMINI_MODEL", "gemini-2.0-flash"),
            system_instruction=SYSTEM_INSTRUCTION,
        )
        resp = model.generate_content(
            _build_user_prompt(log_dict),
            generation_config={"temperature": 0.2},
        )
        return resp.text.strip()

    def _groq(self, log_dict: dict) -> str:
        key = os.environ.get("GROQ_API_KEY")
        if not key:
            raise RuntimeError("falta GROQ_API_KEY")
        from groq import Groq

        client = Groq(api_key=key)
        resp = client.chat.completions.create(
            model=self.model or os.environ.get("GROQ_MODEL", "llama-3.3-70b-versatile"),
            messages=[
                {"role": "system", "content": SYSTEM_INSTRUCTION},
                {"role": "user", "content": _build_user_prompt(log_dict)},
            ],
            temperature=0.2,  # bajo = determinista, menos margen para alucinar
        )
        return resp.choices[0].message.content.strip()
