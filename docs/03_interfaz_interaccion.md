# 03 — Interfaz e interacción humano–IA · (Integrante 3)

> **Qué debes dominar:** cómo el usuario interactúa, cómo se ven las 5 variaciones, y el **esquema del registro** (lo consume el agente).

## 1. Tecnología: Gradio
Elegimos **Gradio** ([por qué](../README.md)): mínimo código, se ve profesional, corre en Kaggle/Colab con enlace público y es trivial de grabar para la demo.

## 2. Flujo de la interfaz
1. El usuario sube una imagen.
2. Botón "Generar" → muestra las 5 variaciones en una galería.
3. Por cada variación, botones Aceptar / Rechazar.
4. Botón "Finalizar" → guarda el registro y dispara el resumen del agente, que se muestra en pantalla.

## 3. Esquema del registro estructurado (CONTRATO CLAVE)
Este JSON es el contrato con Integrante 4 (agente + evaluación). Propuesta:
```json
{
  "session_id": "uuid",
  "timestamp": "2026-06-20T12:00:00Z",
  "input_image": "ruta/o/hash",
  "variations": [
    {
      "id": 1,
      "params": {"strength": 0.6, "guidance_scale": 7.5, "seed": 123, "preset": "estilo_A"},
      "decision": "accepted",        // "accepted" | "rejected"
      "reason": "",                   // motivo opcional (la persona puede escribir por qué)
      "image_path": "outputs/var_1.png"
    }
    // ... 5 en total
  ],
  "summary": null                     // lo rellena el agente
}
```
> **Regla:** siempre exactamente 5 entradas en `variations`; `decision` solo "accepted"/"rejected".

## 4. Usabilidad y appropriate reliance (lo que da los 4 puntos)
La interfaz busca appropriate reliance (Sem12): que la persona ni acepte todo sin mirar (automation bias) ni rechace todo por desconfianza (algorithm aversion). Para eso:
- Visualización clara (galería con etiquetas 1-5).
- Estado visible de cada decisión (aceptada/rechazada) — la persona tiene epistemic access (ve lo que el modelo hizo) y causal power (su decisión queda registrada).
- Mensajes claros y manejo de errores (sin imagen → aviso).
- Aviso de uso responsable (enlace a ética).

## 5. El agente (lo presentas tú en el guion)
En la presentación, después de la demo explicas cómo funciona el agente. El hilo es natural: acabas de mostrar el resumen, ahora cuentas cómo se genera.
- Lo escribe un LLM (Llama 3.3 70B) vía Groq, gratis y sin tarjeta. Gemini pedía tarjeta en nuestra región.
- Es una explicación post-hoc (XAI, Sem12): no interviene en la generación, sino que después explica lo que pasó, como LIME o SHAP explican una predicción ya hecha.
- El agente recibe solo el registro JSON, nunca las imágenes. Se le pide ceñirse a esos datos.
- No inventa motivos: si la persona no escribió uno, dice "no indicado".
- Lo probamos en 150 casos y las decisiones siempre coincidieron con lo marcado.
- El agente describe, no juzga.

Para más detalle del diseño anti-alucinación y las métricas de fidelidad, ver `docs/04` §A.

## 6. Cómo demostrarlo
- Subir un rostro, generar, aceptar 3 y rechazar 2, finalizar → mostrar el resumen del agente.
- Enseñar el JSON guardado (evidencia del registro estructurado).
- Explicar el agente: "esto que acaban de ver lo escribió un LLM, y así funciona..."

## 7. Preguntas probables (y respuesta)
- *¿Cómo registran las decisiones?* → JSON estructurado (§3), una entrada por variación.
- *¿Qué pasa si el usuario no decide?* → por defecto queda sin decidir ("pending"); la interfaz muestra el estado de cada variación.
- *¿Es usable?* → galería clara, botones explícitos, feedback inmediato.
- *¿El agente puede inventar?* → recibe solo el registro y se le pide ceñirse a él; lo probamos en 150 casos y siempre coincidió.

## 8. Estado
- [x] `src/interface/app.py` (Gradio) conectada a `src/generation` y `src/logging`.
- [x] Esquema JSON validado (`src/logging/decision_log.py`).
- [ ] Captura de la UI para el informe (se toma en la demo).
