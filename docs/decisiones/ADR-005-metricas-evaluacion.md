# ADR-005: Métricas de evaluación — LPIPS, CLIP-I y CLIP-T (FID considerado, no usado)

- **Estado:** Aceptada
- **Fecha:** 2026-06-20

## Contexto

## Opciones consideradas
- Métricas estándar de modelos generativos (elegidas).

## Decisión
Usar un conjunto de **4 métricas cuantitativas** + análisis cualitativo:

| Métrica | Mide | Interpretación |
|---|---|---|
| **LPIPS** (par a par entre las 5) | Diversidad perceptual | ↑ = más diversas |
| **FID** | Calidad/realismo vs. distribución real | ↓ = mejor |
| **CLIP-T** | Adherencia imagen↔prompt | ↑ = más fiel al prompt |
| **CLIP-I** | Preservación de identidad vs. entrada | ↑ = conserva al sujeto |

Para la **explicabilidad**: medir la **fidelidad** del resumen del agente vs. el log (¿menciona correctamente aceptadas/rechazadas?). Para **usabilidad**: checklist + (opcional) mini-cuestionario al usuario.

## Justificación (basada en investigación)
- **LPIPS** (Zhang et al., 2018) es el estándar de *similitud perceptual*; su promedio par a par entre las 5 variaciones cuantifica diversidad (más alto = más diverso).
- **FID** (Heusel et al., 2017) compara distribuciones de imágenes reales y generadas; estándar de calidad/realismo.
- **CLIP / CLIPScore** (Radford et al., 2021; Hessel et al., 2021): CLIP-T mide adherencia al prompt; CLIP-I (similitud de *embeddings* imagen-imagen) mide preservación del sujeto/identidad.
- Estas métricas son las **convencionalmente reportadas** en literatura de generación/edición de imágenes, lo que hace el análisis comparable y defendible.

## Consecuencias
- ⚠️ **FID** requiere muchas muestras para ser estable; como nuestra evaluación es pequeña, finalmente no lo calculamos y reportamos LPIPS, CLIP-I y CLIP-T. Queda como métrica futura con un conjunto mayor.
- ⚠️ Las métricas no capturan todo (p.ej. estética subjetiva). **Mitigación:** complementar con ejemplos cualitativos en el informe.

## Fuentes
- Zhang et al. (2018), *The Unreasonable Effectiveness of Deep Features as a Perceptual Metric* (LPIPS), arXiv:1801.03924.
- Heusel et al. (2017), *GANs Trained by a Two Time-Scale Update Rule…* (FID), arXiv:1706.08500.
- Radford et al. (2021), *Learning Transferable Visual Models From Natural Language Supervision* (CLIP), arXiv:2103.00020.
- Hessel et al. (2021), *CLIPScore: A Reference-free Evaluation Metric for Image Captioning*, arXiv:2104.08718.
