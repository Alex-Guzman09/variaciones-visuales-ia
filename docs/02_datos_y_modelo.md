# 02 — Datos y modelo generativo · (Integrante 2)

> **Qué debes dominar:** cómo funciona img2img, por qué genera variaciones, qué parámetros las controlan y qué muestran las métricas.

## 1. Dataset y preparación
- **Dataset:** rostros, subconjunto de **CelebA-HQ / FFHQ** ([ADR-002](decisiones/ADR-002-dataset-rostros.md)).
- **Análisis exploratorio (EDA):** tamaño, resolución, variedad de iluminación/pose/expresión; ejemplos representativos.
- **Preprocesamiento:** *resize* a 512×512 (la resolución que espera SD 1.5), normalización. CelebA-HQ ya viene alineado al rostro, así que no hace falta recorte adicional. (Implementación en `src/generation` / `src/utils`.)

## 2. Cómo generamos 5 variaciones (el núcleo)
Usamos **Stable Diffusion img2img**, que es un caso de transfer learning (Sem10): el modelo ya fue preentrenado sobre millones de pares imagen-texto (LAION) y lo reutilizamos para nuestro dominio de rostros sin entrenar desde cero. A la imagen del usuario se le añade ruido controlado por `strength` y se reconstruye guiada por un *prompt* (la idea de SDEdit). Variando **seed**, **strength** y **prompt**, obtenemos **5 variaciones diversas pero reconocibles**.

| Parámetro | Qué controla | Rango típico |
|---|---|---|
| `strength` | cuánto se aleja de la entrada | 0.5–0.75 |
| `guidance_scale` (CFG) | adherencia al prompt | 6–9 |
| `seed` | aleatoriedad → diversidad | distinta por variación |
| `num_inference_steps` | calidad vs. velocidad | 20–40 |
| ControlNet *(opcional)* | respeta estructura (bordes/pose) | canny/openpose |

**Estrategia de las 5 variaciones (ejemplo de diseño):** 5 *presets* combinando estilos/iluminación distintos + seeds distintas, de modo que sean perceptiblemente diferentes entre sí (lo verificamos con LPIPS).

## 3. Reglas GPU-safe (importante para que corra en Kaggle)
- `torch_dtype=torch.float16` (nunca `bfloat16`).
- `pipe.enable_attention_slicing()` y `pipe.enable_vae_slicing()` (en vez de xformers/flash-attention).
- Sin bitsandbytes/8-bit. Ver [ADR-004](decisiones/ADR-004-computo-kaggle-p100.md) y `CLAUDE.md` §5.

Para cada conjunto de 5 variaciones reportamos:
- **Diversidad:** LPIPS medio par a par (↑ mejor).
- **Adherencia al estilo:** CLIP-T vs. el prompt (↑ mejor).
- **Identidad:** CLIP-I vs. la entrada (↑ conserva al sujeto).
- **Observaciones cualitativas:** ¿qué `strength` da el mejor equilibrio diversidad/identidad? ¿cuándo se "rompe" la cara?

> Este análisis se nutre del **loop de auto-mejora** (`CLAUDE.md` §6): probamos configs, medimos y elegimos la mejor con evidencia.

**Hallazgo medido (4 iteraciones + evaluación robusta, ver `docs/04` §B.3):** existe un trade-off claro `strength` ↔ (diversidad/identidad). Subir `strength` aumenta la diversidad (LPIPS) pero destruye la identidad (CLIP-I). La diversidad se logra mejor con **variedad de estilo en los prompts a `strength` moderado**. Config final: `strength=0.55` + 5 estilos. Evaluación sobre 100 rostros con IC del 95% y prueba pareada: LPIPS 0.27 ± 0.01, CLIP-I 0.68 ± 0.01, ArcFace 0.46 ± 0.02 (variaciones reconocibles pero distintas). ControlNet se probó (exp_004) pero no mejoró la frontera diversidad/identidad, así que queda como opción, no por defecto.

## 5. Cómo demostrarlo
- Mostrar la misma entrada con `strength` bajo vs. alto → ilustra el trade-off identidad/diversidad.
- Tabla de métricas por config (la genera `scripts/analyze_results.py`).

## 6. Ética (lo presentas tú en el guion)
En la presentación, después de datos y generación, cierras con ética. El hilo es directo: tú hablas del dataset, y los sesgos vienen de ahí.
- Rostros = riesgo de suplantación. Usamos solo imágenes públicas de investigación, sin datos personales.
- CelebA-HQ tiene sesgo conocido hacia rostros jóvenes y de tez clara. Lo reconocemos como limitación.
- El sistema es de exploración, no de producción.
- El trade-off diversidad/identidad se administra pero no se elimina; faltaría una métrica de calidad que no penalice el estilo.

## 7. Preguntas probables (y respuesta)
- *¿Cómo aseguran diversidad?* → seeds/prompts/strength distintos; lo medimos con LPIPS.
- *¿Cómo evitan perder la identidad?* → `strength` moderado (0.55) + variedad de estilo en los prompts; lo medimos con CLIP-I y ArcFace sobre 100 rostros.
- *¿Por qué SD 1.5 y no SDXL?* → más liviano que SDXL y suficiente para el objetivo; corre bien en la T4.
- *¿Por qué T4 y no P100?* → la P100 falló: el PyTorch de la imagen nueva de Kaggle no trae kernels para Pascal; la T4 sí funciona.

## 8. Estado
- [x] `src/generation/generator.py` (pipeline + 5 presets, config final `estilo_s055`).
- [x] Experimentos corridos en Kaggle/Colab (exp_001–exp_007), con la tabla de métricas en `docs/04` §B.3.
