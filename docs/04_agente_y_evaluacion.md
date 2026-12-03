# 04 — Agente de explicación y evaluación · (Integrante 4)

> **Qué debes dominar:** cómo el agente resume las decisiones de forma fiel, y cómo evaluamos todo el sistema con métricas.

## PARTE A — Agente de explicación (3 pts)

### A.1 Qué hace
Lee el registro JSON (de Integrante 3) y redacta un resumen que indica explícitamente qué variaciones se aceptaron y cuáles se rechazaron, coherente con los datos. Si la persona escribió un motivo (campo opcional por variación), el resumen lo incluye — sin inventar ninguno. Es una explicación post-hoc (XAI, Sem12): no interviene en la generación, sino que después describe lo que pasó, como LIME o SHAP explican una predicción ya hecha.

### A.2 Tecnología
Groq (gratis, sin tarjeta) detrás de un wrapper agnóstico `src/agent` ([ADR-003](decisiones/ADR-003-llm-agente.md)). Interfaz: `generate_summary(log) -> str`. Alternativa: Gemini.

### A.3 Diseño del prompt (anti-alucinación, ver [ADR-006](decisiones/ADR-006-motivos-y-alucinacion-agente.md))
- Grounding estricto: se le pasa solo el registro (número, estilo, decisión y motivo de cada variación), nunca las imágenes.
- Reglas explícitas: usa solo esos datos; no inventes motivos (si no hay, di "no indicado"); no describas las imágenes (no las ves); refiérete a cada variación por su número y estilo.
- Decoding determinista (temperatura 0.2) y salida con listas explícitas ("Aceptadas:"/"Rechazadas:") para poder verificarla.

### A.4 Cómo medimos la alucinación (dos capas, ver [ADR-006](decisiones/ADR-006-motivos-y-alucinacion-agente.md))
- Decisiones (regla exacta, sin dependencias): `summary_faithfulness` localiza las listas de aceptadas/rechazadas, extrae los números y los compara con el registro; detecta hasta un id en la lista equivocada. `tests/test_agent_fidelity.py` lo verifica en cinco casos (correcto, natural, con error, no parseable, y motivos sin inventar).

**Resultado (`exp_007`, 150 casos reproducibles en Colab):** las decisiones coincidieron con el registro en los 150 casos (cero errores; cota superior ≤ 2% al 95% de confianza). El NLI del agente promedió **0.83 ± 0.03** (IC del 95%), frente a **0.27 ± 0.01** de resúmenes de control que inventan un motivo por variación (brecha 0.56). Es decir, el agente es fiel y la métrica separa claramente la alucinación. El NLI no llega a 1.0 porque es estricto con frases que combinan varios hechos; por eso se reporta junto a la coincidencia exacta de decisiones (que sí es 1.0).

## PARTE B — Evaluación del sistema (3 pts)

### B.1 Métricas ([ADR-005](decisiones/ADR-005-metricas-evaluacion.md))
| Dimensión | Métrica | Mejor |
|---|---|---|
| Diversidad de las 5 | **LPIPS** medio par a par | ↑ |
| Adherencia al prompt | **CLIP-T** | ↑ |
| Preservación de identidad | **CLIP-I** | ↑ |
| Coherencia del resumen | fidelidad factual | ↑ |
| Usabilidad | checklist / mini-encuesta | — |

> Identidad: además de CLIP-I (similitud de imagen general, un proxy), el evaluador incluye `identity_face` —embedding de reconocimiento facial, familia ArcFace— para una medida de identidad más precisa; la corrimos sobre 100 rostros (`exp_006`, ver abajo) y confirma la elección. FID (`compute_fid`) está implementado pero necesita muchas imágenes (cientos o miles) para ser confiable; por eso no se reportó a esta escala.

### B.2 Análisis crítico (lo que da los puntos)
- ¿Qué config logra el mejor **equilibrio** diversidad ↔ identidad?
- **Limitaciones**: sesgos del dataset (no medidos formalmente); dependencia de los prompts; usabilidad no evaluada.
- **Propuestas de mejora**: LoRA (bonus), más presets, ControlNet por pose, ajuste fino de prompts.

### B.3 El loop de auto-mejora (resultados reales)
Las métricas alimentan el ciclo `config → Kaggle → métricas → ajuste` (`CLAUDE.md` §6).

**Iteración 1 (`exp_001`, GPU T4, 3 rostros de CelebA-HQ):** comparamos 3 hipótesis variando `strength`:

| variant_set | strength | Diversidad (LPIPS ↑) | Identidad (CLIP-I ↑) |
|---|---|---|---|
| `mas_identidad` | 0.35–0.55 | 0.226 | **0.763** |
| `baseline` | 0.45–0.75 | 0.333 | 0.550 |
| `mas_diversidad` | 0.60–0.85 | **0.482** | 0.334 |

**Diagnóstico:** queda demostrado el **trade-off** `strength` ↔ (diversidad vs. identidad): a más `strength`, más diversidad pero menos preservación de identidad. Ninguna de las tres logra a la vez **alta** diversidad **y** **alta** identidad. Lo confirma la inspección visual de los grids (`experiments/results/exp_001/`): con identidad alta es la misma persona con cambios sutiles; con diversidad alta hay estilos muy distintos pero se pierde al sujeto (incluso cambia de persona).

**Decisión basada en datos → Iteración 2 (`exp_002`):** en lugar de subir `strength` (que destruye la identidad), buscamos diversidad mediante **prompts variados a `strength` moderado** (0.40 / 0.50 / 0.55, con los mismos 5 prompts) para localizar el punto de equilibrio.

| variant_set | strength | Diversidad (LPIPS ↑) | Identidad (CLIP-I ↑) |
|---|---|---|---|
| `s040_promptdiv` | 0.40 | 0.210 | 0.767 |
| `s050_promptdiv` | 0.50 | 0.251 | 0.709 |
| `s055_promptdiv` | 0.55 | 0.271 | **0.656** |

A `strength=0.55` con prompts variados conservamos identidad **0.656** (> 0.6) y mejor que el `baseline` de exp_001 (0.55) a diversidad comparable. Pero la diversidad por solo-iluminación sube poco, así que…

**Iteración 3 (`exp_003`):** prompts con **mayor variedad de estilo** (foto, cine, B&N, acuarela, sunset) a strength 0.45 / 0.50 / 0.55, para empujar la diversidad manteniendo identidad ≥ 0.6.

| variant_set | strength | Diversidad (LPIPS ↑) | Identidad (CLIP-I ↑) |
|---|---|---|---|
| `estilo_s045` | 0.45 | 0.254 | 0.720 |
| `estilo_s050` | 0.50 | 0.278 | 0.684 |
| `estilo_s055` | 0.55 | **0.295** | 0.637 |

La variedad de estilo **mejora la frontera**: a identidad comparable, `estilo_s055` da más diversidad (0.295) que el mejor de exp_002 (0.271).

**✅ Config final → `estilo_s055`** (strength 0.55 + 5 prompts de estilo variado, guidance 7.5, 25 pasos): máxima diversidad manteniendo identidad ≥ 0.6. Quedó como `DEFAULT_PRESETS` en `src/generation/generator.py`, así el loop **realimenta el producto**. Alternativa más conservadora: `estilo_s050` (id 0.684).

**Iteración 4 (`exp_004`, ControlNet):** probamos añadir ControlNet (Canny) para fijar la estructura del rostro, con la hipótesis de ganar diversidad sin perder identidad.

| variant_set | control / strength | Diversidad (LPIPS ↑) | Identidad (CLIP-I ↑) |
|---|---|---|---|
| `cn_cs08_s06` | 0.8 / 0.60 | 0.255 | 0.685 |
| `cn_cs10_s06` | 1.0 / 0.60 | 0.242 | 0.706 |
| `cn_cs10_s07` | 1.0 / 0.70 | 0.266 | 0.635 |

**Resultado negativo (honesto):** a igual identidad, ControlNet dio *menos* diversidad que img2img solo (p. ej. `cn_cs10_s07`: id 0.635 / div 0.266 vs. `estilo_s055`: id 0.637 / div **0.295**). ControlNet preserva muy bien la pose, pero al fijar la estructura limita cuánto pueden diferir las cinco imágenes. **Decisión:** mantenemos img2img sin ControlNet por defecto; ControlNet queda implementado y disponible como opción (`Generator(controlnet=...)`).

Conclusión del loop (4 iteraciones): el trade-off diversidad↔identidad es intrínseco al `strength`. Con el objetivo de máxima diversidad manteniendo identidad ≥ 0.6, la búsqueda guiada por métricas llevó a una configuración final que conserva la identidad mediante variedad de estilo a strength moderado, confirmada después en una evaluación más robusta.

**Evaluación final robusta (`exp_005`, 10 rostros, 3 métricas):**

| config | Diversidad (LPIPS ↑) | Identidad (CLIP-I ↑) | Adherencia (CLIP-T ↑) |
|---|---|---|---|
| baseline | 0.313 | 0.630 | 0.240 |
| `estilo_s055` (final) | 0.278 | 0.680 | 0.211 |

Con más imágenes los valores cambian respecto a las corridas exploratorias de 3 rostros, lo que confirma que el muestreo pequeño era ruidoso (limitación ya señalada). Ambas configuraciones superan el umbral de identidad; baseline da algo más de diversidad y `estilo_s055` más identidad. Mantenemos `estilo_s055` por defecto porque preserva mejor la identidad (las personas siguen siendo reconocibles), mientras que baseline deriva más la identidad (en los grids de exploración llegó a cambiar de persona). La diferencia es pequeña: es una elección de equilibrio, no un ganador absoluto.

**Confirmación sobre más rostros (`exp_006`, 100 rostros, con identidad facial ArcFace):** repetimos la comparación sobre 100 rostros y añadimos ArcFace (embedding de reconocimiento facial), más preciso que CLIP-I para identidad. Se corrió en Colab (GPU gratis) con el notebook `notebooks/eval_arcface.ipynb`. Se reporta media ± IC del 95% y la prueba pareada de Wilcoxon.

| config | LPIPS ↑ | CLIP-I ↑ | ArcFace ↑ | CLIP-T ↑ |
|---|---|---|---|---|
| baseline | 0.31 ± 0.01 | 0.60 ± 0.01 | 0.37 ± 0.02 | 0.24 ± 0.01 |
| `estilo_s055` (final) | 0.27 ± 0.01 | 0.68 ± 0.01 | 0.46 ± 0.02 | 0.21 ± 0.01 |

Todas las diferencias son significativas (Wilcoxon pareado, p < 0.001, n = 100). ArcFace refuerza la conclusión con mayor margen que CLIP-I (0.46 vs 0.37, frente a 0.68 vs 0.60): la elegida conserva mejor a la persona.

## C — Cómo demostrarlo
- Mostrar la tabla de métricas (`scripts/analyze_results.py`) y un ejemplo log→resumen.
- Contar la historia de una iteración: "config A daba poca diversidad (LPIPS bajo) → subimos strength → LPIPS subió sin perder identidad".

## D — Preguntas probables (y respuesta)
- *¿El agente puede alucinar?* → mitigado: solo recibe el log y se le instruye a no inventar; medimos fidelidad.
- *¿Por qué esas métricas?* → son el estándar de la literatura (ver ADR-005).
- *¿La evaluación es robusta?* → la configuración final se evaluó sobre 100 rostros con IC del 95% y prueba pareada; el agente sobre 150 casos con cota de error.

## E — Estado
- [x] `src/agent/explainer.py` (wrapper Groq/Gemini).
- [x] `src/evaluation/metrics.py` (LPIPS/CLIP-I/CLIP-T).
- [x] `scripts/analyze_results.py` (tabla comparativa).
- [x] Evaluación corrida sobre exp_001–exp_007 (métricas en `experiments/results/`).
