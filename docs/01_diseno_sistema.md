# 01 — Diseño del sistema · (Integrante 1)

> **Qué debes dominar:** el problema, el caso de uso, la arquitectura y cómo se integran las piezas. Eres quien "cuenta la historia" del sistema.

## 1. Definición del problema
Problema. Los sistemas generativos producen muchas salidas posibles, pero decidir cuál sirve sigue siendo humano. Falta un flujo que combine generación, criterio humano y justificación.

Caso de uso. Un asistente de exploración de retratos: el usuario sube un retrato y el sistema propone 5 variaciones (iluminación, estilo, composición). El usuario acepta o rechaza según su criterio, y el sistema documenta la decisión. Útil para foto de perfil, branding personal o exploración creativa.

**Objetivos.**
1. Generar exactamente 5 variaciones de la imagen del usuario.
2. Integrar al humano en el ciclo de decisión (aceptar/rechazar).
3. Registrar decisiones de forma estructurada.
4. Explicar las decisiones con un agente LLM.
5. Evaluar el sistema con métricas y criterio crítico.

**Restricciones.** Cómputo gratuito (Kaggle, GPU T4), sin costos de API (LLM gratis), reproducible, y con cuidado ético (rostros).

## 2. Diseño general y flujo de información/decisiones
```mermaid
flowchart TD
    A[👤 Usuario sube imagen] --> B[Preprocesamiento<br/>resize/normalización]
    B --> C{Módulo generativo<br/>img2img}
    C --> V1 & V2 & V3 & V4 & V5
    V1 & V2 & V3 & V4 & V5 --> D[Interfaz Gradio]
    D -->|acepta/rechaza| E[(Registro estructurado<br/>JSON)]
    E --> F[Agente LLM<br/>resumen]
    E --> G[Evaluación<br/>LPIPS/CLIP-I/ArcFace/CLIP-T]
    F --> H[📝 Resumen + análisis final]
    G --> H
```
**Decisión que fluye por el sistema:** la *aceptación/rechazo* del usuario es el dato central; alimenta tanto la explicación como la evaluación.

## 3. Integración de componentes (contrato entre piezas)
| Pieza | Entrada | Salida | Módulo |
|---|---|---|---|
| Generación | imagen + config | 5 imágenes + metadatos | `src/generation` |
| Interfaz | 5 imágenes | eventos aceptar/rechazar | `src/interface` |
| Registro | eventos | JSON estructurado | `src/logging` |
| Agente | JSON | texto resumen | `src/agent` |
| Evaluación | imágenes + JSON | métricas | `src/evaluation` |

> El **contrato clave** es el esquema del JSON de decisiones (lo define Integrante 3, lo consume Integrante 4). Ver `03` y `04`.

## 4. Cómo presentarlo (guion para Integrante 1)
1. Plantea el problema (toma de decisiones sobre salidas generativas).
2. Muestra el diagrama y explica el flujo en 4 pasos: generar → curar → registrar → explicar.
3. Resalta que cada decisión técnica tiene su **ADR justificado**.

- *¿Por qué este nivel y no una GAN propia?* → ver [ADR-001](decisiones/ADR-001-modelo-generativo-img2img.md): el requisito es variar una imagen dada; img2img encaja, una GAN desde ruido no. Además, usar SD preentrenado es transfer learning: reutilizamos lo que el modelo ya aprendió y lo aplicamos a nuestro dominio.
- *¿Cómo se integran los componentes?* → por contratos claros (tabla §3) y un esquema JSON común.
- *¿Dónde está la "toma de decisiones" (tema del curso)?* → en el human-in-the-loop y en el loop de auto-mejora que optimiza parámetros por métricas.

## 6. Estado
- [x] Diagrama de arquitectura en el informe (hecho en TikZ, no requiere imagen aparte).
- [x] Sección de diseño redactada en el informe.
