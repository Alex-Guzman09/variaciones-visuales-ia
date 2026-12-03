# 00 — Resumen y guía de estudio

Empieza por aquí. Este documento es el mapa del proyecto: qué hicimos, por qué, y quién estudia qué.

## 1. El proyecto en un párrafo
El usuario sube la foto de un rostro y el sistema genera cinco variaciones de esa imagen con Stable Diffusion en modo img2img. Las muestra en una interfaz Gradio donde el usuario acepta o rechaza cada una (con un motivo opcional), guarda esas decisiones en un registro JSON, y un agente de lenguaje (Groq) redacta un resumen de lo aceptado y lo rechazado. Además evaluamos el sistema con métricas y reflexionamos sobre la ética de trabajar con rostros.

| Criterio | Pts | Integrante | Documento |
|---|---|---|---|
| Diseño del sistema | 4 | 1 | 01_diseno_sistema.md |
| Modelo generativo | 4 | 2 | 02_datos_y_modelo.md |
| Interacción humano–IA | 4 | 3 | 03_interfaz_interaccion.md |
| Explicabilidad | 3 | 4 | 04_agente_y_evaluacion.md |
| Evaluación y análisis | 3 | 4 | 04_agente_y_evaluacion.md |
| Ética y documentación | 2 | 1 | 05_etica.md |

Lo que pesa no es la complejidad del modelo, sino la claridad, las métricas y el análisis. Por eso elegimos un nivel intermedio (img2img) bien ejecutado y justificado.

## 3. Arquitectura
```
Imagen del usuario
   -> Generador (img2img)      5 variaciones (distinto prompt, strength y seed)
   -> Interfaz Gradio          el usuario acepta o rechaza cada una
   -> Registro JSON            id, parámetros, decisión, timestamp
        -> Agente (Groq)       resumen coherente con el registro
        -> Evaluación          LPIPS (diversidad), CLIP-I (identidad), ArcFace (identidad facial), CLIP-T (adherencia)
```

## 4. Decisiones técnicas y por qué
| Componente | Elección | Por qué (ADR) |
|---|---|---|
| Generación | Stable Diffusion img2img | encaja con "variar una imagen dada" — ADR-001 |
| Dataset | Rostros (CelebA-HQ) | permite ver variaciones y medir identidad — ADR-002 |
| Agente | Groq (gratis, sin tarjeta) | costo cero, sin lock-in — ADR-003 |
| Cómputo | Kaggle, GPU T4 | gratis y automatizable — ADR-004 |
| Métricas | LPIPS, CLIP-I, ArcFace, CLIP-T | estándar y citables — ADR-005 |

ControlNet quedó implementado pero no mejoró los resultados, así que se dejó como opción (ver ADR-001 y docs/04).

## 5. Cómo estudiar
1. Lee este resumen.
2. Lee los ADRs en decisiones/ (el porqué de cada decisión, con fuentes).
3. Cada integrante estudia su documento (01–04) y 05_etica.md.
4. Repasa el glosario para hablar con propiedad en la presentación.

## 6. Glosario
- img2img: el modelo toma tu imagen, le añade ruido y la reconstruye según un texto; así produce variaciones de tu foto en lugar de imágenes desde cero.
- strength: cuánto ruido se añade. Bajo conserva la imagen, alto la transforma. Usamos 0.55.
- guidance scale: cuánto sigue el modelo al prompt.
- prompt: la descripción de texto que orienta cada variación.
- LPIPS: compara dos imágenes y da un valor alto cuando se ven distintas. Mide la diversidad entre las cinco.
- CLIP-I: compara la variación con la foto original; alto significa que se conserva la persona (identidad).
- CLIP-T: compara la imagen con su descripción de texto; mide la adherencia al estilo pedido.
- ArcFace: embedding de reconocimiento facial. Compara si dos caras son la misma persona; más preciso que CLIP-I para identidad.
- NLI (entailment): técnica que verifica si una frase está respaldada por otra. La usamos para medir si el resumen del agente es fiel al registro.
- ControlNet: técnica que fija la estructura (bordes, pose) de la imagen.
- Agente: programa que usa un modelo de lenguaje; aquí, para resumir las decisiones.
- Transfer learning: reutilizar un modelo ya entrenado y aplicarlo a otro dominio. SD fue preentrenado sobre millones de imágenes; nosotros lo usamos para rostros.

## 7. Frase de apertura para la demo (30 s)
"Es un sistema de toma de decisiones humano–IA: el usuario sube un rostro, la IA propone cinco variaciones, el usuario se queda con las que sirven aceptando o rechazando, y un agente de lenguaje resume la selección. Medimos diversidad e identidad, y discutimos la ética de trabajar con rostros."

## 8. Estado
Ver el checklist en ../CLAUDE.md §9.
