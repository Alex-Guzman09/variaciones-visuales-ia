# ADR-003: Agente de explicación — LLM gratuito (Groq) con wrapper agnóstico

- **Estado:** Aceptada
- **Fecha:** 2026-06-20

## Contexto
Un agente basado en un LLM debe leer el **registro estructurado** de decisiones (qué variaciones aceptó/rechazó el usuario, con sus metadatos) y producir un **resumen textual coherente**. Hay que elegir el proveedor del LLM.

## Opciones consideradas
1. **Claude API** (pago) — máxima calidad.
2. **Gemini** (free tier de Google AI Studio).
3. **Groq** (free tier, Llama 3.x).
4. **LLM local** (Llama en GPU) — sin costo pero pesado.

## Decisión
**Groq** (free tier, Llama 3.x) como proveedor principal, detrás de un **wrapper agnóstico de proveedor** (`src/agent`), con **Gemini** como alternativa configurable por variable de entorno (`AGENT_PROVIDER`).

> **Cambio respecto a la decisión inicial (Gemini):** en la práctica, Google AI Studio en algunas regiones (incluida la del equipo) redirige a Google Cloud / Vertex AI, que **exige tarjeta de crédito y un importe inicial**. Groq, en cambio, es **gratis y sin tarjeta** (registro con Google/GitHub, key `gsk_...`, 30 req/min), suficiente para esta tarea.

## Justificación (basada en investigación)
- **Costo cero**: el resumen es una tarea de texto corta; el free tier de Gemini/Groq sobra. El usuario priorizó solución gratuita.
- **Calidad suficiente**: resumir un log estructurado y mantener coherencia con los hechos es una tarea sencilla para LLMs modernos; no requiere el mejor modelo del mercado.
- **Sin lock-in**: el wrapper expone una interfaz única (`generate_summary(log) -> str`); cambiar de proveedor o modelo es editar una variable de entorno. Esto también facilita comparar proveedores en la evaluación.
- **Coherencia verificable**: el prompt instruye al agente a basarse **solo** en el log; en evaluación medimos la fidelidad del resumen vs. las decisiones reales (ver `docs/04`).

## Consecuencias
- ✅ Gratis, flexible, fácil de evaluar y de presentar.
- ⚠️ Límites de tasa del free tier. **Mitigación:** reintentos con *backoff* y *cache* del último resumen.
- ⚠️ Privacidad: no enviar imágenes ni datos personales al LLM, solo metadatos de decisiones (ids, parámetros, aceptado/rechazado).

## Fuentes
- Groq API (free tier, sin tarjeta): https://console.groq.com
- Límites del free tier de Groq (2026): https://www.grizzlypeaksoftware.com/articles/p/groq-api-free-tier-limits-in-2026-what-you-actually-get-uwysd6mb
- Google AI Studio (Gemini, alternativa): https://aistudio.google.com
