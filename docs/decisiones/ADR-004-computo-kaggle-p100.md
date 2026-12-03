# ADR-004: Cómputo — Kaggle, GPU NVIDIA T4 (vía API `machine_shape`), código GPU-safe

- **Estado:** Aceptada
- **Fecha:** 2026-06-20

## Contexto
Necesitamos GPU gratuita y, sobre todo, **automatizable**: Claude debe poder *enviar* experimentos, *monitorearlos* y *traer resultados* para cerrar el loop de auto-mejora.

## Opciones consideradas
1. **Kaggle** — 30 h/sem GPU gratis + API de kernels.
2. **Google Colab** — GPU gratis, pero automatización por API más frágil.
3. **Local / este entorno** — sin GPU dedicada garantizada.

## Decisión
**Kaggle** con **GPU NVIDIA T4** (seleccionada por API con `machine_shape: NvidiaTeslaT4`), código **GPU-safe** (fp16, attention/vae slicing).

> **Actualización basada en evidencia (no intuición):** la primera corrida en **P100 falló** con `CUDA error: no kernel image is available for execution on the device` (`cudaErrorNoKernelImageForDevice`). La imagen más reciente de Kaggle (Python 3.12) trae un PyTorch **sin kernels para Pascal (sm_60)**. La **T4** (Turing, sm_75) sí está soportada. Esto confirma los problemas de compatibilidad de P100 que el equipo ya había observado.

## Justificación (basada en investigación)
- **Automatizable de verdad**: la API de Kaggle permite `kernels push` (enviar notebook), `kernels status` (monitorear) y `kernels output` (traer salidas). Esto es exactamente el loop que necesitamos.
- **Selección de GPU por API**: el campo `machine_shape` del `kernel-metadata.json` (o `--accelerator`) acepta `NvidiaTeslaT4`, `NvidiaTeslaP100` o `Tpu1VmV38`. Elegimos **T4** por compatibilidad; una sola T4 basta para `img2img`.
- **Free tier suficiente**: 30 h/semana de GPU (P100 16 GB), sesiones de hasta 9 h. De sobra para `img2img` y experimentos de parámetros.
- **Compatibilidad (GPU-safe)**: usamos `float16` (nunca `bf16`), `attention_slicing` + `vae.enable_slicing()`, sin flash-attention ni bitsandbytes (ver `CLAUDE.md` §5). Reglas válidas tanto para T4 como para P100; la T4 además tiene Tensor Cores fp16.

## Consecuencias
- ✅ Loop de auto-mejora 100% automatizable; gratis; reproducible.
- ⚠️ Límites del free tier (9 h/sesión, 30 h/sem). **Mitigación:** experimentos acotados y por lotes.
- ✅ T4: Tensor Cores fp16 y compatibilidad con el stack moderno de difusión. **Mitigación de tiempo:** SD 1.5, pocos pasos de inferencia, batch chico.

## Fuentes
- Kaggle — límites de GPU (30 h/sem, P100/T4): https://www.kaggle.com/general/108481
- Kaggle — selección de acelerador por API (`--accelerator`, default P100): https://www.kaggle.com/product-feedback/664303
- Kaggle API (kernels push/status/output): https://www.kaggle.com/docs/api
