# ADR-001: Módulo generativo — Stable Diffusion img2img + ControlNet (nivel intermedio)

- **Estado:** Aceptada
- **Fecha:** 2026-06-20

## Contexto
El sistema debe producir **exactamente 5 variaciones a partir de una imagen que aporta el usuario**. La generación está **condicionada por una imagen de entrada**, no es generación libre. Hay que elegir el enfoque generativo y el nivel (básico/intermedio/avanzado).

## Opciones consideradas
1. **GAN entrenada desde cero (DCGAN/StyleGAN)** — nivel avanzado.
2. **Difusión `img2img` (Stable Diffusion) + ControlNet** — nivel intermedio.
3. **Solo API de pago (DALL·E, SD API)** — nivel básico.

## Decisión
Usar **Stable Diffusion `img2img`** como núcleo, con **ControlNet** para control estructural. Nivel **intermedio**. (Fine-tuning LoRA queda como bonus opcional, no requerido.)

## Justificación (basada en investigación)
- **Encaje con el requisito.** El requisito es *editar/variar una imagen dada*. `img2img` hace exactamente eso: añade ruido a la imagen de entrada y la "redenoisa" guiada por un prompt — formalizado por **SDEdit** (Meng et al., 2021). Stable Diffusion / **Latent Diffusion Models** (Rombach et al., 2022) lo hacen eficiente y de alta calidad.
- **Por qué NO una GAN desde cero.** Una GAN genera desde *ruido aleatorio*, no desde una imagen concreta; condicionar en la imagen del usuario exigiría *GAN inversion* (proyectar la imagen al espacio latente), que es complejo e inestable, además del notorio entrenamiento inestable de las GANs. Mal encaje con el requisito y alto riesgo.
- **Control de la diversidad.** Con `strength≈0.5–0.75` y variando la *seed* se obtienen variaciones **diversas pero reconocibles** (buena práctica documentada). **ControlNet** (Zhang et al., 2023) añade control estructural (bordes/pose) → "modelo generativo controlable", lo que sitúa la solución sólidamente en el nivel intermedio.
- **Gratis y reproducible** con `diffusers` de Hugging Face, y corre en GPU T4 (ver ADR-004).

## Consecuencias
- ✅ Encaje natural con el requisito, reproducible, gratis, robusto en GPU (T4).
- 📝 ControlNet (Canny) se implementó y evaluó (`exp_004`): preserva la estructura del rostro pero no mejoró el equilibrio diversidad/identidad medido; el sistema usa img2img por defecto y deja ControlNet como opción. Ver `docs/04` §B.3.
- ✅ Las "5 variaciones" se logran con 5 configuraciones controladas (seeds/strength/prompt/ControlNet).
- ⚠️ Riesgo: variaciones demasiado parecidas (poca diversidad) o demasiado distintas (pierde identidad). **Mitigación:** el loop de auto-mejora ajusta parámetros guiado por LPIPS (diversidad) y CLIP-I (identidad).

## Fuentes
- Rombach et al. (2022), *High-Resolution Image Synthesis with Latent Diffusion Models*, arXiv:2112.10752.
- Meng et al. (2021), *SDEdit: Guided Image Synthesis and Editing with Stochastic Differential Equations*, arXiv:2108.01073.
- Zhang et al. (2023), *Adding Conditional Control to Text-to-Image Diffusion Models* (ControlNet), arXiv:2302.05543.
- Hugging Face Diffusers — *Image-to-image pipeline*: https://huggingface.co/docs/diffusers/api/pipelines/stable_diffusion/img2img
- Guía práctica de `img2img` y parámetro *strength*: https://stable-diffusion-art.com/img2img/
