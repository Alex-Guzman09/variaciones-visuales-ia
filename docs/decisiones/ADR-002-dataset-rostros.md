# ADR-002: Dataset — Rostros (CelebA-HQ / FFHQ, subconjunto)

- **Estado:** Aceptada
- **Fecha:** 2026-06-20

## Contexto
Hay que elegir un dataset coherente con "variaciones visuales" y justificarlo por objetivos, calidad de datos y ética (sección 2.4 del enunciado).

## Opciones consideradas
1. **Rostros** — CelebA / CelebA-HQ / FFHQ.
2. **Caras de animales** — AFHQ.
3. **Objetos/escenas** — flores, autos, paisajes.

## Decisión
**Rostros**, usando un **subconjunto** de **CelebA-HQ** (y/o **FFHQ**) para pruebas y evaluación.

## Justificación (basada en investigación)
- **Sugerido por el enunciado**: los rostros permiten explorar variaciones naturales (iluminación, expresión, estilo) y facilitan la evaluación.
- **Habilita una métrica de identidad** (CLIP-I): podemos medir cuánto se preserva la identidad entre la entrada y cada variación — clave para el análisis (ADR-005).
- **Calidad y estandarización**: CelebA (Liu et al., 2015), CelebA-HQ (Karras et al., 2018) y FFHQ (Karras et al., 2019) son datasets de investigación públicos, alineados y de alta calidad.

## Consecuencias
- ✅ Variaciones visualmente interpretables; métricas de identidad disponibles; buena base ética.
- ⚠️ Riesgos éticos (identidad, sesgo). **Mitigación:** usar solo subconjuntos públicos de investigación, no datos personales sin consentimiento, y documentar sesgos/limitaciones (ver `docs/05_etica.md`).
- ⚠️ Descarga/tamaño. **Mitigación:** trabajar con subconjuntos pequeños; los pesos/datos no se versionan (`.gitignore`).

## Fuentes
- Liu et al. (2015), *Deep Learning Face Attributes in the Wild* (CelebA), arXiv:1411.7766.
- Karras et al. (2018), *Progressive Growing of GANs* (CelebA-HQ), arXiv:1710.10196.
- Karras et al. (2019), *A Style-Based Generator Architecture for GANs* (FFHQ), arXiv:1812.04948.
