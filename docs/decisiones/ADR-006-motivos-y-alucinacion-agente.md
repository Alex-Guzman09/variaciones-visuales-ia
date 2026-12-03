# ADR-006: Captura de motivos del usuario + mitigación y medición de alucinación del agente

- **Estado:** Aceptada
- **Fecha:** 2026-06-24

## Contexto
El agente resume las decisiones (aceptar/rechazar) del usuario. Queríamos enriquecer la explicación dejando que la persona escriba, opcionalmente, **por qué** acepta o rechaza cada variación, y que el agente lo refleje. El riesgo es que el LLM **alucine**: invente motivos que la persona no dio, mezcle aceptadas con rechazadas o describa imágenes que no ve. Hay que decidir el flujo, cómo prevenir la alucinación y cómo medirla.

## Opciones consideradas
3. **Capturar el motivo real de la persona** (campo opcional) y que el agente lo reporte, con grounding estricto. **Elegida.**

## Decisión
Agregar un campo de **motivo opcional por variación** en la interfaz, guardarlo en el registro (`Variation.reason`) y pasárselo al agente. El agente se *ancla* solo en esos hechos. Medimos la fidelidad en dos capas: una regla exacta para las decisiones y **entailment NLI** para el texto libre.

## Justificación (basada en investigación)
- **Grounding estricto** (pasar solo los hechos estructurados y prohibir agregar información) es la mitigación estándar de alucinación en generación *datos→texto* y en resumen: la mayoría de las alucinaciones vienen de no condicionar la salida en la fuente (Ji et al., 2022). Por eso el prompt incluye número, estilo, decisión y motivo de cada variación, y la instrucción explícita de **no inventar motivos** y de marcar "no indicado" cuando falte.
- **Decoding determinista** (temperatura baja, 0.2) reduce el margen de invención frente a un muestreo creativo.
- **Salida verificable**: pedimos listas explícitas ("Aceptadas:"/"Rechazadas:") para poder chequearlas automáticamente (verificación post-generación, también recomendada en la literatura).
- **Dos capas, por costo/robustez**: la fidelidad de las decisiones (categórica) se verifica con una regla exacta, barata y sin dependencias (`summary_faithfulness`); la del texto libre con NLI (`nli_faithfulness`), que necesita un modelo y se corre donde hay GPU.

## Consecuencias
- ✅ Explicación más rica y centrada en la decisión humana, sin sacrificar fidelidad.
- ✅ El motivo es **opcional**: si la persona no escribe nada, el agente no inventa (lo dice).
- ✅ La alucinación es **medible**, no una promesa: regla exacta + NLI.
- ⚠️ La métrica NLI depende de un modelo (transformers); el chequeo de decisiones queda como respaldo siempre disponible. El campo `reason` es retrocompatible (vacío por defecto).

## Fuentes
- Ji et al. (2022), *Survey of Hallucination in Natural Language Generation*, arXiv:2202.03629.
- Maynez et al. (2020), *On Faithfulness and Factuality in Abstractive Summarization*, arXiv:2005.00661.
- Laban et al. (2022), *SummaC: Re-Visiting NLI-based Models for Inconsistency Detection in Summarization*, TACL.
- *A review of faithfulness metrics for hallucination assessment in LLMs* (2025), arXiv:2501.00269.
- *A Systematic Review of Data-to-Text NLG* (2024), arXiv:2402.08496.
