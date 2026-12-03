# 05 — Consideraciones éticas · (Integrante 1)


## 1. Marco ético (principios del curso)
Aplicamos los cuatro principios éticos vistos en clase (Sem14), adaptados a nuestro sistema:
- **Beneficencia:** el sistema apoya la exploración creativa de retratos, genera valor real para el usuario.
- **No maleficencia:** generar variaciones de rostros puede usarse para suplantar; por eso limitamos el alcance a exploración.
- **Autonomía:** la persona decide qué acepta o rechaza, con información visible; el sistema no decide por ella.
- **Justicia:** los datasets de rostros tienen sesgos demográficos que el modelo puede reproducir.

Sumamos transparencia (el agente explica lo que pasó, no oculta nada) y accountability (el registro JSON deja trazabilidad de quién decidió qué).

## 2. Riesgos identificados
1. **Manipulación de identidad / deepfakes.** Generar variaciones de rostros puede usarse para suplantar o tergiversar a una persona (no maleficencia).
2. **Sesgos en los datos (data bias).** CelebA-HQ tiene sesgo hacia rostros jóvenes y de tez clara (Buolamwini & Gebru, 2018, documenta disparidades similares en facial analysis). El modelo puede reproducir o amplificar ese sesgo.
3. **Consentimiento y privacidad.** Usar rostros reales sin permiso es problemático (autonomía). Los rostros son datos biométricos sensibles.
4. **Uso indebido.** El sistema podría aplicarse a fines no consentidos (perfiles falsos, desinformación).
5. **Sobre-confianza en la IA (automation bias).** El resumen del agente podría leerse como "verdad" cuando solo refleja decisiones del usuario.

## 3. Mitigaciones adoptadas
| Riesgo | Mitigación en el proyecto |
|---|---|
| Identidad/deepfakes | Marco de uso "exploración creativa con consentimiento"; declaración de uso responsable en la interfaz; no se publican identidades. |
| Sesgos | Usamos subconjuntos públicos de investigación y **documentamos** el sesgo como limitación; reportamos resultados en muestras variadas. |
| Consentimiento/privacidad | Solo datasets públicos de investigación o imágenes propias; **no** datos personales de terceros sin permiso. |
| Uso indebido | El sistema es académico/demostrativo; se explicita que no es para producción ni suplantación. |
| Sobre-confianza | El agente se limita a **describir** las decisiones del usuario, sin emitir juicios de valor. |

## 4. Reflexión sobre el impacto
La colaboración humano-IA mejora la transparencia: la IA propone, el humano decide y el sistema documenta. Esto encaja con el modelo de "appropriate reliance" (Sem12): la interfaz busca que la persona ni acepte todo sin mirar (automation bias) ni rechace todo por desconfianza (algorithm aversion), sino que ejerza criterio propio. Aun así, la capacidad de alterar rostros exige responsabilidad: el valor del sistema está en apoyar decisiones humanas, no en reemplazarlas, y en dejar trazabilidad de quién decidió qué.

**Trabajo pendiente (fairness):** No medimos formalmente si la calidad de las variaciones difiere por grupo demográfico (por ejemplo, si el modelo genera peores resultados para tonos de piel oscuros). Un análisis de demographic parity o equalized odds sobre la calidad generada sería el siguiente paso para evaluar justicia.

## 5. Qué decir en la presentación (1 minuto)
> "Trabajamos con rostros porque maximizan el valor pedagógico, pero somos conscientes de los riesgos: deepfakes, sesgos y consentimiento. Por eso usamos solo datasets públicos de investigación, documentamos los sesgos como limitación, y diseñamos al agente para describir —no juzgar— las decisiones del usuario."

## 6. Fuentes de apoyo
- Buolamwini & Gebru (2018). Gender Shades: disparidades de exactitud por género y tono de piel en análisis facial. PMLR.
- Mirsky & Lee (2021). The Creation and Detection of Deepfakes: A Survey. ACM Computing Surveys.
- Karras et al. (2019). FFHQ — referencia del dataset de rostros (sesgos demográficos en estos conjuntos).
