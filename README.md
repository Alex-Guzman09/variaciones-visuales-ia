# Sistema generativo interactivo para variaciones visuales

Proyecto colaborativo que genera cinco variaciones de una imagen, permite aceptarlas o rechazarlas y registra las decisiones para producir una explicación textual mediante un modelo de lenguaje.

## Componentes

- Generación de imágenes mediante Stable Diffusion img2img, con ControlNet opcional.
- Interfaz de interacción en Gradio.
- Registro de decisiones y agente de explicación.
- Experimentos y evaluación de diversidad, similitud y fidelidad.

## Uso

Instala las dependencias con `pip install -r requirements.txt`. Copia `.env.example` a `.env` y configura las credenciales necesarias; no publiques ese archivo. Ejecuta `python -m src.interface.app`. Los modelos y conjuntos de datos se obtienen por separado y están sujetos a sus respectivas condiciones de uso.

Consulta `docs/`, `experiments/`, `notebooks/` y `src/` para explorar el diseño y los resultados.

## Autoría

Trabajo colaborativo preparado a partir del repositorio de juanpedrovv.
