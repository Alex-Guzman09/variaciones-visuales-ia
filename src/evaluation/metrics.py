"""Métricas de evaluación.

Cada métrica pesada importa sus dependencias de forma perezosa y devuelve `None`
si no están instaladas (se calculan en Kaggle, donde sí existen). Para pruebas
locales rápidas existe `simple_diversity` (solo numpy/PIL).

- simple_diversity   : proxy de diversidad sin deps pesadas (RMS par a par)
- pairwise_lpips     : diversidad perceptual (↑ mejor)        [lpips]
- clip_image_similarity: identidad, proxy general (↑ mejor)   [open_clip]
- identity_face      : identidad facial, más precisa (↑ mejor)[facenet-pytorch]
- compute_fid        : calidad/realismo (↓ mejor, requiere muchas imágenes) [torch-fidelity]
- summary_faithfulness: fidelidad de decisiones aceptadas/rechazadas vs. el log (sin deps)
- nli_faithfulness   : fidelidad por entailment NLI del resumen vs. los hechos [transformers]
"""
from __future__ import annotations

from itertools import combinations


def _to_array(im, size=(256, 256)):
    import numpy as np
    from PIL import Image

    if isinstance(im, str):
        im = Image.open(im)
    im = im.convert("RGB").resize(size)
    return np.asarray(im, dtype="float32") / 255.0


def simple_diversity(images) -> float:
    """Proxy de diversidad sin dependencias pesadas: RMS medio par a par en [0,1].

    NO sustituye a LPIPS; sirve para smoke tests. Más alto = más diverso.
    """
    import numpy as np

    arrs = [_to_array(im) for im in images]
    if len(arrs) < 2:
        return 0.0
    diffs = [float(np.sqrt(np.mean((a - b) ** 2))) for a, b in combinations(arrs, 2)]
    return sum(diffs) / len(diffs)


def pairwise_lpips(images) -> float | None:
    """Diversidad perceptual: LPIPS medio par a par. Requiere `lpips` + torch."""
    try:
        import lpips
        import numpy as np
        import torch
    except Exception:
        return None
    net = lpips.LPIPS(net="alex")
    tensors = []
    for im in images:
        a = _to_array(im, (256, 256))  # HWC [0,1]
        t = torch.from_numpy(a).permute(2, 0, 1).unsqueeze(0) * 2 - 1  # [-1,1]
        tensors.append(t)
    with torch.no_grad():
        ds = [float(net(a, b)) for a, b in combinations(tensors, 2)]
    return sum(ds) / len(ds) if ds else 0.0


def clip_image_similarity(img_a, img_b) -> float | None:
    """Similitud CLIP imagen-imagen (preservación de identidad). Requiere open_clip."""
    try:
        import open_clip
        import torch
        from PIL import Image
    except Exception:
        return None
    model, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-B-32", pretrained="laion2b_s34b_b79k"
    )
    model.eval()

    def emb(x):
        if isinstance(x, str):
            x = Image.open(x)
        t = preprocess(x.convert("RGB")).unsqueeze(0)
        with torch.no_grad():
            f = model.encode_image(t)
        return f / f.norm(dim=-1, keepdim=True)

    a, b = emb(img_a), emb(img_b)
    return float((a @ b.T).item())


def identity_face(img_a, img_b) -> float | None:
    """Identidad facial: coseno entre embeddings de reconocimiento de rostro.

    Métrica de identidad más precisa que CLIP-I (que es similitud de imagen
    general). Detecta el rostro con MTCNN y compara embeddings de FaceNet
    (InceptionResnetV1, pesos VGGFace2) — la misma familia que ArcFace, pensada
    para identidad de personas. Requiere `facenet-pytorch` (se corre en Kaggle).

    Devuelve el coseno en [-1, 1] (↑ = misma persona) o None si no hay deps o no
    se detecta un rostro en alguna imagen.
    """
    try:
        import torch
        from facenet_pytorch import MTCNN, InceptionResnetV1
        from PIL import Image
    except Exception:
        return None
    mtcnn = MTCNN(image_size=160, post_process=True)
    model = InceptionResnetV1(pretrained="vggface2").eval()

    def emb(x):
        if isinstance(x, str):
            x = Image.open(x)
        face = mtcnn(x.convert("RGB"))
        if face is None:
            return None
        with torch.no_grad():
            f = model(face.unsqueeze(0))
        return f / f.norm(dim=-1, keepdim=True)

    a, b = emb(img_a), emb(img_b)
    if a is None or b is None:
        return None
    return float((a @ b.T).item())


def compute_fid(real_dir: str, gen_dir: str, min_images: int = 2000) -> float | None:
    """FID (calidad/realismo, ↓ mejor) entre dos carpetas de imágenes.

    Requiere torch-fidelity (se corre en Kaggle/Colab con GPU).

    Importante — escala: el FID estima la media y covarianza de los features de
    Inception, así que necesita MUCHAS imágenes por lado para ser estable
    (el paper original usa 50k; en la práctica conviene ≥ 2000). Con pocas
    imágenes el valor es muy sesgado y no es comparable. Por eso en este proyecto
    no se reportó un FID con la evaluación pequeña (10 rostros × 5 = 50 imágenes):
    para usarlo de verdad hay que generar variaciones de cientos de rostros y
    compararlas contra un subconjunto grande de CelebA-HQ real.

    Si cualquiera de las carpetas tiene menos de `min_images`, devuelve el valor
    pero avisa de que no es confiable.
    """
    try:
        from pathlib import Path

        from torch_fidelity import calculate_metrics
    except Exception:
        return None
    exts = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
    n_real = sum(1 for p in Path(real_dir).iterdir() if p.suffix.lower() in exts)
    n_gen = sum(1 for p in Path(gen_dir).iterdir() if p.suffix.lower() in exts)
    if min(n_real, n_gen) < min_images:
        print(
            f"[compute_fid] aviso: {n_real}/{n_gen} imágenes (< {min_images}); "
            "el FID no será confiable a esta escala."
        )
    m = calculate_metrics(input1=real_dir, input2=gen_dir, fid=True, verbose=False)
    return float(m["frechet_inception_distance"])


def summary_faithfulness(log_dict: dict, summary_text: str) -> dict:
    """Mide si el resumen del agente cita correctamente aceptadas/rechazadas.

    El agente está instruido para terminar con dos etiquetas explícitas
    ("ACEPTADAS: ..." y "RECHAZADAS: ..."). Esta función localiza esas dos
    secciones, extrae los números de variación de cada una y los compara con el
    log. A diferencia de un simple "¿aparece el número?", detecta cuando un id
    queda en la lista equivocada.

    Devuelve, entre otros, `faithful`: True solo si ambos conjuntos coinciden.
    """
    import re

    variations = log_dict.get("variations", [])
    n = len(variations)
    acc = sorted(v["id"] for v in variations if v["decision"] == "accepted")
    rej = sorted(v["id"] for v in variations if v["decision"] == "rejected")
    text = summary_text or ""
    low = text.lower()

    def _list_after(label_pat: str, other_pat: str):
        # Ancla en la ETIQUETA explícita ("Aceptadas:"/"Rechazadas:"), NO en el primer
        # "aceptada" que aparezca en la prosa, y acota a esa línea o hasta la otra etiqueta.
        m = re.search(label_pat, low)
        if not m:
            return None
        start = m.end()
        end = len(low)
        nl = low.find("\n", start)
        if nl != -1:
            end = min(end, nl)
        om = re.search(other_pat, low[start:])
        if om:
            end = min(end, start + om.start())
        return text[start:end]

    def _ids(section: str | None):
        if section is None:
            return None
        nums = {int(x) for x in re.findall(r"\d+", section)}
        return sorted(x for x in nums if 1 <= x <= n)

    acc_pat = r"aceptad[ao]s?\s*:"
    rej_pat = r"rechazad[ao]s?\s*:"
    parsed_acc = _ids(_list_after(acc_pat, rej_pat))
    parsed_rej = _ids(_list_after(rej_pat, acc_pat))
    parseable = parsed_acc is not None and parsed_rej is not None
    acc_ok = parseable and parsed_acc == acc
    rej_ok = parseable and parsed_rej == rej
    return {
        "n_variations": n,
        "log_accepted": acc,
        "log_rejected": rej,
        "parsed_accepted": parsed_acc,
        "parsed_rejected": parsed_rej,
        "parseable": parseable,
        "accepted_ok": acc_ok,
        "rejected_ok": rej_ok,
        "faithful": bool(acc_ok and rej_ok),
    }


_ESTILO = {"foto": "foto natural", "cine": "tono cine", "byn": "blanco y negro",
           "acuarela": "acuarela", "sunset": "atardecer"}


def decisions_as_text(log_dict: dict) -> str:
    """Convierte el registro en los 'hechos' de origen para verificar el resumen: una frase
    por variación con su estilo, su decisión y su motivo (o 'no indicó motivo'). Incluir el
    estilo evita falsos positivos: el resumen menciona el estilo, y debe estar respaldado."""
    es = {"accepted": "fue aceptada", "rejected": "fue rechazada", "pending": "sin decidir"}
    parts = []
    for v in log_dict.get("variations", []):
        estilo = _ESTILO.get((v.get("params") or {}).get("preset"), "")
        et = f" (estilo {estilo})" if estilo else ""
        motivo = (v.get("reason") or "").strip()
        m = f" El motivo fue: {motivo}." if motivo else " La persona no indicó motivo."
        parts.append(f"La variación {v['id']}{et} {es.get(v['decision'], v['decision'])}.{m}")
    return " ".join(parts)


def nli_faithfulness(source_text: str, summary_text: str,
                     model_name: str = "microsoft/deberta-large-mnli") -> float | None:
    """Faithfulness por entailment, estilo SummaC / Maynez et al. (2020): fracción de
    oraciones del resumen que el texto de origen *entail-a*. Una oración no respaldada por
    los hechos (p. ej. un motivo inventado) sale como 'neutral'/'contradiction' y baja el
    puntaje. La literatura muestra que el entailment correlaciona mejor con el juicio humano
    de fidelidad que ROUGE/BERTScore.

    Requiere transformers + torch (se corre en Kaggle/Colab). Devuelve None sin deps.
    """
    try:
        import re

        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
    except Exception:
        return None
    raw = (summary_text or "").replace("\n", ". ")
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", raw) if len(s.strip()) > 2]
    if not sents:
        return None
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name).eval()
    ent_ids = [i for i, lab in model.config.id2label.items() if "ENTAIL" in lab.upper()]
    ent_id = ent_ids[0] if ent_ids else 2
    entailed = 0
    for s in sents:
        enc = tok(source_text, s, return_tensors="pt", truncation=True, max_length=512)
        with torch.no_grad():
            entailed += int(int(model(**enc).logits[0].argmax()) == ent_id)
    return round(entailed / len(sents), 4)
