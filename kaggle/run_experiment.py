"""Experimento de generación para Kaggle (GPU T4). Script auto-contenido.

`scripts/kaggle_submit.py` inyecta CONFIG (reemplaza la línea marcada abajo). El script:
1) instala dependencias, 2) carga SD img2img (o img2img + ControlNet) con ajustes
GPU-safe, 3) por cada `variant_set` genera 5 variaciones de N imágenes de entrada,
4) mide diversidad (LPIPS par a par), identidad (CLIP-I y, más preciso, identidad
   facial ArcFace/facenet vs. la entrada) y adherencia al prompt (CLIP-T),
5) guarda `results.json` + grids de muestra en `/kaggle/working`.

ControlNet (opcional): si CONFIG["controlnet"]["enabled"], se condiciona la generación
con los bordes (Canny) de la imagen de entrada para fijar la estructura del rostro.
"""
CONFIG = {}  # <CONFIG_INJECTED_BY_SUBMIT>

import glob
import json
import os
import sys
from itertools import combinations
from pathlib import Path

WORK = Path("/kaggle/working")


def sh(cmd: str) -> None:
    print("+", cmd, flush=True)
    os.system(cmd)


def pip_install() -> None:
    sh(f"{sys.executable} -m pip install -q diffusers transformers accelerate "
       f"safetensors lpips open_clip_torch facenet-pytorch")


def device_settings():
    import torch

    if torch.cuda.is_available():
        return "cuda", torch.float16, True, torch.cuda.get_device_name(0)
    return "cpu", torch.float32, False, "cpu"


def find_inputs(n: int):
    files = []
    for e in ("*.jpg", "*.jpeg", "*.png"):
        files += glob.glob(f"/kaggle/input/**/{e}", recursive=True)
    return sorted(files)[:n]


def canny_image(img):
    """Bordes (Canny) de la imagen, como imagen RGB de 3 canales (control de ControlNet)."""
    import cv2
    import numpy as np
    from PIL import Image

    a = np.array(img.convert("RGB"))
    edges = cv2.Canny(a, 100, 200)
    edges = np.stack([edges, edges, edges], axis=-1)
    return Image.fromarray(edges)


def load_pipe(cfg, dev, dtype, slicing):
    cn = cfg.get("controlnet") or {}
    if cn.get("enabled"):
        from diffusers import ControlNetModel, StableDiffusionControlNetImg2ImgPipeline

        controlnet = ControlNetModel.from_pretrained(
            cn.get("model", "lllyasviel/sd-controlnet-canny"), torch_dtype=dtype
        )
        pipe = StableDiffusionControlNetImg2ImgPipeline.from_pretrained(
            cfg.get("model_id", "runwayml/stable-diffusion-v1-5"),
            controlnet=controlnet, torch_dtype=dtype, safety_checker=None,
        )
    else:
        from diffusers import StableDiffusionImg2ImgPipeline

        pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
            cfg.get("model_id", "runwayml/stable-diffusion-v1-5"),
            torch_dtype=dtype, safety_checker=None,
        )
    pipe = pipe.to(dev)
    if slicing:
        pipe.enable_attention_slicing()
        try:
            pipe.vae.enable_slicing()
        except Exception:
            pipe.enable_vae_slicing()
    return pipe


def _lpips_tensor(im, dev):
    import numpy as np
    import torch

    a = np.asarray(im.convert("RGB").resize((256, 256)), dtype="float32") / 255.0
    return (torch.from_numpy(a).permute(2, 0, 1).unsqueeze(0) * 2 - 1).to(dev)


def mean_pairwise_lpips(net, dev, images):
    import torch

    ts = [_lpips_tensor(im, dev) for im in images]
    with torch.no_grad():
        ds = [float(net(a, b)) for a, b in combinations(ts, 2)]
    return sum(ds) / len(ds) if ds else 0.0


def mean_clip_identity(model, preprocess, dev, ref, images):
    import torch

    def emb(x):
        t = preprocess(x.convert("RGB")).unsqueeze(0).to(dev)
        with torch.no_grad():
            f = model.encode_image(t)
        return f / f.norm(dim=-1, keepdim=True)

    r = emb(ref)
    sims = [float((r @ emb(im).T).item()) for im in images]
    return sum(sims) / len(sims) if sims else 0.0


def mean_clip_text(model, tokenizer, preprocess, dev, prompts, images):
    """CLIP-T: adherencia de cada variación a su prompt (cosine imagen-texto)."""
    import torch

    toks = tokenizer(prompts).to(dev)
    with torch.no_grad():
        tf = model.encode_text(toks)
        tf = tf / tf.norm(dim=-1, keepdim=True)
    sims = []
    for k, im in enumerate(images):
        t = preprocess(im.convert("RGB")).unsqueeze(0).to(dev)
        with torch.no_grad():
            f = model.encode_image(t)
            f = f / f.norm(dim=-1, keepdim=True)
        sims.append(float((tf[k] @ f[0]).item()))
    return sum(sims) / len(sims) if sims else 0.0


def load_face_model(dev):
    """Identidad facial: MTCNN (detección) + InceptionResnetV1 (embedding VGGFace2)."""
    from facenet_pytorch import MTCNN, InceptionResnetV1

    mtcnn = MTCNN(image_size=160, post_process=True, device=dev)
    resnet = InceptionResnetV1(pretrained="vggface2").eval().to(dev)
    return mtcnn, resnet


def _face_emb(mtcnn, resnet, dev, im):
    import torch

    face = mtcnn(im.convert("RGB"))
    if face is None:
        return None
    with torch.no_grad():
        f = resnet(face.unsqueeze(0).to(dev))
    return f / f.norm(dim=-1, keepdim=True)


def mean_face_identity(mtcnn, resnet, dev, ref, images):
    """Identidad facial (familia ArcFace): coseno medio entre el rostro de entrada y
    cada variación. Más preciso que CLIP-I. None si no se detecta rostro en la entrada."""
    r = _face_emb(mtcnn, resnet, dev, ref)
    if r is None:
        return None
    sims = []
    for im in images:
        e = _face_emb(mtcnn, resnet, dev, im)
        if e is not None:
            sims.append(float((r @ e.T).item()))
    return sum(sims) / len(sims) if sims else None


def main():
    pip_install()
    from PIL import Image
    import torch

    dev, dtype, slicing, gpu = device_settings()
    print(f"Dispositivo={dev} | GPU={gpu} | dtype={dtype}", flush=True)
    if dev == "cuda":
        print("torch arch list:", torch.cuda.get_arch_list(), flush=True)

    steps = int(CONFIG.get("num_inference_steps", 25))
    n_inputs = int(CONFIG.get("num_inputs", 3))
    cn_enabled = bool((CONFIG.get("controlnet") or {}).get("enabled"))
    cn_default_scale = float((CONFIG.get("controlnet") or {}).get("conditioning_scale", 0.8))
    print(f"ControlNet: {'ON' if cn_enabled else 'OFF'}", flush=True)

    inputs = find_inputs(n_inputs)
    print("Imágenes de entrada:", inputs, flush=True)
    if not inputs:
        print("ADVERTENCIA: no se hallaron imágenes en /kaggle/input. Adjunta un dataset de rostros.")

    pipe = load_pipe(CONFIG, dev, dtype, slicing)

    import lpips as lpips_lib
    lpips_net = lpips_lib.LPIPS(net="alex").to(dev)

    import open_clip
    clip_model, _, clip_pre = open_clip.create_model_and_transforms(
        "ViT-B-32", pretrained="laion2b_s34b_b79k"
    )
    clip_model = clip_model.to(dev).eval()
    clip_tok = open_clip.get_tokenizer("ViT-B-32")

    try:
        mtcnn, face_resnet = load_face_model(dev)
        face_ok = True
        print("Identidad facial (ArcFace/facenet): ON", flush=True)
    except Exception as e:
        mtcnn = face_resnet = None
        face_ok = False
        print("Identidad facial no disponible:", e, flush=True)

    results = {
        "experiment_id": CONFIG.get("experiment_id"),
        "gpu": gpu,
        "model_id": CONFIG.get("model_id", "runwayml/stable-diffusion-v1-5"),
        "controlnet": cn_enabled,
        "num_inference_steps": steps,
        "variant_sets": [],
    }

    for vs in CONFIG.get("variant_sets", []):
        name, presets = vs["name"], vs["presets"]
        cn_scale = float(vs.get("conditioning_scale", cn_default_scale))
        print(f"\n=== variant_set: {name} (cn_scale={cn_scale if cn_enabled else 'n/a'}) ===", flush=True)
        per_input = []
        for k, path in enumerate(inputs):
            img = Image.open(path).convert("RGB").resize((512, 512))
            ctrl = canny_image(img) if cn_enabled else None
            variations = []
            for p in presets:
                g = torch.Generator(device=dev).manual_seed(int(p["seed"]))
                kwargs = dict(
                    prompt=p["prompt"],
                    negative_prompt=p.get("negative_prompt", "lowres, deformed, blurry, disfigured"),
                    image=img,
                    strength=float(p["strength"]),
                    guidance_scale=float(p["guidance_scale"]),
                    num_inference_steps=steps,
                    generator=g,
                )
                if cn_enabled:
                    kwargs["control_image"] = ctrl
                    kwargs["controlnet_conditioning_scale"] = cn_scale
                variations.append(pipe(**kwargs).images[0])
            div = mean_pairwise_lpips(lpips_net, dev, variations)
            idt = mean_clip_identity(clip_model, clip_pre, dev, img, variations)
            clt = mean_clip_text(clip_model, clip_tok, clip_pre, dev,
                                 [p["prompt"] for p in presets], variations)
            arc = mean_face_identity(mtcnn, face_resnet, dev, img, variations) if face_ok else None
            per_input.append({
                "input": os.path.basename(path),
                "diversity_lpips": round(div, 4),
                "identity_clip_i": round(idt, 4),
                "adherence_clip_t": round(clt, 4),
                "identity_arcface": round(arc, 4) if arc is not None else None,
            })
            print(f"  [{name}] {os.path.basename(path)} -> div={div:.4f} id={idt:.4f} "
                  f"clipT={clt:.4f} arc={arc if arc is None else round(arc, 4)}", flush=True)
            if k == 0:
                grid = Image.new("RGB", (512 * len(variations), 512))
                for j, v in enumerate(variations):
                    grid.paste(v.resize((512, 512)), (512 * j, 0))
                grid.save(WORK / f"grid_{name}.png")

        n = max(1, len(per_input))
        agg = {
            "mean_diversity_lpips": round(sum(d["diversity_lpips"] for d in per_input) / n, 4),
            "mean_identity_clip_i": round(sum(d["identity_clip_i"] for d in per_input) / n, 4),
            "mean_adherence_clip_t": round(sum(d["adherence_clip_t"] for d in per_input) / n, 4),
        }
        arc_vals = [d["identity_arcface"] for d in per_input if d.get("identity_arcface") is not None]
        agg["mean_identity_arcface"] = round(sum(arc_vals) / len(arc_vals), 4) if arc_vals else None
        results["variant_sets"].append({"name": name, "aggregate": agg, "per_input": per_input})
        print(f"  >> {name} agregado: {agg}", flush=True)

    (WORK / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print("\nGuardado /kaggle/working/results.json", flush=True)
    print(json.dumps(results, indent=2, ensure_ascii=False))


main()
