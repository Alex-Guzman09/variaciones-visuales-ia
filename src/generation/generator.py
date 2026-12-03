"""Módulo generativo: produce exactamente cinco variaciones de una imagen.

- Real: Stable Diffusion img2img con ajustes GPU-safe (fp16, attention/vae slicing).
- `dry_run=True`: genera variaciones-placeholder con transformaciones PIL (sin GPU
  ni modelo), para probar la interfaz y el pipeline completo sin credenciales.

Las 5 variaciones se definen con `DEFAULT_PRESETS` (strength/guidance/seed/prompt
distintos) → diversas pero reconocibles. La diversidad real se mide con LPIPS.
"""
from __future__ import annotations

# 5 presets = config elegida por el loop de auto-mejora (exp_003 / estilo_s055):
# strength moderado (0.55) + variedad de estilo en los prompts da el mejor
# equilibrio diversidad/identidad. Ver docs/04 §B.3.
DEFAULT_PRESETS = [
    {"preset": "foto",     "strength": 0.55, "guidance_scale": 7.5, "seed": 11,
     "prompt": "portrait photo, natural daylight, realistic"},
    {"preset": "cine",     "strength": 0.55, "guidance_scale": 7.5, "seed": 22,
     "prompt": "portrait, warm cinematic film look, bokeh"},
    {"preset": "byn",      "strength": 0.55, "guidance_scale": 7.5, "seed": 33,
     "prompt": "portrait, classic black and white photography, high contrast"},
    {"preset": "acuarela", "strength": 0.55, "guidance_scale": 7.5, "seed": 44,
     "prompt": "portrait, soft watercolor painting style"},
    {"preset": "sunset",   "strength": 0.55, "guidance_scale": 7.5, "seed": 55,
     "prompt": "portrait, vivid golden sunset backlight, colorful"},
]

NEGATIVE_PROMPT = "lowres, deformed, blurry, disfigured, extra limbs"
IMG_SIZE = (512, 512)


class Generator:
    def __init__(
        self,
        model_id: str = "runwayml/stable-diffusion-v1-5",
        dry_run: bool = False,
        presets: list[dict] | None = None,
        controlnet: dict | None = None,
    ):
        # controlnet: None o {"model": "...", "conditioning_scale": 0.8}
        self.model_id = model_id
        self.dry_run = dry_run
        self.presets = presets or DEFAULT_PRESETS
        self.controlnet = controlnet
        self._pipe = None

    # ------------------------------------------------------------------ API
    def generate_variations(self, image, n: int = 5):
        """Devuelve lista de (PIL.Image, params) con exactamente `n` variaciones."""
        presets = self.presets[:n]
        if len(presets) != n:
            raise ValueError(f"se necesitan {n} presets, hay {len(presets)}")
        img = self._open(image)
        if self.dry_run:
            return [(self._placeholder(img, p), p) for p in presets]
        return self._generate_real(img, presets)

    # ----------------------------------------------------------- utilidades
    @staticmethod
    def _open(image):
        from PIL import Image

        if isinstance(image, str):
            image = Image.open(image)
        return image.convert("RGB").resize(IMG_SIZE)

    def _placeholder(self, img, preset):
        """Variación-placeholder (sin GPU): transformaciones deterministas por preset."""
        from PIL import ImageEnhance, ImageOps

        s = preset["strength"]
        seed = preset["seed"]
        out = ImageEnhance.Color(img).enhance(0.4 + s)              # saturación
        out = ImageEnhance.Brightness(out).enhance(0.8 + 0.4 * ((seed % 5) / 5))
        out = ImageEnhance.Contrast(out).enhance(0.8 + s / 2)
        if seed % 2 == 0:
            out = ImageOps.mirror(out)
        if "frio" in preset["preset"] or "dramatico" in preset["preset"]:
            out = ImageOps.autocontrast(out)
        return out

    @staticmethod
    def _canny(img):
        """Bordes (Canny) de la imagen como RGB de 3 canales (control de ControlNet)."""
        import cv2
        import numpy as np
        from PIL import Image

        e = cv2.Canny(np.array(img.convert("RGB")), 100, 200)
        return Image.fromarray(np.stack([e, e, e], axis=-1))

    def _get_pipe(self):
        if self._pipe is not None:
            return self._pipe
        import torch

        from ..utils.config import device_settings

        ds = device_settings()
        dtype = ds["dtype"] or torch.float32
        if self.controlnet:
            from diffusers import ControlNetModel, StableDiffusionControlNetImg2ImgPipeline

            cn = ControlNetModel.from_pretrained(
                self.controlnet.get("model", "lllyasviel/sd-controlnet-canny"), torch_dtype=dtype
            )
            pipe = StableDiffusionControlNetImg2ImgPipeline.from_pretrained(
                self.model_id, controlnet=cn, torch_dtype=dtype, safety_checker=None
            )
        else:
            from diffusers import StableDiffusionImg2ImgPipeline

            pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
                self.model_id, torch_dtype=dtype, safety_checker=None  # ver nota ética en docs/05
            )
        pipe = pipe.to(ds["device"])
        if ds["slicing"]:
            pipe.enable_attention_slicing()
            try:
                pipe.vae.enable_slicing()
            except Exception:
                pipe.enable_vae_slicing()
        self._pipe = pipe
        return pipe

    def _generate_real(self, img, presets):
        import torch

        from ..utils.config import device_settings

        ds = device_settings()
        pipe = self._get_pipe()
        ctrl = self._canny(img) if self.controlnet else None
        cn_scale = float(self.controlnet.get("conditioning_scale", 0.8)) if self.controlnet else None
        out = []
        for p in presets:
            gen = torch.Generator(device=ds["device"]).manual_seed(int(p["seed"]))
            kwargs = dict(
                prompt=p["prompt"],
                negative_prompt=NEGATIVE_PROMPT,
                image=img,
                strength=float(p["strength"]),
                guidance_scale=float(p["guidance_scale"]),
                num_inference_steps=int(p.get("num_inference_steps", 30)),
                generator=gen,
            )
            if self.controlnet:
                kwargs["control_image"] = ctrl
                kwargs["controlnet_conditioning_scale"] = cn_scale
            out.append((pipe(**kwargs).images[0], p))
        return out
