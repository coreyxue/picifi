"""
Synchronous client for the Automatic1111 WebUI API.
Uses httpx (sync) because Gradio event handlers are synchronous.
"""
import base64
import io
from typing import Optional

import httpx
from PIL import Image


_BASE_URL = "http://localhost:7860"
_TIMEOUT = 300.0  # seconds — long enough for slow GPU inference

_client = httpx.Client(base_url=_BASE_URL, timeout=_TIMEOUT)


# ── helpers ───────────────────────────────────────────────────────────────────

def _encode_image(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def _decode_image(b64: str) -> Image.Image:
    data = base64.b64decode(b64)
    return Image.open(io.BytesIO(data)).convert("RGB")


def _post(endpoint: str, payload: dict) -> dict:
    resp = _client.post(endpoint, json=payload)
    resp.raise_for_status()
    return resp.json()


def _get(endpoint: str) -> dict:
    resp = _client.get(endpoint)
    resp.raise_for_status()
    return resp.json()


# ── public API ────────────────────────────────────────────────────────────────

def check_health() -> bool:
    """Return True if A1111 is up and responding."""
    try:
        _get("/sdapi/v1/progress")
        return True
    except Exception:
        return False


def get_models() -> list[str]:
    """Return list of checkpoint titles available in A1111."""
    try:
        data = _get("/sdapi/v1/sd-models")
        return [m["title"] for m in data]
    except Exception:
        return []


def set_model(model_name: str):
    """Switch the active SD checkpoint."""
    _post("/sdapi/v1/options", {"sd_model_checkpoint": model_name})


def txt2img(
    prompt: str,
    negative_prompt: str = "",
    width: int = 512,
    height: int = 512,
    steps: int = 28,
    cfg_scale: float = 7.0,
    sampler_name: str = "DPM++ 2M Karras",
    seed: int = -1,
) -> Image.Image:
    """Generate an image from text and return a PIL Image."""
    payload = {
        "prompt": prompt,
        "negative_prompt": negative_prompt,
        "width": width,
        "height": height,
        "steps": steps,
        "cfg_scale": cfg_scale,
        "sampler_name": sampler_name,
        "seed": seed,
    }
    data = _post("/sdapi/v1/txt2img", payload)
    return _decode_image(data["images"][0])


def img2img_inpaint(
    image: Image.Image,
    mask: Image.Image,
    prompt: str,
    negative_prompt: str = "",
    width: Optional[int] = None,
    height: Optional[int] = None,
    steps: int = 28,
    cfg_scale: float = 7.0,
    sampler_name: str = "DPM++ 2M Karras",
    inpaint_fill: int = 1,
    denoising_strength: float = 0.75,
) -> Image.Image:
    """Inpaint a masked region and return a PIL Image."""
    if width is None:
        width = image.width
    if height is None:
        height = image.height

    payload = {
        "init_images": [_encode_image(image)],
        "mask": _encode_image(mask),
        "mask_blur": 4,
        "inpainting_fill": inpaint_fill,
        "inpaint_full_res": True,
        "prompt": prompt,
        "negative_prompt": negative_prompt,
        "steps": steps,
        "cfg_scale": cfg_scale,
        "sampler_name": sampler_name,
        "width": width,
        "height": height,
        "denoising_strength": denoising_strength,
    }
    data = _post("/sdapi/v1/img2img", payload)
    return _decode_image(data["images"][0])


def unload_model():
    """Unload the current checkpoint from VRAM (frees ~4 GB)."""
    try:
        _post("/sdapi/v1/unload-checkpoint", {})
    except Exception as e:
        print(f"[a1111_client] unload_model warning: {e}")


def reload_model():
    """Reload the last-used checkpoint back into VRAM."""
    try:
        _post("/sdapi/v1/reload-checkpoint", {})
    except Exception as e:
        print(f"[a1111_client] reload_model warning: {e}")
