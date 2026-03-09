"""
ComfyUI API client for WAN2.2 I2V video generation.

Workflow:
  WanVideoLoraSelect(lora)
       ↓ (lora)
  WanVideoModelLoader(safetensors, lora=↑)
  WanVideoVAELoader
  LoadWanVideoT5TextEncoder → WanVideoTextEncode
  LoadImage → WanVideoImageToVideoEncode
       ↓ (image_embeds + text_embeds)
  WanVideoSampler → WanVideoDecode → VHS_VideoCombine → MP4
"""
import io
import random
import time
import uuid
from pathlib import Path
from typing import Optional

import httpx
from PIL import Image

_client: Optional[httpx.Client] = None
_config: Optional[dict] = None


def init(config: dict):
    global _client, _config
    port = config["comfyui"]["port"]
    _client = httpx.Client(base_url=f"http://localhost:{port}", timeout=60.0)
    _config = config


def _c() -> httpx.Client:
    if _client is None:
        raise RuntimeError("comfyui_client not initialized — call init(config) first")
    return _client


# ── health ────────────────────────────────────────────────────────────────────

def check_health() -> bool:
    try:
        _c().get("/system_stats")
        return True
    except Exception:
        return False


# ── image upload ──────────────────────────────────────────────────────────────

def upload_image(img: Image.Image) -> str:
    """Upload a PIL image to ComfyUI's input folder; return the stored filename."""
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    resp = _c().post(
        "/upload/image",
        files={"image": ("picfi_input.png", buf, "image/png")},
    )
    resp.raise_for_status()
    return resp.json()["name"]


# ── workflow builder ──────────────────────────────────────────────────────────

def _build_workflow(
    model_file: str,
    lora_file: Optional[str],
    lora_strength: float,
    vae_file: str,
    t5_file: str,
    t5_dtype: str,
    image_filename: str,
    pos_prompt: str,
    neg_prompt: str,
    width: int,
    height: int,
    num_frames: int,
    steps: int,
    cfg: float,
    seed: int,
    scheduler: str,
    fps: int,
) -> dict:
    if seed < 0:
        seed = random.randint(0, 2 ** 32 - 1)

    # Node 1: optional LoRA selector — conditionally wired into model loader
    wf = {}

    if lora_file:
        wf["10"] = {
            "class_type": "WanVideoLoraSelect",
            "inputs": {
                "lora": lora_file,
                "strength": lora_strength,
            },
        }
        model_lora_input = {"lora": ["10", 0]}
    else:
        model_lora_input = {}

    # Node 1: load safetensors model
    wf["1"] = {
        "class_type": "WanVideoModelLoader",
        "inputs": {
            "model": model_file,
            "base_precision": "fp8_e4m3fn",   # fp8 model — pass through as-is
            "quantization": "disabled",
            "load_device": "offload_device",
            "attention_mode": "sdpa",
            **model_lora_input,
        },
    }

    wf.update({
        # 2 — VAE
        "2": {
            "class_type": "WanVideoVAELoader",
            "inputs": {
                "model_name": vae_file,
                "precision": "bf16",
            },
        },
        # 3 — T5 text encoder
        "3": {
            "class_type": "LoadWanVideoT5TextEncoder",
            "inputs": {
                "model": t5_file,
                "dtype": t5_dtype,
            },
        },
        # 4 — Encode prompts
        "4": {
            "class_type": "WanVideoTextEncode",
            "inputs": {
                "positive_prompt": pos_prompt,
                "negative_prompt": neg_prompt,
                "t5": ["3", 0],
                "force_offload": True,
            },
        },
        # 5 — Load input image
        "5": {
            "class_type": "LoadImage",
            "inputs": {
                "image": image_filename,
            },
        },
        # 6 — I2V image conditioning
        "6": {
            "class_type": "WanVideoImageToVideoEncode",
            "inputs": {
                "width": width,
                "height": height,
                "num_frames": num_frames,
                "noise_aug_strength": 0.0,
                "start_latent_strength": 1.0,
                "end_latent_strength": 1.0,
                "force_offload": True,
                "vae": ["2", 0],
                "start_image": ["5", 0],
            },
        },
        # 7 — Sample
        "7": {
            "class_type": "WanVideoSampler",
            "inputs": {
                "model": ["1", 0],
                "image_embeds": ["6", 0],
                "text_embeds": ["4", 0],
                "steps": steps,
                "cfg": cfg,
                "shift": 5.0,
                "seed": seed,
                "force_offload": True,
                "scheduler": scheduler,
                "riflex_freq_index": 0,
            },
        },
        # 8 — Decode
        "8": {
            "class_type": "WanVideoDecode",
            "inputs": {
                "vae": ["2", 0],
                "samples": ["7", 0],
                "enable_vae_tiling": False,
                "tile_x": 272,
                "tile_y": 272,
                "tile_stride_x": 144,
                "tile_stride_y": 128,
            },
        },
        # 9 — Export MP4
        "9": {
            "class_type": "VHS_VideoCombine",
            "inputs": {
                "images": ["8", 0],
                "frame_rate": fps,
                "loop_count": 0,
                "video_format": "h264-mp4",
                "save_output": True,
                "filename_prefix": "picfi_",
                "pingpong": False,
            },
        },
    })

    return wf


# ── main inference call ───────────────────────────────────────────────────────

def img2video(
    img: Image.Image,
    pos_prompt: str,
    neg_prompt: str = "",
    width: int = 832,
    height: int = 480,
    steps: Optional[int] = None,
    cfg: Optional[float] = None,
    seed: int = -1,
    model_file: Optional[str] = None,
    lora_file: Optional[str] = None,
    num_frames: Optional[int] = None,
) -> Path:
    """Generate a video from an image via ComfyUI. Returns local output path."""
    cfg_c = _config["comfyui"]

    if model_file is None:
        model_file = cfg_c["model_high"]
    if lora_file is None:
        lora_file = cfg_c.get("lora_high")  # None = no LoRA
    if steps is None:
        steps = cfg_c.get("default_steps", 4)
    if cfg is None:
        cfg = cfg_c.get("default_cfg", 1.0)
    if num_frames is None:
        num_frames = cfg_c.get("num_frames", 81)

    img_filename = upload_image(img.resize((width, height)))

    workflow = _build_workflow(
        model_file=model_file,
        lora_file=lora_file,
        lora_strength=cfg_c.get("lora_strength", 1.0),
        vae_file=cfg_c["vae"],
        t5_file=cfg_c["t5_encoder"],
        t5_dtype=cfg_c.get("t5_dtype", "fp8_e4m3fn"),
        image_filename=img_filename,
        pos_prompt=pos_prompt,
        neg_prompt=neg_prompt,
        width=width,
        height=height,
        num_frames=num_frames,
        steps=steps,
        cfg=cfg,
        seed=seed,
        scheduler=cfg_c.get("scheduler", "unipc"),
        fps=cfg_c.get("fps", 16),
    )

    resp = _c().post("/prompt", json={"prompt": workflow})
    resp.raise_for_status()
    prompt_id = resp.json()["prompt_id"]
    print(f"[comfyui_client] Queued {prompt_id}  model={model_file}  lora={lora_file}  steps={steps}")

    timeout = _config["services"].get("wan22_inference_timeout", 600)
    deadline = time.time() + timeout
    while time.time() < deadline:
        hist_resp = _c().get(f"/history/{prompt_id}")
        if hist_resp.status_code == 200:
            hist = hist_resp.json()
            if prompt_id in hist:
                result = hist[prompt_id]
                status = result.get("status", {})
                if status.get("status_str") == "error":
                    msgs = [m.get("details", "") for m in status.get("messages", [])]
                    raise RuntimeError(f"ComfyUI error: {'; '.join(msgs)}")

                for node_out in result.get("outputs", {}).values():
                    gifs = node_out.get("gifs", [])
                    if gifs:
                        vid_info = gifs[0]
                        params = {"filename": vid_info["filename"], "type": "output"}
                        if vid_info.get("subfolder"):
                            params["subfolder"] = vid_info["subfolder"]
                        dl = _c().get("/view", params=params, timeout=120.0)
                        dl.raise_for_status()
                        out_dir = Path(_config["paths"]["outputs_dir"])
                        out_dir.mkdir(parents=True, exist_ok=True)
                        out_path = out_dir / f"video_{uuid.uuid4().hex[:8]}.mp4"
                        out_path.write_bytes(dl.content)
                        print(f"[comfyui_client] Saved: {out_path}")
                        return out_path

                raise RuntimeError("ComfyUI prompt completed but produced no video output")

        time.sleep(3)

    raise TimeoutError(f"ComfyUI inference timed out after {timeout}s")


# ── model/lora helpers (used by app.py) ──────────────────────────────────────

def model_high() -> str:
    return _config["comfyui"]["model_high"]

def model_low() -> str:
    return _config["comfyui"]["model_low"]

def lora_high() -> Optional[str]:
    return _config["comfyui"].get("lora_high")

def lora_low() -> Optional[str]:
    return _config["comfyui"].get("lora_low")
