"""
WAN2.2 persistent worker — diffusers backend, fully local model loading.
Runs in the wan22 venv. No ComfyUI dependency. No HF weight downloads.

On first run: downloads configs/tokenizer/preprocessors (~few MB) from HF
              into config_cache_dir.  No weight files are downloaded.
All heavy weights (transformer, VAE, T5, image_encoder) are loaded from
local safetensors paths supplied via CLI args (ComfyUI model folder).

Protocol (stdin/stdout JSON lines):
  Request : {"image":"path","prompt":"...","negative_prompt":"...",
             "size":"832*480","save_file":"out.mp4",
             "steps":4,"cfg":1.0,"seed":-1,"num_frames":81,"fps":16}
  Response: {"status":"ok","output":"path/to/out.mp4"}
         or {"status":"error","message":"..."}

Print READY\\n to stdout when the pipeline is loaded and LoRA fused.
"""
import argparse
import json
import sys
from pathlib import Path


def parse_args():
    p = argparse.ArgumentParser(description="WAN2.2 diffusers worker (local weights)")
    # Config/tokenizer source (HF model ID — only metadata downloaded, no weights)
    p.add_argument("--model_id", required=True,
                   help="HuggingFace model ID used ONLY for config/tokenizer download")
    p.add_argument("--config_cache_dir", default=None,
                   help="Directory to cache HF configs/tokenizers (~few MB, one-time)")
    # Local weight files
    p.add_argument("--transformer_path", required=True,
                   help="Local path to transformer .safetensors (e.g. ComfyUI diffusion_models/)")
    p.add_argument("--vae_path", required=True,
                   help="Local path to VAE .safetensors (e.g. ComfyUI vae/)")
    p.add_argument("--t5_path", required=True,
                   help="Local path to T5 text encoder .safetensors (e.g. ComfyUI text_encoders/)")
    p.add_argument("--image_encoder_path", default=None,
                   help="Local path to CLIP/SigLIP image encoder .safetensors (optional)")
    # LoRA
    p.add_argument("--lora_path", default=None,
                   help="Local path to LoRA .safetensors file (optional)")
    p.add_argument("--lora_strength", type=float, default=1.0)
    # Runtime options
    p.add_argument("--torch_dtype", default="bfloat16",
                   choices=["bfloat16", "float16", "float32"])
    p.add_argument("--cpu_offload", action="store_true", default=True)
    return p.parse_args()


def _to_dtype(state_dict: dict, dtype) -> dict:
    """Cast all float tensors in a state dict to *dtype* (handles fp8 → bf16/f16)."""
    import torch
    out = {}
    for k, v in state_dict.items():
        if v.is_floating_point():
            out[k] = v.to(dtype)
        else:
            out[k] = v
    return out


def _load_component_from_config(config_dir: Path, component_name: str,
                                 weight_path: str, dtype, model_cls):
    """Instantiate *model_cls* from config JSON then load local safetensors weights."""
    from safetensors.torch import load_file

    comp_cfg_dir = config_dir / component_name
    print(f"[wan22_worker]   config  : {comp_cfg_dir}", file=sys.stderr, flush=True)
    print(f"[wan22_worker]   weights : {weight_path}", file=sys.stderr, flush=True)

    model = model_cls.from_config(comp_cfg_dir)
    sd = _to_dtype(load_file(weight_path), dtype)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if missing:
        print(f"[wan22_worker]   WARNING {component_name}: {len(missing)} missing keys",
              file=sys.stderr, flush=True)
    if unexpected:
        print(f"[wan22_worker]   WARNING {component_name}: {len(unexpected)} unexpected keys",
              file=sys.stderr, flush=True)
    model = model.to(dtype)
    del sd
    return model


def load_pipeline(args):
    import torch
    from huggingface_hub import snapshot_download

    dtype_map = {
        "bfloat16": torch.bfloat16,
        "float16":  torch.float16,
        "float32":  torch.float32,
    }
    dtype = dtype_map[args.torch_dtype]

    # ── Step 1: Download configs / tokenizer / preprocessors (no weights) ─────
    print(f"[wan22_worker] Fetching config for {args.model_id} (weights excluded)…",
          file=sys.stderr, flush=True)
    config_dir = Path(snapshot_download(
        args.model_id,
        cache_dir=args.config_cache_dir,
        ignore_patterns=["*.safetensors", "*.bin", "*.pt", "*.gguf",
                         "*.ot", "*.msgpack", "flax_model*", "tf_model*",
                         "rust_model*", "onnx*"],
    ))
    print(f"[wan22_worker] Config dir: {config_dir}", file=sys.stderr, flush=True)

    # ── Step 2: Transformer ───────────────────────────────────────────────────
    print("[wan22_worker] Loading transformer…", file=sys.stderr, flush=True)
    from diffusers.models.transformers.transformer_wan import WanTransformer3DModel
    transformer = _load_component_from_config(
        config_dir, "transformer", args.transformer_path, dtype, WanTransformer3DModel
    )

    # ── Step 3: VAE ───────────────────────────────────────────────────────────
    print("[wan22_worker] Loading VAE…", file=sys.stderr, flush=True)
    from diffusers.models.autoencoders.autoencoder_kl_wan import AutoencoderKLWan
    vae = _load_component_from_config(
        config_dir, "vae", args.vae_path, dtype, AutoencoderKLWan
    )

    # ── Step 4: T5 text encoder ───────────────────────────────────────────────
    print("[wan22_worker] Loading T5 encoder…", file=sys.stderr, flush=True)
    from transformers import UMT5EncoderModel, AutoTokenizer
    text_encoder = _load_component_from_config(
        config_dir, "text_encoder", args.t5_path, dtype, UMT5EncoderModel
    )
    tokenizer = AutoTokenizer.from_pretrained(config_dir / "tokenizer")

    # ── Step 5: Scheduler ─────────────────────────────────────────────────────
    from diffusers import FlowMatchUniPCMultistepScheduler
    try:
        scheduler = FlowMatchUniPCMultistepScheduler.from_pretrained(
            config_dir / "scheduler"
        )
    except Exception:
        from diffusers import UniPCMultistepScheduler
        scheduler = UniPCMultistepScheduler.from_pretrained(config_dir / "scheduler")
    print(f"[wan22_worker] Scheduler: {type(scheduler).__name__}", file=sys.stderr, flush=True)

    # ── Step 6: Image encoder (CLIP / SigLIP for I2V) ─────────────────────────
    print("[wan22_worker] Loading image encoder…", file=sys.stderr, flush=True)
    from transformers import CLIPVisionModelWithProjection, CLIPImageProcessor
    image_encoder_cfg_dir = config_dir / "image_encoder"

    if args.image_encoder_path and Path(args.image_encoder_path).exists():
        # Load from local ComfyUI clip_vision file
        from safetensors.torch import load_file
        image_encoder = CLIPVisionModelWithProjection.from_config(image_encoder_cfg_dir)
        sd = _to_dtype(load_file(args.image_encoder_path), dtype)
        image_encoder.load_state_dict(sd, strict=False)
        image_encoder = image_encoder.to(dtype)
        del sd
        print(f"[wan22_worker]   weights : {args.image_encoder_path}",
              file=sys.stderr, flush=True)
    else:
        # Image encoder weights are small (~400MB); download once via from_pretrained
        print("[wan22_worker]   image_encoder_path not set — downloading from HF…",
              file=sys.stderr, flush=True)
        image_encoder = CLIPVisionModelWithProjection.from_pretrained(
            image_encoder_cfg_dir if (image_encoder_cfg_dir / "model.safetensors").exists()
            else args.model_id + "/image_encoder" if args.model_id else str(image_encoder_cfg_dir),
            torch_dtype=dtype,
            cache_dir=args.config_cache_dir,
        )

    # Image processor (preprocessor_config.json, no weights)
    img_proc_dir = config_dir / "image_processor"
    if not img_proc_dir.exists():
        img_proc_dir = config_dir  # fallback: some repos put it at root
    image_processor = CLIPImageProcessor.from_pretrained(img_proc_dir)

    # ── Step 7: Build pipeline ────────────────────────────────────────────────
    print("[wan22_worker] Assembling pipeline…", file=sys.stderr, flush=True)
    from diffusers import WanImageToVideoPipeline
    pipe = WanImageToVideoPipeline(
        vae=vae,
        text_encoder=text_encoder,
        tokenizer=tokenizer,
        transformer=transformer,
        scheduler=scheduler,
        image_encoder=image_encoder,
        image_processor=image_processor,
    )

    # ── Step 8: LoRA ──────────────────────────────────────────────────────────
    if args.lora_path:
        lora_path = Path(args.lora_path)
        if not lora_path.exists():
            print(f"[wan22_worker] WARNING: LoRA not found: {lora_path}",
                  file=sys.stderr, flush=True)
        else:
            print(f"[wan22_worker] Loading LoRA: {lora_path.name}  "
                  f"strength={args.lora_strength}", file=sys.stderr, flush=True)
            pipe.load_lora_weights(str(lora_path.parent), weight_name=lora_path.name)
            pipe.fuse_lora(lora_scale=args.lora_strength)
            print("[wan22_worker] LoRA fused.", file=sys.stderr, flush=True)

    # ── Step 9: Device placement ──────────────────────────────────────────────
    if args.cpu_offload:
        pipe.enable_model_cpu_offload()
    else:
        pipe.to("cuda")

    return pipe


def run_inference(pipe, request: dict) -> str:
    import torch
    from diffusers.utils import export_to_video
    from PIL import Image

    image_path = request["image"]
    prompt     = request["prompt"]
    neg_prompt = request.get("negative_prompt", "")
    size_str   = request["size"]
    save_file  = request["save_file"]
    steps      = int(request.get("steps", 4))
    cfg        = float(request.get("cfg", 1.0))
    seed       = int(request.get("seed", -1))
    num_frames = int(request.get("num_frames", 81))
    fps        = int(request.get("fps", 16))

    w, h = (int(x) for x in size_str.split("*"))
    image = Image.open(image_path).convert("RGB").resize((w, h))

    generator = None
    if seed >= 0:
        generator = torch.Generator(device="cpu").manual_seed(seed)

    output = pipe(
        image=image,
        prompt=prompt,
        negative_prompt=neg_prompt,
        height=h,
        width=w,
        num_frames=num_frames,
        num_inference_steps=steps,
        guidance_scale=cfg,
        generator=generator,
    )

    frames = output.frames[0]
    Path(save_file).parent.mkdir(parents=True, exist_ok=True)
    export_to_video(frames, save_file, fps=fps)
    return save_file


def main():
    args = parse_args()

    try:
        pipe = load_pipeline(args)
    except Exception as e:
        import traceback
        tb = traceback.format_exc()
        print(json.dumps({"status": "error", "message": f"Pipeline load failed: {e}\n{tb}"}),
              flush=True)
        sys.exit(1)

    print("READY", flush=True)
    print("[wan22_worker] Ready. Waiting for requests…", file=sys.stderr, flush=True)

    for raw_line in sys.stdin:
        raw_line = raw_line.strip()
        if not raw_line:
            continue
        try:
            request = json.loads(raw_line)
            output_path = run_inference(pipe, request)
            print(json.dumps({"status": "ok", "output": output_path}), flush=True)
        except Exception as e:
            print(json.dumps({"status": "error", "message": str(e)}), flush=True)


if __name__ == "__main__":
    main()
