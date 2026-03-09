"""
Picfi · Main entry point

Usage:
  python start.py              # Full startup
  python start.py --setup-only # Clone repos + create venvs, then exit
  python start.py --skip-comfyui  # A1111 only (no video generation)
"""
import argparse
import atexit
import signal
import sys
from pathlib import Path


def load_config() -> dict:
    import yaml
    cfg_path = Path(__file__).parent / "config.yaml"
    if not cfg_path.exists():
        print(f"ERROR: config.yaml not found at {cfg_path}")
        sys.exit(1)
    with open(cfg_path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def ensure_main_deps():
    """Try to import required packages; install them if missing."""
    try:
        import yaml   # noqa
        import httpx  # noqa
        import gradio  # noqa
        return
    except ImportError:
        pass

    print("[start] Installing main venv dependencies...")
    import subprocess
    req = Path(__file__).parent / "requirements.txt"
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-r", str(req)],
        check=True,
    )


def main():
    parser = argparse.ArgumentParser(description="Picfi · AI Image→Video Pipeline")
    parser.add_argument(
        "--setup-only",
        action="store_true",
        help="Clone/update repos and set up venvs, then exit",
    )
    parser.add_argument(
        "--force-setup",
        action="store_true",
        help="Force dependency reinstall even if sentinel exists",
    )
    parser.add_argument(
        "--skip-comfyui",
        action="store_true",
        help="Skip launching ComfyUI (A1111 + Gradio UI only)",
    )
    parser.add_argument(
        "--skip-a1111",
        action="store_true",
        help="Skip launching A1111 (ComfyUI + Gradio UI only)",
    )
    args = parser.parse_args()

    ensure_main_deps()
    config = load_config()
    Path(config["paths"]["outputs_dir"]).mkdir(parents=True, exist_ok=True)

    # ── Step 1: Clone / update repos ─────────────────────────────────────
    print("\n=== Step 1: Setup repos ===")
    from scripts.setup_repos import setup_repos
    a1111_env = setup_repos(config)

    # ── Step 2: Create venvs + install deps ──────────────────────────────
    print("\n=== Step 2: Setup dependencies ===")
    from scripts.dep_analyzer import setup_dependencies
    setup_dependencies(config, force=args.force_setup)

    if args.setup_only:
        print("\n[start] --setup-only complete. Exiting.")
        return

    video_backend = config.get("video_backend", "comfyui")
    print(f"\n[start] Video backend: {video_backend}")

    a1111_proc = None
    comfyui_proc = None
    from scripts.start_services import start_a1111, start_comfyui

    # ── Step 3: Start A1111 ───────────────────────────────────────────────
    if not args.skip_a1111:
        print("\n=== Step 3: Start A1111 ===")
        a1111_proc = start_a1111(config, extra_env=a1111_env)

    # ── Step 4: Start video backend ───────────────────────────────────────
    if not args.skip_comfyui:
        if video_backend == "comfyui":
            print("\n=== Step 4: Start ComfyUI ===")
            comfyui_proc = start_comfyui(config)

        elif video_backend == "diffusers":
            print("\n=== Step 4: Start WAN2.2 diffusers worker ===")
            df_cfg = config.get("diffusers", {})
            transformer = df_cfg.get("transformer_high", "")
            lora_high   = df_cfg.get("lora_high")
            print(f"  transformer : {transformer}")
            print(f"  lora        : {lora_high or '(none)'}")
            import service.wan22_runner as _wr
            _wr.instance = _wr.Wan22Runner(config)
            _wr.instance.start(model_id=transformer, lora_path=lora_high, timeout=600)

    def shutdown(signum=None, frame=None):
        print("\n[start] Shutting down...")
        for proc in (a1111_proc, comfyui_proc):
            if proc and proc.poll() is None:
                proc.terminate()
        import service.wan22_runner as _wr
        if _wr.instance:
            _wr.instance.stop()
        sys.exit(0)

    atexit.register(shutdown)
    signal.signal(signal.SIGINT, shutdown)
    signal.signal(signal.SIGTERM, shutdown)

    # ── Step 5: Init clients & launch Gradio UI ───────────────────────────
    print("\n=== Step 5: Launch Gradio UI ===")
    if video_backend == "comfyui":
        from service import comfyui_client
        comfyui_client.init(config)

    from service.app import build_app
    demo = build_app(config)

    port = config["services"]["main_port"]
    print(f"[start] Gradio UI → http://localhost:{port}")
    demo.launch(server_port=port, prevent_thread_lock=False)


if __name__ == "__main__":
    main()
