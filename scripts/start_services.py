"""
Launch A1111 WebUI as a subprocess and poll until it is ready.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

import httpx


def _bootstrap_a1111_venv(a1111_dir: Path):
    """
    Install the bare-minimum packages that A1111's launch.py needs before
    it can even check whether full dependencies are satisfied.
    Only runs if the venv already exists (A1111 creates it on first launch via
    webui.bat before calling launch.py).
    """
    venv_py = a1111_dir / "venv" / "Scripts" / "python.exe"
    if not venv_py.exists():
        venv_py = a1111_dir / "venv" / "bin" / "python"
    if not venv_py.exists():
        return  # venv not created yet — A1111 will create it and install deps itself

    # Check if packaging is already present
    result = subprocess.run(
        [str(venv_py), "-c", "import packaging"],
        capture_output=True,
    )
    if result.returncode == 0:
        return  # already installed

    print("[start_services] Installing bootstrap packages in A1111 venv...")
    subprocess.run(
        [str(venv_py), "-m", "pip", "install", "packaging", "--quiet"],
        check=True,
    )


def start_a1111(config: dict, extra_env: dict | None = None) -> subprocess.Popen:
    a1111_dir = Path(config["paths"]["a1111_dir"])
    port = config["services"]["a1111_port"]
    timeout = config["services"]["a1111_startup_timeout"]

    if not a1111_dir.exists():
        print(f"[start_services] ERROR: A1111 not found at {a1111_dir}")
        print("  Run: python start.py --setup-only")
        sys.exit(1)

    import os
    env = os.environ.copy()
    env["SKIP_INSTALL"] = "1"
    # Override A1111's hardcoded torch==2.1.2+cu121 (removed from PyPI).
    env.setdefault(
        "TORCH_COMMAND",
        "pip install torch torchvision torchaudio "
        "--index-url https://download.pytorch.org/whl/cu124",
    )
    # Apply sub-repo URL/hash overrides from setup_repos (avoids Stability-AI 404)
    if extra_env:
        env.update(extra_env)

    # Ensure A1111's venv has 'packaging' — required by requirements_met() even
    # when SKIP_INSTALL=1.  A1111 creates the venv itself but leaves it empty.
    _bootstrap_a1111_venv(a1111_dir)

    # Prefer webui-user.bat (written by setup_repos with correct COMMANDLINE_ARGS)
    bat = a1111_dir / "webui-user.bat"
    if bat.exists():
        cmd = ["cmd.exe", "/c", "webui-user.bat"]
    else:
        cmd = ["cmd.exe", "/c", "webui.bat"]

    print(f"[start_services] Starting A1111: {' '.join(cmd)}")
    proc = subprocess.Popen(
        cmd,
        cwd=str(a1111_dir),
        env=env,
        # Don't pipe stdout/stderr — let A1111 log to console
    )

    health_url = f"http://localhost:{port}/sdapi/v1/progress"
    client = httpx.Client(timeout=5.0)
    start_t = time.time()
    last_log = start_t

    print(f"[start_services] Waiting for A1111 on :{port}", end="", flush=True)
    while True:
        elapsed = time.time() - start_t

        if elapsed > timeout:
            print(f"\n[start_services] ERROR: A1111 did not start within {timeout}s")
            proc.terminate()
            sys.exit(1)

        if proc.poll() is not None:
            print(f"\n[start_services] ERROR: A1111 process exited (code {proc.returncode})")
            sys.exit(1)

        # Log every 10 s
        if time.time() - last_log >= 10:
            print(f"\n  ... still waiting ({int(elapsed)}s elapsed)", end="", flush=True)
            last_log = time.time()

        try:
            resp = client.get(health_url)
            if resp.status_code == 200:
                print(f"\n[start_services] A1111 ready ({int(elapsed)}s)")
                return proc
        except Exception:
            pass

        print(".", end="", flush=True)
        time.sleep(2)


def start_comfyui(config: dict) -> subprocess.Popen:
    comfyui_dir = Path(config["comfyui"]["dir"])
    port = config["comfyui"]["port"]
    timeout = config["comfyui"].get("startup_timeout", 120)

    if not comfyui_dir.exists():
        print(f"[start_services] ERROR: ComfyUI not found at {comfyui_dir}")
        sys.exit(1)

    main_py = comfyui_dir / "main.py"
    if not main_py.exists():
        print(f"[start_services] ERROR: {main_py} not found")
        sys.exit(1)

    # Find Python: prefer ComfyUI's own venv, fall back to system python
    venv_py = comfyui_dir / "venv" / "Scripts" / "python.exe"
    if not venv_py.exists():
        venv_py = comfyui_dir / ".venv" / "Scripts" / "python.exe"
    if not venv_py.exists():
        venv_py = Path(sys.executable)  # fall back to current Python

    cmd = [str(venv_py), str(main_py), "--port", str(port)]

    import os
    env = os.environ.copy()

    print(f"[start_services] Starting ComfyUI: {' '.join(cmd)}")
    proc = subprocess.Popen(cmd, cwd=str(comfyui_dir), env=env)

    health_url = f"http://localhost:{port}/system_stats"
    client = httpx.Client(timeout=5.0)
    start_t = time.time()
    last_log = start_t

    print(f"[start_services] Waiting for ComfyUI on :{port}", end="", flush=True)
    while True:
        elapsed = time.time() - start_t

        if elapsed > timeout:
            print(f"\n[start_services] ERROR: ComfyUI did not start within {timeout}s")
            proc.terminate()
            sys.exit(1)

        if proc.poll() is not None:
            print(f"\n[start_services] ERROR: ComfyUI process exited (code {proc.returncode})")
            sys.exit(1)

        if time.time() - last_log >= 10:
            print(f"\n  ... still waiting ({int(elapsed)}s elapsed)", end="", flush=True)
            last_log = time.time()

        try:
            if client.get(health_url).status_code == 200:
                print(f"\n[start_services] ComfyUI ready ({int(elapsed)}s)")
                return proc
        except Exception:
            pass

        print(".", end="", flush=True)
        time.sleep(2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", choices=["a1111", "comfyui"], default="a1111")
    args = parser.parse_args()

    import yaml
    cfg_path = Path(__file__).parent.parent / "config.yaml"
    with open(cfg_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if args.only == "a1111":
        proc = start_a1111(cfg)
        print("A1111 is running. Press Ctrl+C to stop.")
        try:
            proc.wait()
        except KeyboardInterrupt:
            proc.terminate()
    elif args.only == "comfyui":
        proc = start_comfyui(cfg)
        print("ComfyUI is running. Press Ctrl+C to stop.")
        try:
            proc.wait()
        except KeyboardInterrupt:
            proc.terminate()
