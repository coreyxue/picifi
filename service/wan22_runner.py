"""
WAN2.2 persistent worker manager (diffusers backend).

Launches wan22_worker.py in the wan22 venv, waits for READY,
then forwards generate() calls via stdin/stdout JSON.
Each (model_id, lora_path) pair runs as one persistent process.
Switching noise level restarts the worker with new model + LoRA.
"""
import json
import subprocess
import threading
import time
import uuid
from pathlib import Path
from typing import Optional


class Wan22Runner:
    def __init__(self, config: dict):
        self.config = config
        self._proc: Optional[subprocess.Popen] = None
        self._lock = threading.Lock()
        self._ready = False

        df_cfg = config.get("diffusers", {})
        # _current_model tracks the transformer local path (not HF ID)
        self._current_model: str = df_cfg.get("transformer_high", df_cfg.get("model_high_id", ""))
        self._current_lora: Optional[str] = df_cfg.get("lora_high")

    # ── lifecycle ─────────────────────────────────────────────────────────

    def start(
        self,
        model_id: Optional[str] = None,
        lora_path: Optional[str] = None,
        timeout: float = 600.0,
    ):
        """Launch the worker subprocess and wait for READY."""
        if model_id is not None:
            self._current_model = model_id
        if lora_path is not None:
            self._current_lora = lora_path

        if self._proc is not None and self._proc.poll() is None:
            print("[wan22_runner] Worker already running.")
            return

        venvs_dir = Path(self.config["paths"]["venvs_dir"])
        wan22_python = venvs_dir / "wan22" / "Scripts" / "python.exe"
        if not wan22_python.exists():
            wan22_python = venvs_dir / "wan22" / "bin" / "python"

        worker_script = Path(__file__).parent / "wan22_worker.py"
        df_cfg = self.config.get("diffusers", {})

        # Resolve which model_id (for HF config) matches the transformer path
        if self._current_model == df_cfg.get("transformer_high"):
            model_id = df_cfg.get("model_high_id", "Wan-Video/Wan2.2-I2V-14B-720P")
        else:
            model_id = df_cfg.get("model_low_id", "Wan-Video/Wan2.2-I2V-14B-480P")

        cmd = [
            str(wan22_python),
            str(worker_script),
            "--model_id", model_id,
            "--transformer_path", self._current_model,
            "--vae_path", df_cfg.get("vae", ""),
            "--t5_path", df_cfg.get("t5_encoder", ""),
            "--torch_dtype", df_cfg.get("torch_dtype", "bfloat16"),
            "--lora_strength", str(df_cfg.get("lora_strength", 1.0)),
        ]
        if df_cfg.get("image_encoder"):
            cmd += ["--image_encoder_path", df_cfg["image_encoder"]]
        if self._current_lora:
            cmd += ["--lora_path", self._current_lora]
        if df_cfg.get("cpu_offload", True):
            cmd.append("--cpu_offload")
        if df_cfg.get("config_cache_dir"):
            cmd += ["--config_cache_dir", df_cfg["config_cache_dir"]]

        import os
        env = os.environ.copy()

        print(f"[wan22_runner] Starting worker:")
        print(f"  model_id   : {model_id}")
        print(f"  transformer: {self._current_model}")
        print(f"  lora       : {self._current_lora or '(none)'}")
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=None,   # inherit → visible in console
            text=True,
            bufsize=1,
            env=env,
        )
        self._ready = False

        deadline = time.time() + timeout
        print("[wan22_runner] Waiting for model to load", end="", flush=True)
        while time.time() < deadline:
            if self._proc.poll() is not None:
                raise RuntimeError(
                    f"WAN2.2 worker exited early (code {self._proc.returncode})"
                )
            line = self._proc.stdout.readline().strip()
            if line == "READY":
                self._ready = True
                print(" READY")
                return
            if line:
                try:
                    msg = json.loads(line)
                    if msg.get("status") == "error":
                        raise RuntimeError(f"WAN2.2 worker error: {msg['message']}")
                except json.JSONDecodeError:
                    pass
            print(".", end="", flush=True)
            time.sleep(1)

        raise TimeoutError(f"WAN2.2 worker did not send READY within {timeout}s")

    def stop(self):
        if self._proc is not None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self._proc.kill()
            self._proc = None
            self._ready = False
        print("[wan22_runner] Worker stopped.")

    def is_alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None and self._ready

    def switch_model(
        self,
        model_id: str,
        lora_path: Optional[str],
        timeout: float = 600.0,
    ):
        """Stop current worker and restart with a new model + LoRA."""
        if (self._current_model == model_id
                and self._current_lora == lora_path
                and self.is_alive()):
            print("[wan22_runner] Already using this model+LoRA, no switch needed.")
            return
        print(f"[wan22_runner] Switching → {model_id}  lora={lora_path or 'none'}")
        with self._lock:
            self.stop()
            self.start(model_id=model_id, lora_path=lora_path, timeout=timeout)

    # ── inference ─────────────────────────────────────────────────────────

    def generate(
        self,
        image_path: str,
        prompt: str,
        neg_prompt: str = "",
        size: str = "832*480",
        steps: int = 4,
        cfg: float = 1.0,
        seed: int = -1,
        num_frames: Optional[int] = None,
        save_file: Optional[str] = None,
    ) -> Path:
        if not self.is_alive():
            raise RuntimeError("WAN2.2 worker is not running")

        df_cfg = self.config.get("diffusers", {})
        outputs_dir = Path(self.config["paths"]["outputs_dir"])
        outputs_dir.mkdir(parents=True, exist_ok=True)
        if save_file is None:
            save_file = str(outputs_dir / f"video_{uuid.uuid4().hex[:8]}.mp4")
        if num_frames is None:
            num_frames = df_cfg.get("num_frames", 81)

        request = {
            "image": str(image_path),
            "prompt": prompt,
            "negative_prompt": neg_prompt,
            "size": size,
            "save_file": save_file,
            "steps": steps,
            "cfg": cfg,
            "seed": seed,
            "num_frames": num_frames,
            "fps": df_cfg.get("fps", 16),
        }

        with self._lock:
            self._proc.stdin.write(json.dumps(request) + "\n")
            self._proc.stdin.flush()

            timeout = self.config["services"].get("wan22_inference_timeout", 600)
            deadline = time.time() + timeout
            while time.time() < deadline:
                if self._proc.poll() is not None:
                    raise RuntimeError("WAN2.2 worker died during inference")
                response_line = self._proc.stdout.readline().strip()
                if not response_line:
                    time.sleep(0.5)
                    continue
                response = json.loads(response_line)
                if response["status"] == "ok":
                    return Path(response["output"])
                raise RuntimeError(f"WAN2.2 inference error: {response['message']}")

            raise TimeoutError(f"WAN2.2 inference timed out after {timeout}s")


# Singleton instance — set in start.py
instance: Optional[Wan22Runner] = None
