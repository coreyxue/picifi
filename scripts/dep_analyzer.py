"""
Parse requirements for all three components, create venvs, install deps.
Venv isolation strategy:
  - main venv: gradio, httpx, pillow, pyyaml, packaging
  - A1111 venv: managed by A1111 itself (SKIP_INSTALL=1 after first run)
  - wan22 venv: torch cu124, transformers>=4.49, accelerate>=1.1, wan22 deps
"""
import hashlib
import re
import subprocess
import sys
from pathlib import Path


# ── helpers ──────────────────────────────────────────────────────────────────

def normalize_name(name: str) -> str:
    """PEP 503 normalization."""
    return re.sub(r"[-_.]+", "-", name).lower()


def parse_req_file(req_file: Path) -> list[str]:
    """Return raw requirement lines (skip comments / blank / -r / --index)."""
    if not req_file.exists():
        print(f"  [dep_analyzer] WARNING: {req_file} not found — skipping")
        return []
    lines = []
    for raw in req_file.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or line.startswith("-"):
            continue
        lines.append(line)
    return lines


def pkg_name(req_line: str) -> str:
    """Extract normalized package name from a requirement line."""
    # strip extras, version specifiers, env markers
    m = re.match(r"^([A-Za-z0-9_.\-]+)", req_line)
    return normalize_name(m.group(1)) if m else ""


def run_pip(venv_python: Path, *args, check=True):
    cmd = [str(venv_python), "-m", "pip", *args]
    print(f"  $ {' '.join(cmd)}")
    return subprocess.run(cmd, check=check)


def create_venv(venv_dir: Path):
    if not venv_dir.exists():
        print(f"  [dep_analyzer] Creating venv at {venv_dir}")
        subprocess.run([sys.executable, "-m", "venv", str(venv_dir)], check=True)
    else:
        print(f"  [dep_analyzer] Venv already exists: {venv_dir}")


def venv_python(venv_dir: Path) -> Path:
    p = venv_dir / "Scripts" / "python.exe"
    if p.exists():
        return p
    return venv_dir / "bin" / "python"


def file_hash(path: Path) -> str:
    if not path.exists():
        return ""
    return hashlib.md5(path.read_bytes()).hexdigest()


# ── sentinel ──────────────────────────────────────────────────────────────────

def sentinel_path(venvs_dir: Path) -> Path:
    return venvs_dir / ".setup_complete"


def sentinel_current(req_files: list[Path]) -> str:
    return "|".join(file_hash(f) for f in req_files)


def sentinel_matches(venvs_dir: Path, req_files: list[Path]) -> bool:
    sp = sentinel_path(venvs_dir)
    if not sp.exists():
        return False
    return sp.read_text().strip() == sentinel_current(req_files)


def write_sentinel(venvs_dir: Path, req_files: list[Path]):
    sentinel_path(venvs_dir).write_text(sentinel_current(req_files))


# ── main ──────────────────────────────────────────────────────────────────────

def setup_dependencies(config: dict, force: bool = False):
    venvs_dir = Path(config["paths"]["venvs_dir"])
    venvs_dir.mkdir(parents=True, exist_ok=True)

    project_root = Path(__file__).parent.parent
    main_req = project_root / "requirements.txt"
    a1111_req = Path(config["paths"]["a1111_dir"]) / "requirements_versions.txt"
    wan22_req = Path(config["paths"]["wan22_dir"]) / "requirements.txt"

    req_files = [main_req, a1111_req, wan22_req]

    if not force and sentinel_matches(venvs_dir, req_files):
        print("[dep_analyzer] Dependencies up-to-date (sentinel matches). Skipping.")
        return

    # ── Parse requirements ────────────────────────────────────────────────
    main_lines = parse_req_file(main_req)
    a1111_lines = parse_req_file(a1111_req)
    wan22_lines = parse_req_file(wan22_req)

    main_names = {pkg_name(l) for l in main_lines if pkg_name(l)}
    a1111_names = {pkg_name(l) for l in a1111_lines if pkg_name(l)}
    wan22_names = {pkg_name(l) for l in wan22_lines if pkg_name(l)}

    conflicts = a1111_names & wan22_names - main_names
    if conflicts:
        print(f"  [dep_analyzer] Conflicting packages (venv isolation handles): {conflicts}")

    a1111_only = [(l, pkg_name(l)) for l in a1111_lines if pkg_name(l) not in main_names]
    wan22_only = [(l, pkg_name(l)) for l in wan22_lines if pkg_name(l) not in main_names]

    print(f"  main pkgs   : {len(main_names)}")
    print(f"  a1111 extra : {len(a1111_only)}")
    print(f"  wan22 extra : {len(wan22_only)}")

    # ── Main venv ─────────────────────────────────────────────────────────
    print("\n[dep_analyzer] Setting up main venv...")
    main_venv = venvs_dir / "main"
    create_venv(main_venv)
    py = venv_python(main_venv)
    run_pip(py, "install", "--upgrade", "pip", "--quiet")
    run_pip(py, "install", "-r", str(main_req))

    # ── A1111 venv: managed by A1111 itself ───────────────────────────────
    print("\n[dep_analyzer] A1111 manages its own venv (SKIP_INSTALL=1 set in webui-user.bat).")
    print("  First launch will install A1111 dependencies automatically.")

    # ── WAN22 venv ────────────────────────────────────────────────────────
    print("\n[dep_analyzer] Setting up wan22 venv...")
    wan22_venv = venvs_dir / "wan22"
    create_venv(wan22_venv)
    w_py = venv_python(wan22_venv)
    run_pip(w_py, "install", "--upgrade", "pip", "--quiet")

    # Install PyTorch cu124
    print("  Installing PyTorch (cu124)...")
    run_pip(
        w_py,
        "install",
        "torch", "torchvision", "torchaudio",
        "--index-url", "https://download.pytorch.org/whl/cu124",
    )

    # Install wan22 deps — exclude torch family (already installed above)
    # and flash_attn (handled separately below, requires torch to be present first)
    _torch_family = {"torch", "torchvision", "torchaudio"}
    _build_special = {"flash-attn", "flash_attn"}
    wan22_install = [
        l for l, n in wan22_only
        if n not in _torch_family and n not in _build_special
    ]
    if wan22_install:
        run_pip(w_py, "install", *wan22_install)

    # diffusers backend — always install in wan22 venv
    print("  Installing diffusers backend...")
    run_pip(w_py, "install",
            "diffusers>=0.32.0",
            "transformers>=4.49.0",
            "accelerate>=1.1.1",
            "peft>=0.13.0",        # required for load_lora_weights
            "imageio[ffmpeg]",
            "--quiet")

    # Try flash_attn (optional — requires torch; may fail on some systems)
    print("  Attempting flash_attn installation (optional)...")
    result = run_pip(w_py, "install", "flash-attn", "--no-build-isolation", check=False)
    if result.returncode != 0:
        print("  flash_attn install failed — will use USE_FLASH_ATTN=0 at runtime (OK)")

    write_sentinel(venvs_dir, req_files)
    print("\n[dep_analyzer] All venvs ready.")


if __name__ == "__main__":
    import argparse
    import yaml

    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="Force reinstall")
    args = parser.parse_args()

    config_path = Path(__file__).parent.parent / "config.yaml"
    with open(config_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    setup_dependencies(cfg, force=args.force)
