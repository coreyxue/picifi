"""Clone or update A1111 and WAN2.2 repositories."""
import subprocess
import sys
from pathlib import Path


def run(cmd: list, cwd=None, check=True):
    print(f"  $ {' '.join(str(c) for c in cmd)}")
    result = subprocess.run(cmd, cwd=cwd, capture_output=False, check=check)
    return result


def clone_or_update(url: str, target_dir: Path, branch: str = "main"):
    if not target_dir.exists():
        print(f"[setup_repos] Cloning {url} → {target_dir}")
        target_dir.parent.mkdir(parents=True, exist_ok=True)
        run(["git", "clone", "--depth=1", "--branch", branch, url, str(target_dir)])
    else:
        print(f"[setup_repos] Updating {target_dir}")
        run(["git", "fetch", "origin"], cwd=target_dir)
        run(["git", "reset", "--hard", f"origin/{branch}"], cwd=target_dir)


def git_head(repo_dir: Path) -> str:
    """Return the current HEAD commit hash, or '' on failure."""
    result = subprocess.run(
        ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
        capture_output=True, text=True,
    )
    return result.stdout.strip() if result.returncode == 0 else ""


def clone_subrepo(url: str, target_dir: Path, branch: str = "main") -> str:
    """Clone a sub-repository with --depth=1. Return HEAD hash."""
    if target_dir.exists():
        h = git_head(target_dir)
        if h:
            print(f"[setup_repos] Sub-repo already exists: {target_dir.name}  ({h[:10]})")
            return h
    target_dir.parent.mkdir(parents=True, exist_ok=True)
    print(f"[setup_repos] Cloning sub-repo {url} → {target_dir.name}")
    try:
        run(["git", "clone", "--depth=1", "--config", "core.filemode=false",
             "--branch", branch, url, str(target_dir)])
    except SystemExit:
        # check=True raises SystemExit on failure — try without branch
        run(["git", "clone", "--depth=1", "--config", "core.filemode=false",
             url, str(target_dir)])
    return git_head(target_dir)


def setup_a1111_subrepos(a1111_dir: Path) -> dict:
    """
    Pre-clone A1111's internal sub-repositories so A1111's prepare_environment()
    finds them already present and skips cloning.

    Returns a dict of env-var overrides to pass when starting A1111.
    """
    sub_dir = a1111_dir / "repositories"

    # Stability-AI/stablediffusion was deleted from GitHub.
    # CompVis/stable-diffusion is the original upstream with the same ldm/ structure.
    sd_hash = clone_subrepo(
        "https://github.com/CompVis/stable-diffusion.git",
        sub_dir / "stable-diffusion-stability-ai",
        branch="main",
    )

    # Stability-AI/generative-models (SDXL) — still available
    sdxl_hash = clone_subrepo(
        "https://github.com/Stability-AI/generative-models.git",
        sub_dir / "generative-models",
        branch="main",
    )

    env_overrides = {
        "STABLE_DIFFUSION_REPO": "https://github.com/CompVis/stable-diffusion.git",
    }
    if sd_hash:
        env_overrides["STABLE_DIFFUSION_COMMIT_HASH"] = sd_hash
    if sdxl_hash:
        env_overrides["STABLE_DIFFUSION_XL_COMMIT_HASH"] = sdxl_hash
    return env_overrides


def setup_repos(config: dict) -> dict:
    """Clone/update all repos. Returns extra env vars for A1111 startup."""
    repos_dir = Path(config["paths"]["repos_dir"])
    a1111_dir = Path(config["paths"]["a1111_dir"])
    wan22_dir = Path(config["paths"]["wan22_dir"])

    # Clone A1111 (master branch)
    clone_or_update(config["repos"]["a1111_url"], a1111_dir, branch="master")

    # Write webui-user.bat with COMMANDLINE_ARGS
    launch_args = " ".join(config["a1111"]["launch_args"])
    webui_user = a1111_dir / "webui-user.bat"
    webui_user.write_text(
        f"@echo off\n"
        f"set PYTHON=\n"
        f"set GIT=\n"
        f"set VENV_DIR=\n"
        f"set COMMANDLINE_ARGS={launch_args}\n"
        f"set SKIP_INSTALL=1\n"
        f"call webui.bat\n",
        encoding="utf-8",
    )
    print(f"[setup_repos] Wrote {webui_user}")

    # Pre-clone A1111 sub-repos (avoids cloning deleted/moved GitHub repos at startup)
    print("[setup_repos] Pre-cloning A1111 internal sub-repositories...")
    a1111_env = setup_a1111_subrepos(a1111_dir)

    # Clone WAN2.2 (main branch)
    clone_or_update(config["repos"]["wan22_url"], wan22_dir, branch="main")

    print("[setup_repos] Done.")
    return a1111_env


if __name__ == "__main__":
    import yaml
    config_path = Path(__file__).parent.parent / "config.yaml"
    with open(config_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    setup_repos(cfg)
