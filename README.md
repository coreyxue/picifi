# Picfi · AI Image → Video Pipeline

本地运行的 AI 图像生成 + 图生视频一站式工作台。
- **图片生成**：Stable Diffusion（AUTOMATIC1111 WebUI API）
- **局部重绘**：A1111 img2img + 画笔遮罩
- **图生视频**：WAN2.2 I2V 14B（diffusers 原生推理，lightx2v 4-step LoRA）
- **一键流水线**：txt2img → I2V，自动管理 VRAM

---

## 目录结构

```
picfi/
├── start.py                  # 主入口
├── config.yaml               # 所有路径 / 参数配置
├── requirements.txt          # 主 venv 依赖
├── scripts/
│   ├── setup_repos.py        # 克隆 / 更新 A1111、WAN2.2 仓库
│   ├── dep_analyzer.py       # 创建 venv、安装依赖
│   └── start_services.py     # 启动 A1111 子进程
├── service/
│   ├── app.py                # Gradio UI（port 8000）
│   ├── a1111_client.py       # A1111 REST API 客户端
│   ├── wan22_runner.py       # WAN2.2 worker 管理器（主进程）
│   └── wan22_worker.py       # WAN2.2 推理进程（wan22 venv）
├── repos/                    # git clone 目标（自动生成）
├── venvs/                    # Python 虚拟环境（自动生成）
│   ├── main/                 # gradio / httpx / pyyaml
│   └── wan22/                # torch cu124 / diffusers / peft
└── outputs/                  # 生成的图片和视频
```

---

## 环境要求

| 组件 | 要求 |
|---|---|
| Python | 3.10 – 3.12 |
| CUDA | 12.4（cu124）|
| VRAM | ≥ 16 GB（推荐 24 GB）|
| 磁盘 | A1111 ~10 GB · WAN2.2 模型已在 ComfyUI 文件夹中 |

---

## 前置：模型文件

本项目直接复用 ComfyUI 已有的模型文件，**不需要额外下载权重**。

在 `config.yaml` 的 `diffusers:` 节填写以下本地路径：

| 配置键 | 说明 | 典型路径 |
|---|---|---|
| `transformer_high` | 高噪声 Transformer | `ComfyUI/models/diffusion_models/wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors` |
| `transformer_low` | 低噪声 Transformer | `ComfyUI/models/diffusion_models/wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors` |
| `vae` | VAE | `ComfyUI/models/vae/wan_2.1_vae.safetensors` |
| `t5_encoder` | T5 文本编码器 | `ComfyUI/models/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors` |
| `image_encoder` | SigLIP 图像编码器 | `ComfyUI/models/clip_vision/sigclip_vision_patch14_384.safetensors` |
| `lora_high` | 高噪声 4-step LoRA | `ComfyUI/models/loras/wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors` |
| `lora_low` | 低噪声 4-step LoRA | `ComfyUI/models/loras/wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors` |

首次启动时会从 HuggingFace 下载模型配置文件（tokenizer、scheduler 等，共约几 MB），
缓存到 `config_cache_dir`（默认 `F:/picfi/models/hf_configs`），之后离线可用。

---

## 快速开始

```bash
# 1. 安装主 venv 依赖（仅首次）
python -m pip install -r requirements.txt

# 2. 仅 setup（克隆仓库 + 创建 wan22 venv）
python start.py --setup-only

# 3. 正式启动（A1111 + WAN2.2 worker + Gradio UI）
python start.py

# 浏览器打开
# http://localhost:8000
```

### 常用启动参数

| 参数 | 说明 |
|---|---|
| `--setup-only` | 仅初始化环境，不启动服务 |
| `--force-setup` | 强制重装所有依赖（忽略 sentinel） |
| `--skip-a1111` | 跳过 A1111（仅视频生成） |
| `--skip-comfyui` | 跳过视频 worker（仅图片生成） |

---

## 架构说明

### 三 venv 隔离

```
主进程 (main venv)
  ├─ gradio / httpx / pyyaml / pillow
  └─ 通过 subprocess + stdin/stdout JSON 通信

A1111 WebUI (自管理 venv)
  └─ transformers==4.30、torch 等旧版依赖

WAN2.2 Worker (wan22 venv)
  └─ torch cu124 / diffusers≥0.32 / transformers≥4.49 / peft / imageio
```

A1111 需要 transformers==4.30，WAN2.2 需要 ≥4.49，两者不兼容，因此各自独立 venv。

### WAN2.2 Worker 协议

Worker 进程启动后打印 `READY`，之后通过 stdin/stdout 收发 JSON：

```json
// 请求（一行）
{"image":"path.png","prompt":"...","size":"832*480",
 "save_file":"out.mp4","steps":4,"cfg":1.0,"seed":-1,"num_frames":81,"fps":16}

// 响应
{"status":"ok","output":"F:/picfi/outputs/video_abc12345.mp4"}
{"status":"error","message":"..."}
```

### VRAM 管理（一键流水线）

```
txt2img (A1111, ~4GB)
  → unload_model()       # 释放 A1111 显存
  → WAN2.2 推理 (~14GB)
  → reload_model()       # 恢复 A1111
```

### 视频尺寸映射

用户任意图片尺寸 → 按宽高比最近邻匹配 WAN2.2 有效尺寸：

| WAN2.2 尺寸 | 适用场景 |
|---|---|
| 480×832 | 竖屏 / 9:16 |
| 832×480 | 横屏 / 16:9 |
| 480×480 | 正方形 |
| 720×480 | 3:2 |
| 1280×720 | 720p 横屏 |

---

## config.yaml 主要配置

```yaml
video_backend: "diffusers"   # "diffusers"（默认）或 "comfyui"

diffusers:
  model_high_id: "Wan-Video/Wan2.2-I2V-14B-720P"  # 仅用于下载 config
  config_cache_dir: "F:/picfi/models/hf_configs"
  transformer_high: "C:/.../diffusion_models/wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors"
  vae:              "C:/.../vae/wan_2.1_vae.safetensors"
  t5_encoder:       "C:/.../text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors"
  image_encoder:    "C:/.../clip_vision/sigclip_vision_patch14_384.safetensors"
  lora_high:        "C:/.../loras/wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors"
  torch_dtype: "bfloat16"
  cpu_offload: true
  default_steps: 4
  default_cfg: 1.0

a1111:
  launch_args: ["--api", "--nowebui", "--port=7860", "--skip-install", "--medvram"]

services:
  a1111_port: 7860
  main_port: 8000
  wan22_inference_timeout: 600
```

---

## 常见问题

**Q: flash_attn 安装失败**
A: 正常，已作为可选依赖处理。失败时自动以标准 attention 运行，性能略低但完全可用。

**Q: 首次启动很慢**
A: A1111 首次启动需安装自身依赖（10–20 分钟），WAN2.2 模型加载约 60 秒。后续启动均正常。

**Q: 切换高/低噪声模型**
A: UI 中选择"高噪声（大动态）"或"低噪声（小动态）"。切换时 worker 重启、重新加载模型（约 60 秒）。

**Q: 推理报显存不足**
A: 确保 `cpu_offload: true`（config.yaml 默认已开启）。一键流水线会在视频推理前自动卸载 A1111 模型。

**Q: config.yaml 读取报编码错误**
A: 确保文件以 UTF-8 保存（记事本另存为时选 UTF-8）。
