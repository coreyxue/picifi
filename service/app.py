"""
Picfi · Gradio UI  (port 8000)

Tabs:
  1. 图片生成  (A1111 txt2img)
  2. 局部重绘  (A1111 img2img + mask)
  3. 视频生成  (ComfyUI WAN2.2 GGUF I2V)
  4. 一键流水线 (txt2img → video)
"""
from pathlib import Path
from typing import Optional

import gradio as gr
from PIL import Image

from service import a1111_client
from service import comfyui_client
from service import wan22_runner as _wan22_runner_mod

# resolved at build_app() time from config
_video_backend: str = "comfyui"   # "comfyui" | "diffusers"


# ── WAN2.2 size helpers ───────────────────────────────────────────────────────

_WAN22_VALID = [(480, 832), (832, 480), (480, 480), (720, 480), (1280, 720)]


def find_nearest_wan22_size(width: int, height: int) -> tuple[int, int]:
    target_ratio = width / height
    return min(_WAN22_VALID, key=lambda s: abs(s[0] / s[1] - target_ratio))


# ── status bar ────────────────────────────────────────────────────────────────

def get_status() -> str:
    a_ok = "✅" if a1111_client.check_health() else "❌"
    if _video_backend == "diffusers":
        runner = _wan22_runner_mod.instance
        v_ok = "✅" if runner and runner.is_alive() else "❌"
        v_label = "WAN2.2"
    else:
        v_ok = "✅" if comfyui_client.check_health() else "❌"
        v_label = "ComfyUI"
    return f"A1111: {a_ok}  |  {v_label}: {v_ok}"


# ── Tab 1: 图片生成 ────────────────────────────────────────────────────────────

def generate_image(prompt, neg, width, height, steps, cfg, sampler):
    img = a1111_client.txt2img(
        prompt=prompt,
        negative_prompt=neg,
        width=int(width),
        height=int(height),
        steps=int(steps),
        cfg_scale=float(cfg),
        sampler_name=sampler,
    )
    return img, img  # out_image, current_image state


# ── Tab 2: 局部重绘 ────────────────────────────────────────────────────────────

def _extract_mask(editor_value) -> Optional[Image.Image]:
    if editor_value is None:
        return None
    if isinstance(editor_value, dict):
        composite = editor_value.get("composite")
        if composite is not None:
            img = composite if isinstance(composite, Image.Image) else Image.fromarray(composite)
            if img.mode == "RGBA":
                return img.split()[3].convert("L")
            return Image.new("L", img.size, 255)
        bg = editor_value.get("background")
        if bg is not None:
            img = bg if isinstance(bg, Image.Image) else Image.fromarray(bg)
            return Image.new("L", img.size, 255)
    return None


def _extract_base_image(editor_value) -> Optional[Image.Image]:
    if editor_value is None:
        return None
    if isinstance(editor_value, dict):
        bg = editor_value.get("background")
        if bg is not None:
            img = bg if isinstance(bg, Image.Image) else Image.fromarray(bg)
            return img.convert("RGB")
    return None


def run_inpaint(editor_value, prompt, neg, denoising, current_img):
    base = _extract_base_image(editor_value)
    mask = _extract_mask(editor_value)

    if base is None:
        base = current_img
        mask = Image.new("L", base.size, 255) if base else None

    if base is None:
        raise gr.Error("请先上传或生成图片")
    if mask is None:
        mask = Image.new("L", base.size, 255)

    result = a1111_client.img2img_inpaint(
        image=base,
        mask=mask,
        prompt=prompt,
        negative_prompt=neg,
        denoising_strength=float(denoising),
    )
    return result, result


# ── Tab 3: 视频生成 ────────────────────────────────────────────────────────────

_NOISE_LABELS = ["高噪声 (大动态)", "低噪声 (小动态)"]


def _noise_assets(noise_label: str, config: dict):
    """Return (transformer_path_or_model, lora_file) for the selected noise level."""
    is_high = "高噪声" in noise_label
    key = "high" if is_high else "low"
    if _video_backend == "diffusers":
        df = config["diffusers"]
        return df[f"transformer_{key}"], df.get(f"lora_{key}")
    else:
        return (
            config["comfyui"][f"model_{key}"],
            config["comfyui"].get(f"lora_{key}"),
        )


def _do_img2video(src, vid_prompt, vid_neg, noise_label, w, h,
                  steps, cfg, num_frames, config) -> str:
    """Dispatch to diffusers worker or ComfyUI client."""
    model, lora = _noise_assets(noise_label, config)

    if _video_backend == "diffusers":
        import tempfile
        tmp = tempfile.mktemp(suffix=".png")
        src.save(tmp)
        runner = _wan22_runner_mod.instance
        if runner is None:
            raise gr.Error("WAN2.2 worker 未启动")
        if runner._current_model != model or runner._current_lora != lora:
            runner.switch_model(model, lora_path=lora)
        video_path = runner.generate(
            image_path=tmp,
            prompt=vid_prompt,
            neg_prompt=vid_neg,
            size=f"{w}*{h}",
            steps=int(steps),
            cfg=float(cfg),
            num_frames=int(num_frames),
        )
        return str(video_path)
    else:
        video_path = comfyui_client.img2video(
            img=src,
            pos_prompt=vid_prompt,
            neg_prompt=vid_neg,
            width=w,
            height=h,
            steps=int(steps),
            cfg=float(cfg),
            model_file=model,
            lora_file=lora,
            num_frames=int(num_frames),
        )
        return str(video_path)


def generate_video(
    uploaded_img, use_current, current_img,
    vid_prompt, vid_neg,
    noise_label,
    link_size, vid_width, vid_height,
    steps, cfg, num_frames,
    config,
):
    if use_current and current_img is not None:
        src = current_img
    elif uploaded_img is not None:
        src = uploaded_img if isinstance(uploaded_img, Image.Image) else Image.fromarray(uploaded_img)
    else:
        raise gr.Error("请先生成或上传图片")

    if link_size:
        w, h = find_nearest_wan22_size(src.width, src.height)
    else:
        w, h = find_nearest_wan22_size(int(vid_width), int(vid_height))

    return _do_img2video(src, vid_prompt, vid_neg, noise_label,
                         w, h, steps, cfg, num_frames, config)


# ── Tab 4: 一键流水线 ──────────────────────────────────────────────────────────

def run_pipeline(
    img_prompt, img_neg,
    vid_prompt, vid_neg,
    img_width, img_height,
    noise_label,
    link_size, vid_width, vid_height,
    img_steps, img_cfg, img_sampler,
    vid_steps, vid_cfg, num_frames,
    config,
):
    img = a1111_client.txt2img(
        prompt=img_prompt,
        negative_prompt=img_neg,
        width=int(img_width),
        height=int(img_height),
        steps=int(img_steps),
        cfg_scale=float(img_cfg),
        sampler_name=img_sampler,
    )

    if link_size:
        w, h = find_nearest_wan22_size(img.width, img.height)
    else:
        w, h = find_nearest_wan22_size(int(vid_width), int(vid_height))

    # Free A1111 VRAM before heavy video inference
    a1111_client.unload_model()
    try:
        video_path = _do_img2video(img, vid_prompt, vid_neg, noise_label,
                                   w, h, vid_steps, vid_cfg, num_frames, config)
    finally:
        a1111_client.reload_model()

    return img, video_path, img


# ── SD model helpers ──────────────────────────────────────────────────────────

def refresh_models():
    models = a1111_client.get_models()
    return gr.Dropdown(choices=models, value=models[0] if models else None)


def switch_model(model_name):
    if model_name:
        a1111_client.set_model(model_name)
        return f"已切换到: {model_name}"
    return ""


# ── Build Gradio app ──────────────────────────────────────────────────────────

SAMPLERS = [
    "DPM++ 2M Karras", "DPM++ SDE Karras", "Euler a", "Euler",
    "DDIM", "UniPC", "LMS",
]


def build_app(config: dict) -> gr.Blocks:
    global _video_backend
    _video_backend = config.get("video_backend", "comfyui")

    defaults = config.get("image_defaults", {})
    backend_cfg = config.get(_video_backend, config.get("comfyui", {}))
    default_frames = backend_cfg.get("num_frames", 81)
    default_vid_steps = backend_cfg.get("default_steps", 4)
    default_vid_cfg   = backend_cfg.get("default_cfg", 1.0)

    backend_label = "ComfyUI GGUF" if _video_backend == "comfyui" else "diffusers"

    with gr.Blocks(title="Picfi · Image→Video Pipeline") as demo:
        current_image = gr.State(None)

        # ── Header ──────────────────────────────────────────────────────────
        with gr.Row():
            gr.Markdown("## Picfi · Image → Video Pipeline")
            status_box = gr.Textbox(
                value=get_status,
                label="服务状态",
                interactive=False,
                every=5,
                scale=1,
            )

        # ── SD Model selector ────────────────────────────────────────────────
        with gr.Row():
            model_dd = gr.Dropdown(
                choices=a1111_client.get_models(),
                label="SD 模型 (A1111)",
                interactive=True,
                scale=4,
            )
            refresh_btn = gr.Button("🔄 刷新", scale=1)

        model_status = gr.Textbox(label="", interactive=False, visible=False)
        refresh_btn.click(refresh_models, outputs=model_dd)
        model_dd.change(switch_model, inputs=model_dd, outputs=model_status)

        # ── Tab 1: 图片生成 ──────────────────────────────────────────────────
        with gr.Tab("图片生成"):
            with gr.Row():
                t1_prompt = gr.Textbox(label="提示词", lines=2, scale=3)
                t1_neg = gr.Textbox(label="反向提示词", lines=2, scale=3)
            with gr.Row():
                t1_width = gr.Slider(64, 2048, step=64,
                                     value=defaults.get("width", 512), label="宽度")
                t1_height = gr.Slider(64, 2048, step=64,
                                      value=defaults.get("height", 512), label="高度")
                t1_steps = gr.Slider(1, 100, step=1,
                                     value=defaults.get("steps", 28), label="步数")
                t1_cfg = gr.Slider(1, 30, step=0.5,
                                   value=defaults.get("cfg_scale", 7.0), label="CFG")
            t1_sampler = gr.Dropdown(choices=SAMPLERS,
                                     value=defaults.get("sampler", "DPM++ 2M Karras"),
                                     label="采样器")
            t1_btn = gr.Button("生成图片", variant="primary")
            t1_out = gr.Image(label="生成结果", type="pil")

            t1_btn.click(
                generate_image,
                inputs=[t1_prompt, t1_neg, t1_width, t1_height,
                        t1_steps, t1_cfg, t1_sampler],
                outputs=[t1_out, current_image],
            )

        # ── Tab 2: 局部重绘 ──────────────────────────────────────────────────
        with gr.Tab("局部重绘"):
            gr.Markdown("在图片上涂抹要重绘的区域（白色 = 重绘区域）")
            t2_editor = gr.ImageEditor(
                label="输入图片 + 涂抹遮罩",
                type="pil",
                brush=gr.Brush(colors=["#FFFFFF"], default_color="#FFFFFF"),
            )
            with gr.Row():
                t2_prompt = gr.Textbox(label="提示词", lines=2, scale=3)
                t2_neg = gr.Textbox(label="反向提示词", lines=2, scale=3)
            t2_denoising = gr.Slider(0.0, 1.0, step=0.05, value=0.75, label="降噪强度")
            t2_btn = gr.Button("执行重绘", variant="primary")
            t2_out = gr.Image(label="重绘结果", type="pil")

            t2_btn.click(
                run_inpaint,
                inputs=[t2_editor, t2_prompt, t2_neg, t2_denoising, current_image],
                outputs=[t2_out, current_image],
            )

        # ── Tab 3: 视频生成 ──────────────────────────────────────────────────
        with gr.Tab("视频生成"):
            with gr.Row():
                t3_use_current = gr.Checkbox(value=True, label="使用当前生成图片")
                t3_upload = gr.Image(label="或上传图片", type="pil", scale=2)
            with gr.Row():
                t3_prompt = gr.Textbox(label="视频提示词", lines=2, scale=3)
                t3_neg = gr.Textbox(label="视频反向提示词", lines=2, scale=3)
            with gr.Row():
                t3_noise = gr.Radio(
                    choices=_NOISE_LABELS,
                    value=_NOISE_LABELS[0],
                    label=f"模型选择 ({backend_label})",
                    info="高噪声=大动态运动  低噪声=小动态/贴近原图",
                )
            with gr.Row():
                t3_link_size = gr.Checkbox(value=True, label="视频大小与图片相同")
                t3_vid_w = gr.Slider(480, 1280, step=8, value=832,
                                     label="视频宽度", visible=False)
                t3_vid_h = gr.Slider(480, 1280, step=8, value=480,
                                     label="视频高度", visible=False)
            with gr.Row():
                t3_steps = gr.Slider(1, 60, step=1, value=default_vid_steps, label="步数")
                t3_cfg = gr.Slider(0.1, 20, step=0.1, value=default_vid_cfg, label="CFG")
                t3_frames = gr.Slider(17, 201, step=4, value=default_frames,
                                      label="帧数 (81=5s@16fps)")

            t3_link_size.change(
                lambda v: [gr.update(visible=not v), gr.update(visible=not v)],
                inputs=t3_link_size,
                outputs=[t3_vid_w, t3_vid_h],
            )

            t3_btn = gr.Button("生成视频", variant="primary")
            t3_vid_out = gr.Video(label="生成视频")

            t3_config = gr.State(config)
            t3_btn.click(
                generate_video,
                inputs=[t3_upload, t3_use_current, current_image,
                        t3_prompt, t3_neg,
                        t3_noise,
                        t3_link_size, t3_vid_w, t3_vid_h,
                        t3_steps, t3_cfg, t3_frames,
                        t3_config],
                outputs=t3_vid_out,
            )

        # ── Tab 4: 一键流水线 ────────────────────────────────────────────────
        with gr.Tab("一键流水线"):
            with gr.Row():
                with gr.Column():
                    gr.Markdown("**图片生成 (A1111)**")
                    p4_img_prompt = gr.Textbox(label="图片提示词", lines=2)
                    p4_img_neg = gr.Textbox(label="图片反向提示词", lines=2)
                    with gr.Row():
                        p4_img_w = gr.Slider(64, 2048, step=64,
                                             value=defaults.get("width", 512), label="图片宽度")
                        p4_img_h = gr.Slider(64, 2048, step=64,
                                             value=defaults.get("height", 512), label="图片高度")
                    with gr.Row():
                        p4_img_steps = gr.Slider(1, 100, step=1,
                                                 value=defaults.get("steps", 28), label="步数")
                        p4_img_cfg = gr.Slider(1, 30, step=0.5,
                                               value=defaults.get("cfg_scale", 7.0), label="CFG")
                    p4_img_sampler = gr.Dropdown(
                        choices=SAMPLERS,
                        value=defaults.get("sampler", "DPM++ 2M Karras"),
                        label="采样器",
                    )

                with gr.Column():
                    gr.Markdown("**视频生成 (ComfyUI GGUF)**")
                    p4_vid_prompt = gr.Textbox(label="视频提示词", lines=2)
                    p4_vid_neg = gr.Textbox(label="视频反向提示词", lines=2)
                    p4_noise = gr.Radio(
                        choices=_NOISE_LABELS,
                        value=_NOISE_LABELS[0],
                        label=f"模型选择 ({backend_label})",
                        info="高噪声=大动态  低噪声=小动态",
                    )
                    p4_link_size = gr.Checkbox(value=True, label="视频大小与图片相同")
                    with gr.Row():
                        p4_vid_w = gr.Slider(480, 1280, step=8, value=832,
                                             label="视频宽度", visible=False)
                        p4_vid_h = gr.Slider(480, 1280, step=8, value=480,
                                             label="视频高度", visible=False)
                    with gr.Row():
                        p4_vid_steps = gr.Slider(1, 60, step=1, value=default_vid_steps, label="视频步数")
                        p4_vid_cfg = gr.Slider(0.1, 20, step=0.1, value=default_vid_cfg, label="视频CFG")
                    p4_frames = gr.Slider(17, 201, step=4, value=default_frames,
                                         label="帧数")

            p4_link_size.change(
                lambda v: [gr.update(visible=not v), gr.update(visible=not v)],
                inputs=p4_link_size,
                outputs=[p4_vid_w, p4_vid_h],
            )

            p4_btn = gr.Button("▶ 一键流水线", variant="primary", size="lg")

            with gr.Row():
                p4_img_out = gr.Image(label="生成图片", type="pil")
                p4_vid_out = gr.Video(label="生成视频")

            p4_config = gr.State(config)
            p4_btn.click(
                run_pipeline,
                inputs=[
                    p4_img_prompt, p4_img_neg,
                    p4_vid_prompt, p4_vid_neg,
                    p4_img_w, p4_img_h,
                    p4_noise,
                    p4_link_size, p4_vid_w, p4_vid_h,
                    p4_img_steps, p4_img_cfg, p4_img_sampler,
                    p4_vid_steps, p4_vid_cfg, p4_frames,
                    p4_config,
                ],
                outputs=[p4_img_out, p4_vid_out, current_image],
            )

    return demo


if __name__ == "__main__":
    import yaml
    cfg_path = Path(__file__).parent.parent / "config.yaml"
    with open(cfg_path) as f:
        config = yaml.safe_load(f)

    comfyui_client.init(config)
    demo = build_app(config)
    demo.launch(server_port=config["services"]["main_port"])
