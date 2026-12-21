# Copyright © 2026 TPM-MLX Authors. All rights reserved.

import os
import sys
import click
import logging
import uvicorn
from pathlib import Path
from typing import Optional, Dict, Any, List

from tpm_mlx.utils import install_safe_streams

install_safe_streams()

# Set up logging before loading other modules
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)
logger = logging.getLogger("tpm-mlx.cli")


@click.group()
def main():
    """TPM-MLX: Optimized Apple Silicon Inference Engine CLI"""
    pass


@main.command()
@click.option("--model", "-m", type=str, default="mlx-community/gemma-4-e2b-it-4bit", help="Model path or Hugging Face repository ID")
@click.option("--draft-model", "-d", type=str, default=None, help="Companion draft model path for speculative decoding (e.g. Gemma 4 assistant)")
@click.option("--port", "-p", type=int, default=2505, help="Port to run the server on (default: 2505)")
@click.option("--host", "-h", type=str, default="0.0.0.0", help="Host address to run the server on (default: 0.0.0.0 for all interfaces including Tailscale)")
@click.option("--max-kv-size", type=int, default=4096, help="Pre-allocated KV cache size (default: 4096)")
@click.option("--mtp/--no-mtp", default=True, help="Toggle Multi-Token Prediction (MTP) self-speculation (default: True)")
@click.option("--num-draft-tokens", type=int, default=None, help="Number of speculative tokens to draft per step")
@click.option("--reasoning/--no-reasoning", default=False, help="Toggle whether the server outputs <think> blocks by default (default: False)")
@click.option("--image-model", type=str, default=None, help="Optional image generation model to preload (default: None)")
@click.option("--video-model", type=str, default=None, help="Optional video generation model to preload (e.g. apple/FastFrames-S, PocketAiHub/Wan2.2-T2V-A14B-MLX)")
@click.option("--3d-model", "three_d_model", type=str, default=None, help="Optional 3D mesh synthesis model to preload (e.g. tencent/Hunyuan3D-2)")
@click.option("--stt-model", type=str, default=None, help="Optional Audio STT model to preload (e.g. mlx-community/whisper-large-v3-turbo)")
@click.option("--tts-model", type=str, default=None, help="Optional Audio TTS model to preload (e.g. mlx-community/chatterbox-multilingual-v3)")
@click.option("--no-llm", is_flag=True, default=False, help="Run without loading a text LLM (pure image/video generation / minimal VRAM mode)")
@click.option("--standby", is_flag=True, default=False, help="Start in zero-VRAM standby mode and load model on-demand upon first request")
@click.option("--idle-timeout", type=int, default=300, help="Idle timeout in seconds before unloader evicts inactive models (default: 300; 0 to disable)")
def serve(
    model: str,
    draft_model: Optional[str],
    port: int,
    host: str,
    max_kv_size: int,
    mtp: bool,
    num_draft_tokens: Optional[int],
    reasoning: bool,
    image_model: Optional[str],
    video_model: Optional[str],
    three_d_model: Optional[str],
    stt_model: Optional[str],
    tts_model: Optional[str],
    no_llm: bool,
    standby: bool,
    idle_timeout: int,
):
    """Starts the FastAPI OpenAI-compatible server and Web Playground."""
    logger.info(f"Starting TPM-MLX REST server on http://{host}:{port}/")
    os.environ["TPM_PORT"] = str(port)
    from tpm_mlx.utils import update_process_title
    update_process_title(port=port, extra="starting")
    
    # Store settings in environment variables for server startup loading

    if standby:
        logger.info(f"Standby Mode: Server starting with zero active VRAM. '{model}' will load on-demand.")
        os.environ["TPM_STANDBY_MODE"] = "True"
        os.environ["TPM_STANDBY_MODEL"] = model
        if draft_model:
            os.environ["TPM_STANDBY_DRAFT_MODEL"] = draft_model
        elif "qwen3.6-35b-a3b" in model.lower():
            os.environ["TPM_STANDBY_DRAFT_MODEL"] = "mlx-community/Qwen3.6-35B-A3B-MTP-4bit"
        elif "gemma-4-e2b" in model.lower():
            os.environ["TPM_STANDBY_DRAFT_MODEL"] = "mlx-community/gemma-4-E2B-it-assistant-bf16"
        elif "gemma-4-e4b" in model.lower():
            os.environ["TPM_STANDBY_DRAFT_MODEL"] = "mlx-community/gemma-4-E4B-it-qat-assistant-4bit"

        os.environ["TPM_DEFAULT_MODEL"] = "none"
        os.environ.pop("TPM_DEFAULT_DRAFT_MODEL", None)
    elif no_llm or (model and model.lower() in ("none", "null")):
        os.environ["TPM_DEFAULT_MODEL"] = "none"
        os.environ.pop("TPM_DEFAULT_DRAFT_MODEL", None)
    else:
        os.environ["TPM_DEFAULT_MODEL"] = model
        if draft_model:
            os.environ["TPM_DEFAULT_DRAFT_MODEL"] = draft_model
        elif "gemma-4-e2b" in model.lower():
            os.environ["TPM_DEFAULT_DRAFT_MODEL"] = "mlx-community/gemma-4-E2B-it-assistant-bf16"
        elif "qwen3.6-35b-a3b" in model.lower():
            os.environ["TPM_DEFAULT_DRAFT_MODEL"] = "mlx-community/Qwen3.6-35B-A3B-MTP-4bit"
        else:
            os.environ.pop("TPM_DEFAULT_DRAFT_MODEL", None)

    os.environ["TPM_MAX_KV_SIZE"] = str(max_kv_size)
    os.environ["TPM_ENABLE_MTP"] = str(mtp)

    if num_draft_tokens is not None:
        os.environ["TPM_NUM_DRAFT_TOKENS"] = str(num_draft_tokens)
    else:
        os.environ.pop("TPM_NUM_DRAFT_TOKENS", None)

    os.environ["TPM_DEFAULT_REASONING"] = str(reasoning)

    if image_model:
        os.environ["TPM_DEFAULT_IMAGE_MODEL"] = image_model
    else:
        os.environ.pop("TPM_DEFAULT_IMAGE_MODEL", None)

    if video_model:
        os.environ["TPM_DEFAULT_VIDEO_MODEL"] = video_model
    else:
        os.environ.pop("TPM_DEFAULT_VIDEO_MODEL", None)

    if three_d_model:
        os.environ["TPM_DEFAULT_3D_MODEL"] = three_d_model
    else:
        os.environ.pop("TPM_DEFAULT_3D_MODEL", None)

    if stt_model:
        os.environ["TPM_DEFAULT_STT_MODEL"] = stt_model
    else:
        os.environ.pop("TPM_DEFAULT_STT_MODEL", None)

    if tts_model:
        os.environ["TPM_DEFAULT_TTS_MODEL"] = tts_model
    else:
        os.environ.pop("TPM_DEFAULT_TTS_MODEL", None)


    os.environ["TPM_IDLE_TIMEOUT"] = str(idle_timeout)
    os.environ["TPM_IDLE_TIMEOUT_TEXT"] = str(idle_timeout)
    
    # Run Uvicorn ASGI server
    uvicorn.run("tpm_mlx.server:app", host=host, port=port, reload=False)


@main.command()
@click.option("--model", "-m", type=str, default="mlx-community/gemma-4-e2b-it-4bit", help="Model path or Hugging Face repository ID")
@click.option("--draft-model", "-d", type=str, default=None, help="Companion draft model path for speculative decoding")
@click.option("--temp", "-t", type=float, default=0.0, help="Generation temperature (default: 0.0)")
@click.option("--max-tokens", "-n", type=int, default=4096, help="Maximum tokens to generate (default: 4096)")
@click.option("--max-kv-size", type=int, default=4096, help="Pre-allocated KV cache size (default: 4096)")
@click.option("--mtp/--no-mtp", default=True, help="Toggle Multi-Token Prediction (MTP) self-speculation (default: True)")
@click.option("--num-draft-tokens", type=int, default=None, help="Number of speculative tokens to draft per step")
@click.option("--reasoning/--no-reasoning", default=False, help="Toggle displaying model reasoning <think> blocks (default: False)")
def chat(model: str, draft_model: Optional[str], temp: float, max_tokens: int, max_kv_size: int, mtp: bool, num_draft_tokens: Optional[int], reasoning: bool):
    """Starts a local interactive chat session in the terminal."""
    click.echo(click.style(f"Initializing engine for {model}...", fg="cyan"))
    
    try:
        from tpm_mlx.engine import MLXEngine
        engine = MLXEngine(
            model_path_or_id=model, 
            max_kv_size=max_kv_size,
            draft_model_path_or_id=draft_model,
            enable_mtp=mtp,
            num_draft_tokens=num_draft_tokens,
        )
    except Exception as e:
        click.echo(click.style(f"Error loading model: {e}", fg="red"), err=True)
        sys.exit(1)
        
    click.echo(click.style(f"Engine ready! [Speculation: {engine.speculation_mode.upper()}] Type '/exit' or '/quit' to exit.", fg="green"))
    click.echo(click.style(f"Settings: temp={temp}, max_tokens={max_tokens}, reasoning={reasoning}, mtp={engine.has_mtp}", fg="yellow"))
    click.echo("-" * 50)
    
    chat_history = []
    
    while True:
        try:
            user_input = click.prompt(click.style("You", fg="bright_blue"))
        except (KeyboardInterrupt, click.exceptions.Abort):
            click.echo("\nGoodbye!")
            break
            
        if user_input.strip() in ("/exit", "/quit"):
            click.echo("Goodbye!")
            break
            
        if not user_input.strip():
            continue
            
        chat_history.append({"role": "user", "content": user_input})
        
        try:
            # Apply chat template
            prompt = engine.tokenizer.apply_chat_template(
                chat_history, 
                tokenize=False, 
                add_generation_prompt=True
            )
        except Exception:
            from tpm_mlx.utils import apply_chat_template_fallback
            prompt = apply_chat_template_fallback(chat_history, engine.tokenizer)
            
        click.echo(click.style("Assistant: ", fg="bright_green"), nl=False)
        
        # Stream response
        buffer = ""
        full_assistant_text = ""
        inside_thought = False
        active_end_tag = None
        last_response = None
        
        start_tags = ["<think>", "<|channel>thought"]
        
        try:
            for response in engine.generate_stream(
                prompt=prompt,
                max_tokens=max_tokens,
                temperature=temp,
                show_reasoning=reasoning
            ):
                last_response = response
                full_assistant_text += response.text
                
                if reasoning:
                    buffer += response.text
                    if not inside_thought:
                        # Look for any start tag
                        found_tag = None
                        found_idx = -1
                        for tag in start_tags:
                            idx = buffer.find(tag)
                            if idx != -1:
                                if found_idx == -1 or idx < found_idx:
                                    found_idx = idx
                                    found_tag = tag
                        
                        if found_tag is not None:
                            # Print text before tag
                            click.echo(buffer[:found_idx], nl=False)
                            # Print thought header in dimmed + italic
                            click.echo("\n\033[90m\033[3m[Thinking...]\n", nl=False)
                            buffer = buffer[found_idx + len(found_tag):]
                            inside_thought = True
                            active_end_tag = "</think>" if found_tag == "<think>" else "<channel|>"
                    else:
                        # Look for active end tag
                        idx = buffer.find(active_end_tag)
                        if idx != -1:
                            # Print thought content
                            click.echo(buffer[:idx], nl=False)
                            # Reset styles
                            click.echo("\033[0m\n", nl=False)
                            buffer = buffer[idx + len(active_end_tag):]
                            inside_thought = False
                            active_end_tag = None
                            
                    # Avoid splitting partial tags
                    keep_len = 0
                    target = active_end_tag if inside_thought else None
                    if target:
                        for i in range(1, len(target)):
                            if buffer.endswith(target[:i]):
                                keep_len = i
                                break
                    else:
                        for tag in start_tags:
                            for i in range(1, len(tag)):
                                if buffer.endswith(tag[:i]):
                                    keep_len = max(keep_len, i)
                                    break
                                    
                    if keep_len > 0:
                        print_text = buffer[:-keep_len]
                        buffer = buffer[-keep_len:]
                    else:
                        print_text = buffer
                        buffer = ""
                        
                    if print_text:
                        click.echo(print_text, nl=False)
                else:
                    # No reasoning (filtered at engine level)
                    click.echo(response.text, nl=False)
                    
            # Print remaining buffer content
            if buffer:
                click.echo(buffer, nl=False)
            if inside_thought:
                click.echo("\033[0m", nl=False) # Safely reset style if terminated inside thought
                
            click.echo() # Newline
            
            # Print performance metrics at the bottom
            if last_response:
                spec_info = ""
                if engine.speculation_mode != "none":
                    spec_info = f" | Spec: {engine.speculation_mode.upper()} (acc: {engine.speculation_stats.acceptance_rate * 100:.1f}%)"
                metrics_str = (
                    f"TPS: {last_response.generation_tps:.2f} tokens/s | "
                    f"TTFT: {last_response.prompt_tokens / last_response.prompt_tps * 1000.0:.2f} ms | "
                    f"Prompt: {last_response.prompt_tokens} tokens ({last_response.prompt_tps:.2f} tokens/s) | "
                    f"Generation: {last_response.generation_tokens} tokens"
                    f"{spec_info}"
                )
                click.echo(click.style(f"[{metrics_str}]", fg="cyan", dim=True))
                
                # Append full generated text (including <think> if reasoning is enabled) to history
                chat_history.append({"role": "assistant", "content": full_assistant_text})
                
        except Exception as e:
            click.echo(click.style(f"\nGeneration Error: {e}", fg="red"), err=True)
            
        click.echo("-" * 50)


@main.command()
@click.argument("model", type=str)
def download(model: str):
    """Downloads weight files from Hugging Face for a given repository ID."""
    click.echo(f"Resolving and downloading {model} from Hugging Face Hub...")
    try:
        from mlx_lm.utils import _download
        local_path = _download(model)
        click.echo(click.style(f"Download complete! Saved to {local_path}", fg="green"))
    except Exception as e:
        click.echo(click.style(f"Download failed: {e}", fg="red"), err=True)
        sys.exit(1)


@main.command(name="generate-image")
@click.option("--prompt", "-p", type=str, required=True, help="Text description of the image to generate")
@click.option("--model", "-m", type=str, default="flux2-klein-4b", help="Image model path or ID (default: flux2-klein-4b)")
@click.option("--output", "-o", type=str, default="output.png", help="Output PNG file path (default: output.png)")
@click.option("--size", "-s", type=str, default="512x512", help="Image size (e.g. 512x512, 1024x1024, 16:9)")
@click.option("--steps", type=int, default=4, help="Denoising flow steps (default: 4)")
@click.option("--seed", type=int, default=None, help="Deterministic random seed")
def generate_image_cli(prompt: str, model: str, output: str, size: str, steps: int, seed: Optional[int]):
    """Generates an image from a text prompt using Apple Silicon MLX."""
    from tpm_mlx.image_engine import MLXImageEngine
    click.echo(click.style(f"Loading image model: {model}...", fg="cyan"))
    engine = MLXImageEngine(model_path_or_id=model)
    click.echo(click.style(f"Generating image ({size}, {steps} steps) for: '{prompt}'...", fg="yellow"))
    res = engine.generate(prompt=prompt, size=size, steps=steps, seed=seed, output_path=output)
    click.echo(click.style(f"Success! Image saved to {output}", fg="green", bold=True))
    click.echo(f"Latency: {res.metrics.generation_time_s}s ({res.metrics.step_time_s}s/step) | Peak VRAM: {res.metrics.peak_memory_gb} GB")


@main.command(name="generate-3d")
@click.option("--image", "-i", type=str, default=None, help="Reference image path or URL")
@click.option("--prompt", "-p", type=str, default=None, help="Optional text prompt for 2D->3D chaining")
@click.option("--model", "-m", type=str, default="dgrauet/hunyuan3d-2.1-mlx", help="3D model path or ID (default: dgrauet/hunyuan3d-2.1-mlx)")
@click.option("--output", "-o", type=str, default="output.glb", help="Output 3D mesh file path (default: output.glb)")
@click.option("--steps", type=int, default=30, help="Flow matching denoising steps (default: 30)")
@click.option("--guidance-scale", "-g", type=float, default=7.5, help="Classifier-free guidance scale (default: 7.5)")
@click.option("--octree-res", type=int, default=256, help="Marching cubes resolution (default: 256)")
@click.option("--faces", type=int, default=40000, help="Target face count after decimation (default: 40000)")
@click.option("--seed", type=int, default=None, help="Deterministic random seed")
@click.option("--no-bg-remove", is_flag=True, default=False, help="Skip automated foreground subject isolation")
def generate_3d_cli(
    image: Optional[str],
    prompt: Optional[str],
    model: str,
    output: str,
    steps: int,
    guidance_scale: float,
    octree_res: int,
    faces: int,
    seed: Optional[int],
    no_bg_remove: bool,
):
    """Generates a watertight 3D mesh (.glb) from an image or prompt using MLX."""
    if not image and not prompt:
        click.echo(click.style("Error: Either --image or --prompt must be provided.", fg="red"), err=True)
        sys.exit(1)

    from tpm_mlx.engine_3d import MLX3DEngine
    from tpm_mlx.schemas.threed import ThreeDGenerationRequest

    click.echo(click.style(f"Initializing 3D engine: {model}...", fg="cyan"))
    engine = MLX3DEngine(model_id=model)
    engine.load_pipeline(model)

    out_p = Path(output)
    req = ThreeDGenerationRequest(
        model=model,
        image=image,
        prompt=prompt,
        steps=steps,
        guidance_scale=guidance_scale,
        octree_resolution=octree_res,
        target_face_count=faces,
        seed=seed,
        auto_remove_bg=not no_bg_remove,
        export_formats=["glb"],
    )

    click.echo(click.style(f"Generating 3D mesh ({octree_res}³ grid, {steps} steps, target {faces} faces)...", fg="yellow"))
    resp, exported = engine.generate_mesh(req, output_dir=out_p.parent)

    # Move or rename the exported GLB to the exact target path if different
    glb_path = exported.get("glb")
    if glb_path and Path(glb_path) != out_p:
        import shutil
        shutil.copyfile(glb_path, out_p)

    m = resp.tpm_metrics
    click.echo(click.style(f"Success! Watertight 3D mesh saved to {output}", fg="green", bold=True))
    click.echo(
        f"Latency: {m.generation_time_s}s | Faces: {m.faces:,} | "
        f"Vertices: {m.vertices:,} | Peak VRAM: {m.peak_memory_gb} GB"
    )


@main.command(name="ps")
@click.option("--json", "json_output", is_flag=True, default=False, help="Output process listing in JSON format")
def list_running_processes(json_output: bool):
    """Lists all running TPM-MLX server daemons, ports, models, and memory."""
    import subprocess
    import json
    import urllib.request

    try:
        ps_out = subprocess.check_output(["ps", "-eo", "pid,command"], text=True)
    except Exception as e:
        click.echo(click.style(f"Error querying process table: {e}", fg="red"), err=True)
        return

    instances = []
    for line in ps_out.splitlines():
        line_clean = line.strip()
        if "tpm-mlx:" in line_clean and "grep" not in line_clean and "ps -eo" not in line_clean:
            parts = line_clean.split(None, 1)
            if len(parts) == 2:
                pid = int(parts[0])
                cmd = parts[1]
                port = None
                try:
                    port_str = cmd.split("tpm-mlx:")[1].split()[0].split("[")[0].strip()
                    port = int(port_str)
                except Exception:
                    pass

                model_str = "unknown"
                if "[" in cmd and "]" in cmd:
                    model_str = cmd.split("[")[1].split("]")[0]

                # Query HTTP /v1/status if available
                status_info = {"status": "running", "active_memory_gb": "N/A"}
                if port:
                    try:
                        req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/status")
                        with urllib.request.urlopen(req, timeout=0.5) as resp:
                            if resp.status == 200:
                                data = json.loads(resp.read().decode())
                                status_info["status"] = "healthy"
                                status_info["active_memory_gb"] = f"{data.get('active_memory_gb', 0.0):.2f} GB"
                                if "process_title" in data:
                                    cmd = data["process_title"]
                    except Exception:
                        pass

                instances.append({
                    "pid": pid,
                    "port": port,
                    "command": cmd,
                    "models": model_str,
                    "status": status_info["status"],
                    "memory": status_info["active_memory_gb"],
                })

    if json_output:
        click.echo(json.dumps(instances, indent=2))
        return

    if not instances:
        click.echo(click.style("No active TPM-MLX server daemons found.", fg="yellow"))
        return

    click.echo(click.style("\n=== Active TPM-MLX Server Daemons ===", fg="cyan", bold=True))
    header = f"{'PID':<8} {'PORT':<8} {'STATUS':<10} {'MEMORY':<12} {'ACTIVE MODELS'}"
    click.echo(click.style(header, bold=True))
    click.echo("-" * 75)
    for inst in instances:
        color = "green" if inst["status"] == "healthy" else "yellow"
        click.echo(
            f"{inst['pid']:<8} "
            f"{str(inst['port']) if inst['port'] else 'N/A':<8} "
            f"{click.style(inst['status'], fg=color):<19} "
            f"{inst['memory']:<12} "
            f"{inst['models']}"
        )
    click.echo("")


if __name__ == "__main__":
    main()

