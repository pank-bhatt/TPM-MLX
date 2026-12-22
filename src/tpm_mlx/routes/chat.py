# Copyright © 2026 TPM-MLX Authors. All rights reserved.

"""
OpenAI-compatible /v1/chat/completions endpoint.
Supports streaming SSE chunks with real-time performance telemetry,
speculative token acceptance statistics, reasoning <think> flags, and multimodal vision.
"""

import os
import re
import json
import time
import uuid
import asyncio
import threading
import logging
from typing import Optional, Dict, Any, List
from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse, JSONResponse

from tpm_mlx import state
from tpm_mlx.schemas.chat import ChatCompletionRequest
from tpm_mlx.vlm import extract_multimodal_inputs
from tpm_mlx.utils import apply_chat_template_fallback, get_active_memory_gb

logger = logging.getLogger("tpm-mlx.routes.chat")
router = APIRouter(prefix="/v1", tags=["chat"])


def parse_model_tool_calls(text: str) -> List[Dict[str, Any]]:
    """
    Extracts structured tool calls from model output supporting Qwen, Nemotron, Hermes, and XML formats.
    Returns list of dicts: [{"id": "call_...", "type": "function", "function": {"name": "...", "arguments": "{...}"}}]
    """
    calls = []

    # 1. Nemotron/Bolt syntax: <|tool_call>call: "name", "args": {...}}<|tool_end|>
    p1 = re.finditer(r'<\|tool_call>call:\s*["\']([^"\']+)["\'],\s*"args":\s*(\{.*?\})\}?<\|tool_end\|>', text, re.DOTALL)
    for m in p1:
        name = m.group(1).strip()
        raw_args = m.group(2).strip()
        call_id = f"call_{uuid.uuid4().hex[:8]}"
        calls.append({
            "id": call_id,
            "type": "function",
            "function": {
                "name": name,
                "arguments": raw_args
            }
        })

    # 2. Standard XML tag syntax: <tool_call>...</tool_call>
    p2 = re.finditer(r'<tool_call>(.*?)</tool_call>', text, re.DOTALL)
    for m in p2:
        raw_content = m.group(1).strip()
        try:
            parsed = json.loads(raw_content)
            if isinstance(parsed, dict):
                t_name = parsed.get("name") or parsed.get("tool")
                t_args = parsed.get("arguments") or parsed.get("parameters") or parsed.get("args") or {}
                call_id = f"call_{uuid.uuid4().hex[:8]}"
                calls.append({
                    "id": call_id,
                    "type": "function",
                    "function": {
                        "name": t_name,
                        "arguments": json.dumps(t_args) if isinstance(t_args, dict) else str(t_args)
                    }
                })
        except Exception:
            continue

    # 3. Markdown code block fallback: ```tool_call\n{...}\n```
    p3 = re.finditer(r'```(?:tool_call|json)\s*\n(\s*\{.*?"(?:name|tool)"\s*:.*?\})\s*```', text, re.DOTALL)
    for m in p3:
        raw_content = m.group(1).strip()
        try:
            parsed = json.loads(raw_content)
            if isinstance(parsed, dict) and ("name" in parsed or "tool" in parsed):
                t_name = parsed.get("name") or parsed.get("tool")
                t_args = parsed.get("arguments") or parsed.get("parameters") or parsed.get("args") or {}
                call_id = f"call_{uuid.uuid4().hex[:8]}"
                calls.append({
                    "id": call_id,
                    "type": "function",
                    "function": {
                        "name": t_name,
                        "arguments": json.dumps(t_args) if isinstance(t_args, dict) else str(t_args)
                    }
                })
        except Exception:
            continue

    return calls


@router.post("/chat/completions")
async def chat_completions(req: ChatCompletionRequest):
    """
    OpenAI-compatible chat completions endpoint with reasoning filtering and performance stats.
    """
    current_engine = state.engine
    current_model_id = state.loaded_model_id

    # If model is currently loading, await completion or return 503
    if current_engine is None:
        if state.is_loading:
            if state.loading_task and not state.loading_task.done():
                logger.info(f"Chat request arrived while model '{state.loading_model_id}' is loading. Waiting for load task...")
                try:
                    await asyncio.wait_for(asyncio.shield(state.loading_task), timeout=20.0)
                    current_engine = state.engine
                    current_model_id = state.loaded_model_id
                except Exception as wait_err:
                    logger.warning(f"Wait for in-flight model loading concluded with: {wait_err}")

            if current_engine is None:
                raise HTTPException(
                    status_code=503,
                    detail=f"Model '{state.loading_model_id}' is currently loading. Please retry in a few moments.",
                    headers={"Retry-After": "5"}
                )

        # On-Demand Auto-Loading: if no engine is active and not loading, auto-load designated model
        if current_engine is None:
            target_model = None
            alias_names = {"default", "model", "auto", "fast", "heavy", "clinical", "tpm-mlx", "llm", "chat"}
            req_model_clean = req.model.strip() if (req.model and req.model.strip()) else ""

            # If explicit repo path or local directory provided and not a tier alias
            if req_model_clean and req_model_clean.lower() not in alias_names and ("/" in req_model_clean or os.path.exists(req_model_clean)):
                target_model = req_model_clean
            elif os.environ.get("TPM_STANDBY_MODEL"):
                target_model = os.environ.get("TPM_STANDBY_MODEL")
            elif os.environ.get("TPM_DEFAULT_MODEL") and os.environ.get("TPM_DEFAULT_MODEL").lower() not in ("none", "null", ""):
                target_model = os.environ.get("TPM_DEFAULT_MODEL")
            elif req_model_clean and req_model_clean.lower() not in alias_names:
                target_model = req_model_clean

            if target_model:
                logger.info(f"On-Demand Activation: Auto-loading '{target_model}' for chat completion...")
                target_draft = os.environ.get("TPM_STANDBY_DRAFT_MODEL") or os.environ.get("TPM_DEFAULT_DRAFT_MODEL")
                if not target_draft:
                    if "qwen3.6-35b-a3b" in target_model.lower():
                        target_draft = "mlx-community/Qwen3.6-35B-A3B-MTP-4bit"
                    elif "gemma-4-e2b" in target_model.lower():
                        target_draft = "mlx-community/gemma-4-E2B-it-assistant-bf16"
                    elif "gemma-4-e4b" in target_model.lower():
                        target_draft = "mlx-community/gemma-4-E4B-it-qat-assistant-4bit"

                kv_size = int(os.environ.get("TPM_MAX_KV_SIZE", str(state.default_max_kv_size)))
                enable_mtp = os.environ.get("TPM_ENABLE_MTP", "True").lower() == "true"
                num_draft = int(os.environ.get("TPM_NUM_DRAFT_TOKENS")) if os.environ.get("TPM_NUM_DRAFT_TOKENS") else None

                load_coro = state.load_engine(
                    model_id=target_model,
                    max_kv_size=kv_size,
                    draft_model=target_draft,
                    enable_mtp=enable_mtp,
                    num_draft_tokens=num_draft,
                )
                load_task = asyncio.create_task(load_coro)
                state.loading_task = load_task
                try:
                    await asyncio.shield(load_task)
                    current_engine = state.engine
                    current_model_id = state.loaded_model_id
                except (state.EngineBusyError, state.MemoryAdmissionError):
                    raise
                except Exception as load_err:
                    logger.error(f"On-demand auto-load of {target_model} failed: {load_err}")
                    raise HTTPException(status_code=500, detail=f"Failed to auto-load model '{target_model}': {load_err}")

        if current_engine is None:
            raise HTTPException(
                status_code=400,
                detail="No model is loaded. Please specify a model in request or load via /v1/load_model.",
            )

    # Resolve reasoning flag
    if req.reasoning is not None:
        show_reasoning = req.reasoning
    else:
        show_reasoning = os.environ.get("TPM_DEFAULT_REASONING", "False").lower() == "true"

    # Standard OpenAI Chat template format mapping with multimodal image/audio extraction
    formatted_messages, images, audios = extract_multimodal_inputs(req.messages)
    last_msg = formatted_messages[-1].get("content", "") if formatted_messages else ""
    logger.info(
        f"Chat completion request: model={req.model}, msgs_count={len(formatted_messages)}, "
        f"images_count={len(images)}, audios_count={len(audios)}, last_msg={last_msg[:120]!r}"
    )

    try:
        if hasattr(current_engine, "processor") and hasattr(current_engine.processor, "apply_chat_template"):
            from mlx_vlm.prompt_utils import apply_chat_template
            cfg = getattr(current_engine.model, "config", getattr(current_engine, "config", None))
            if getattr(current_engine, "backend", "") == "bonsai2" or (isinstance(cfg, dict) and cfg.get("model_type") == "prism_hadamard_qwen35") or getattr(cfg, "model_type", None) == "prism_hadamard_qwen35":
                from tpm_mlx.bonsai2 import chat_config
                cfg = chat_config(current_engine.config if isinstance(current_engine.config, dict) else cfg)
            kwargs = {}
            if req.tools:
                kwargs["tools"] = req.tools
            prompt = apply_chat_template(
                current_engine.processor,
                cfg,
                formatted_messages,
                num_images=len(images) if images else 0,
                num_audios=len(audios) if audios else 0,
                **kwargs
            )
            if prompt.endswith("<tool_response|>"):
                prompt += "<|turn>model\n"
        else:
            kwargs = {
                "tokenize": False,
                "add_generation_prompt": True,
            }
            if req.tools:
                kwargs["tools"] = req.tools
            prompt = current_engine.tokenizer.apply_chat_template(
                formatted_messages,
                **kwargs
            )
            if prompt.endswith("<tool_response|>"):
                prompt += "<|turn>model\n"
    except Exception as e:
        prompt = apply_chat_template_fallback(formatted_messages, current_engine.tokenizer)
        logger.warning(f"Could not apply tokenizer template ({e}), using fallback formatting.")

    chat_id = f"chatcmpl-{uuid.uuid4()}"
    created_time = int(time.time())

    loop = asyncio.get_running_loop()

    if req.stream:
        async def event_generator():
            queue = asyncio.Queue()
            cancel_event = threading.Event()

            def producer():
                with state.active_inference("text"):
                    try:
                        for response in current_engine.generate_stream(
                            prompt=prompt,
                            max_tokens=req.max_tokens,
                            temperature=req.temperature,
                            show_reasoning=show_reasoning,
                            images=images if images else None,
                            audios=audios if audios else None,
                        ):
                            if cancel_event.is_set():
                                logger.info("Stream generation aborted: client disconnected.")
                                break
                            loop.call_soon_threadsafe(queue.put_nowait, response)
                        if not cancel_event.is_set():
                            loop.call_soon_threadsafe(queue.put_nowait, None)
                    except Exception as ex:
                        logger.error(f"Error in stream producer thread: {ex}")
                        loop.call_soon_threadsafe(queue.put_nowait, ex)

            # Start generator in executor thread
            loop.run_in_executor(state.mlx_executor, producer)

            prompt_tokens_count = 0
            completion_tokens_count = 0
            generation_tps = 0.0
            prompt_tps = 0.0
            peak_mem = 0.0
            ttft = 0.0
            start_time = time.perf_counter()
            metrics_sent = False
            accumulated_stream_text = ""

            try:
                while True:
                    item = await queue.get()
                    if item is None:
                        # Finalize stream and emit metrics chunk if not already sent
                        if not metrics_sent and completion_tokens_count > 0:
                            detected_tools = parse_model_tool_calls(accumulated_stream_text) if req.tools else []
                            finish_res = "tool_calls" if detected_tools else "stop"
                            delta_payload = {}
                            if detected_tools:
                                delta_payload["tool_calls"] = [
                                    {"index": idx, "id": tc["id"], "type": "function", "function": tc["function"]}
                                    for idx, tc in enumerate(detected_tools)
                                ]
                            final_chunk = {
                                "id": chat_id,
                                "object": "chat.completion.chunk",
                                "created": created_time,
                                "model": current_model_id,
                                "choices": [
                                    {
                                        "index": 0,
                                        "delta": delta_payload,
                                        "finish_reason": finish_res
                                    }
                                ],
                                "usage": {
                                    "prompt_tokens": prompt_tokens_count,
                                    "completion_tokens": completion_tokens_count,
                                    "total_tokens": prompt_tokens_count + completion_tokens_count
                                },
                                "tpm_metrics": {
                                    "tps": round(generation_tps, 2),
                                    "ttft_ms": round(ttft, 2),
                                    "prompt_tps": round(prompt_tps, 2),
                                    "peak_memory_gb": round(peak_mem if peak_mem > 0 else get_active_memory_gb(), 2),
                                    "active_memory_gb": round(get_active_memory_gb(), 2),
                                    "prompt_tokens": prompt_tokens_count,
                                    "generation_tokens": completion_tokens_count,
                                    "speculation_mode": current_engine.speculation_mode if current_engine else "none",
                                    "acceptance_rate": round(current_engine.speculation_stats.acceptance_rate, 4) if current_engine else 0.0,
                                    "draft_tokens_total": current_engine.speculation_stats.draft_tokens_total if current_engine else 0,
                                    "accepted_tokens_total": current_engine.speculation_stats.accepted_tokens_total if current_engine else 0,
                                }
                            }
                            yield f"data: {json.dumps(final_chunk)}\n\n"
                        break

                    if isinstance(item, Exception):
                        yield f"data: {{\"error\": \"{str(item)}\"}}\n\n"
                        break

                    completion_tokens_count = item.generation_tokens
                    prompt_tokens_count = item.prompt_tokens
                    generation_tps = item.generation_tps
                    prompt_tps = item.prompt_tps
                    peak_mem = item.peak_memory
                    if item.text:
                        accumulated_stream_text += item.text

                    if ttft == 0.0 and (completion_tokens_count > 0 or bool(item.text)):
                        ttft = max((time.perf_counter() - start_time) * 1000.0, 1.0)

                    finish_r = item.finish_reason
                    delta_content: Dict[str, Any] = {"content": item.text}

                    if finish_r is not None and req.tools:
                        detected_tools = parse_model_tool_calls(accumulated_stream_text)
                        if detected_tools:
                            finish_r = "tool_calls"
                            delta_content["tool_calls"] = [
                                {"index": idx, "id": tc["id"], "type": "function", "function": tc["function"]}
                                for idx, tc in enumerate(detected_tools)
                            ]

                    chunk = {
                        "id": chat_id,
                        "object": "chat.completion.chunk",
                        "created": created_time,
                        "model": current_model_id,
                        "choices": [
                            {
                                "index": 0,
                                "delta": delta_content,
                                "finish_reason": finish_r
                            }
                        ]
                    }

                    if item.finish_reason is not None:
                        metrics_sent = True
                        chunk["usage"] = {
                            "prompt_tokens": prompt_tokens_count,
                            "completion_tokens": completion_tokens_count,
                            "total_tokens": prompt_tokens_count + completion_tokens_count
                        }
                        chunk["tpm_metrics"] = {
                            "tps": round(generation_tps, 2),
                            "ttft_ms": round(ttft, 2),
                            "prompt_tps": round(prompt_tps, 2),
                            "peak_memory_gb": round(peak_mem, 2),
                            "prompt_tokens": prompt_tokens_count,
                            "generation_tokens": completion_tokens_count,
                            "speculation_mode": current_engine.speculation_mode if current_engine else "none",
                            "acceptance_rate": round(current_engine.speculation_stats.acceptance_rate, 4) if current_engine else 0.0,
                            "draft_tokens_total": current_engine.speculation_stats.draft_tokens_total if current_engine else 0,
                            "accepted_tokens_total": current_engine.speculation_stats.accepted_tokens_total if current_engine else 0,
                        }

                    yield f"data: {json.dumps(chunk)}\n\n"

                yield "data: [DONE]\n\n"
            finally:
                cancel_event.set()

        return StreamingResponse(event_generator(), media_type="text/event-stream")

    else:
        def consume_generator():
            with state.active_inference("text"):
                responses = []
                for response in current_engine.generate_stream(
                    prompt=prompt,
                    max_tokens=req.max_tokens,
                    temperature=req.temperature,
                    show_reasoning=show_reasoning,
                    images=images if images else None,
                    audios=audios if audios else None,
                ):
                    responses.append(response)
                return responses

        try:
            responses = await loop.run_in_executor(state.mlx_executor, consume_generator)
        except asyncio.CancelledError:
            raise HTTPException(status_code=503, detail="Generation interrupted due to model reload.")

        if not responses:
            raise HTTPException(status_code=500, detail="Model generated zero responses")

        full_text = "".join(r.text for r in responses)
        last_resp = responses[-1]
        ttft_ms = (last_resp.prompt_tokens / max(last_resp.prompt_tps, 1e-6) * 1000.0) if last_resp.prompt_tps > 0 else 1.0

        detected_tools = parse_model_tool_calls(full_text) if req.tools else []
        finish_res = "tool_calls" if detected_tools else (last_resp.finish_reason or "stop")
        msg_payload: Dict[str, Any] = {
            "role": "assistant",
            "content": full_text
        }
        if detected_tools:
            msg_payload["tool_calls"] = detected_tools

        response_json = {
            "id": chat_id,
            "object": "chat.completion",
            "created": created_time,
            "model": current_model_id,
            "choices": [
                {
                    "index": 0,
                    "message": msg_payload,
                    "finish_reason": finish_res
                }
            ],
            "usage": {
                "prompt_tokens": last_resp.prompt_tokens,
                "completion_tokens": last_resp.generation_tokens,
                "total_tokens": last_resp.prompt_tokens + last_resp.generation_tokens
            },
            "tpm_metrics": {
                "tps": round(last_resp.generation_tps, 2),
                "ttft_ms": round(ttft_ms, 2),
                "prompt_tps": round(last_resp.prompt_tps, 2),
                "peak_memory_gb": round(last_resp.peak_memory if last_resp.peak_memory > 0 else get_active_memory_gb(), 2),
                "active_memory_gb": round(get_active_memory_gb(), 2),
                "speculation_mode": current_engine.speculation_mode,
                "acceptance_rate": round(current_engine.speculation_stats.acceptance_rate, 4),
                "draft_tokens_total": current_engine.speculation_stats.draft_tokens_total,
                "accepted_tokens_total": current_engine.speculation_stats.accepted_tokens_total,
            }
        }

        return JSONResponse(content=response_json)
