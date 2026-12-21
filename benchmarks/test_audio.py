# Copyright © 2026 TPM-MLX Authors. All rights reserved.

"""Unit and API contract tests for TPM-MLX Native Audio (STT, TTS, multimodal chat, coexistence)."""

import asyncio
import base64
import io
import subprocess
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from tpm_mlx import state
from tpm_mlx.audio_engine import (
    MAX_AUDIO_UPLOAD_BYTES,
    decode_audio_to_pcm16k,
    decode_audio_to_pcm16k_sync,
    encode_audio_bytes,
)
from tpm_mlx.server import app
from tpm_mlx.utils import classify_audio_model, get_cached_models, update_process_title
from tpm_mlx.vlm import extract_multimodal_inputs, extract_text_and_images


def _make_sine_wav_bytes(sr: int = 44100, duration_s: float = 0.5, stereo: bool = True) -> bytes:
    t = np.linspace(0, duration_s, int(sr * duration_s), endpoint=False, dtype=np.float32)
    wave = 0.3 * np.sin(2.0 * np.pi * 440.0 * t)
    if stereo:
        wave = np.stack([wave, wave * 0.5], axis=-1)
    buf = io.BytesIO()
    sf.write(buf, wave, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def _transcode_via_ffmpeg(wav_bytes: bytes, fmt: str) -> bytes:
    if fmt == "mp3":
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "wav", "-i", "pipe:0", "-f", "mp3", "pipe:1"]
    elif fmt == "m4a":
        cmd = [
            "ffmpeg", "-y", "-loglevel", "error", "-f", "wav", "-i", "pipe:0",
            "-c:a", "aac", "-movflags", "frag_keyframe+empty_moov", "-f", "mp4", "pipe:1",
        ]
    else:
        raise ValueError(fmt)
    res = subprocess.run(cmd, input=wav_bytes, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
    return res.stdout


# ---------------------------------------------------------------------------
# 1. Audio Decoding & Encoding
# ---------------------------------------------------------------------------

def test_decode_stereo_wav_to_pcm16k():
    wav_bytes = _make_sine_wav_bytes(sr=44100, duration_s=0.5, stereo=True)
    pcm, dur = decode_audio_to_pcm16k_sync(wav_bytes, fmt_hint="wav")
    assert pcm.dtype == np.float32
    assert pcm.ndim == 1
    assert abs(dur - 0.5) < 0.02
    assert abs(pcm.size - 8000) <= 50


def test_decode_mp3_and_m4a_ffmpeg_fallback():
    wav_bytes = _make_sine_wav_bytes(sr=24000, duration_s=0.4, stereo=False)
    for fmt in ("mp3", "m4a"):
        encoded = _transcode_via_ffmpeg(wav_bytes, fmt)
        pcm, dur = asyncio.run(decode_audio_to_pcm16k(encoded, fmt_hint=fmt))
        assert pcm.dtype == np.float32
        assert pcm.ndim == 1
        assert pcm.size > 0
        assert abs(dur - 0.4) < 0.15


def test_encode_audio_bytes_formats():
    t = np.linspace(0, 0.25, 4000, endpoint=False, dtype=np.float32)
    pcm = 0.25 * np.sin(2.0 * np.pi * 440.0 * t)

    wav_b, wav_mime = encode_audio_bytes(pcm, 16000, "wav")
    assert wav_mime == "audio/wav"
    assert wav_b[:4] == b"RIFF"

    pcm_b, pcm_mime = encode_audio_bytes(pcm, 16000, "pcm")
    assert pcm_mime == "audio/pcm"
    assert len(pcm_b) == pcm.size * 2

    flac_b, flac_mime = encode_audio_bytes(pcm, 16000, "flac")
    assert flac_mime == "audio/flac"
    assert flac_b[:4] == b"fLaC"

    mp3_b, mp3_mime = encode_audio_bytes(pcm, 16000, "mp3")
    assert mp3_mime == "audio/mpeg"
    assert len(mp3_b) > 100


# ---------------------------------------------------------------------------
# 2. Model Discovery & Classification
# ---------------------------------------------------------------------------

def test_classify_audio_model():
    assert classify_audio_model("mlx-community/whisper-large-v3-turbo", {"model_type": "whisper"}) == "stt"
    assert classify_audio_model("mlx-community/whisper-small-mlx", {}) == "stt"
    assert classify_audio_model("mlx-community/chatterbox-multilingual-v3", {}) == "tts"
    assert classify_audio_model("mlx-community/Kokoro-82M-bf16", {}) == "tts"
    assert classify_audio_model("mlx-community/gemma-4-e4b-it-4bit", {"audio_config": {}}) == "multimodal_audio"
    assert classify_audio_model("mlx-community/Qwen3-8B-4bit", {"model_type": "qwen3"}) is None
    assert classify_audio_model("mlx-community/NVIDIA-Nemotron-3.5-Bolt-E4B-OptiQ-4bit", {}) is None


def test_get_cached_models_includes_audio():
    cached = get_cached_models()
    by_id = {m["repo_id"]: m for m in cached}

    if "mlx-community/whisper-large-v3-turbo" in by_id:
        w = by_id["mlx-community/whisper-large-v3-turbo"]
        assert w["is_audio"] is True
        assert w["audio_type"] == "stt"
        assert w["is_image"] is False
        assert w["is_draft"] is False

    if "mlx-community/chatterbox-multilingual-v3" in by_id:
        c = by_id["mlx-community/chatterbox-multilingual-v3"]
        assert c["is_audio"] is True
        assert c["audio_type"] == "tts"
        assert c["is_image"] is False

    if "mlx-community/gemma-4-e4b-it-4bit" in by_id:
        g = by_id["mlx-community/gemma-4-e4b-it-4bit"]
        assert g["audio_type"] == "multimodal_audio"
        assert g["is_audio"] is True


# ---------------------------------------------------------------------------
# 3. Coexistence Policy, Busy Guards & Process Title
# ---------------------------------------------------------------------------

def test_audio_coexistence_and_process_title():
    mock_llm = MagicMock()
    mock_stt = MagicMock()
    mock_stt.model_id = "mlx-community/whisper-large-v3-turbo"
    mock_tts = MagicMock()
    mock_tts.model_id = "mlx-community/chatterbox-multilingual-v3"

    orig = (
        state.engine, state.loaded_model_id,
        state.stt_engine, state.loaded_stt_model_id,
        state.tts_engine, state.loaded_tts_model_id,
    )
    try:
        state.engine = mock_llm
        state.loaded_model_id = "mlx-community/gemma-4-e4b-it-4bit"

        with patch("tpm_mlx.audio_engine.MLXSTTEngine") as MockSTT, \
             patch("tpm_mlx.audio_engine.MLXTTSEngine") as MockTTS:
            MockSTT.return_value = mock_stt
            MockTTS.return_value = mock_tts

            asyncio.run(state.get_or_load_stt_engine("mlx-community/whisper-large-v3-turbo"))
            asyncio.run(state.get_or_load_tts_engine("mlx-community/chatterbox-multilingual-v3"))

        # All three coexist simultaneously without mutual unload
        assert state.engine is mock_llm
        assert state.stt_engine is mock_stt
        assert state.tts_engine is mock_tts

        title = update_process_title(port=2505)
        assert "llm:gemma-4-e4b-it-4bit" in title
        assert "stt:whisper-large-v3-turbo" in title
        assert "tts:chatterbox-multilingual-v3" in title

        client = TestClient(app)
        status_resp = client.get("/v1/status")
        assert status_resp.status_code == 200
        active_models = status_resp.json()["active_models"]
        assert active_models["stt"] == "mlx-community/whisper-large-v3-turbo"
        assert active_models["tts"] == "mlx-community/chatterbox-multilingual-v3"

        # Busy guard returns 409 Conflict on unload while active_inference is held
        with state.active_inference("audio_stt"):
            conflict_resp = client.post("/v1/unload", json={"modality": "stt"})
            assert conflict_resp.status_code == 409
            conflict_audio = client.post("/v1/audio/models/unload", json={"modality": "stt"})
            assert conflict_audio.status_code == 409

        # Unload STT individually leaves TTS and LLM loaded
        ok_resp = client.post("/v1/unload", json={"modality": "stt"})
        assert ok_resp.status_code == 200
        assert "stt" in ok_resp.json()["unloaded"]
        assert state.stt_engine is None
        assert state.tts_engine is mock_tts
        assert state.engine is mock_llm

        # Unload TTS individually
        ok_tts = client.post("/v1/audio/models/unload", json={"modality": "tts"})
        assert ok_tts.status_code == 200
        assert "tts" in ok_tts.json()["unloaded"]
        assert state.tts_engine is None
        assert state.engine is mock_llm
    finally:
        (
            state.engine, state.loaded_model_id,
            state.stt_engine, state.loaded_stt_model_id,
            state.tts_engine, state.loaded_tts_model_id,
        ) = orig
        state.busy_counts["audio_stt"] = 0
        state.busy_counts["audio_tts"] = 0


# ---------------------------------------------------------------------------
# 4. Audio API Endpoint Contracts
# ---------------------------------------------------------------------------

def test_transcriptions_and_translations_endpoints():
    wav_bytes = _make_sine_wav_bytes(sr=16000, duration_s=0.5, stereo=False)
    mock_stt = MagicMock()
    mock_stt.transcribe.return_value = {
        "text": "Hello Nidhi and Lokesh.",
        "language": "en",
        "segments": [{"id": 0, "start": 0.0, "end": 0.5, "text": "Hello Nidhi and Lokesh."}],
        "inference_ms": 123.4,
    }

    client = TestClient(app)
    with patch.object(state, "get_or_load_stt_engine", return_value=mock_stt):
        r_json = client.post(
            "/v1/audio/transcriptions",
            files={"file": ("sample.wav", wav_bytes, "audio/wav")},
            data={"model": "mlx-community/whisper-large-v3-turbo", "language": "en", "prompt": "Nidhi, Lokesh"},
        )
        assert r_json.status_code == 200
        assert r_json.json() == {"text": "Hello Nidhi and Lokesh."}
        call_kwargs = mock_stt.transcribe.call_args.kwargs
        assert call_kwargs["prompt"] == "Nidhi, Lokesh"
        assert call_kwargs["task"] == "transcribe"

        r_text = client.post(
            "/v1/audio/transcriptions",
            files={"file": ("sample.wav", wav_bytes, "audio/wav")},
            data={"response_format": "text"},
        )
        assert r_text.status_code == 200
        assert r_text.text == "Hello Nidhi and Lokesh."

        r_verbose = client.post(
            "/v1/audio/transcriptions",
            files={"file": ("sample.wav", wav_bytes, "audio/wav")},
            data={"response_format": "verbose_json"},
        )
        assert r_verbose.status_code == 200
        vb = r_verbose.json()
        assert vb["text"] == "Hello Nidhi and Lokesh."
        assert vb["task"] == "transcribe"
        assert vb["language"] == "en"
        assert vb["inference_ms"] == 123.4
        assert len(vb["segments"]) == 1

        r_trans = client.post(
            "/v1/audio/translations",
            files={"file": ("sample.wav", wav_bytes, "audio/wav")},
            data={"model": "mlx-community/whisper-large-v3-turbo"},
        )
        assert r_trans.status_code == 200
        assert mock_stt.transcribe.call_args.kwargs["task"] == "translate"


def test_transcription_rejects_oversized_upload():
    client = TestClient(app)
    huge = b"0" * (MAX_AUDIO_UPLOAD_BYTES + 1)
    r = client.post(
        "/v1/audio/transcriptions",
        files={"file": ("big.wav", huge, "audio/wav")},
    )
    assert r.status_code == 413


def test_speech_endpoint_formats():
    t = np.linspace(0, 0.25, 6000, endpoint=False, dtype=np.float32)
    fake_pcm = 0.2 * np.sin(2.0 * np.pi * 440.0 * t)
    mock_tts = MagicMock()
    mock_tts.synthesize.return_value = (fake_pcm, 24000, 210.5)
    mock_tts.synthesize_stream.return_value = iter([(fake_pcm[:3000], 24000), (fake_pcm[3000:], 24000)])

    client = TestClient(app)
    with patch.object(state, "get_or_load_tts_engine", return_value=mock_tts):
        r_wav = client.post("/v1/audio/speech", json={"input": "Hello", "response_format": "wav"})
        assert r_wav.status_code == 200
        assert r_wav.headers["content-type"].startswith("audio/wav")
        assert r_wav.content[:4] == b"RIFF"

        r_pcm = client.post("/v1/audio/speech", json={"input": "Hello", "response_format": "pcm"})
        assert r_pcm.status_code == 200
        assert r_pcm.headers["content-type"].startswith("audio/pcm")
        assert len(r_pcm.content) == fake_pcm.size * 2

        r_mp3 = client.post("/v1/audio/speech", json={"input": "Hello", "response_format": "mp3"})
        assert r_mp3.status_code == 200
        assert r_mp3.headers["content-type"].startswith("audio/mpeg")
        assert len(r_mp3.content) > 100


def test_audio_model_load_endpoint():
    client = TestClient(app)
    with patch.object(state, "get_or_load_stt_engine") as mock_stt_load, \
         patch.object(state, "get_or_load_tts_engine") as mock_tts_load:
        r1 = client.post("/v1/audio/models/load", json={"model_id": "mlx-community/whisper-small-mlx", "modality": "stt"})
        assert r1.status_code == 200
        mock_stt_load.assert_awaited_once_with("mlx-community/whisper-small-mlx")

        r2 = client.post("/v1/audio/models/load", json={"model_id": "mlx-community/chatterbox-multilingual-v3", "modality": "tts"})
        assert r2.status_code == 200
        mock_tts_load.assert_awaited_once_with("mlx-community/chatterbox-multilingual-v3")


# ---------------------------------------------------------------------------
# 5. Multimodal Audio Input Extraction & Path-Traversal Safety
# ---------------------------------------------------------------------------

def test_extract_multimodal_inputs_and_traversal_guard():
    wav_bytes = _make_sine_wav_bytes(sr=16000, duration_s=0.3, stereo=False)
    b64 = base64.b64encode(wav_bytes).decode("ascii")

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "What did I say?"},
                {"type": "input_audio", "input_audio": {"data": b64, "format": "wav"}},
                {"type": "audio_url", "audio_url": {"url": f"data:audio/wav;base64,{b64}"}},
                {"type": "audio_url", "audio_url": {"url": "/etc/passwd"}},
                {"type": "audio_url", "audio_url": {"url": "/audio/../../pyproject.toml"}},
            ],
        }
    ]
    formatted, images, audios = extract_multimodal_inputs(messages)
    assert formatted[0]["content"] == "What did I say?"
    assert images == []
    # Only the two valid base64 audio blocks should load; traversal paths rejected
    assert len(audios) == 2
    for arr in audios:
        assert isinstance(arr, np.ndarray)
        assert arr.dtype == np.float32
        assert arr.ndim == 1

    # Backwards-compatible wrapper still returns (messages, images)
    f2, imgs2 = extract_text_and_images(messages)
    assert f2[0]["content"] == "What did I say?"
    assert imgs2 == []
