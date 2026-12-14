"""Handler RunPod Serverless (e servidor HTTP FastAPI opcional) para VoxCPM2 + Faster-Whisper Turbo v3."""

import base64
import os
from typing import Any
import urllib.request

from engine import VoxCPMServerlessEngine

VOICES_DIR = os.environ.get("VOICES_DIR", "/runpod-volume/voices")
_ENGINE: VoxCPMServerlessEngine | None = None


def get_engine() -> VoxCPMServerlessEngine:
    global _ENGINE
    if _ENGINE is None:
        _ENGINE = VoxCPMServerlessEngine(
            vox_model_id=os.environ.get("VOXCPM_MODEL_ID", "openbmb/VoxCPM2"),
            whisper_model_id=os.environ.get("WHISPER_MODEL_ID", "large-v3-turbo"),
            load_denoiser=os.environ.get("VOXCPM_LOAD_DENOISER", "0") == "1",
            optimize=os.environ.get("VOXCPM_OPTIMIZE", "1") == "1",
            cache_max_voices=int(os.environ.get("VOXCPM_CACHE_VOICES", "16")),
        )
    return _ENGINE


def _resolve_reference_audio(inp: dict[str, Any]) -> tuple[bytes, str | None]:
    """Resolve referência a partir de voice_id (volume), ref_audio_base64 ou ref_audio_url."""
    ref_text = inp.get("ref_text")

    if inp.get("voice_id"):
        voice_id = os.path.basename(str(inp["voice_id"]))
        wav_path = os.path.join(VOICES_DIR, f"{voice_id}.wav")
        if not os.path.exists(wav_path):
            raise ValueError(f"voice_id não encontrado em {VOICES_DIR}: {voice_id}")
        txt_path = os.path.join(VOICES_DIR, f"{voice_id}.txt")
        if not ref_text and os.path.exists(txt_path):
            ref_text = open(txt_path, encoding="utf-8").read().strip()
        return open(wav_path, "rb").read(), ref_text

    if inp.get("ref_audio_base64"):
        raw = str(inp["ref_audio_base64"])
        if "," in raw and raw.startswith("data:"):
            raw = raw.split(",", 1)[1]
        return base64.b64decode(raw), ref_text

    if inp.get("ref_audio_url"):
        url = str(inp["ref_audio_url"])
        if not url.startswith(("http://", "https://")):
            raise ValueError("ref_audio_url precisa começar com http:// ou https://")
        req = urllib.request.Request(url, headers={"User-Agent": "voxcpm2-serverless/1.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            return resp.read(), ref_text

    raise ValueError("Informe uma referência: 'ref_audio_url', 'ref_audio_base64' ou 'voice_id'.")


def process_request(inp: dict[str, Any], engine: VoxCPMServerlessEngine | None = None) -> dict[str, Any]:
    """Valida payload, executa síntese e devolve JSON serializável com audio_base64."""
    text = (inp.get("text") or "").strip()
    if not text:
        raise ValueError("Campo obrigatório 'text' está vazio.")

    ref_bytes, resolved_ref_text = _resolve_reference_audio(inp)
    eng = engine or get_engine()

    res = eng.synthesize(
        text=text,
        ref_bytes=ref_bytes,
        mode=str(inp.get("mode", "ultimate")).lower(),
        ref_text=resolved_ref_text,
        style_prompt=inp.get("style_prompt"),
        language=str(inp.get("language", "pt")).lower(),
        normalize_ptbr_enabled=bool(inp.get("normalize_ptbr", True)),
        split_sentences_enabled=bool(inp.get("split_sentences", True)),
        pause_ms=int(inp.get("pause_ms", 250)),
        cfg_value=float(inp.get("cfg_value", 2.0)),
        inference_timesteps=int(inp.get("inference_timesteps", 10)),
        seed=int(inp["seed"]) if inp.get("seed") is not None else None,
        auto_validate=bool(inp.get("auto_validate", False)),
        max_wer=float(inp.get("max_wer", 0.35)),
        max_retries=int(inp.get("max_retries", 2)),
        output_format=str(inp.get("output_format", "wav")).lower(),
    )

    audio_b64 = base64.b64encode(res.pop("audio_bytes")).decode("ascii")
    if not inp.get("return_ref_text", True):
        res.pop("ref_text_used", None)
    res["audio_base64"] = audio_b64
    return res


def handler(job: dict[str, Any]) -> dict[str, Any]:
    """Entrypoint padrão RunPod Serverless."""
    try:
        return process_request(job.get("input") or {})
    except Exception as exc:
        return {"error": str(exc)}


def _run_http_server(port: int) -> None:
    import uvicorn
    from fastapi import FastAPI, HTTPException

    app = FastAPI(title="VoxCPM2 + Faster-Whisper Turbo v3")

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/generate")
    def generate(payload: dict[str, Any]) -> dict[str, Any]:
        try:
            return process_request(payload)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    get_engine().load()
    uvicorn.run(app, host="0.0.0.0", port=port)


if __name__ == "__main__":
    import sys

    if "--http" in sys.argv:
        port = int(os.environ.get("PORT", "8000"))
        _run_http_server(port)
    else:
        import runpod

        get_engine().load()  # Pré-aquece VoxCPM2 + Whisper Turbo no boot do worker
        runpod.serverless.start({"handler": handler})
