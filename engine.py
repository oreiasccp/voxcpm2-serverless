"""Motor VoxCPM2 + Faster-Whisper Large-v3-Turbo com cache LRU por voz e suporte a modos ultimate/reference."""

from collections import OrderedDict
import hashlib
import io
import os
import subprocess
import tempfile
import time
from typing import Any

import numpy as np
import soundfile as sf

from ptbr_normalizer import calcular_wer, dividir_frases, normalizar_ptbr

PROMPT_COLOQUIAL_PTBR = (
    "Então, é... tipo assim, né? Eu tô falando pra vocês, tá? Aí a gente vê isso aí, beleza?"
)
MIME_TYPES = {
    "wav": "audio/wav",
    "mp3": "audio/mpeg",
    "ogg": "audio/ogg; codecs=opus",
}


class VoxCPMServerlessEngine:
    """Mantém VoxCPM2 e Faster-Whisper Turbo residentes na GPU com cache LRU de vozes."""

    def __init__(
        self,
        vox_model_id: str = "openbmb/VoxCPM2",
        whisper_model_id: str = "large-v3-turbo",
        load_denoiser: bool = False,
        optimize: bool = False,
        cache_max_voices: int = 16,
        tts_model: Any = None,
        whisper_model: Any = None,
    ):
        self.vox_model_id = vox_model_id
        self.whisper_model_id = whisper_model_id
        self.load_denoiser = load_denoiser
        self.optimize = optimize
        self.cache_max_voices = cache_max_voices

        self._tts = tts_model
        self._whisper = whisper_model
        self._sample_rate = getattr(tts_model, "sample_rate", 48000) if tts_model else 48000
        self._transcript_cache: OrderedDict[str, str] = OrderedDict()
        self._prompt_cache: OrderedDict[str, Any] = OrderedDict()

    def load(self) -> None:
        """Carrega VoxCPM2 (bf16) e Faster-Whisper large-v3-turbo (fp16) sob demanda."""
        if self._tts is None:
            import torch
            from voxcpm import VoxCPM

            torch.set_default_dtype(torch.bfloat16)
            wrapper = VoxCPM.from_pretrained(
                self.vox_model_id,
                load_denoiser=self.load_denoiser,
                optimize=self.optimize,
            )
            torch.set_default_dtype(torch.float32)
            self._tts = wrapper.tts_model
            self._sample_rate = self._tts.sample_rate

        if self._whisper is None:
            from faster_whisper import WhisperModel

            self._whisper = WhisperModel(
                self.whisper_model_id,
                device="cuda",
                compute_type="float16",
            )

    def _lru_get(self, store: OrderedDict, key: str) -> Any:
        if key not in store:
            return None
        store.move_to_end(key)
        return store[key]

    def _lru_set(self, store: OrderedDict, key: str, value: Any) -> None:
        store[key] = value
        store.move_to_end(key)
        while len(store) > self.cache_max_voices:
            store.popitem(last=False)

    def _load_audio_16k_mono(self, wav_path: str) -> np.ndarray:
        """Lê áudio via soundfile e reamostra para 16 kHz mono float32 (evita bug do PyAV no faster-whisper)."""
        wav, sr = sf.read(wav_path, dtype="float32", always_2d=False)
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        return self._to_16k_mono(np.asarray(wav, dtype=np.float32), int(sr))

    def _write_clean_wav(self, ref_bytes: bytes, out_wav_path: str) -> None:
        """Converte referência (WAV/FLAC/OGG/MP3/M4A) para WAV PCM_16 mono limpo."""
        try:
            wav, sr = sf.read(io.BytesIO(ref_bytes), dtype="float32", always_2d=False)
            if wav.ndim > 1:
                wav = wav.mean(axis=1)
            sf.write(out_wav_path, np.asarray(wav, dtype=np.float32), int(sr), subtype="PCM_16")
            return
        except Exception:
            pass

        with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as raw_tmp:
            raw_path = raw_tmp.name
            raw_tmp.write(ref_bytes)
        try:
            subprocess.run(
                ["ffmpeg", "-nostdin", "-y", "-i", raw_path, "-ac", "1", "-ar", "48000", "-c:a", "pcm_s16le", out_wav_path],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        finally:
            if os.path.exists(raw_path):
                os.remove(raw_path)

    def transcribe_audio(self, audio_path_or_array: Any, language: str = "pt") -> str:
        """Transcreve áudio com Faster-Whisper large-v3-turbo preservando fala coloquial."""
        self.load()
        audio_input = (
            self._load_audio_16k_mono(str(audio_path_or_array))
            if isinstance(audio_path_or_array, (str, os.PathLike))
            else audio_path_or_array
        )
        segs, _ = self._whisper.transcribe(
            audio_input,
            language=language,
            beam_size=5,
            vad_filter=True,
            initial_prompt=PROMPT_COLOQUIAL_PTBR if language == "pt" else None,
        )
        return " ".join(s.text.strip() for s in segs if s.text.strip()).strip()

    def _get_or_build_cache(
        self,
        ref_bytes: bytes,
        mode: str,
        ref_text: str | None,
        language: str,
    ) -> tuple[Any, str | None, bool, bool]:
        """Retorna (prompt_cache, ref_text_usado, cache_hit, auto_transcribed)."""
        audio_hash = hashlib.sha256(ref_bytes).hexdigest()
        auto_transcribed = False
        used_text: str | None = None

        if mode == "ultimate":
            if ref_text and ref_text.strip():
                used_text = ref_text.strip()
            else:
                used_text = self._lru_get(self._transcript_cache, f"{audio_hash}:{language}")

        if mode == "reference" or used_text is not None:
            text_hash = hashlib.sha256((used_text or "").encode("utf-8")).hexdigest()[:16]
            cache_key = f"{audio_hash}:{mode}:{text_hash}"
            cached_prompt = self._lru_get(self._prompt_cache, cache_key)
            if cached_prompt is not None:
                return cached_prompt, used_text, True, False

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            ref_wav_path = tmp.name

        try:
            self._write_clean_wav(ref_bytes, ref_wav_path)
            if mode == "ultimate" and used_text is None:
                used_text = self.transcribe_audio(ref_wav_path, language=language)
                self._lru_set(self._transcript_cache, f"{audio_hash}:{language}", used_text)
                auto_transcribed = True

            text_hash = hashlib.sha256((used_text or "").encode("utf-8")).hexdigest()[:16]
            cache_key = f"{audio_hash}:{mode}:{text_hash}"
            cached_prompt = self._lru_get(self._prompt_cache, cache_key)
            if cached_prompt is not None:
                return cached_prompt, used_text, True, auto_transcribed

            if mode == "ultimate":
                prompt_cache = self._tts.build_prompt_cache(
                    prompt_text=used_text,
                    prompt_wav_path=ref_wav_path,
                    reference_wav_path=ref_wav_path,
                )
            else:
                prompt_cache = self._tts.build_prompt_cache(reference_wav_path=ref_wav_path)
        finally:
            if os.path.exists(ref_wav_path):
                os.remove(ref_wav_path)

        self._lru_set(self._prompt_cache, cache_key, prompt_cache)
        return prompt_cache, used_text, False, auto_transcribed

    def _generate_one(
        self,
        phrase: str,
        prompt_cache: Any,
        cfg_value: float,
        inference_timesteps: int,
        seed: int | None,
    ) -> np.ndarray:
        if seed is not None:
            import torch
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)

        wav, _, _ = self._tts.generate_with_prompt_cache(
            target_text=phrase,
            prompt_cache=prompt_cache,
            inference_timesteps=inference_timesteps,
            cfg_value=cfg_value,
            retry_badcase=True,
        )
        if hasattr(wav, "detach"):
            wav = wav.detach().squeeze(0).float().cpu().numpy()
        return np.asarray(wav, dtype=np.float32).squeeze()

    def _to_16k_mono(self, wav: np.ndarray, sr: int) -> np.ndarray:
        if sr == 16000:
            return wav
        import librosa
        return librosa.resample(wav, orig_sr=sr, target_sr=16000)

    def synthesize(
        self,
        text: str,
        ref_bytes: bytes,
        mode: str = "ultimate",
        ref_text: str | None = None,
        style_prompt: str | None = None,
        language: str = "pt",
        normalize_ptbr_enabled: bool = True,
        split_sentences_enabled: bool = True,
        pause_ms: int = 250,
        cfg_value: float = 2.0,
        inference_timesteps: int = 10,
        seed: int | None = None,
        auto_validate: bool = False,
        max_wer: float = 0.35,
        max_retries: int = 2,
        output_format: str = "wav",
    ) -> dict[str, Any]:
        """Executa clonagem ponta a ponta e retorna áudio em bytes + telemetria."""
        if mode not in ("ultimate", "reference"):
            raise ValueError(f"mode inválido: {mode!r}. Use 'ultimate' ou 'reference'.")
        if output_format not in ("wav", "mp3", "ogg"):
            raise ValueError(f"output_format inválido: {output_format!r}. Use 'wav', 'mp3' ou 'ogg'.")

        self.load()
        t0 = time.time()
        warnings: list[str] = []

        # No modo ultimate, instrução (...) é lida em voz alta pelo VoxCPM2; ignoramos com aviso.
        prefix = ""
        if style_prompt and style_prompt.strip():
            if mode == "reference":
                sp = style_prompt.strip()
                prefix = sp if (sp.startswith("(") and sp.endswith(")")) else f"({sp})"
            else:
                warnings.append("style_prompt ignorado no modo 'ultimate' (use mode='reference' para instruções de estilo).")

        prepared_text = normalizar_ptbr(text) if (normalize_ptbr_enabled and language == "pt") else text.strip()
        phrases = dividir_frases(prepared_text) if split_sentences_enabled else [prepared_text]
        if not phrases:
            raise ValueError("Texto vazio após normalização.")

        prompt_cache, used_ref_text, cache_hit, auto_transcribed = self._get_or_build_cache(
            ref_bytes=ref_bytes,
            mode=mode,
            ref_text=ref_text,
            language=language,
        )

        pause_samples = int(self._sample_rate * max(0, pause_ms) / 1000)
        silence = np.zeros(pause_samples, dtype=np.float32)
        chunks: list[np.ndarray] = []
        wers: list[float] = []

        for idx, phrase in enumerate(phrases):
            target = prefix + phrase
            best_audio = None
            best_wer = 1.0
            attempts = (1 + max_retries) if auto_validate else 1

            for attempt in range(attempts):
                cur_seed = None if seed is None else (seed + idx * 100 + attempt)
                cand = self._generate_one(target, prompt_cache, cfg_value, inference_timesteps, cur_seed)
                if not auto_validate:
                    best_audio = cand
                    break
                hyp = self.transcribe_audio(self._to_16k_mono(cand, self._sample_rate), language=language)
                # Normaliza a hipótese do Whisper também, pois ele transcreve números falados em dígitos (ex.: R$ 85.900).
                hyp_cmp = normalizar_ptbr(hyp) if (normalize_ptbr_enabled and language == "pt") else hyp
                cur_wer = calcular_wer(phrase, hyp_cmp)
                if cur_wer < best_wer or best_audio is None:
                    best_wer = cur_wer
                    best_audio = cand
                if cur_wer <= max_wer:
                    break

            chunks.append(best_audio)
            if idx < len(phrases) - 1 and pause_samples > 0:
                chunks.append(silence)
            if auto_validate:
                wers.append(best_wer)

        full_wav = np.concatenate(chunks)
        audio_bytes = encode_audio(full_wav, self._sample_rate, output_format)
        gen_s = time.time() - t0
        dur_s = len(full_wav) / self._sample_rate

        return {
            "audio_bytes": audio_bytes,
            "output_format": output_format,
            "mime_type": MIME_TYPES[output_format],
            "sample_rate": self._sample_rate,
            "mode": mode,
            "duration_s": round(dur_s, 2),
            "gen_s": round(gen_s, 2),
            "rtf": round(gen_s / max(dur_s, 0.01), 3),
            "phrases_count": len(phrases),
            "normalized_text": prepared_text,
            "ref_text_used": used_ref_text,
            "ref_cache_hit": cache_hit,
            "ref_auto_transcribed": auto_transcribed,
            "wer_avg": round(float(np.mean(wers)), 3) if wers else None,
            "warnings": warnings,
        }


def encode_audio(wav: np.ndarray, sr: int, output_format: str) -> bytes:
    """Codifica array float32 em WAV (direto) ou MP3/OGG-Opus via ffmpeg."""
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f_in:
        wav_path = f_in.name
    sf.write(wav_path, wav, sr, subtype="PCM_16")
    try:
        if output_format == "wav":
            with open(wav_path, "rb") as f:
                return f.read()
        ext = ".mp3" if output_format == "mp3" else ".ogg"
        # Ogg Opus mono 48 kHz VoIP garante compatibilidade nativa como PTT no WhatsApp (iOS/Android/APIs).
        codec = (
            ["-vn", "-c:a", "libmp3lame", "-b:a", "192k"]
            if output_format == "mp3"
            else ["-vn", "-ac", "1", "-ar", "48000", "-c:a", "libopus", "-b:a", "48k", "-application", "voip"]
        )
        out_path = wav_path.replace(".wav", ext)
        try:
            subprocess.run(
                ["ffmpeg", "-nostdin", "-y", "-i", wav_path, *codec, out_path],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            with open(out_path, "rb") as f:
                return f.read()
        finally:
            if os.path.exists(out_path):
                os.remove(out_path)
    finally:
        if os.path.exists(wav_path):
            os.remove(wav_path)
