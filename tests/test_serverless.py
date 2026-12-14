"""Testes unitários do normalizador PT-BR, motor VoxCPM2+Whisper e handler Serverless (sem GPU)."""

import base64
import io
import os
import sys
from types import SimpleNamespace
import unittest
import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ptbr_normalizer import calcular_wer, dividir_frases, inteiro_por_extenso, normalizar_ptbr
from engine import VoxCPMServerlessEngine
import handler


class FakeTTS:
    sample_rate = 16000

    def __init__(self):
        self.cache_calls = []
        self.gen_calls = []

    def build_prompt_cache(self, **kwargs):
        self.cache_calls.append(kwargs)
        return {"cache_id": len(self.cache_calls), **kwargs}

    def generate_with_prompt_cache(self, target_text, prompt_cache, **kwargs):
        self.gen_calls.append({"target_text": target_text, "prompt_cache": prompt_cache, **kwargs})
        wav = np.zeros(16000, dtype=np.float32)  # 1s de áudio sintético
        return wav, None, None


class FakeWhisper:
    def __init__(self, texts=None):
        self.calls = []
        self._texts = list(texts or ["Então, esse é o áudio de referência transcrito automaticamente."])

    def transcribe(self, audio, **kwargs):
        self.calls.append({"audio": audio, **kwargs})
        txt = self._texts.pop(0) if len(self._texts) > 1 else self._texts[0]
        return [SimpleNamespace(text=txt)], SimpleNamespace(language="pt")


class TestPTBRNormalizer(unittest.TestCase):
    def test_inteiros_ptbr(self):
        self.assertEqual(inteiro_por_extenso(0), "zero")
        self.assertEqual(inteiro_por_extenso(100), "cem")
        self.assertEqual(inteiro_por_extenso(1000), "mil")
        self.assertEqual(inteiro_por_extenso(2021), "dois mil e vinte e um")
        self.assertEqual(inteiro_por_extenso(85900), "oitenta e cinco mil e novecentos")

    def test_normalizacao_carro_moeda_km_ano(self):
        out = normalizar_ptbr("O carro tá por R$ 85.900, com 42.000 km, ano 2021.")
        self.assertEqual(
            out,
            "O carro tá por oitenta e cinco mil e novecentos reais, com quarenta e dois mil quilômetros, ano dois mil e vinte e um.",
        )

    def test_moeda_centavos_percentual_hora_vezes(self):
        out = normalizar_ptbr("De R$ 1.250,50 em 3x às 10h30 com 15% de desconto no site loja.com.br.")
        self.assertIn("mil duzentos e cinquenta reais e cinquenta centavos", out)
        self.assertIn("três vezes", out)
        self.assertIn("dez horas e meia", out)
        self.assertIn("quinze por cento", out)
        self.assertIn("ponto com ponto bê érre", out)

    def test_dividir_frases(self):
        frases = dividir_frases("Primeira frase aqui. Segunda frase! Terceira frase?")
        self.assertEqual(frases, ["Primeira frase aqui.", "Segunda frase!", "Terceira frase?"])

    def test_wer(self):
        self.assertEqual(calcular_wer("Olá mundo!", "olá, mundo"), 0.0)
        self.assertGreater(calcular_wer("o carro tá por oitenta mil", "o carro tá por oito mil"), 0.1)


class TestServerlessEngineAndHandler(unittest.TestCase):
    def _dummy_wav_bytes(self) -> bytes:
        buf = io.BytesIO()
        sf.write(buf, np.zeros(1600, dtype=np.float32), 16000, format="WAV", subtype="PCM_16")
        return buf.getvalue()

    def test_ultimate_auto_transcribe_and_lru_cache(self):
        tts = FakeTTS()
        whisper = FakeWhisper(["Transcrição automática da voz."])
        eng = VoxCPMServerlessEngine(tts_model=tts, whisper_model=whisper)
        ref_b64 = base64.b64encode(self._dummy_wav_bytes()).decode("ascii")

        # 1ª chamada sem ref_text -> roda Whisper Turbo v3 e monta prompt_cache ultimate
        r1 = handler.process_request(
            {"text": "O carro tá por R$ 85.900.", "mode": "ultimate", "ref_audio_base64": ref_b64},
            engine=eng,
        )
        self.assertEqual(r1["mode"], "ultimate")
        self.assertEqual(r1["mime_type"], "audio/wav")
        self.assertTrue(r1["ref_auto_transcribed"])
        self.assertFalse(r1["ref_cache_hit"])
        self.assertEqual(r1["ref_text_used"], "Transcrição automática da voz.")
        self.assertEqual(len(whisper.calls), 1)
        self.assertIsInstance(whisper.calls[0]["audio"], np.ndarray)
        self.assertEqual(whisper.calls[0]["audio"].dtype, np.float32)
        self.assertEqual(len(tts.cache_calls), 1)
        self.assertIn("prompt_text", tts.cache_calls[0])
        self.assertIn("oitenta e cinco mil e novecentos reais", tts.gen_calls[0]["target_text"])

        # 2ª chamada com a MESMA referência -> acerta cache (0 chamadas extras de Whisper e build_prompt_cache)
        r2 = handler.process_request(
            {"text": "Segunda frase.", "mode": "ultimate", "ref_audio_base64": ref_b64},
            engine=eng,
        )
        self.assertTrue(r2["ref_cache_hit"])
        self.assertFalse(r2["ref_auto_transcribed"])
        self.assertEqual(len(whisper.calls), 1)
        self.assertEqual(len(tts.cache_calls), 1)

    def test_reference_mode_skips_whisper_and_applies_style(self):
        tts = FakeTTS()
        whisper = FakeWhisper()
        eng = VoxCPMServerlessEngine(tts_model=tts, whisper_model=whisper)
        ref_b64 = base64.b64encode(self._dummy_wav_bytes()).decode("ascii")

        res = handler.process_request(
            {
                "text": "Fala pessoal!",
                "mode": "reference",
                "style_prompt": "speaking faster, cheerful",
                "ref_audio_base64": ref_b64,
            },
            engine=eng,
        )
        self.assertEqual(res["mode"], "reference")
        self.assertIsNone(res["ref_text_used"])
        self.assertEqual(len(whisper.calls), 0)
        self.assertNotIn("prompt_text", tts.cache_calls[0])
        self.assertTrue(tts.gen_calls[0]["target_text"].startswith("(speaking faster, cheerful)"))

    def test_ultimate_ignores_style_prompt_with_warning(self):
        tts = FakeTTS()
        whisper = FakeWhisper(["Oi."])
        eng = VoxCPMServerlessEngine(tts_model=tts, whisper_model=whisper)
        ref_b64 = base64.b64encode(self._dummy_wav_bytes()).decode("ascii")

        res = handler.process_request(
            {
                "text": "Teste.",
                "mode": "ultimate",
                "ref_text": "Oi.",
                "style_prompt": "(whispering)",
                "ref_audio_base64": ref_b64,
            },
            engine=eng,
        )
        self.assertEqual(len(whisper.calls), 0)
        self.assertEqual(tts.gen_calls[0]["target_text"], "Teste.")
        self.assertTrue(any("style_prompt ignorado" in w for w in res["warnings"]))

    def test_whatsapp_ogg_opus_roundtrip(self):
        tts = FakeTTS()
        whisper = FakeWhisper(["Áudio do WhatsApp."])
        eng = VoxCPMServerlessEngine(tts_model=tts, whisper_model=whisper)
        # Gera um .ogg Opus real via encode_audio e usa esse mesmo .ogg como entrada de referência.
        from engine import encode_audio

        ogg_ref = encode_audio(np.zeros(16000, dtype=np.float32), 16000, "ogg")
        self.assertTrue(ogg_ref.startswith(b"OggS"))

        res = handler.process_request(
            {
                "text": "Oi, tudo bem?",
                "mode": "ultimate",
                "output_format": "ogg",
                "ref_audio_base64": base64.b64encode(ogg_ref).decode("ascii"),
            },
            engine=eng,
        )
        self.assertEqual(res["output_format"], "ogg")
        self.assertEqual(res["mime_type"], "audio/ogg; codecs=opus")
        out_bytes = base64.b64decode(res["audio_base64"])
        self.assertTrue(out_bytes.startswith(b"OggS"))
        self.assertEqual(len(whisper.calls), 1)

    def test_auto_validate_normalizes_whisper_digits(self):
        tts = FakeTTS()
        whisper = FakeWhisper(["O carro tá por R$ 85.900, com 42.000 km, ano 2021."])
        eng = VoxCPMServerlessEngine(tts_model=tts, whisper_model=whisper)
        ref_b64 = base64.b64encode(self._dummy_wav_bytes()).decode("ascii")

        res = handler.process_request(
            {
                "text": "O carro tá por R$ 85.900, com 42.000 km, ano 2021.",
                "mode": "reference",
                "auto_validate": True,
                "ref_audio_base64": ref_b64,
            },
            engine=eng,
        )
        self.assertEqual(res["wer_avg"], 0.0)
        self.assertEqual(len(tts.gen_calls), 1)


if __name__ == "__main__":
    result = unittest.main(verbosity=2, exit=False)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0 if result.result.wasSuccessful() else 1)
