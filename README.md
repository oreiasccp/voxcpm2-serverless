# VoxCPM2 + Faster-Whisper Large-v3-Turbo — RunPod Serverless

Endpoint serverless para clonagem de voz em PT-BR com **`openbmb/VoxCPM2`** (Apache-2.0, 48 kHz) e **`faster-whisper` (`large-v3-turbo`)** embutido.

## Recursos

- **Escolha de modo por requisição (`mode`):**
  - `"ultimate"` *(padrão)*: máxima fidelidade de timbre e tom. Se `ref_text` não for enviado, o **Faster-Whisper `large-v3-turbo`** transcreve a referência automaticamente (com prompt coloquial PT-BR) e guarda em **cache LRU pelo SHA-256 do áudio** — nas próximas chamadas com a mesma voz, o Whisper nem roda.
  - `"reference"`: usa apenas o áudio de referência (sem transcrição) e aceita `style_prompt` opcional (ex.: `"(speaking faster, cheerful tone)"`).
- **Normalizador PT-BR determinístico (`normalize_ptbr=true`):** converte `R$ 85.900`, `42.000 km`, `50%`, `10h30`, `3x`, anos e `.com.br` para português falado por extenso antes do VoxCPM2.
- **Quebra frase a frase (`split_sentences=true`):** evita instabilidade em textos longos e concatena com pausas configuráveis (`pause_ms`).
- **Auto-validação opcional (`auto_validate=true`):** reutiliza o Whisper Turbo v3 já residente na VRAM para validar cada frase e regerar se `WER > max_wer`.
- **Formatos de saída:** `wav` (48 kHz), `mp3` (192 kbps) ou `ogg` (Opus 64 kbps, ideal para WhatsApp).

## Payload de exemplo (`POST /v2/<ENDPOINT_ID>/runsync`)

```json
{
  "input": {
    "text": "O carro tá por R$ 85.900, com 42.000 km, ano 2021. Se tiver interesse, preparo uma prévia hoje!",
    "mode": "ultimate",
    "ref_audio_url": "https://seu-bucket/voz_exemplo_30s.wav",
    "normalize_ptbr": true,
    "split_sentences": true,
    "auto_validate": true,
    "output_format": "ogg"
  }
}
```

## Build & Deploy (RunPod Serverless)

```bash
# 1. Build e push da imagem (com modelos embutidos p/ cold start rápido)
docker build -t <seu_usuario>/voxcpm2-serverless:latest ./serverless_voxcpm2
docker push <seu_usuario>/voxcpm2-serverless:latest

# 2. Criar template + endpoint serverless (escala a zero: US$ 0/h parado)
python serverless_voxcpm2/deploy_runpod.py --image <seu_usuario>/voxcpm2-serverless:latest
```

## Teste local (HTTP FastAPI)

```bash
python serverless_voxcpm2/handler.py --http
python serverless_voxcpm2/client_example.py --local-url http://localhost:8000/generate --ref refs_vox/ref030s.wav --text "O carro tá por R$ 85.900."
```
