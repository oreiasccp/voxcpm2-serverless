"""Cliente exemplo para chamar o endpoint RunPod Serverless do VoxCPM2 (modos ultimate e reference)."""

import argparse
import base64
import json
import os
import sys
import urllib.request


def load_api_key() -> str:
    if os.environ.get("RUNPOD_API_KEY"):
        return os.environ["RUNPOD_API_KEY"].strip()
    env_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env")
    for line in open(env_path, encoding="utf-8"):
        if line.startswith("RUNPOD_API_KEY="):
            return line.split("=", 1)[1].strip()
    raise RuntimeError("RUNPOD_API_KEY não encontrada.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpoint-id", help="ID do endpoint RunPod Serverless")
    ap.add_argument("--local-url", help="Alternativa: testar servidor --http local (ex.: http://localhost:8000/generate)")
    ap.add_argument("--ref", required=True, help="Arquivo WAV de referência (sem precisar de transcrição)")
    ap.add_argument("--text", required=True, help="Texto PT-BR para gerar")
    ap.add_argument("--mode", choices=["ultimate", "reference"], default="ultimate")
    ap.add_argument("--style-prompt", default=None, help="Usado apenas em mode=reference")
    ap.add_argument("--format", choices=["wav", "mp3", "ogg"], default="wav")
    ap.add_argument("--out", default="saida_serverless.wav")
    args = ap.parse_args()

    ref_b64 = base64.b64encode(open(args.ref, "rb").read()).decode("ascii")
    payload_input = {
        "text": args.text,
        "mode": args.mode,
        "ref_audio_base64": ref_b64,
        # ref_text omitido propositalmente: no modo ultimate, o Faster-Whisper large-v3-turbo transcreve e faz cache!
        "style_prompt": args.style_prompt,
        "normalize_ptbr": True,
        "split_sentences": True,
        "auto_validate": True,
        "output_format": args.format,
    }

    if args.local_url:
        url = args.local_url
        body = json.dumps(payload_input).encode()
        headers = {"Content-Type": "application/json"}
    else:
        if not args.endpoint_id:
            raise SystemExit("Informe --endpoint-id ou --local-url.")
        url = f"https://api.runpod.ai/v2/{args.endpoint_id}/runsync"
        body = json.dumps({"input": payload_input}).encode()
        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {load_api_key()}"}

    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = json.loads(resp.read().decode())

    out = data.get("output", data)
    if "error" in out:
        raise RuntimeError(f"Erro do worker: {out['error']}")

    open(args.out, "wb").write(base64.b64decode(out["audio_base64"]))
    meta = {k: v for k, v in out.items() if k != "audio_base64"}
    print("Salvo em:", args.out)
    print("Metadados:", json.dumps(meta, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    os._exit(0)
