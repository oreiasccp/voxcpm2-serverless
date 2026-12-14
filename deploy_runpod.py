"""Cria template e endpoint RunPod Serverless para o worker VoxCPM2 + Faster-Whisper Turbo v3.

Uso (somente após publicar a imagem Docker):
    python serverless_voxcpm2/deploy_runpod.py --image <seu_usuario>/voxcpm2-serverless:latest
"""

import argparse
import json
import os
import sys
import urllib.request


def load_api_key() -> str:
    if os.environ.get("RUNPOD_API_KEY"):
        return os.environ["RUNPOD_API_KEY"].strip()
    env_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env")
    if os.path.exists(env_path):
        for line in open(env_path, encoding="utf-8"):
            if line.startswith("RUNPOD_API_KEY="):
                return line.split("=", 1)[1].strip()
    raise RuntimeError("RUNPOD_API_KEY não encontrada em .env nem nas variáveis de ambiente.")


def gql(api_key: str, query: str, variables: dict | None = None) -> dict:
    payload = {"query": query}
    if variables:
        payload["variables"] = variables
    req = urllib.request.Request(
        "https://api.runpod.io/graphql",
        data=json.dumps(payload).encode(),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
            "User-Agent": "voxcpm2-deploy/1.0",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode())
    if data.get("errors"):
        raise RuntimeError(f"GraphQL error: {data['errors']}")
    return data["data"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True, help="Imagem Docker publicada (ex.: usuario/voxcpm2-serverless:latest)")
    ap.add_argument("--name", default="voxcpm2-turbo-ptbr")
    ap.add_argument("--gpu-ids", default="ADA_24,AMPERE_24,AMPERE_16", help="Pool de GPUs RunPod Serverless (16–24 GB)")
    ap.add_argument("--workers-min", type=int, default=0, help="0 = escala a zero (US$ 0/h parado)")
    ap.add_argument("--workers-max", type=int, default=2)
    ap.add_argument("--idle-timeout", type=int, default=30, help="Segundos para manter worker quente após requisição")
    ap.add_argument("--container-disk-gb", type=int, default=25)
    ap.add_argument("--flashboot", action=argparse.BooleanOptionalAction, default=True, help="Ativa FlashBoot no RunPod")
    ap.add_argument("--optimize", action="store_true", help="Ativa torch.compile (mais lento no cold start, melhor com workers-min>=1)")
    ap.add_argument("--dry-run", action="store_true", help="Mostra payload sem criar recursos")
    args = ap.parse_args()

    template_input = {
        "name": f"{args.name}-tpl",
        "imageName": args.image,
        "containerDiskInGb": args.container_disk_gb,
        "volumeInGb": 0,
        "isServerless": True,
        "dockerArgs": "",
        "env": [
            {"key": "VOXCPM_MODEL_ID", "value": "openbmb/VoxCPM2"},
            {"key": "WHISPER_MODEL_ID", "value": "large-v3-turbo"},
            {"key": "VOXCPM_OPTIMIZE", "value": "1" if args.optimize else "0"},
            {"key": "VOXCPM_LOAD_DENOISER", "value": "0"},
        ],
    }

    ep_input = {
        "name": f"{args.name} -fb" if args.flashboot else args.name,
        "templateId": "<TEMPLATE_ID>",
        "gpuIds": args.gpu_ids,
        "gpuCount": 1,
        "workersMin": args.workers_min,
        "workersMax": args.workers_max,
        "idleTimeout": args.idle_timeout,
        "executionTimeoutMs": 600000,
        "scalerType": "QUEUE_DELAY",
        "scalerValue": 4,
    }
    if args.flashboot:
        ep_input["flashBootType"] = "FLASHBOOT"

    if args.dry_run:
        print("DRY RUN — Template:", json.dumps(template_input, indent=2))
        print("DRY RUN — Endpoint:", json.dumps(ep_input, indent=2))
        return

    api_key = load_api_key()
    tpl = gql(
        api_key,
        "mutation($input: SaveTemplateInput!) { saveTemplate(input: $input) { id name } }",
        {"input": template_input},
    )["saveTemplate"]
    print("Template criado:", tpl)

    ep_input["templateId"] = tpl["id"]
    ep = gql(
        api_key,
        "mutation($input: EndpointInput!) { saveEndpoint(input: $input) { id name gpuIds flashBootType workersMin workersMax } }",
        {"input": ep_input},
    )["saveEndpoint"]
    print("Endpoint Serverless criado:", ep)
    print(f"URL runsync: https://api.runpod.ai/v2/{ep['id']}/runsync")


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    os._exit(0)
