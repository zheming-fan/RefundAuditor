import argparse
import os
from pathlib import Path

from expert_service.http import create_server


def main(argv=None):
    parser = argparse.ArgumentParser(description='Deploy the trained AIGI detector as an HTTP service.')
    parser.add_argument("--checkpoint", required=True, type=Path, help="Trained LoRA + classifier weights")
    parser.add_argument("--model-path", required=True, type=Path, help="Local pretrained DINOv3 ViT-H/16+ directory")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--api-key-env", default="AIGI_API_KEY")
    parser.add_argument("--max-request-mb", type=int, default=64)
    args = parser.parse_args(argv)
    if args.batch_size < 1 or args.max_request_mb < 1:
        parser.error("batch-size and max-request-mb must be positive")
    if not args.model_path.is_dir():
        parser.error("A local --model-path directory is required")
    if not args.checkpoint.is_file():
        parser.error("Checkpoint file does not exist")
    from expert_service.detector import ArtifactDetector
    backend = ArtifactDetector(args.model_path, args.checkpoint, args.device, args.batch_size)
    server = create_server(backend, args.host, args.port,
                           os.environ.get(args.api_key_env), args.max_request_mb * 1024 * 1024)
    print(f"Expert ready: http://{args.host}:{server.server_port}/predict ({backend.health()['mode']})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
