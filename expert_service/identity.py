import hashlib
import json
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path


def canonical_digest(value):
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"),
                         ensure_ascii=False, allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def file_record(path):
    path = Path(path)
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
            size += len(block)
    return {"sha256": digest.hexdigest(), "size_bytes": size}


def identity_record(identity):
    identity = json.loads(json.dumps(identity, allow_nan=False))
    return {"mode": identity["mode"], "identity_sha256": canonical_digest(identity),
            "identity": identity}


def model_identity(model_path, checkpoint, preprocessing, adaptation):
    root = Path(model_path).resolve()
    if not (root / "config.json").is_file():
        raise ValueError("Backbone identity requires config.json")
    suffixes = {".json", ".safetensors", ".bin", ".pt", ".pth", ".py"}
    files = sorted((path for path in root.rglob("*") if path.is_file()
                    and path.suffix.lower() in suffixes
                    and not any(part.startswith(".") for part in path.relative_to(root).parts)),
                   key=lambda path: path.relative_to(root).as_posix())
    if not any(path.suffix.lower() in {".safetensors", ".bin", ".pt", ".pth"} for path in files):
        raise ValueError("Backbone identity requires local weight files")
    backbone = [{"name": path.relative_to(root).as_posix(), **file_record(path)} for path in files]
    project = Path(__file__).resolve().parents[1]
    sources = ["expert_service/detector.py", "expert_training/models/dinov3_models.py",
               "expert_training/models/dinov3_models_lora.py", "expert_training/models/lora.py"]
    software = {}
    for package in ("torch", "torchvision", "transformers", "Pillow"):
        try:
            software[package] = version(package)
        except PackageNotFoundError:
            software[package] = None
    return {"schema_version": 1, "mode": "model_inference",
            "checkpoint": file_record(checkpoint), "backbone_files": backbone,
            "adaptation": adaptation, "preprocessing": preprocessing,
            "output": {"activation": "sigmoid", "score": "AI-generated image risk"},
            "implementation_files": [{"name": name, **file_record(project / name)} for name in sources],
            "software": software}
