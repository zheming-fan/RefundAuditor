from io import BytesIO
from threading import Lock

from .http import decode_images
from .identity import identity_record, model_identity


PREPROCESSING = {"color_mode": "RGB", "center_crop": [336, 336], "resize": None,
                 "exif_transpose": False, "tensor_scale": "uint8 / 255",
                 "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]}
ADAPTATION = {"backbone_name": "dinov3-vith16plus-pretrain-lvd1689m",
              "lora_rank": 8, "lora_alpha": 1.0,
              "lora_targets": ["q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj"]}


def load_weights(model, state):
    if not isinstance(state, dict) or not state:
        raise ValueError("Checkpoint model state must be a nonempty dictionary")
    if all(key.startswith("module.") for key in state):
        state = {key[7:]: value for key, value in state.items()}
    expected = set(model.get_trainable_state_dict())
    missing = expected - state.keys()
    unexpected = state.keys() - model.state_dict().keys()
    if missing or unexpected:
        raise ValueError(f"Incompatible checkpoint: {len(missing)} missing trainable tensors, "
                         f"{len(unexpected)} unexpected tensors")
    model.load_state_dict(state, strict=False)


class ArtifactDetector:
    def __init__(self, model_path, checkpoint, device="cuda:0", batch_size=8):
        import torch
        from torchvision import transforms
        from expert_training.models.dinov3_models_lora import DINOv3ModelWithLoRA

        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        self.torch, self.device, self.batch_size = torch, torch.device(device), batch_size
        self.lock = Lock()
        self.model = DINOv3ModelWithLoRA(
            name=ADAPTATION["backbone_name"], model_path=str(model_path),
            lora_rank=ADAPTATION["lora_rank"], lora_alpha=ADAPTATION["lora_alpha"],
            lora_targets=ADAPTATION["lora_targets"],
        )
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        load_weights(self.model, payload.get("model", payload))
        self.model.to(self.device).eval()
        self.transform = transforms.Compose([
            transforms.CenterCrop(PREPROCESSING["center_crop"]), transforms.ToTensor(),
            transforms.Normalize(PREPROCESSING["mean"], PREPROCESSING["std"]),
        ])
        self.identity = model_identity(model_path, checkpoint, PREPROCESSING, ADAPTATION)

    def health(self):
        result = {"mode": "model_inference", "device": str(self.device)}
        result.update(identity_record(self.identity))
        return result

    def predict(self, payload):
        from PIL import Image, UnidentifiedImageError

        images = decode_images(payload)
        results = []
        with self.lock, self.torch.inference_mode():
            for start in range(0, len(images), self.batch_size):
                batch = images[start:start + self.batch_size]
                tensors = []
                for image_id, data in batch:
                    try:
                        with Image.open(BytesIO(data)) as image:
                            tensors.append(self.transform(image.convert("RGB")))
                    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
                        raise ValueError(f"Invalid image: {image_id}") from exc
                inputs = self.torch.stack(tensors).to(self.device)
                scores = self.model(inputs).sigmoid().reshape(-1)
                if scores.numel() != len(batch) or not self.torch.isfinite(scores).all().item():
                    raise RuntimeError("Detector returned invalid scores")
                results.extend({"image_id": image_id, "risk_score": score}
                               for (image_id, _), score in zip(batch, scores.cpu().tolist()))
        return {"per_image": results}
