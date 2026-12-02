import torch.nn as nn


class DINOv3Model(nn.Module):
    def __init__(self, name, num_classes=1, model_path=None):
        super().__init__()
        from transformers import AutoModel
        if not model_path:
            raise ValueError("A local DINOv3 model directory is required")
        self.model = AutoModel.from_pretrained(model_path, local_files_only=True)
        self.fc = nn.Linear(self.model.config.hidden_size, num_classes)

    def forward(self, x, return_feature=False, return_tokens=False):
        outputs = self.model(pixel_values=x)
        features = getattr(outputs, "pooler_output", None)
        if features is None:
            features = outputs.last_hidden_state[:, 0]
        logits = self.fc(features)
        return (features, logits) if return_feature else logits
