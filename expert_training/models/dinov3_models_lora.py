import torch.nn as nn
from .dinov3_models import DINOv3Model


class DINOv3ModelWithLoRA(nn.Module):
    def __init__(
        self,
        name,
        num_classes=1,
        lora_rank=8,
        lora_alpha=1.0,
        lora_targets=None,
        model_path=None,
    ):
        super(DINOv3ModelWithLoRA, self).__init__()

        self.base_model = DINOv3Model(
            name=name,
            num_classes=num_classes,
            model_path=model_path,
        )

        self.name = name
        from .lora import apply_lora_to_linear_layers, get_lora_params
        if lora_targets is None:
            lora_targets = ["q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj"]

        for param in self.base_model.model.parameters():
            param.requires_grad = False

        print(f"Adding LoRA to backbone (rank={lora_rank}, alpha={lora_alpha})")
        print(f"LoRA target modules: {lora_targets}")
        self.base_model.model = apply_lora_to_linear_layers(
            self.base_model.model,
            rank=lora_rank,
            alpha=lora_alpha,
            target_modules=lora_targets,
            trainable_orig=False,
        )

        self._get_lora_params = lambda: get_lora_params(self.base_model.model)

    def get_trainable_params(self):

        lora_params = list(self._get_lora_params())
        fc_params = list(self.base_model.fc.parameters())
        total_lora_params = sum(p.numel() for p in lora_params)
        total_fc_params = sum(p.numel() for p in fc_params)
        print(f"  - LoRA parameters: {total_lora_params:,}")
        print(f"  - FC parameters: {total_fc_params:,}")
        return lora_params + fc_params

    def get_trainable_state_dict(self):
        return {
            key: value
            for key, value in self.state_dict().items()
            if ".lora." in key or key.startswith("base_model.fc.")
        }

    def forward(self, x, return_feature=False, return_tokens=False):

        return self.base_model(
            x, return_feature=return_feature, return_tokens=return_tokens
        )
