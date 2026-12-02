from pathlib import Path
import torch
import torch.nn as nn
from pytorch_metric_learning import losses
from models.dinov3_models_lora import DINOv3ModelWithLoRA
from .accumulation import GradientAccumulator


class Trainer:
    def __init__(self, opt):
        self.accumulation_steps = opt.accumulation_steps
        self.total_steps = 0
        self.save_dir = Path(opt.checkpoints_dir) / opt.name
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.device = torch.device(f"cuda:{opt.gpu_ids[0]}" if opt.gpu_ids else "cpu")
        self.model = DINOv3ModelWithLoRA(
            name=opt.model_name, model_path=opt.model_path,
            lora_rank=opt.lora_rank, lora_alpha=opt.lora_alpha,
            lora_targets=opt.lora_targets.split(","),
        )
        nn.init.normal_(self.model.base_model.fc.weight.data, 0.0, 0.02)
        self.model.to(self.device)
        self.optimizer = torch.optim.AdamW(
            self.model.get_trainable_params(), lr=opt.lr,
            betas=(0.9, 0.999), weight_decay=opt.weight_decay,
        )
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, eta_min=opt.lr * 0.001, T_max=1000,
        )
        self.loss_fn = nn.BCEWithLogitsLoss()
        self.contrastive_loss_fn = losses.ContrastiveLoss(pos_margin=0.0, neg_margin=1.0)
        self.accumulator = GradientAccumulator(
            self.optimizer, self.scheduler, opt.microbatch_size, self.accumulation_steps,
        )

    def save_networks(self, filename):
        if self.accumulator.pending_steps:
            raise RuntimeError("Finalize the accumulation window before saving a checkpoint")
        torch.save({"model": self.model.get_trainable_state_dict(),
                    "total_steps": self.total_steps, "checkpoint_type": "lora_fc_only",
                    "training_metadata": self.accumulator.summary()},
                   self.save_dir / filename)

    def set_input(self, input):
        components = ["real", "fake"]

        input_stack = []
        for key in components:
            if input[key] is not None:
                input_stack.append(input[key])
        self.input = torch.cat(input_stack, dim=0).to(self.device)

        LABELS = {
            "real": 0,
            "fake": 1,
        }
        label_stack = []
        for key in components:
            if input[key] is not None:
                label_stack += [LABELS[key]] * len(input[key])
        self.label = torch.tensor(label_stack).to(self.device).float()

    def forward(self):

        self.feature, self.output = self.model(self.input, return_feature=True)

        if hasattr(self.output, "view"):
            self.output = self.output.view(-1).unsqueeze(1)

    def optimize_parameters(self):
        self.forward()

        cls_loss = self.loss_fn(self.output.squeeze(1), self.label)

        contrastive_loss = self.contrastive_loss_fn(self.feature, self.label)
        
        total_loss = 0.5 * cls_loss + 0.5 * contrastive_loss

        self.loss = total_loss
        return self.accumulator.backward(self.loss, len(self.label))

    def finalize_epoch(self):
        return self.accumulator.flush()
