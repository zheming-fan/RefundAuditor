import argparse
import json
from pathlib import Path


def set_seed(seed):
    import random
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description='Train the DINOv3 ViT-H/16+ artifact expert on paired DDA images.')
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--model-path", required=True, help="Local Hugging Face DINOv3 model directory")
    parser.add_argument("--quality-json", type=Path, help="Default: DATA_ROOT/MSCOCO_train2017.json")
    parser.add_argument("--output", type=Path, default=Path("checkpoints"))
    parser.add_argument("--name", default="dinov3_vith16plus_dda")
    parser.add_argument("--epochs", dest="niter", required=True, type=int)
    parser.add_argument("--gpu", type=int, default=0, help="GPU index; -1 for CPU")
    parser.add_argument("--workers", dest="num_threads", type=int, default=8)
    parser.add_argument("--batch-size", dest="batch_size", type=int, default=12,
                        help="Total images per step; must be a positive even number")
    parser.add_argument("--accumulation-steps", dest="accumulation_steps", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--check-data", action="store_true", help="Validate paths without importing training dependencies")
    opt = parser.parse_args(argv)
    if opt.niter < 1 or (opt.batch_size < 2 or opt.batch_size % 2 != 0) or opt.accumulation_steps < 1 or opt.num_threads < 0:
        parser.error("epochs/accumulation must be positive, batch-size must be even and >= 2, workers >= 0")
    if not 0 < opt.lr < float("inf"):
        parser.error("lr must be finite and positive")
    if Path(opt.name).name != opt.name or opt.name in (".", ".."):
        parser.error("name must be a single directory name")
    opt.quality_json = opt.quality_json or opt.data_root / "MSCOCO_train2017.json"
    opt.real_image_dir = str(opt.data_root / "0_real")
    opt.vae_image_dir = str(opt.data_root / "1_fake")
    for directory in (opt.real_image_dir, opt.vae_image_dir, opt.model_path):
        if not Path(directory).is_dir():
            parser.error(f"Directory not found: {directory}")
    if not opt.quality_json.is_file():
        parser.error(f"Quality metadata not found: {opt.quality_json}")
    opt.checkpoints_dir = str(opt.output)
    opt.gpu_ids = [opt.gpu] if opt.gpu >= 0 else []
    opt.isTrain = True
    opt.seed = 2026
    opt.model_name = "dinov3-vith16plus-pretrain-lvd1689m"
    opt.cropSize, opt.norm_stats = 336, "imagenet"
    opt.lora_rank, opt.lora_alpha = 8, 1.0
    opt.lora_targets = "q_proj,k_proj,v_proj,o_proj,up_proj,down_proj"
    opt.optim, opt.weight_decay = "adamw", 0.0
    opt.microbatch_size = opt.batch_size
    opt.effective_batch_size = opt.microbatch_size * opt.accumulation_steps
    opt.partial_window_policy = "image_weighted_mean_flush_each_epoch"
    opt.drop_last = False
    opt.images_per_pair = 2
    return opt


def main(argv=None):
    opt = parse_args(argv)
    if opt.check_data:
        print("Required paths exist. Full image pairing is checked when training loads the data.")
        return 0
    import torch
    from tqdm import tqdm
    from data import create_dataloader
    from networks.trainer import Trainer

    if opt.gpu_ids:
        torch.cuda.set_device(opt.gpu_ids[0])
    set_seed(opt.seed)
    loader = create_dataloader(opt)
    opt.training_pairs = len(loader.dataset)
    opt.microbatches_per_epoch = len(loader)
    opt.images_per_epoch = opt.training_pairs * 2
    directory = opt.output / opt.name
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "config.json").write_text(
        json.dumps(vars(opt), default=str, indent=2), encoding="utf-8")
    model = Trainer(opt)
    log_path = directory / "training_log.jsonl"
    log_path.write_text("", encoding="utf-8")
    print(f"Training {opt.training_pairs} pairs; up to {opt.microbatch_size} images per "
          f"microbatch, {opt.effective_batch_size} per complete accumulation window. "
          "Partial windows use their actual image count and flush each epoch.")
    for epoch in range(1, opt.niter + 1):
        previous = model.accumulator.summary()
        progress = tqdm(loader, desc=f"Epoch {epoch}/{opt.niter}", unit="batch")
        for data in progress:
            model.total_steps += 1
            model.set_input(data)
            update = model.optimize_parameters()
            if update and update["partial"]:
                tqdm.write(f"Epoch {epoch}: partial update {json.dumps(update)}")
            progress.set_postfix(step=model.total_steps, loss=f"{model.loss.detach().item():.4f}")
        update = model.finalize_epoch()
        if update and update["partial"]:
            tqdm.write(f"Epoch {epoch}: partial update {json.dumps(update)}")
        filename = f"model_epoch_{epoch}.pth"
        model.save_networks(filename)
        summary = model.accumulator.summary()
        summary.update(epoch=epoch, checkpoint=filename, total_microbatches=model.total_steps,
                       epoch_images=summary["processed_images"] - previous["processed_images"],
                       epoch_optimizer_steps=summary["optimizer_steps"] - previous["optimizer_steps"],
                       epoch_partial_updates=summary["partial_optimizer_steps"] - previous["partial_optimizer_steps"])
        with log_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(summary) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
