import torchvision.transforms as transforms
from torch.utils.data import Dataset
import random
from PIL import Image
from PIL import ImageFile
import os
import torch
import json
from tqdm import tqdm

from .custom_transforms import (
    PadRandomCrop,
    RandomJPEGCompression,
    RandomGaussianNoise,
    RandomPepperNoise,
    MedianBlur,
    MotionBlur,
    RandomSharpen,
    JPEG_Compression,
    get_list
)


ImageFile.LOAD_TRUNCATED_IMAGES = True

MEAN = {"imagenet": [0.485, 0.456, 0.406], "clip": [0.48145466, 0.4578275, 0.40821073]}

STD = {"imagenet": [0.229, 0.224, 0.225], "clip": [0.26862954, 0.26130258, 0.27577711]}


def create_train_transforms(
    size=224,
    mean=(0.485, 0.456, 0.406),
    std=(0.229, 0.224, 0.225),
    is_crop=True,
):
    if is_crop:
        resize_func = PadRandomCrop(size)
    else:
        print(f"Using Resize to {size} x {size}")
        resize_func = transforms.Resize((size, size))

    transform_list = [
        RandomJPEGCompression(quality_lower=55, quality_upper=100, p=0.15),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        RandomGaussianNoise(p=0.1),
        RandomPepperNoise(p=0.1),
        transforms.RandomApply(
            [
                transforms.RandomChoice(
                    [
                        transforms.GaussianBlur(kernel_size=3),
                        transforms.GaussianBlur(kernel_size=5),
                        MedianBlur(kernel_size=3),
                        MotionBlur(kernel_size=5),
                    ]
                )
            ],
            p=0.2,
        ),
        RandomSharpen(p=0.1),
        transforms.RandomApply(
            [
                transforms.ColorJitter(
                    brightness=0.4, contrast=0.4, saturation=0.4, hue=0.175
                )
            ],
            p=0.2,
        ),
        transforms.RandomGrayscale(p=0.1),
        resize_func,
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ]
    return transforms.Compose(transform_list)


class RealFakeDataset(Dataset):
    def __init__(self, opt):

        self.opt = opt

        self.data_list = []

        self.dataset_sources = {}

        with open(self.opt.quality_json, "rb") as file:
            self.real_quality_factor_mapping = json.load(file)

        primary_samples = self._load_dataset(
            real_image_dir=opt.real_image_dir,
            vae_models=[opt.vae_image_dir],
            source_name="primary",
        )
        self.data_list.extend(primary_samples)

        for source, count in self.dataset_sources.items():
            print(f"Loaded {count} samples from {source} dataset")

        random.shuffle(self.data_list)

        stat_from = getattr(opt, "norm_stats", "clip")
        if stat_from not in MEAN:
            raise ValueError(
                f"norm_stats must be one of {list(MEAN.keys())}, got {stat_from}"
            )
        print(f"Mean and std stats are from: {stat_from}")

        transform_list = create_train_transforms(
            size=opt.cropSize,
            mean=MEAN[stat_from],
            std=STD[stat_from],
            is_crop=True,
        )
        self.transform = transform_list

    def _load_dataset(self, real_image_dir, vae_models, source_name):

        samples = []

        self.dataset_sources[source_name] = 0

        real_list = get_list(real_image_dir)
        real_list.sort()

        for real_path in tqdm(real_list, desc=f"Loading {source_name} dataset..."):

            sample = {
                "real_path": real_path,
                "fake_paths": [],
                "source": source_name,
                "format": (
                    "jpeg"
                    if real_path.lower().endswith(".jpg")
                    or real_path.lower().endswith(".jpeg")
                    else "png"
                ),
                "jpeg_quality": self.real_quality_factor_mapping.get(
                    os.path.basename(real_path), 96
                ),
            }

            basename_real_path = os.path.basename(real_path)
            basename_real_path_without_suffix = os.path.splitext(basename_real_path)[0]
            basename_fake_path = basename_real_path_without_suffix + ".png"

            missing_path = False
            missing_vae_models = []

            for vae_rec_dir in vae_models:
                vae_rec_path = os.path.join(vae_rec_dir, basename_fake_path)
                if not os.path.exists(vae_rec_path):
                    missing_path = True
                    missing_vae_models.append(vae_rec_dir)

                else:
                    sample["fake_paths"].append(vae_rec_path)

            if not missing_path:
                samples.append(sample)
                self.dataset_sources[source_name] += 1
            else:
                continue

        return samples

    def __len__(self):

        return len(self.data_list)

    def __getitem__(self, idx):
        sample = self.data_list[idx]
        with Image.open(sample["real_path"]) as image:
            real_image = image.convert("RGB")
        with Image.open(random.choice(sample["fake_paths"])) as image:
            fake_image = image.convert("RGB")

        if random.random() < 0.5:
            fake_image = JPEG_Compression(fake_image, int(sample["jpeg_quality"]))

        return {
            "real": self.transform(real_image),
            "fake": self.transform(fake_image),
            "source": sample["source"],
        }


def custom_collate_fn(batch):
    if not batch:
        raise ValueError("Cannot collate an empty training batch")
    return {key: torch.stack([item[key] for item in batch])
            for key in ("real", "fake")}
