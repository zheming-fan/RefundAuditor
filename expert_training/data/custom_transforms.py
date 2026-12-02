import cv2
import numpy as np
import torchvision.transforms as transforms
import torchvision.transforms.functional as F
import random
from io import BytesIO
from PIL import Image
import pickle
import os


def recursively_read(rootdir, must_contain, exts=["png", "jpg", "JPEG", "jpeg"]):
    out = []
    for r, d, f in os.walk(rootdir, followlinks=True):
        for file in f:
            if (file.split(".")[1].lower() in exts) and (
                must_contain in os.path.join(r, file)
            ):
                out.append(os.path.join(r, file))
    return out

def get_list(path, must_contain=""):
    if ".pickle" in path:
        with open(path, "rb") as f:
            image_list = pickle.load(f)
        image_list = [item for item in image_list if must_contain in item]
    else:
        image_list = recursively_read(path, must_contain)
    return image_list


def JPEG_Compression(img, quality_factor):
    if quality_factor == 100:
        return img
    out = BytesIO()
    img.save(out, format="jpeg", quality=quality_factor)
    out.seek(0)
    img = Image.open(out)
    return img


class PadRandomCrop:
    def __init__(self, size):
        self.size = size

    def __call__(self, img):
        w, h = img.size
        pad_h = max(0, self.size - h)
        pad_w = max(0, self.size - w)

        if pad_h > 0 or pad_w > 0:
            padding = (pad_w // 2, pad_h // 2, pad_w - pad_w // 2, pad_h - pad_h // 2)
            img = F.pad(img, padding, fill=0)

        cropped = transforms.RandomCrop(self.size)(img)
        return cropped


class MedianBlur:
    def __init__(self, kernel_size=3):
        self.kernel_size = kernel_size
        if kernel_size % 2 == 0:
            self.kernel_size = kernel_size + 1

    def __call__(self, img):
        img_np = np.array(img)
        blurred = cv2.medianBlur(img_np, self.kernel_size)
        return Image.fromarray(blurred)

    def __repr__(self):
        return self.__class__.__name__ + f"(kernel_size={self.kernel_size})"

class MotionBlur:
    def __init__(self, kernel_size=5, angle=None):
        self.kernel_size = kernel_size
        if kernel_size % 2 == 0:
            self.kernel_size = kernel_size + 1
        self.angle = angle

    def __call__(self, img):
        img_np = np.array(img)

        angle = self.angle
        if angle is None:
            angle = np.random.uniform(0, 180)

        kernel = np.zeros((self.kernel_size, self.kernel_size))
        center = self.kernel_size // 2
        angle_rad = np.deg2rad(angle)

        for i in range(self.kernel_size):
            offset = i - center
            x = int(center + np.round(offset * np.cos(angle_rad)))
            y = int(center + np.round(offset * np.sin(angle_rad)))

            if 0 <= x < self.kernel_size and 0 <= y < self.kernel_size:
                kernel[y, x] = 1

        kernel = kernel / np.sum(kernel)

        if len(img_np.shape) == 3:
            blurred = np.zeros_like(img_np)
            for c in range(img_np.shape[2]):
                blurred[:, :, c] = cv2.filter2D(img_np[:, :, c], -1, kernel)
        else:
            blurred = cv2.filter2D(img_np, -1, kernel)

        return Image.fromarray(blurred)

class RandomSharpen:
    def __init__(self, p=0.1, factor=(1.0, 3.0)):
        self.p = p
        self.factor = factor
        if isinstance(factor, (list, tuple)):
            assert len(factor) == 2, "factor should be a tuple of (min, max)"
            self.min_factor, self.max_factor = factor
        else:
            self.min_factor = self.max_factor = factor

    def __call__(self, img):
        if random.random() > self.p:
            return img

        img_np = np.array(img).astype(np.float32)
        blurred = cv2.GaussianBlur(img_np, (0, 0), 3.0)
        factor = random.uniform(self.min_factor, self.max_factor)
        sharpened = img_np + factor * (img_np - blurred)
        sharpened = np.clip(sharpened, 0, 255).astype(np.uint8)

        return Image.fromarray(sharpened)

    def __repr__(self):
        return (
            self.__class__.__name__
            + f"(p={self.p}, factor=({self.min_factor}, {self.max_factor}))"
        )

class RandomPepperNoise:
    def __init__(self, p=0.1, noise_ratio=(0.01, 0.10)):
        self.p = p
        self.noise_ratio = noise_ratio
        if isinstance(noise_ratio, (list, tuple)):
            assert len(noise_ratio) == 2, "noise_ratio should be a tuple of (min, max)"
            self.min_ratio, self.max_ratio = noise_ratio
        else:
            self.min_ratio = self.max_ratio = noise_ratio

    def __call__(self, img):
        if random.random() > self.p:
            return img

        img_np = np.array(img)
        height, width = img_np.shape[:2]
        noise_ratio = random.uniform(self.min_ratio, self.max_ratio)
        n_pixels = int(height * width * noise_ratio)

        y_coords = np.random.randint(0, height, n_pixels)
        x_coords = np.random.randint(0, width, n_pixels)

        if len(img_np.shape) == 3:
            img_np[y_coords, x_coords, :] = 0
        else:
            img_np[y_coords, x_coords] = 0

        return Image.fromarray(img_np)

    def __repr__(self):
        return (
            self.__class__.__name__
            + f"(p={self.p}, noise_ratio=({self.min_ratio}, {self.max_ratio}))"
        )

class RandomGaussianNoise:
    def __init__(self, mean=0, std=55, p=0.5):
        self.mean = mean
        self.std = std
        self.p = p

    def __call__(self, img):
        if random.random() < self.p:
            img_array = np.array(img).astype(np.float32)
            noise = np.random.normal(self.mean, self.std, img_array.shape)
            noisy_img = img_array + noise
            noisy_img = np.clip(noisy_img, 0, 255).astype(np.uint8)
            return Image.fromarray(noisy_img)
        return img

class RandomJPEGCompression:
    def __init__(self, quality_lower=30, quality_upper=95, p=0.3):
        self.quality_lower = quality_lower
        self.quality_upper = quality_upper
        self.p = p

    def __call__(self, img):
        if random.random() < self.p:
            quality = random.randint(self.quality_lower, self.quality_upper)
            img = JPEG_Compression(img, quality_factor=quality)
            return img
        return img

    def __repr__(self):
        return (
            self.__class__.__name__
            + f"(quality_lower={self.quality_lower}, quality_upper={self.quality_upper}, p={self.p})"
        )


