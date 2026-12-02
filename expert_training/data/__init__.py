import random
import numpy as np
import torch
from torch.utils.data import DataLoader
from .datasets import RealFakeDataset, custom_collate_fn


def seed_worker(worker_id):
    seed = torch.initial_seed() % (2 ** 32)
    random.seed(seed)
    np.random.seed(seed)


def create_dataloader(opt):
    dataset = RealFakeDataset(opt)
    pairs_per_batch = opt.batch_size // 2
    if not len(dataset):
        raise ValueError("No matched image pairs found")
    return DataLoader(dataset, batch_size=pairs_per_batch, shuffle=True,
                      num_workers=opt.num_threads, pin_memory=True,
                      drop_last=False, collate_fn=custom_collate_fn,
                      worker_init_fn=seed_worker,
                      generator=torch.Generator().manual_seed(opt.seed))
