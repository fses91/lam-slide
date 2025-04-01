from typing import Optional

import lightning as L
import torch
from einops import rearrange
from torch.utils.data import DataLoader, Dataset

from src.datasets.collate_functions import CollatePadBatch, CollatePadBatchTemp
from src.datasets.geo_tdm.nbody import NBody
from src.utils.data_utils import random_rotation_matrix, rotate_point_cloud


class NBodyDataset(Dataset):
    """Dataset for NBody.

    Dataset is based on:
    https://github.com/hanjq17/GeoTDM/blob/main/configs/nbody_train_cond.yaml
    """

    def __init__(
        self,
        first_stage: bool,
        root: str,
        name: str,
        suffix: str,
        span: int,
        force_reprocess: bool,
        force_length: int,
        return_index: bool,
        obs_noise_scale: float,
        rand_rotation: bool = True,
        rand_translation: Optional[float] = None,
        data_scale: float = 1,
        num_entities: int = 50,
        scale: float = 1,
        shift: float = 0,
    ):
        self.dataset = NBody(
            root=root,
            name=name,
            suffix=suffix,
            span=span,
            force_reprocess=force_reprocess,
            force_length=force_length,
            return_index=return_index,
            obs_noise_scale=obs_noise_scale,
        )
        self.first_stage = first_stage
        self.rand_rotation = rand_rotation
        self.rand_translation = rand_translation
        self.data_scale = data_scale
        self.num_entities = num_entities
        self.span = span
        self.scale = torch.tensor(scale)
        self.shift = torch.tensor(shift)

    def augment_data(self, pos, vel):
        pos = (pos - self.shift) / self.scale
        if self.rand_rotation:
            rotation_matrix = random_rotation_matrix()
            pos = rotate_point_cloud(pos, R=rotation_matrix)
            vel = rotate_point_cloud(vel, R=rotation_matrix, center_coords=False)
        if self.rand_translation is not None:
            translation_vector = torch.randn(3) * self.rand_translation
            pos = pos + translation_vector
        return pos, vel

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index: int):
        item = self.dataset[index]
        pos = item["x"]
        vel = item["v"]
        charge = torch.clamp(item["h"], min=0).long().squeeze()

        entities = torch.randperm(self.num_entities)[: charge.shape[0]].long()

        # Center the positions around the first frame. Dims here are (A, P, T)
        pos = pos - pos[..., 0].mean(dim=0)[None, ..., None]
        pos, vel = (rearrange(item, "A P T -> (T A) P") for item in (pos, vel))
        pos, vel = self.augment_data(pos=pos, vel=vel)
        pos, vel = (rearrange(item, "(T A) P -> T A P", T=self.span) for item in (pos, vel))

        if self.first_stage:
            rand_idx = torch.randint(0, pos.shape[0], (1,)).item()
            pos = pos[rand_idx]
            vel = vel[rand_idx]
        else:
            pos = pos[None]
            vel = vel[None]
            charge = charge.repeat(self.span, 1)[None]
            entities = entities.expand(self.span, -1)[None]

        return {
            "pos": pos,
            "vel": vel,
            "charge": charge,
            "entities": entities,
        }


class NBodyDataModule(L.LightningDataModule):

    def __init__(
        self,
        first_stage: bool,
        root: str,
        name: str,
        suffix: str,
        span: int,
        force_reprocess: bool,
        return_index: bool,
        obs_noise_scale: float,
        rand_rotation: bool,
        rand_translation: Optional[float],
        data_scale: float,
        scale: float,
        shift: float,
        num_entities: int,
        batch_size: int,
        drop_last: bool,
        num_workers: int,
        pin_memory: bool,
        persistent_workers: bool,
        prefetch_factor: int,
    ):
        super().__init__()
        self.first_stage = first_stage
        self.root = root
        self.name = name
        self.suffix = suffix
        self.span = span
        self.force_reprocess = force_reprocess
        self.return_index = return_index
        self.obs_noise_scale = obs_noise_scale
        self.rand_rotation = rand_rotation
        self.rand_translation = rand_translation
        self.data_scale = data_scale
        self.shift = shift
        self.scale = scale
        self.num_entities = num_entities

        self.batch_size = batch_size
        self.drop_last = drop_last
        self.num_workers = num_workers
        self.pin_memory = pin_memory
        self.persistent_workers = persistent_workers
        self.prefetch_factor = prefetch_factor
        self.collate_fn = CollatePadBatch() if self.first_stage else CollatePadBatchTemp()

    def _create_dataloader(self, mode: str):
        # Setup from the benchmark paper: https://github.com/vita-epfl/DePOSit/blob/main/main_tcd_h36m.py#L230
        match mode:
            case "train":
                suffix = f"train_{self.suffix}"
                name = f"{self.name}_train"
                force_length = 3000
            case "valid":
                suffix = f"valid_{self.suffix}"
                name = f"{self.name}_valid"
                force_length = 256
            case "test":
                suffix = f"test_{self.suffix}"
                name = f"{self.name}_test"
                force_length = None

        return DataLoader(
            NBodyDataset(
                first_stage=self.first_stage,
                root=self.root,
                name=name,
                suffix=suffix,
                span=self.span,
                force_reprocess=self.force_reprocess,
                force_length=force_length,
                return_index=self.return_index,
                obs_noise_scale=self.obs_noise_scale,
                rand_rotation=self.rand_rotation if mode == "train" else False,
                rand_translation=self.rand_translation if mode == "train" else 0.0,
                data_scale=self.data_scale,
                scale=self.scale,
                shift=self.shift,
                num_entities=self.num_entities,
            ),
            batch_size=self.batch_size,
            shuffle=mode == "train",
            drop_last=mode == "train" and self.drop_last,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            persistent_workers=self.persistent_workers,
            prefetch_factor=self.prefetch_factor,
            collate_fn=self.collate_fn,
        )

    def train_dataloader(self):
        """For training, we use all molecules."""
        return self._create_dataloader(mode="train")

    def val_dataloader(self):
        """For validation, we use each molecule separately."""
        return self._create_dataloader(mode="valid")

    def test_dataloader(self):
        """For testing, we use each molecule separately."""
        return self._create_dataloader(mode="test")
