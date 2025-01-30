import os
from bisect import bisect_right
from itertools import accumulate

import lightning as L
import mdtraj as md
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from src.datasets.collate_functions import CollatePadBatch, CollatePadBatchTemp
from src.utils import RankedLogger
from src.utils.constants import ATOM_ENCODING
from src.utils.data_utils import random_rotation_matrix, rotate_point_cloud
from src.utils.traj_utils import load_traj

log = RankedLogger(__name__, rank_zero_only=True)


class PeptideDataset(Dataset):
    def __init__(
        self,
        first_stage: bool,
        data_dir: str,
        rand_rotation: bool = False,
        rand_translation: float = 0,
        n_timesteps: int = 100,
        with_h: bool = True,
        scale: float = 2.2,
        shift: float = 0,
        by_frame: bool = False,
    ):
        super().__init__()
        self.first_stage = first_stage
        self.data_dir = data_dir
        self.rand_rotation = rand_rotation
        self.rand_translation = rand_translation
        self.n_timesteps = n_timesteps
        self.with_h = with_h
        self.scale = scale
        self.shift = shift
        self.by_frame = by_frame
        self.trajectories = []
        self.valid_lengths = []

        self.samples = []
        unique_aas = [f.split("-")[0] for f in os.listdir(self.data_dir) if f.endswith(".npz")]
        unique_aas.sort()
        for aa in tqdm(unique_aas, desc="Loading trajectories"):
            traj_file = os.path.join(self.data_dir, f"{aa}-traj-arrays.npz")
            top_file = os.path.join(self.data_dir, f"{aa}-traj-state0.pdb")
            traj: md.Traj = load_traj(traj_file, top_file)
            traj.superpose(traj)

            if not self.with_h:
                traj = traj.atom_slice(traj.topology.select("not element H"))
            traj.center_coordinates()

            frames_pos = (torch.tensor(traj.xyz) - self.shift) / self.scale
            atoms_enc = [ATOM_ENCODING[atom.element.symbol] for atom in traj.top.atoms]
            atoms_tensor = torch.tensor(atoms_enc, dtype=torch.long)
            n_atoms = len(atoms_tensor)
            n_frames = frames_pos.shape[0]

            valid_length = n_frames - self.n_timesteps - 1
            assert valid_length > 0
            trajectory_data = {
                "pos": frames_pos,
                "atoms": atoms_tensor,
                "n_frames": n_frames,
                "n_atoms": n_atoms,
                "top_file_path": top_file,
                "trajectory_name": aa,
            }

            self.trajectories.append(trajectory_data)
            self.valid_lengths.append(valid_length)

        if not self.trajectories:
            raise ValueError("No valid trajectories found.")

        self.cumulative_sizes = list(accumulate(self.valid_lengths))

    def augment_data(self, pos):
        if self.rand_rotation:
            rotation_matrix = random_rotation_matrix()
            pos = rotate_point_cloud(pos, R=rotation_matrix)
        if self.rand_translation is not None:
            translation_vector = torch.randn(3) * self.rand_translation
            pos = pos + translation_vector.unsqueeze(0)
        return pos

    def __len__(self):
        if self.by_frame:
            return self.cumulative_sizes[-1]
        else:
            return len(self.trajectories)

    def get_item_by_frame(self, idx):
        trajectory_idx = bisect_right(self.cumulative_sizes, idx)
        traj = self.trajectories[trajectory_idx]
        atoms = traj["atoms"]

        if self.first_stage:
            rand_idx = np.random.randint(traj["n_frames"])
            pos = traj["pos"][rand_idx]
        else:
            if trajectory_idx == 0:
                sample_idx = idx
            else:
                sample_idx = idx - self.cumulative_sizes[trajectory_idx - 1]

            assert sample_idx + self.n_timesteps < traj["n_frames"]

            pos = traj["pos"][sample_idx : sample_idx + self.n_timesteps]
            pos = self.augment_data(pos)
            pos = pos.unsqueeze(0)
            atoms = atoms.repeat(self.n_timesteps, 1).unsqueeze(0)

        return {
            "pos": pos,
            "atom": atoms,
            "n_atoms": traj["n_atoms"],
            "trajectory_name": traj["trajectory_name"],
        }

    def get_item_by_traj(self, idx):
        traj = self.trajectories[idx]
        atoms = traj["atoms"]

        if self.first_stage:
            rand_idx = np.random.randint(traj["n_frames"])
            pos = traj["pos"][rand_idx]
            pos = self.augment_data(pos)
        else:
            valid_frames = traj["n_frames"] - self.n_timesteps
            assert (
                valid_frames > 0
            ), f"Trajectory {traj['trajectory_name']} has insufficient frames"
            frame_start = np.random.randint(valid_frames)
            frame_end = frame_start + self.n_timesteps
            pos = traj["pos"][frame_start:frame_end]
            pos = self.augment_data(pos)
            atoms = atoms.repeat(self.n_timesteps, 1)

            atoms = atoms.unsqueeze(0)
            pos = pos.unsqueeze(0)

        return {
            "pos": pos,
            "atom": atoms,
            "n_atoms": traj["n_atoms"],
            "trajectory_name": traj["trajectory_name"],
        }

    def __getitem__(self, idx):
        if idx < 0 or idx >= self.__len__():
            raise IndexError("Index out of bounds.")
        if self.by_frame:
            return self.get_item_by_frame(idx)
        else:
            return self.get_item_by_traj(idx)


class PeptideDataModule(L.LightningDataModule):

    def __init__(
        self,
        first_stage: bool,
        data_dir: str,
        with_h: bool,
        rand_rotation: bool,
        rand_translation: float,
        n_timesteps: int,
        shift: float,
        scale: float,
        by_frame: bool,
        batch_size: int,
        drop_last: bool,
        num_workers: int,
        pin_memory: bool,
        persistent_workers: bool,
        prefetch_factor: int,
    ):
        super().__init__()
        self.first_stage = first_stage
        self.data_dir = data_dir
        self.with_h = with_h
        self.rand_rotation = rand_rotation
        self.rand_translation = rand_translation
        self.shift = shift
        self.scale = scale
        self.n_timesteps = n_timesteps
        self.by_frame = by_frame
        self.batch_size = batch_size
        self.drop_last = drop_last
        self.num_workers = num_workers
        self.pin_memory = pin_memory
        self.persistent_workers = persistent_workers
        self.prefetch_factor = prefetch_factor
        self.collate_fn = CollatePadBatch() if self.first_stage else CollatePadBatchTemp()

    def _create_dataloader(self, mode: str, data_dir: str):
        return DataLoader(
            PeptideDataset(
                first_stage=self.first_stage,
                data_dir=data_dir,
                rand_rotation=self.rand_rotation if mode == "train" else False,
                rand_translation=self.rand_translation if mode == "train" else 0,
                n_timesteps=self.n_timesteps,
                shift=self.shift,
                scale=self.scale,
                by_frame=self.by_frame,
                with_h=self.with_h,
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
        data_dir = f"{self.data_dir}/train"
        return self._create_dataloader(mode="train", data_dir=data_dir)

    def val_dataloader(self):
        data_dir = f"{self.data_dir}/val"
        return self._create_dataloader(mode="val", data_dir=data_dir)

    def test_dataloader(self):
        data_dir = f"{self.data_dir}/test"
        return self._create_dataloader(mode="test", data_dir=data_dir)
