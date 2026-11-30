from __future__ import annotations
import numpy as np
import random
import pandas as pd

import torch
from torch.utils.data import Dataset
from torchvision import transforms
from decord import VideoReader, cpu

from hive_vqa.fragments import get_spatial_fragments, sample_temporally
from hive_vqa.utils.yuv import YUVFile


class UGCVQADataset(Dataset):
    """
    PyTorch Dataset that reads a CSV where each row corresponds to one video.

    It loads each video with decord, samples/pads to `num_frames` frames,
    and resizes every frame to (`size`, `size`).

    Returned tensor shape: [T, C, H, W] (default [16, 3, 384, 384]).

    If `yuv` is True, videos are read as raw YUV files instead. The CSV must then
    have `width` and `height` columns, and `yuv_format` gives the remaining
    YUVFile arguments (pixel_format, bit_depth, resolution, full_range).
    """
    def __init__(
        self, 
        metadata_path, 
        img_size=384, 
        num_frames=16, 
        sampling_mode='uniform', 
        spatial_sampling_mode='resize',
        f_t=2,
        fsize_h=32,
        fsize_w=32, 
        fragments_random=True,
        augmentation_probability=None,
        subset=None,
        yuv=False,
        yuv_format=None,

    ):
        self.df = pd.read_csv(metadata_path)
        if subset is not None:
            # allow `subset` to be a float (fraction), int (n rows), or list/array of indices
            if isinstance(subset, float):
                if not (0 < subset <= 1):
                    raise ValueError("If float, subset must be in (0, 1].")
                self.df = self.df.sample(frac=subset, random_state=42).reset_index(drop=True)
            elif isinstance(subset, int):
                if not (0 < subset <= len(self.df)):
                    raise ValueError("If int, subset must be between 1 and len(df).")
                self.df = self.df.sample(n=subset, random_state=42).reset_index(drop=True)
            elif isinstance(subset, (list, np.ndarray, pd.Series)):
                self.df = self.df.iloc[subset].reset_index(drop=True)
            else:
                raise TypeError("subset must be float, int, or list/array of indices.")

        self.augmentation_probability = augmentation_probability
        self.img_size = img_size
        self.num_frames = num_frames
        self.sampling_mode = sampling_mode
        self.spatial_sampling_mode = spatial_sampling_mode
        if self.sampling_mode == 'fragments':
            self.spatial_sampling_mode = None
            self.f_t = f_t
            self.fsize_h = fsize_h
            self.fsize_w = fsize_w
            self.f_h = self.img_size // self.fsize_h
            self.f_w = self.img_size // self.fsize_w
            
        else:
            self.f_t = None
            self.fsize_h = None
            self.fsize_w = None
            self.f_h = None
            self.f_w = None
        self.fragments_random = fragments_random
        self.yuv = yuv
        self.yuv_format = yuv_format or {}

        # Standard ImageNet normalization used by V-JEPA
        self.img_net_mean = [0.485, 0.456, 0.406]
        self.img_net_std = [0.229, 0.224, 0.225]

    def __len__(self) -> int:
        return len(self.df)

    def read_frames(self, vr, indices):
        """
        Reads frames from either reader as a uint8 numpy array (T, H, W, C).
        """
        frames = vr.get_batch(indices)
        return frames if self.yuv else frames.asnumpy()

    def get_video_tensor(self, video_path, sampling_choice, spatial_choice, fsize_t=8, f_h=12, f_w=12, fsize_h=32, fsize_w=32, width=None, height=None):
        """
        Samples frames from a video and returns a 4D tensor (C, T, H, W).
        Ensures the temporal dimension (T) is always exactly self.num_frames.
        `width` and `height` are only needed for raw YUV videos.
        """
        if self.yuv:
            vr = YUVFile(video_path, width, height, **self.yuv_format)
        else:
            vr = VideoReader(video_path, ctx=cpu(0))
        total_frames = len(vr)

        if sampling_choice == 'fragments':
            if total_frames < self.num_frames:
                # Pad with the last frame if video is too short
                pad_length = self.num_frames - total_frames
                pad_indices = np.full((pad_length,), total_frames - 1)
                indices = np.concatenate([np.arange(total_frames), pad_indices])
            # sample frames
            else:
                indices = sample_temporally(
                    total_frames, 
                    num_fragments=self.num_frames//fsize_t, 
                    fsize_t=fsize_t,
                    random_sample=self.fragments_random
                )
            frames = self.read_frames(vr, indices)  # Shape: (T, H, W, C)
            frames = torch.from_numpy(frames).permute(0, 3, 1, 2)
            frames = frames.float() / 255.0
            frames = get_spatial_fragments(
                frames, 
                fragments_h=f_h,
                fragments_w=f_w,
                fsize_h=fsize_h,
                fsize_w=fsize_w,
                random_sample=self.fragments_random
            ) # [T, C, H, W]
            frames = transforms.Normalize(mean=self.img_net_mean, std=self.img_net_std)(frames)  # Add batch dimension and move to device
            frames = frames.permute(1, 0, 2, 3)  # [C, T, H, W]
            return frames

        elif sampling_choice == 'uniform':
            # This handles both long and short videos correctly by 
            # interpolating the indices to exactly self.num_frames
            indices = np.linspace(0, total_frames - 1, self.num_frames).astype(int)
            
        elif sampling_choice == 'contiguous':
            if total_frames <= self.num_frames:
                # Video is too short: take all frames and pad the rest
                indices = np.arange(total_frames)
                # repeat the last frame index to fill up to num_frames
                pad_indices = np.full((self.num_frames - total_frames,), indices[-1])
                indices = np.concatenate([indices, pad_indices])
            else:
                # Video is long enough: take a random chunk
                start_idx = np.random.randint(0, total_frames - self.num_frames + 1)
                indices = np.arange(start_idx, start_idx + self.num_frames)

        else:
            raise ValueError(f"Unknown sampling_mode '{sampling_choice}'.")

        # spatial sampling unless fragments already handled it
        if spatial_choice == 'resize':
            spatial_transform = transforms.Resize((self.img_size, self.img_size))
        elif spatial_choice == 'center_crop':
            spatial_transform = transforms.CenterCrop((self.img_size, self.img_size))
        else:
            raise ValueError(f"Unknown spatial_sampling_mode '{spatial_choice}'.")

        dynamic_transform = transforms.Compose([
            transforms.ToPILImage(),
            spatial_transform,
            transforms.ToTensor(),
            transforms.Normalize(mean=self.img_net_mean, std=self.img_net_std)
        ])
        # Extract frames and transform
        frames = self.read_frames(vr, indices)
        video_list = [dynamic_transform(f) for f in frames]

        # Stack into (T, C, H, W) then permute to (C, T, H, W)
        return torch.stack(video_list).permute(1, 0, 2, 3)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        video_path = row['dis_path']
        mos = row['mos']
        
        # 1. Establish robust defaults based on instantiation parameters
        sampling_choice = self.sampling_mode
        spatial_choice = self.spatial_sampling_mode
        f_h = self.f_h
        f_w = self.f_w
        fsize_h = self.fsize_h
        fsize_w = self.fsize_w
        f_t = self.f_t
        # 2. Safely apply augmentations to LOCAL variables only
        if self.augmentation_probability is not None and np.random.rand() < self.augmentation_probability:
            grid = random.choice(['fragments_8', 'fragments_16'])
            f_t = random.choice([2, 4, 8, 16])
            
            if grid == 'fragments_8':
                sampling_choice = 'fragments'
                spatial_choice = None
                f_h = f_w = 8
                fsize_h = fsize_w = self.img_size // 8
            elif grid == 'fragments_16':
                sampling_choice = 'fragments'
                spatial_choice = None
                f_h = f_w = 16
                fsize_h = fsize_w = self.img_size // 16
            elif grid == 'resize':
                sampling_choice = 'uniform'
                spatial_choice = 'resize'
            elif grid == 'center_crop':
                sampling_choice = 'uniform'
                spatial_choice = 'center_crop'

        # 3. Pass the dynamic spatial choice down
        video_tensor = self.get_video_tensor(
            video_path, 
            sampling_choice=sampling_choice,
            spatial_choice=spatial_choice, # Added parameter
            fsize_t=f_t, 
            f_h=f_h, 
            f_w=f_w, 
            fsize_h=fsize_h,
            fsize_w=fsize_w,
            width=int(row['width']) if self.yuv else None,
            height=int(row['height']) if self.yuv else None
        )

        mos_tensor = torch.tensor(mos, dtype=torch.float32)
        return video_tensor, mos_tensor, video_path
