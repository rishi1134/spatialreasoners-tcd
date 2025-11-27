
import os
import json
import random
from dataclasses import dataclass
from typing import Dict, List, Tuple, Union, Sequence

import numpy as np
from PIL import Image

import torch
import torch.nn.functional as F
import torchvision.transforms as transforms

from .. import register_dataset
from . import DatasetImage, DatasetImageCfg
from spatialreasoners.type_extensions import ConditioningCfg, Stage, UnstructuredExample, BatchUnstructuredExample
from .type_extensions import ImageExample

@dataclass(frozen=True, kw_only=True)
class DatasetFSC147Cfg(DatasetImageCfg):
    """Configuration for FSC-147 dataset with SDXL-style preprocessing."""
    root: str = ""  # Path to FSC_147 dataset root directory
    data_shape: Sequence[int] 
    latent_downscale_factor: int = 8  # SDXL VAE downscale factor
    augment: bool = True  # Augment only in train split
    max_count: int = 1000  # Maximum object count for clipping


@register_dataset("fsc147", DatasetFSC147Cfg)
class DatasetFSC147(DatasetImage[DatasetFSC147Cfg]):
    def __init__(
        self, 
        cfg: DatasetFSC147Cfg, 
        conditioning_cfg: ConditioningCfg, 
        stage: Stage
    ) -> None:
        super().__init__(cfg, conditioning_cfg, stage)
        self.split = "val" if stage == "test" else stage
        self.cfg = cfg

        # Validate paths
        if not os.path.exists(cfg.root):
            raise ValueError(f"Dataset root {cfg.root} does not exist")

        # Paths (adjust names if your dataset differs)
        self.images_dir = os.path.join(cfg.root, "images_384_VarV2")
        self.density_dir = os.path.join(cfg.root, "gt_density_map_adaptive_384_VarV2")
        self.anno_file = os.path.join(cfg.root, "data/annotation_FSC147_384.json")
        self.split_file = os.path.join(cfg.root, "data/Train_Test_Val_FSC_147.json")
        self.label_file = os.path.join(cfg.root, "data/ImageClasses_FSC147.txt")

        # Load annotations and splits
        self._load_annotations()
        self._setup_transforms()

        print(f"FSC147 {self.split} dataset loaded: {len(self.image_ids)} samples")

    def _load_annotations(self):
        """Load FSC-147 annotations and split information."""
        # Load main annotations
        with open(self.anno_file, 'r') as f:
            self.annotations = json.load(f)

        # Load train/val/test splits
        with open(self.split_file, 'r') as f:
            splits = json.load(f)

        # Get image IDs for current split
        if self.split == "train":
            self.image_ids = splits['train']
        elif self.split == "val":
            self.image_ids = splits['val']
        elif self.split == "test":
            self.image_ids = splits['test']
        else:
            raise ValueError(f"Unknown split: {self.cfg.split}")

        # Filter annotations to only include current split
        self.split_annotations = {
            img_id: self.annotations[img_id] 
            for img_id in self.image_ids 
            if img_id in self.annotations
        }

        # Update image_ids to only include those with annotations
        self.image_ids = list(self.split_annotations.keys())

        self.labels = {}
        self.label_2_id = set()
        with open(self.label_file, 'r') as f:
            for line in f:
                img_id, label = line.strip().split('\t')
                self.label_2_id.add(label)
                if img_id in self.annotations:
                    self.labels[img_id] = label
        self.label_2_id = list(self.label_2_id)

    def _setup_transforms(self):
        """Setup image transformations."""

        class JointTransform:
            def __init__(self, img_size, split):
                self.img_size = img_size
                self.split = split
                self.to_tensor = transforms.ToTensor()
                self.resize = transforms.Resize(self.img_size, interpolation=transforms.InterpolationMode.BICUBIC)
                self.normalize = transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
                self.clamp = transforms.Lambda(lambda x: torch.clamp(x, -1, 1))
            def __call__(self, sample):
                image, density_map = sample

                image = self.to_tensor(image)
                density_map = torch.from_numpy(density_map).float().unsqueeze(0)

                image = self.resize(image)
                density_map = self.resize(density_map)
                
                image = self.normalize(image)
                density_map = density_map/density_map.max()
                density_map = density_map * 32.0  # Increase to 32x
                density_map = density_map.clamp(-16.0, 16.0)  # Wider clamp to preserve boost
                density_map = (density_map / 16.0)
                # density_map = density_map.clamp(0, 1) * 256.0  
                # density_map = (density_map / 128.0) - 1.0  
                # density_map = density_map.clamp(-1, 1)

                # density_map = (density_map * 2.0) - 1.0

                image = self.clamp(image)
                density_map = self.clamp(density_map)

                if self.split == "train" and random.random() > 0.5:
                    image = transforms.functional.hflip(image)
                    density_map = transforms.functional.hflip(density_map)
                
                return image, density_map

        self.transform = JointTransform(self.cfg.image_resolution, self.split)

    def _load_density_map(self, img_id: str) -> np.ndarray:
        """Load or generate ground truth density map and downsample to latent resolution."""
        density_path = os.path.join(self.density_dir, f"{img_id}.npy")

        if os.path.exists(density_path):
            density_map = np.load(density_path)
        else:
            density_map = self._generate_density_map(img_id)

        # resize in varibale_mapper - rishi
        # Resize density to match latent resolution
        # target = self.cfg.image_resolution[1] // self.cfg.latent_downscale_factor
        # if target <= 0:
        #     target = 1
        # density_map = Image.fromarray(density_map.astype(np.float32))
        # density_map = density_map.resize((self.cfg.image_resolution[0], self.cfg.image_resolution[1]), resample=Image.BILINEAR)
        # density_map = np.asarray(density_map)
        return density_map.astype(np.float32)

    def _generate_density_map(self, img_id: str) -> np.ndarray:
        """Generate density map from point annotations using Gaussian kernels."""
        # Load image to get dimensions
        img_path = os.path.join(self.images_dir, f"{img_id}")

        img = Image.open(img_path).convert('RGB')
        w, h = img.size

        # Create empty density map
        density_map = np.zeros((h, w), dtype=np.float32)

        # Get point annotations
        points = self.split_annotations[img_id]['points']

        if len(points) == 0:
            return density_map
       
        # Add Gaussian for each point
        for point in points:
            x, y = int(point[0]), int(point[1])

            # Ensure point is within image bounds
            x = max(0, min(x, w-1))
            y = max(0, min(y, h-1))

            # Adaptive kernel size based on local density
            sigma = self._get_adaptive_sigma(points, (x, y))

            # Generate Gaussian kernel
            kernel_size = int(6 * sigma + 1)
            if kernel_size % 2 == 0:
                kernel_size += 1

            if kernel_size > 1:
                # Create coordinate grids
                y_range = range(max(0, y - kernel_size//2), 
                               min(h, y + kernel_size//2 + 1))
                x_range = range(max(0, x - kernel_size//2), 
                               min(w, x + kernel_size//2 + 1))

                # Add Gaussian to density map
                for gy in y_range:
                    for gx in x_range:
                        dist_sq = (gx - x)**2 + (gy - y)**2
                        density_map[gy, gx] += np.exp(-dist_sq / (2 * sigma**2))

        return density_map

    def _load(self, idx: int) -> ImageExample:
        pass

    def _get_adaptive_sigma(self, points: List[Dict], center: Tuple[int, int]) -> float:
        """Calculate adaptive sigma based on local point density."""
        x, y = center

        # Find k nearest neighbors
        k = min(5, len(points))
        distances = []

        for point in points:
            px, py = point[0], point[1]
            dist = ((px - x)**2 + (py - y)**2)**0.5
            distances.append(dist)

        distances.sort()

        # Use average distance to k nearest neighbors
        if len(distances) >= k and distances[k-1] > 0:
            sigma = distances[k-1] / 3.0
        else:
            sigma = 15.0  # Default sigma

        # Clamp sigma to reasonable range
        sigma = max(2.0, min(sigma, 25.0))

        return sigma

    def __len__(self) -> int:
        """Return dataset size."""
        return len(self.image_ids)
    
    def _num_available(self) -> int:
        """Return dataset size."""
        return len(self.image_ids)
    
    @property
    def num_classes(self) -> int:
        """Number of classes in the dataset. Spiral data is unconditional, so we have 0 classes"""
        return 147

    def __getitem__(self, idx: int) -> Dict[str, Union[torch.Tensor, int, str]]:
        """
        Get a single data sample.

        Returns:
            dict containing:
                - image: RGB image tensor [3, H, W]
                - density_map: Ground truth density map [H//8, W//8]  
                - count: Ground truth object count
                - image_id: Image identifier string
        """
        img_id = self.image_ids[idx]

        # Load image
        img_path = os.path.join(self.images_dir, f"{img_id}")
 
        image = Image.open(img_path).convert('RGB')

        # Load density map and convert to tensor [H_l, W_l] - this is our target z_t
        density_map = self._load_density_map(img_id)
        # density_tensor = torch.from_numpy(density_map)[None]
    
        # Transform image to [-1, 1] for SDXL VAE encoding
        image_tensor, density_tensor = self.transform([image, density_map])  # [3, H, W] in [-1,1]

        # Category text for SDXL text conditioning
        category_label = self.labels.get(img_id, "unknown")
        category_text = f"{category_label} ." 

        return UnstructuredExample(
            in_dataset_index=idx,
            z_t=density_tensor,  # Image will be encoded to SDXL latents by VAE
            fixed_conditioning_fields={
                'image': image_tensor,  # Density map as conditioning/target
                'text': category_text,
            },
        )

    def get_sample_info(self, idx: int) -> Dict[str, Union[str, int]]:
        """Get metadata for a sample."""
        img_id = self.image_ids[idx]
        annotation = self.split_annotations[img_id]

        return {
            'image_id': img_id,
            'count': len(annotation.get('points', [])),
            'num_boxes': len(annotation.get('boxes', [])),
            'category': annotation.get('category', 'unknown')
        }

    @staticmethod
    def collate_fn(batch: List[UnstructuredExample]) -> BatchUnstructuredExample:
        """Collate UnstructuredExample into BatchUnstructuredExample."""
        in_dataset_index = torch.tensor([b['in_dataset_index'] for b in batch], dtype=torch.long)
        z_t = torch.stack([b['z_t'] for b in batch]) if 'z_t' in batch[0] else None

        # Collate fixed conditioning fields
        fixed_conditioning_fields = {}
        keys = batch[0].get('fixed_conditioning_fields', {}).keys()
        for k in keys:
            vals = [b['fixed_conditioning_fields'][k] for b in batch]
            if isinstance(vals[0], torch.Tensor):
                fixed_conditioning_fields[k] = torch.stack(vals)
            else:
                fixed_conditioning_fields[k] = vals
        
        result: BatchUnstructuredExample = {
            'in_dataset_index': in_dataset_index,
            'z_t': z_t,
            'fixed_conditioning_fields': fixed_conditioning_fields,
        }
        return result


# Utility function for creating FSC147 data module
# def create_fsc147_data_module(cfg: DatasetFSC147Cfg) -> 'sr.DataModule':
#     """Create a Lightning data module for FSC147."""

#     # Create datasets for each split
#     base_kwargs = dict(
#         img_size=cfg.img_size,
#         latent_downscale_factor=cfg.latent_downscale_factor,
#         augment=cfg.augment,
#         max_count=cfg.max_count,
#     )
#     train_dataset = DatasetFSC147(DatasetFSC147Cfg(root=cfg.root, split='train', **base_kwargs))
#     val_dataset = DatasetFSC147(DatasetFSC147Cfg(root=cfg.root, split='val', **base_kwargs))
#     test_dataset = DatasetFSC147(DatasetFSC147Cfg(root=cfg.root, split='test', **base_kwargs))

#     # Create data module (this would need to be adapted based on spatialreasoners' DataModule)
#     return sr.DataModule(
#         train_dataset=train_dataset,
#         val_dataset=val_dataset,
#         test_dataset=test_dataset,
#         collate_fn=DatasetFSC147.collate_fn,
#     )
