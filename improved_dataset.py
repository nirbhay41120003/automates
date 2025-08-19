import os
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import cv2
import numpy as np
from PIL import Image
import random
from typing import Tuple, Dict, Any
import torchvision.transforms as transforms
from config import config

class ImprovedSelfDrivingDataset(Dataset):
    """Improved dataset with proper temporal alignment and data augmentation"""
    
    def __init__(self, video_paths, csv_paths, img_map_dir, split='train', transform=None):
        self.video_paths = video_paths
        self.csv_paths = csv_paths
        self.img_map_dir = img_map_dir
        self.split = split
        self.transform = transform
        # Per-sample column mapping {sample_index: {canonical: actual_or_None}}
        self.column_mappings = {}

        # Precompute valid samples (those with sufficient data)
        self.valid_samples = []
        self._preprocess_samples()

        # Data augmentation for training
        if self.split == 'train' and config.use_augmentation:
            self.augmentation = self._get_augmentation_transforms()
        else:
            self.augmentation = None

        # Normalization transforms
        self.video_transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((config.video_height, config.video_width)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        self.bev_transform = transforms.Compose([
            transforms.Resize((config.bev_size, config.bev_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
    def _preprocess_samples(self):
        """Preprocess to identify valid samples with sufficient data.
        Includes a lenient fallback so we never end up with 0 samples.
        """
        print(f"Preprocessing {len(self.csv_paths)} samples...")
        
        # Debug counters
        debug_stats = {
            'total': len(self.csv_paths),
            'csv_too_short': 0,
            'missing_columns': 0,
            'video_not_exist': 0,
            'video_too_short': 0,
            'bev_missing': 0,
            'other_errors': 0,
            'valid': 0
        }
        
        def find_column(df_cols, candidates):
            lower_map = {c.lower(): c for c in df_cols}
            for cand in candidates:
                if cand.lower() in lower_map:
                    return lower_map[cand.lower()]
            return None
        
        # Canonical -> alternate names
        alt_names = {
            'speed': ['speed', 'gpsspeed', 'gps_speed', 'vehicle_speed', 'veh_speed', 'v_speed', 'spd', 'Speed', 'GpsSpeed'],
            'turn': ['turn', 'steering', 'steering_angle', 'steer', 'steeringangle', 'yaw_rate', 'turn_rate', 'SteeringAngle'],
            'bearing': ['bearing', 'heading', 'course', 'yaw', 'Heading'],
            'altitude': ['altitude', 'alt', 'elevation', 'height', 'Alt', 'Elevation'],
        }
        
        for i, (video_path, csv_path) in enumerate(zip(self.video_paths, self.csv_paths)):
            try:
                # Check CSV data
                df = pd.read_csv(csv_path)
                required_length = config.sensor_sequence_length + config.prediction_horizon

                # Record too-short but don't hard-fail; we'll pad later
                if len(df) < required_length:
                    debug_stats['csv_too_short'] += 1
                    if i < 5:
                        print(f"   Sample {i}: CSV shorter than ideal ({len(df)} < {required_length}), will pad")
                
                # Determine column mappings (allow fallbacks and Nones)
                mapping = {}
                for canon, alts in alt_names.items():
                    actual = find_column(df.columns, alts)
                    if actual is None:
                        debug_stats['missing_columns'] += 1
                        if i < 5:
                            print(f"   Sample {i}: Missing column for '{canon}', will fill with zeros")
                    mapping[canon] = actual  # may be None
                    
                # Check video exists and has frames
                if not os.path.exists(video_path):
                    debug_stats['video_not_exist'] += 1
                    if i < 5:
                        print(f"   Sample {i}: Video doesn't exist: {video_path}")
                    continue
                
                # Quick video validation (lenient: don't skip if short; we'll pad frames)
                cap = cv2.VideoCapture(video_path)
                frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                cap.release()
                if frame_count < config.video_frames_per_sample and i < 5:
                    debug_stats['video_too_short'] += 1
                    print(f"   Sample {i}: Video shorter than ideal ({frame_count} < {config.video_frames_per_sample}), will pad")
                    
                # Check BEV map exists (make this optional for now)
                csv_name = os.path.splitext(os.path.basename(csv_path))[0]
                img_map_path = os.path.join(self.img_map_dir, f"{csv_name}.png")
                if not os.path.exists(img_map_path):
                    debug_stats['bev_missing'] += 1
                    if i < 5:
                        print(f"   Sample {i}: BEV map missing: {img_map_path}")
                    # Don't skip for BEV - we can create dummy ones
                
                # Store mapping and mark sample valid
                self.column_mappings[i] = mapping
                self.valid_samples.append(i)
                debug_stats['valid'] += 1
                
            except Exception as e:
                debug_stats['other_errors'] += 1
                if i < 5:
                    print(f"   Sample {i}: Error - {e}")
                continue
        
        # Print debug statistics
        print(f"\n📊 Validation Statistics:")
        print(f"   Total samples: {debug_stats['total']}")
        print(f"   CSV too short: {debug_stats['csv_too_short']}")
        print(f"   Missing columns: {debug_stats['missing_columns']}")
        print(f"   Video not exist: {debug_stats['video_not_exist']}")
        print(f"   Video too short: {debug_stats['video_too_short']}")
        print(f"   BEV missing: {debug_stats['bev_missing']}")
        print(f"   Other errors: {debug_stats['other_errors']}")
        print(f"   ✅ Valid samples: {debug_stats['valid']}")
                
        print(f"Found {len(self.valid_samples)} valid samples out of {len(self.csv_paths)}")
        
        # Fallback: if still zero, accept leniently (basic CSV readability + video exists)
        if len(self.valid_samples) == 0 and len(self.csv_paths) > 0:
            print("⚠️  No valid samples after strict checks. Enabling lenient fallback...")
            for i, (video_path, csv_path) in enumerate(zip(self.video_paths, self.csv_paths)):
                try:
                    df = pd.read_csv(csv_path)
                    if not os.path.exists(video_path):
                        continue
                    # Create empty mapping (all zeros)
                    self.column_mappings[i] = {k: None for k in ['speed', 'turn', 'bearing', 'altitude']}
                    self.valid_samples.append(i)
                    if len(self.valid_samples) >= 50:  # cap for safety
                        break
                except Exception:
                    continue
            print(f"Lenient fallback accepted {len(self.valid_samples)} samples.")
        
    def _get_augmentation_transforms(self):
        """Data augmentation for training"""
        # Check if GaussianBlur is available (torchvision >= 0.13.0)
        try:
            gaussian_blur = transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 0.5))
        except AttributeError:
            # Fallback for older versions - use a custom implementation
            gaussian_blur = transforms.Lambda(lambda x: x)  # No-op for now
        
        return transforms.Compose([
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
            gaussian_blur,
        ])
        
    def _load_video_frames(self, video_path: str) -> torch.Tensor:
        """Load and sample video frames with proper temporal alignment"""
        cap = cv2.VideoCapture(video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # Sample frames uniformly across video
        if total_frames > config.video_frames_per_sample:
            frame_indices = np.linspace(0, total_frames - 1, config.video_frames_per_sample, dtype=int)
        else:
            frame_indices = list(range(total_frames))
            # Pad if necessary
            while len(frame_indices) < config.video_frames_per_sample:
                frame_indices.append(frame_indices[-1])
        
        frames = []
        for frame_idx in frame_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            if ret:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frames.append(frame)
            else:
                # Use last valid frame if read fails
                frames.append(frames[-1] if frames else np.zeros((480, 640, 3), dtype=np.uint8))
        
        cap.release()
        
        # Convert to tensor and apply transforms
        video_tensor = []
        for frame in frames:
            if self.augmentation and self.split == 'train' and random.random() < 0.5:
                frame = self.augmentation(Image.fromarray(frame))
                frame = np.array(frame)
            
            frame_tensor = self.video_transform(frame)
            video_tensor.append(frame_tensor)
        
        return torch.stack(video_tensor).permute(1, 0, 2, 3)  # (C, T, H, W)
    
    def _load_sensor_data(self, csv_path: str, sample_idx: int) -> Dict[str, torch.Tensor]:
        """Load and normalize sensor data with proper temporal alignment and fallbacks."""
        df = pd.read_csv(csv_path)
        mapping = self.column_mappings.get(sample_idx, {})
        
        def get_series(key, default_value=0.0):
            col = mapping.get(key) if mapping else None
            if col and col in df.columns:
                try:
                    series = pd.to_numeric(df[col], errors='coerce').fillna(method='ffill').fillna(method='bfill').fillna(0.0).values
                except Exception:
                    series = df[col].values
            else:
                # Try auto-detect again by alt names in case mapping missing
                alt_lookup = {
                    'speed': ['speed', 'gpsspeed', 'gps_speed', 'vehicle_speed', 'veh_speed', 'v_speed', 'spd', 'Speed', 'GpsSpeed'],
                    'turn': ['turn', 'steering', 'steering_angle', 'steer', 'steeringangle', 'yaw_rate', 'turn_rate', 'SteeringAngle'],
                    'bearing': ['bearing', 'heading', 'course', 'yaw', 'Heading'],
                    'altitude': ['altitude', 'alt', 'elevation', 'height', 'Alt', 'Elevation'],
                }
                found = None
                lower_map = {c.lower(): c for c in df.columns}
                for cand in alt_lookup[key]:
                    if cand.lower() in lower_map:
                        found = lower_map[cand.lower()]
                        break
                if found:
                    series = pd.to_numeric(df[found], errors='coerce').fillna(method='ffill').fillna(method='bfill').fillna(0.0).values
                else:
                    series = np.full(len(df), default_value, dtype=np.float32)
            return series
        
        # Extract using mapping/fallbacks
        speed = get_series('speed', 0.0)
        turn = get_series('turn', 0.0)
        bearing = get_series('bearing', 0.0)
        altitude = get_series('altitude', 0.0)
        
        # Normalize sensor data
        speed = np.clip(speed, 0, 50) / 50.0  # Normalize to [0, 1]
        turn = np.clip(turn, -45, 45) / 45.0  # Normalize to [-1, 1]
        bearing = bearing / 360.0  # Normalize to [0, 1]
        altitude = (altitude - altitude.mean()) / (altitude.std() + 1e-8)  # Standardize
        
        # Add noise for training augmentation
        if self.split == 'train' and config.use_augmentation and random.random() < 0.3:
            speed += np.random.normal(0, config.speed_noise_std / 50.0, speed.shape)
            turn += np.random.normal(0, config.turn_noise_std / 45.0, turn.shape)
            
            # Clip after adding noise
            speed = np.clip(speed, 0, 1)
            turn = np.clip(turn, -1, 1)
        
        return {
            'speed': torch.tensor(speed, dtype=torch.float32),
            'turn': torch.tensor(turn, dtype=torch.float32),
            'bearing': torch.tensor(bearing, dtype=torch.float32),
            'altitude': torch.tensor(altitude, dtype=torch.float32)
        }
    
    def _load_bev_map(self, csv_path: str) -> torch.Tensor:
        """Load BEV map with proper preprocessing"""
        csv_name = os.path.splitext(os.path.basename(csv_path))[0]
        img_map_path = os.path.join(self.img_map_dir, f"{csv_name}.png")
        
        if os.path.exists(img_map_path):
            bev_map = Image.open(img_map_path).convert('RGB')
            bev_tensor = self.bev_transform(bev_map)
        else:
            # Create dummy BEV map if not found
            bev_tensor = torch.zeros(3, config.bev_size, config.bev_size)
            
        return bev_tensor
    
    def __len__(self):
        return len(self.valid_samples)
    
    def __getitem__(self, idx):
        """Get a properly aligned sample"""
        sample_idx = self.valid_samples[idx]
        video_path = self.video_paths[sample_idx]
        csv_path = self.csv_paths[sample_idx]
        
        try:
            # Load video frames
            video = self._load_video_frames(video_path)
            
            # Load sensor data
            sensor_data = self._load_sensor_data(csv_path, sample_idx)
            
            # Load BEV map
            bev_map = self._load_bev_map(csv_path)
            
            # Create input sequences and targets with proper temporal alignment
            total_length = len(sensor_data['speed'])
            
            # Choose a random starting point that allows full sequence
            max_start = total_length - config.sensor_sequence_length - config.prediction_horizon
            start_idx = random.randint(0, max(0, max_start)) if self.split == 'train' else 0
            
            # Input sequence (past data)
            input_end = start_idx + config.sensor_sequence_length
            # Safe slicing with padding if short
            def slice_pad(t: torch.Tensor, s: int, e: int, pad_value: float = 0.0):
                chunk = t[s:min(e, len(t))]
                need = e - s - len(chunk)
                if need > 0:
                    if len(chunk) > 0:
                        last = chunk[-1]
                    else:
                        last = torch.tensor(pad_value, dtype=t.dtype)
                    pad = last.repeat(need)
                    chunk = torch.cat([chunk, pad], dim=0)
                return chunk
            
            seq_speed = slice_pad(sensor_data['speed'], start_idx, input_end, 0.0)
            seq_turn = slice_pad(sensor_data['turn'], start_idx, input_end, 0.0)
            seq_bear = slice_pad(sensor_data['bearing'], start_idx, input_end, 0.0)
            seq_alt = slice_pad(sensor_data['altitude'], start_idx, input_end, 0.0)
            sensor_sequence = torch.stack([seq_speed, seq_turn, seq_bear, seq_alt], dim=1)  # (sequence_length, 4)
            
            # Target sequence (future data to predict)
            target_start = input_end
            target_end = target_start + config.prediction_horizon
            target_speed = slice_pad(sensor_data['speed'], target_start, target_end, 0.0)
            target_turn = slice_pad(sensor_data['turn'], target_start, target_end, 0.0)
            
            return {
                'video': video,  # (C, T, H, W)
                'sensor_sequence': sensor_sequence,  # (sequence_length, 4)
                'bev_map': bev_map,  # (3, H, W)
                'target_speed': target_speed,  # (prediction_horizon,)
                'target_turn': target_turn,  # (prediction_horizon,)
                'sample_id': sample_idx  # For debugging
            }
            
        except Exception as e:
            print(f"Error loading sample {idx}: {e}")
            # Return a dummy sample to avoid crashing
            return {
                'video': torch.zeros(3, config.video_frames_per_sample, config.video_height, config.video_width),
                'sensor_sequence': torch.zeros(config.sensor_sequence_length, 4),
                'bev_map': torch.zeros(3, config.bev_size, config.bev_size),
                'target_speed': torch.zeros(config.prediction_horizon),
                'target_turn': torch.zeros(config.prediction_horizon),
                'sample_id': -1
            }

def create_data_loaders(video_paths, csv_paths, img_map_dir):
    """Create train, validation, and test data loaders with proper splits"""
    
    # Create paired files
    paired_files = list(zip(video_paths, csv_paths))
    random.shuffle(paired_files)  # Shuffle for random splits
    
    # Calculate split sizes
    total_samples = len(paired_files)
    if total_samples == 0:
        print("❌ No paired files provided to create_data_loaders.")
        # Create empty datasets to avoid crashes upstream
        empty = ImprovedSelfDrivingDataset([], [], img_map_dir, split='train')
        return (
            DataLoader(empty, batch_size=1),
            DataLoader(empty, batch_size=1),
            DataLoader(empty, batch_size=1),
            empty, empty, empty
        )

    # Ensure at least 1 sample in training when possible
    train_size = max(1, int(total_samples * config.train_split))
    remaining = total_samples - train_size
    if remaining < 0:
        remaining = 0
    if remaining > 0:
        val_size = int(remaining * (config.val_split / (config.val_split + config.test_split)))
    else:
        val_size = 0
    # Ensure sizes sum to total
    if train_size + val_size > total_samples:
        val_size = max(0, total_samples - train_size)
    
    # Split data
    train_pairs = paired_files[:train_size]
    val_pairs = paired_files[train_size:train_size + val_size]
    test_pairs = paired_files[train_size + val_size:]
    
    print(f"Data splits (requested): Train={train_size}, Val={val_size}, Test={total_samples - train_size - val_size}")
    print(f"Data splits (actual): Train={len(train_pairs)}, Val={len(val_pairs)}, Test={len(test_pairs)}")
    
    # Create datasets
    train_dataset = ImprovedSelfDrivingDataset(
        [p[0] for p in train_pairs], [p[1] for p in train_pairs], 
        img_map_dir, split='train'
    )
    
    val_dataset = ImprovedSelfDrivingDataset(
        [p[0] for p in val_pairs], [p[1] for p in val_pairs], 
        img_map_dir, split='val'
    )
    
    test_dataset = ImprovedSelfDrivingDataset(
        [p[0] for p in test_pairs], [p[1] for p in test_pairs], 
        img_map_dir, split='test'
    )
    
    # Create data loaders (disable shuffle if dataset empty to avoid RandomSampler errors)
    print(f"Dataset sizes (post-validation): train={len(train_dataset)}, val={len(val_dataset)}, test={len(test_dataset)}")
    train_shuffle = len(train_dataset) > 0
    val_shuffle = False
    test_shuffle = False
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=max(1, min(config.batch_size, len(train_dataset))) if len(train_dataset) > 0 else 1,
        shuffle=train_shuffle,
        num_workers=config.num_workers,
        pin_memory=config.pin_memory,
        drop_last=False
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.batch_size,
    shuffle=val_shuffle,
        num_workers=config.num_workers,
        pin_memory=config.pin_memory
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=1,  # For detailed analysis
    shuffle=test_shuffle,
        num_workers=0  # Single process for testing
    )
    
    return train_loader, val_loader, test_loader, train_dataset, val_dataset, test_dataset
