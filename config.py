# === Configuration File ===
import os
from dataclasses import dataclass
from typing import Tuple, List

@dataclass
class Config:
    """Centralized configuration for the autonomous driving model"""
    
    # === Data Paths ===
    video_dir: str = "/media/iiit/9455ace9-969f-46a3-baa4-9ed2a00d8ebd/Project/Data/ddpai/front_C"
    csv_dir: str = "/media/iiit/9455ace9-969f-46a3-baa4-9ed2a00d8ebd/Project/ProcessedData/sensors"
    img_map_dir: str = "saved_image_maps"
    
    # === Model Architecture ===
    # Video processing
    video_frames_per_sample: int = 8  # Fewer frames to reduce memory
    video_height: int = 160  # Lower resolution to reduce memory/compute
    video_width: int = 160
    video_feature_dim: int = 512
    
    # Sensor processing
    sensor_sequence_length: int = 7  # Input sequence length (reduced to fit short CSVs)
    sensor_features: int = 4  # speed, turn, bearing, altitude
    sensor_hidden_dim: int = 128
    sensor_num_layers: int = 2
    
    # BEV processing
    bev_size: int = 160  # Match video height/width scale for efficiency
    bev_feature_dim: int = 256
    
    # Fusion
    fusion_hidden_dim: int = 512
    attention_heads: int = 8
    dropout_rate: float = 0.1
    
    # Output
    prediction_horizon: int = 3  # Predict next 3 timesteps (reduced to fit short CSVs)
    output_features: int = 2  # speed, turn
    
    # === Training Hyperparameters ===
    batch_size: int = 2  # Lower to prevent OOM on 16GB GPUs
    learning_rate: float = 1e-4  # More conservative
    weight_decay: float = 1e-5
    epochs: int = 20
    warmup_epochs: int = 3
    warmup_freeze_epochs: int = 3  # Freeze encoders for first N epochs
    
    # Loss weights
    speed_loss_weight: float = 1.0
    turn_loss_weight: float = 1.0
    smoothness_loss_weight: float = 0.1
    
    # === Data Processing ===
    train_split: float = 0.7
    val_split: float = 0.2
    test_split: float = 0.1
    
    # Data augmentation
    use_augmentation: bool = True
    speed_noise_std: float = 0.5
    turn_noise_std: float = 2.0
    
    # === Validation & Testing ===
    save_best_model: bool = True
    early_stopping_patience: int = 5
    validation_frequency: int = 1  # Validate every epoch
    
    # Metrics thresholds
    speed_accuracy_threshold: float = 2.0  # m/s
    turn_accuracy_threshold: float = 5.0   # degrees
    
    # === Hardware ===
    device: str = "cuda"
    num_workers: int = 2
    pin_memory: bool = True
    
    # === Logging ===
    log_frequency: int = 5  # More frequent logging for small batches
    save_model_frequency: int = 5  # Save every 5 epochs
    
    # === Optimizations ===
    grad_accum_steps: int = 1  # Set >1 to simulate larger batch if needed
    use_mixed_precision: bool = True  # Enable AMP to reduce memory
    plot_predictions: bool = True
    
    def __post_init__(self):
        """Validate configuration"""
        # Use tolerance for floating point comparison
        split_sum = self.train_split + self.val_split + self.test_split
        assert abs(split_sum - 1.0) < 1e-6, f"Train/val/test splits must sum to 1.0, got {split_sum}"
        assert self.sensor_sequence_length > self.prediction_horizon
        os.makedirs(self.img_map_dir, exist_ok=True)

# Global config instance
config = Config()
