import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
import math
from typing import Tuple, Optional
from config import config

class PositionalEncoding(nn.Module):
    """Positional encoding for transformer-like attention"""
    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * 
                           (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return x + self.pe[:x.size(0), :]

class VideoEncoder(nn.Module):
    """Enhanced video encoder with temporal attention"""
    def __init__(self):
        super().__init__()
        # Use EfficientNet as backbone (better than MC3-18)
        self.backbone = models.efficientnet_b2(pretrained=True)
        self.backbone.classifier = nn.Identity()
        
        # Temporal processing
        self.temporal_conv = nn.Conv1d(1408, config.video_feature_dim, kernel_size=3, padding=1)
        self.temporal_attention = nn.MultiheadAttention(
            config.video_feature_dim, 
            num_heads=config.attention_heads,
            dropout=config.dropout_rate,
            batch_first=True
        )
        self.temporal_norm = nn.LayerNorm(config.video_feature_dim)
        
    def forward(self, x):
        # x: (B, C, T, H, W)
        B, C, T, H, W = x.shape
        
        # Reorder to (B, T, C, H, W) to slice contiguous time chunks per batch
        x = x.permute(0, 2, 1, 3, 4)  # (B, T, C, H, W)

        # Extract frame features in chunks to reduce peak memory
        frame_features = []
        chunk = 2  # process 2 time steps at a time
        for start in range(0, T, chunk):
            end = min(T, start + chunk)
            xt = x[:, start:end]  # (B, t, C, H, W)
            bt = end - start
            xt = xt.reshape(B * bt, C, H, W)  # (B*t, C, H, W)
            ft = self.backbone(xt)  # (B*t, 1408)
            ft = ft.view(B, bt, -1)  # (B, t, 1408)
            frame_features.append(ft)
        frame_features = torch.cat(frame_features, dim=1)  # (B, T, 1408)
        
        # Temporal processing
        x = frame_features.permute(0, 2, 1)  # (B, 1408, T)
        x = self.temporal_conv(x)  # (B, 512, T)
        x = x.permute(0, 2, 1)  # (B, T, 512)
        
        # Temporal attention
        x_att, _ = self.temporal_attention(x, x, x)
        x = self.temporal_norm(x + x_att)
        
        # Global temporal pooling
        x = torch.mean(x, dim=1)  # (B, 512)
        
        return x

class SensorEncoder(nn.Module):
    """Enhanced sensor encoder with bidirectional LSTM and attention"""
    def __init__(self):
        super().__init__()
        self.input_projection = nn.Linear(config.sensor_features, config.sensor_hidden_dim)
        
        self.lstm = nn.LSTM(
            input_size=config.sensor_hidden_dim,
            hidden_size=config.sensor_hidden_dim,
            num_layers=config.sensor_num_layers,
            batch_first=True,
            dropout=config.dropout_rate if config.sensor_num_layers > 1 else 0,
            bidirectional=True
        )
        
        # Attention mechanism
        self.attention = nn.MultiheadAttention(
            config.sensor_hidden_dim * 2,  # Bidirectional
            num_heads=config.attention_heads,
            dropout=config.dropout_rate,
            batch_first=True
        )
        
        self.output_projection = nn.Linear(config.sensor_hidden_dim * 2, config.sensor_hidden_dim)
        self.norm = nn.LayerNorm(config.sensor_hidden_dim)
        
    def forward(self, x):
        # x: (B, T, 4)
        x = self.input_projection(x)  # (B, T, hidden_dim)
        
        # LSTM processing
        lstm_out, _ = self.lstm(x)  # (B, T, hidden_dim * 2)
        
        # Self-attention
        att_out, _ = self.attention(lstm_out, lstm_out, lstm_out)
        x = self.norm(self.output_projection(att_out))
        
        # Global temporal pooling with attention weights
        attention_weights = torch.softmax(torch.mean(x, dim=-1), dim=1)  # (B, T)
        x = torch.sum(x * attention_weights.unsqueeze(-1), dim=1)  # (B, hidden_dim)
        
        return x

class BEVEncoder(nn.Module):
    """Enhanced BEV encoder with attention to road features"""
    def __init__(self):
        super().__init__()
        # Use ResNet50 backbone
        resnet = models.resnet50(pretrained=True)
        self.backbone = nn.Sequential(*list(resnet.children())[:-2])  # Remove avgpool and fc
        
        # Spatial attention
        self.spatial_attention = nn.Sequential(
            nn.Conv2d(2048, 512, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 1, kernel_size=1),
            nn.Sigmoid()
        )
        
        # Feature compression
        self.feature_compressor = nn.Sequential(
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
            nn.Linear(2048 * 16, config.bev_feature_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(config.dropout_rate)
        )
        
    def forward(self, x):
        # x: (B, 3, H, W)
        features = self.backbone(x)  # (B, 2048, H/32, W/32)
        
        # Apply spatial attention
        attention = self.spatial_attention(features)
        attended_features = features * attention
        
        # Compress features
        x = self.feature_compressor(attended_features)  # (B, 256)
        
        return x

class CrossModalFusion(nn.Module):
    """Cross-modal fusion with transformer-like attention"""
    def __init__(self):
        super().__init__()
        total_dim = config.video_feature_dim + config.sensor_hidden_dim + config.bev_feature_dim
        
        # Modal projections to same dimension
        self.video_proj = nn.Linear(config.video_feature_dim, config.fusion_hidden_dim)
        self.sensor_proj = nn.Linear(config.sensor_hidden_dim, config.fusion_hidden_dim)
        self.bev_proj = nn.Linear(config.bev_feature_dim, config.fusion_hidden_dim)
        
        # Cross-attention between modalities
        self.cross_attention = nn.MultiheadAttention(
            config.fusion_hidden_dim,
            num_heads=config.attention_heads,
            dropout=config.dropout_rate,
            batch_first=True
        )
        
        # Final fusion layers
        self.fusion_layers = nn.Sequential(
            nn.Linear(config.fusion_hidden_dim * 3, config.fusion_hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(config.dropout_rate),
            nn.Linear(config.fusion_hidden_dim, config.fusion_hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(config.dropout_rate)
        )
        
    def forward(self, video_features, sensor_features, bev_features):
        # Project all modalities to same dimension
        video_proj = self.video_proj(video_features).unsqueeze(1)  # (B, 1, dim)
        sensor_proj = self.sensor_proj(sensor_features).unsqueeze(1)  # (B, 1, dim)
        bev_proj = self.bev_proj(bev_features).unsqueeze(1)  # (B, 1, dim)
        
        # Stack modalities for attention
        modalities = torch.cat([video_proj, sensor_proj, bev_proj], dim=1)  # (B, 3, dim)
        
        # Cross-modal attention
        attended, _ = self.cross_attention(modalities, modalities, modalities)
        
        # Flatten and fuse
        fused = attended.flatten(1)  # (B, 3 * dim)
        output = self.fusion_layers(fused)  # (B, fusion_hidden_dim)
        
        return output

class PredictionHead(nn.Module):
    """Prediction head with separate decoders for speed and turn"""
    def __init__(self):
        super().__init__()
        
        # Shared layers
        self.shared_layers = nn.Sequential(
            nn.Linear(config.fusion_hidden_dim, config.fusion_hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(config.dropout_rate)
        )
        
        # Speed prediction branch
        self.speed_head = nn.Sequential(
            nn.Linear(config.fusion_hidden_dim, config.fusion_hidden_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(config.dropout_rate),
            nn.Linear(config.fusion_hidden_dim // 2, config.prediction_horizon),
            # Output normalized speed in [0,1] to match dataset normalization
            nn.Sigmoid()
        )
        
        # Turn prediction branch
        self.turn_head = nn.Sequential(
            nn.Linear(config.fusion_hidden_dim, config.fusion_hidden_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(config.dropout_rate),
            nn.Linear(config.fusion_hidden_dim // 2, config.prediction_horizon),
            nn.Tanh()  # Turn is bounded
        )
        
    def forward(self, x):
        shared = self.shared_layers(x)
        
        # NOTE: Keep outputs in normalized scale to align with targets used in loss
        #   - speed_pred in [0,1] (where 1.0 => 50 m/s when denormalized)
        #   - turn_pred in [-1,1] (where 1.0 => +45 degrees when denormalized)
        speed_pred = self.speed_head(shared)  # (B, prediction_horizon), normalized [0,1]
        turn_pred = self.turn_head(shared)    # (B, prediction_horizon), normalized [-1,1]
        
        return torch.stack([speed_pred, turn_pred], dim=-1)  # (B, prediction_horizon, 2)

class ImprovedAutoDriveModel(nn.Module):
    """Complete improved autonomous driving model with best practices"""
    def __init__(self):
        super().__init__()
        
        # Encoders for each modality
        self.video_encoder = VideoEncoder()
        self.sensor_encoder = SensorEncoder()
        self.bev_encoder = BEVEncoder()
        
        # Cross-modal fusion
        self.fusion = CrossModalFusion()
        
        # Prediction head
        self.prediction_head = PredictionHead()
        
        # Initialize weights
        self._initialize_weights()
        
    def _initialize_weights(self):
        """Proper weight initialization"""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(module, nn.LSTM):
                for name, param in module.named_parameters():
                    if 'weight_ih' in name:
                        nn.init.xavier_uniform_(param)
                    elif 'weight_hh' in name:
                        nn.init.orthogonal_(param)
                    elif 'bias' in name:
                        nn.init.constant_(param, 0)
    
    def forward(self, video, sensor_seq, bev_map):
        """
        Args:
            video: (B, C, T, H, W) - Video sequence
            sensor_seq: (B, T, 4) - Sensor sequence
            bev_map: (B, 3, H, W) - BEV map
        Returns:
            predictions: (B, prediction_horizon, 2) - Speed and turn predictions
        """
        # Encode each modality
        video_features = self.video_encoder(video)  # (B, video_feature_dim)
        sensor_features = self.sensor_encoder(sensor_seq)  # (B, sensor_hidden_dim)
        bev_features = self.bev_encoder(bev_map)  # (B, bev_feature_dim)
        
        # Cross-modal fusion
        fused_features = self.fusion(video_features, sensor_features, bev_features)
        
        # Make predictions
        predictions = self.prediction_head(fused_features)
        
        return predictions

def count_parameters(model):
    """Count trainable parameters"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

# Test model creation
if __name__ == "__main__":
    model = ImprovedAutoDriveModel()
    print(f"Model created with {count_parameters(model):,} trainable parameters")
    
    # Test forward pass
    batch_size = 2
    video = torch.randn(batch_size, 3, config.video_frames_per_sample, config.video_height, config.video_width)
    sensor = torch.randn(batch_size, config.sensor_sequence_length, config.sensor_features)
    bev = torch.randn(batch_size, 3, config.bev_size, config.bev_size)
    
    with torch.no_grad():
        output = model(video, sensor, bev)
        print(f"Output shape: {output.shape}")  # Should be (2, 5, 2)
