import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts, ReduceLROnPlateau
import numpy as np
from typing import Dict, List, Tuple
import time
import os
from collections import defaultdict
import matplotlib.pyplot as plt
from config import config

class ImprovedLoss(nn.Module):
    """Multi-component loss function for autonomous driving"""
    
    def __init__(self):
        super().__init__()
        self.mse = nn.MSELoss()
        self.smooth_l1 = nn.SmoothL1Loss()
        
    def forward(self, predictions, targets):
        """
        Args:
            predictions: (B, prediction_horizon, 2) - [speed, turn]
            targets: dict with 'speed' and 'turn' keys, each (B, prediction_horizon)
        """
        pred_speed = predictions[:, :, 0]  # (B, prediction_horizon)
        pred_turn = predictions[:, :, 1]   # (B, prediction_horizon)
        
        target_speed = targets['speed']
        target_turn = targets['turn']
        
        # Main prediction losses
        speed_loss = self.smooth_l1(pred_speed, target_speed)
        turn_loss = self.smooth_l1(pred_turn, target_turn)
        
        # Smoothness regularization (penalize abrupt changes)
        speed_diff = torch.diff(pred_speed, dim=1)
        turn_diff = torch.diff(pred_turn, dim=1)
        
        speed_smooth_loss = torch.mean(speed_diff ** 2)
        turn_smooth_loss = torch.mean(turn_diff ** 2)
        
        # Combined loss
        total_loss = (
            config.speed_loss_weight * speed_loss +
            config.turn_loss_weight * turn_loss +
            config.smoothness_loss_weight * (speed_smooth_loss + turn_smooth_loss)
        )
        
        return {
            'total_loss': total_loss,
            'speed_loss': speed_loss,
            'turn_loss': turn_loss,
            'smoothness_loss': speed_smooth_loss + turn_smooth_loss
        }

class MetricsCalculator:
    """Calculate comprehensive metrics for autonomous driving evaluation"""
    
    def __init__(self):
        self.reset()
    
    def reset(self):
        self.predictions = defaultdict(list)
        self.targets = defaultdict(list)
        self.losses = defaultdict(list)
    
    def update(self, predictions, targets, losses):
        """Update metrics with batch data (keeps normalized scale here)."""
        # Store predictions and targets for later analysis (normalized units)
        self.predictions['speed'].extend(predictions[:, :, 0].detach().cpu().numpy().flatten())
        self.predictions['turn'].extend(predictions[:, :, 1].detach().cpu().numpy().flatten())

        self.targets['speed'].extend(targets['speed'].detach().cpu().numpy().flatten())
        self.targets['turn'].extend(targets['turn'].detach().cpu().numpy().flatten())

        # Store losses
        for key, value in losses.items():
            self.losses[key].append(value.item() if hasattr(value, 'item') else value)
    
    def compute_metrics(self):
        """Compute comprehensive metrics"""
        metrics = {}

        # Convert to numpy arrays (normalized values)
        pred_speed = np.array(self.predictions['speed'])
        pred_turn = np.array(self.predictions['turn'])
        target_speed = np.array(self.targets['speed'])
        target_turn = np.array(self.targets['turn'])

        # Denormalize for meaningful metrics
        pred_speed_denorm = pred_speed * 50.0  # m/s
        target_speed_denorm = target_speed * 50.0
        pred_turn_denorm = pred_turn * 45.0    # degrees
        target_turn_denorm = target_turn * 45.0

        # Speed metrics
        speed_mae = np.mean(np.abs(pred_speed_denorm - target_speed_denorm))
        speed_rmse = np.sqrt(np.mean((pred_speed_denorm - target_speed_denorm) ** 2))
        speed_accuracy = np.mean(
            np.abs(pred_speed_denorm - target_speed_denorm) < config.speed_accuracy_threshold
        )

        # Turn metrics
        turn_mae = np.mean(np.abs(pred_turn_denorm - target_turn_denorm))
        turn_rmse = np.sqrt(np.mean((pred_turn_denorm - target_turn_denorm) ** 2))
        turn_accuracy = np.mean(
            np.abs(pred_turn_denorm - target_turn_denorm) < config.turn_accuracy_threshold
        )

        # Loss metrics
        avg_losses = {key: np.mean(values) for key, values in self.losses.items()}

        metrics.update({
            'speed_mae': speed_mae,
            'speed_rmse': speed_rmse,
            'speed_accuracy': speed_accuracy,  # tolerance-based
            'turn_mae': turn_mae,
            'turn_rmse': turn_rmse,
            'turn_accuracy': turn_accuracy,
            **avg_losses
        })

        return metrics

class EarlyStopping:
    """Early stopping with patience"""
    
    def __init__(self, patience=10, min_delta=1e-4):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = float('inf')
        
    def __call__(self, val_loss):
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            return False
        else:
            self.counter += 1
            return self.counter >= self.patience

def train_epoch(model, train_loader, optimizer, criterion, device, epoch):
    """Train for one epoch with proper logging"""
    model.train()
    metrics_calc = MetricsCalculator()
    
    total_batches = len(train_loader)
    start_time = time.time()
    
    # Use new torch.amp API to avoid deprecation warnings
    scaler = torch.amp.GradScaler('cuda', enabled=(config.use_mixed_precision and device.type == 'cuda'))
    accum_steps = max(1, getattr(config, 'grad_accum_steps', 1))

    for batch_idx, batch in enumerate(train_loader):
        # Move data to device
        video = batch['video'].to(device)
        sensor_seq = batch['sensor_sequence'].to(device)
        bev_map = batch['bev_map'].to(device)
        targets = {
            'speed': batch['target_speed'].to(device),
            'turn': batch['target_turn'].to(device)
        }
        
        # Forward pass
        if (batch_idx % accum_steps) == 0:
            optimizer.zero_grad()
        with torch.amp.autocast('cuda', enabled=(config.use_mixed_precision and device.type == 'cuda')):
            predictions = model(video, sensor_seq, bev_map)
        
        # Calculate loss
        losses = criterion(predictions, targets)
        total_loss = losses['total_loss']
        
        # Backward pass
        # Scale loss for accumulation
        total_loss = total_loss / accum_steps
        if scaler.is_enabled():
            scaler.scale(total_loss).backward()
        else:
            total_loss.backward()
        
        # Step optimizer on accumulation boundary
        if ((batch_idx + 1) % accum_steps) == 0:
            if scaler.is_enabled():
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
        
        # Update metrics
        metrics_calc.update(predictions, targets, losses)
        
        # Log progress
        if batch_idx % config.log_frequency == 0:
            batch_time = time.time() - start_time
            print(f'Epoch {epoch} [{batch_idx}/{total_batches}] '
                  f'Loss: {total_loss.item():.4f} '
                  f'Speed: {losses["speed_loss"].item():.4f} '
                  f'Turn: {losses["turn_loss"].item():.4f} '
                  f'Time: {batch_time:.2f}s')
            start_time = time.time()
    
    return metrics_calc.compute_metrics()

def validate_epoch(model, val_loader, criterion, device):
    """Validate for one epoch"""
    model.eval()
    metrics_calc = MetricsCalculator()
    
    with torch.no_grad():
        for batch in val_loader:
            # Move data to device
            video = batch['video'].to(device)
            sensor_seq = batch['sensor_sequence'].to(device)
            bev_map = batch['bev_map'].to(device)
            targets = {
                'speed': batch['target_speed'].to(device),
                'turn': batch['target_turn'].to(device)
            }
            
            # Forward pass
            predictions = model(video, sensor_seq, bev_map)
            
            # Calculate loss
            losses = criterion(predictions, targets)
            
            # Update metrics
            metrics_calc.update(predictions, targets, losses)
    
    return metrics_calc.compute_metrics()

def train_model(model, train_loader, val_loader, device, save_dir='checkpoints'):
    """Complete training loop with best practices"""
    
    # Create save directory
    os.makedirs(save_dir, exist_ok=True)
    
    # Loss function and optimizer
    criterion = ImprovedLoss()
    optimizer = optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay
    )
    
    # Learning rate scheduler
    scheduler = CosineAnnealingWarmRestarts(
        optimizer, 
        T_0=10,  # Initial restart period
        T_mult=2,  # Multiplication factor
        eta_min=1e-6
    )
    
    # Early stopping
    early_stopping = EarlyStopping(patience=config.early_stopping_patience)
    
    # Training history
    history = {
        'train_loss': [], 'val_loss': [],
        'train_speed_acc': [], 'val_speed_acc': [],
        'train_turn_acc': [], 'val_turn_acc': [],
        'learning_rates': []
    }
    
    best_val_loss = float('inf')
    
    print(f"Starting training for {config.epochs} epochs...")
    print(f"Model has {sum(p.numel() for p in model.parameters() if p.requires_grad):,} trainable parameters")
    
    # Optional warmup: freeze heavy encoders for first N epochs
    if getattr(config, 'warmup_freeze_epochs', 0) > 0:
        print(f"Freezing video and BEV encoders for {config.warmup_freeze_epochs} warmup epochs")
        for p in model.video_encoder.parameters():
            p.requires_grad = False
        for p in model.bev_encoder.parameters():
            p.requires_grad = False
        # Rebuild optimizer with new params
        optimizer = optim.AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=config.learning_rate,
            weight_decay=config.weight_decay
        )
    
    for epoch in range(config.epochs):
        epoch_start_time = time.time()
        
        # Unfreeze after warmup
        if getattr(config, 'warmup_freeze_epochs', 0) > 0 and epoch == config.warmup_freeze_epochs:
            print("Unfreezing video and BEV encoders")
            for p in model.video_encoder.parameters():
                p.requires_grad = True
            for p in model.bev_encoder.parameters():
                p.requires_grad = True
            optimizer = optim.AdamW(model.parameters(), lr=config.learning_rate * 0.5, weight_decay=config.weight_decay)
        
        # Training phase
        train_metrics = train_epoch(model, train_loader, optimizer, criterion, device, epoch + 1)
        
        # Validation phase
        if (epoch + 1) % config.validation_frequency == 0:
            val_metrics = validate_epoch(model, val_loader, criterion, device)
            
            # Update history
            history['train_loss'].append(train_metrics['total_loss'])
            history['val_loss'].append(val_metrics['total_loss'])
            history['train_speed_acc'].append(train_metrics['speed_accuracy'])
            history['val_speed_acc'].append(val_metrics['speed_accuracy'])
            history['train_turn_acc'].append(train_metrics['turn_accuracy'])
            history['val_turn_acc'].append(val_metrics['turn_accuracy'])
            history['learning_rates'].append(optimizer.param_groups[0]['lr'])
            
            # Print epoch summary
            epoch_time = time.time() - epoch_start_time
            print(f'\n=== Epoch {epoch + 1}/{config.epochs} Summary ===')
            print(f'Time: {epoch_time:.2f}s')
            print(f'Train Loss: {train_metrics["total_loss"]:.4f} | Val Loss: {val_metrics["total_loss"]:.4f}')
            print(f'Train Speed Acc: {train_metrics["speed_accuracy"]:.3f} | Val Speed Acc: {val_metrics["speed_accuracy"]:.3f}')
            print(f'Train Turn Acc: {train_metrics["turn_accuracy"]:.3f} | Val Turn Acc: {val_metrics["turn_accuracy"]:.3f}')
            print(f'Speed MAE: {val_metrics["speed_mae"]:.2f} m/s | Turn MAE: {val_metrics["turn_mae"]:.2f}°')
            print(f'Learning Rate: {optimizer.param_groups[0]["lr"]:.6f}')
            
            # Save best model
            if val_metrics['total_loss'] < best_val_loss:
                best_val_loss = val_metrics['total_loss']
                torch.save({
                    'epoch': epoch + 1,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'val_loss': best_val_loss,
                    'train_metrics': train_metrics,
                    'val_metrics': val_metrics,
                    'config': config
                }, os.path.join(save_dir, 'best_model.pth'))
                print('✅ Saved new best model!')
            
            # Early stopping check
            if early_stopping(val_metrics['total_loss']):
                print(f'Early stopping triggered after {epoch + 1} epochs')
                break
        
        # Update learning rate
        scheduler.step()
        
        # Save checkpoint periodically
        if (epoch + 1) % config.save_model_frequency == 0:
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'history': history
            }, os.path.join(save_dir, f'checkpoint_epoch_{epoch + 1}.pth'))
    
    print("Training completed!")
    return history

def test_model(model, test_loader, device, checkpoint_path=None):
    """Test the model with comprehensive evaluation"""
    
    if checkpoint_path and os.path.exists(checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"Loaded model from {checkpoint_path}")
    
    model.eval()
    criterion = ImprovedLoss()
    metrics_calc = MetricsCalculator()
    
    detailed_results = []
    per_sample_mae = []  # track per-sample MAE in real units
    
    print("Testing model...")
    with torch.no_grad():
        for batch_idx, batch in enumerate(test_loader):
            # Move data to device
            video = batch['video'].to(device)
            sensor_seq = batch['sensor_sequence'].to(device)
            bev_map = batch['bev_map'].to(device)
            targets = {
                'speed': batch['target_speed'].to(device),
                'turn': batch['target_turn'].to(device)
            }
            
            # Forward pass
            predictions = model(video, sensor_seq, bev_map)
            
            # Calculate loss
            losses = criterion(predictions, targets)
            
            # Update metrics
            metrics_calc.update(predictions, targets, losses)
            
            # Store detailed results for analysis (keep normalized for downstream plots)
            sid = int(batch['sample_id'].item())
            preds_np = predictions.cpu().numpy()
            t_speed_np = targets['speed'].cpu().numpy()
            t_turn_np = targets['turn'].cpu().numpy()

            detailed_results.append({
                'sample_id': sid,
                'predictions': preds_np,
                'targets': {
                    'speed': t_speed_np,
                    'turn': t_turn_np
                }
            })

            # Compute per-sample MAE on denormalized scale (averaged over horizon)
            ps = np.mean(np.abs(preds_np[0, :, 0] * 50.0 - t_speed_np[0] * 50.0))
            pt = np.mean(np.abs(preds_np[0, :, 1] * 45.0 - t_turn_np[0] * 45.0))
            per_sample_mae.append({'sample_id': sid, 'speed_mae': ps, 'turn_mae': pt})
    
    # Calculate final metrics
    final_metrics = metrics_calc.compute_metrics()
    
    print("\n=== Test Results ===")
    print(f"Speed MAE: {final_metrics['speed_mae']:.2f} m/s")
    print(f"Speed RMSE: {final_metrics['speed_rmse']:.2f} m/s")
    print(f"Speed Accuracy (|err|<{config.speed_accuracy_threshold} m/s): {final_metrics['speed_accuracy']:.3f}")
    print(f"Turn MAE: {final_metrics['turn_mae']:.2f}°")
    print(f"Turn RMSE: {final_metrics['turn_rmse']:.2f}°")
    print(f"Turn Accuracy (|err|<{config.turn_accuracy_threshold}°): {final_metrics['turn_accuracy']:.3f}")

    # Print per-sample MAE and compare to global averages
    if per_sample_mae:
        print("\nPer-sample MAE (denormalized):")
        global_s_mae = final_metrics['speed_mae']
        global_t_mae = final_metrics['turn_mae']
        # Show top 10 worst cases
        worst = sorted(per_sample_mae, key=lambda x: (x['speed_mae'] + x['turn_mae']), reverse=True)[:10]
        for r in worst:
            print(f"  sample {r['sample_id']}: speed_mae={r['speed_mae']:.2f} m/s (avg {global_s_mae:.2f}), "
                  f"turn_mae={r['turn_mae']:.2f}° (avg {global_t_mae:.2f})")
    
    return final_metrics, detailed_results
