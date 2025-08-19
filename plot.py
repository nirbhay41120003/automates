import torch
import numpy as np
import matplotlib
# Use headless backend to avoid Qt/xcb issues on servers/CLI
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
import os
import seaborn as sns
from typing import Dict, List
from config import config

plt.style.use('default')
sns.set_palette("husl")

class ImprovedVisualizer:
    """Enhanced visualization system for autonomous driving model"""
    
    def __init__(self, save_dir='plots'):
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)
        
    def plot_training_history(self, history: Dict[str, List], save=True, show=False):
        """Plot comprehensive training history"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        epochs = range(1, len(history['train_loss']) + 1)
        
        # Loss plot
        axes[0, 0].plot(epochs, history['train_loss'], label='Train Loss', linewidth=2)
        axes[0, 0].plot(epochs, history['val_loss'], label='Val Loss', linewidth=2)
        axes[0, 0].set_title('Training & Validation Loss', fontsize=14, fontweight='bold')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Speed accuracy
        axes[0, 1].plot(epochs, history['train_speed_acc'], label='Train Speed Acc', linewidth=2)
        axes[0, 1].plot(epochs, history['val_speed_acc'], label='Val Speed Acc', linewidth=2)
        axes[0, 1].set_title('Speed Prediction Accuracy', fontsize=14, fontweight='bold')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Accuracy')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        axes[0, 1].set_ylim(0, 1)
        
        # Turn accuracy
        axes[1, 0].plot(epochs, history['train_turn_acc'], label='Train Turn Acc', linewidth=2)
        axes[1, 0].plot(epochs, history['val_turn_acc'], label='Val Turn Acc', linewidth=2)
        axes[1, 0].set_title('Turn Prediction Accuracy', fontsize=14, fontweight='bold')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Accuracy')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        axes[1, 0].set_ylim(0, 1)
        
        # Learning rate
        axes[1, 1].plot(epochs, history['learning_rates'], linewidth=2, color='orange')
        axes[1, 1].set_title('Learning Rate Schedule', fontsize=14, fontweight='bold')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('Learning Rate')
        axes[1, 1].grid(True, alpha=0.3)
        axes[1, 1].set_yscale('log')
        
        plt.tight_layout()
        
        if save:
            plt.savefig(os.path.join(self.save_dir, 'training_history.png'), dpi=300, bbox_inches='tight')
        if show:
            plt.show()
        else:
            plt.close(fig)
        
    def plot_predictions_comparison(self, model, test_dataset, device, num_samples=10, save=True, show=False, global_metrics: Dict[str, float]=None):
        """Plot detailed prediction comparisons"""
        model.eval()
        
        # Select samples with varying difficulty
        indices = np.random.choice(len(test_dataset), min(num_samples, len(test_dataset)), replace=False)
        
        for i, idx in enumerate(indices):
            sample = test_dataset[idx]
            
            # Prepare input data
            video = sample['video'].unsqueeze(0).to(device)
            sensor_seq = sample['sensor_sequence'].unsqueeze(0).to(device)
            bev_map = sample['bev_map'].unsqueeze(0).to(device)
            
            target_speed = sample['target_speed'].cpu().numpy() * 50.0  # Denormalize
            target_turn = sample['target_turn'].cpu().numpy() * 45.0   # Denormalize
            
            # Get prediction
            with torch.no_grad():
                pred = model(video, sensor_seq, bev_map)
                pred_speed = pred[0, :, 0].cpu().numpy() * 50.0  # Denormalize
                pred_turn = pred[0, :, 1].cpu().numpy() * 45.0   # Denormalize
            
            # Create figure
            fig, axes = plt.subplots(1, 3, figsize=(18, 5))
            
            # Input sequence visualization
            input_speed = sample['sensor_sequence'][:, 0].numpy() * 50.0
            input_turn = sample['sensor_sequence'][:, 1].numpy() * 45.0
            
            time_input = np.arange(len(input_speed))
            time_pred = np.arange(len(input_speed), len(input_speed) + config.prediction_horizon)
            
            # Speed plot
            axes[0].plot(time_input, input_speed, 'b-', linewidth=2, label='Input History')
            axes[0].plot(time_pred, target_speed, 'g-', linewidth=2, label='Ground Truth')
            axes[0].plot(time_pred, pred_speed, 'r--', linewidth=2, label='Prediction')
            axes[0].set_title(f'Speed Prediction - Sample {idx}', fontsize=12, fontweight='bold')
            axes[0].set_xlabel('Time Steps')
            axes[0].set_ylabel('Speed (m/s)')
            axes[0].legend()
            axes[0].grid(True, alpha=0.3)
            axes[0].axvline(x=len(input_speed)-0.5, color='black', linestyle=':', alpha=0.7)
            
            # Turn plot
            axes[1].plot(time_input, input_turn, 'b-', linewidth=2, label='Input History')
            axes[1].plot(time_pred, target_turn, 'g-', linewidth=2, label='Ground Truth')
            axes[1].plot(time_pred, pred_turn, 'r--', linewidth=2, label='Prediction')
            axes[1].set_title(f'Turn Prediction - Sample {idx}', fontsize=12, fontweight='bold')
            axes[1].set_xlabel('Time Steps')
            axes[1].set_ylabel('Turn (degrees)')
            axes[1].legend()
            axes[1].grid(True, alpha=0.3)
            axes[1].axvline(x=len(input_turn)-0.5, color='black', linestyle=':', alpha=0.7)

            # Print per-sample MAE on the same scale as the plot for quick inspection
            sp_mae = float(np.mean(np.abs(pred_speed - target_speed)))
            tr_mae = float(np.mean(np.abs(pred_turn - target_turn)))
            if global_metrics is not None:
                print(f"Sample {idx}: speed MAE={sp_mae:.2f} m/s (global {global_metrics.get('speed_mae', float('nan')):.2f}), "
                      f"turn MAE={tr_mae:.2f}° (global {global_metrics.get('turn_mae', float('nan')):.2f})")
            else:
                print(f"Sample {idx}: speed MAE={sp_mae:.2f} m/s, turn MAE={tr_mae:.2f}°")
            
            # BEV Map
            bev_img = sample['bev_map'].cpu().numpy()
            # Denormalize for display
            mean = np.array([0.485, 0.456, 0.406]).reshape(3, 1, 1)
            std = np.array([0.229, 0.224, 0.225]).reshape(3, 1, 1)
            bev_img = bev_img * std + mean
            bev_img = np.clip(bev_img, 0, 1)
            bev_img = np.transpose(bev_img, (1, 2, 0))
            
            axes[2].imshow(bev_img)
            axes[2].set_title(f'BEV Map - Sample {idx}', fontsize=12, fontweight='bold')
            axes[2].axis('off')
            
            plt.tight_layout()
            
            if save:
                plt.savefig(os.path.join(self.save_dir, f'prediction_sample_{idx}.png'), 
                           dpi=300, bbox_inches='tight')
            if show:
                plt.show()
            else:
                plt.close(fig)
            
            if i >= 4:  # Limit to first 5 samples for display
                break
    
    def plot_error_analysis(self, detailed_results, save=True, show=False):
        """Plot comprehensive error analysis"""
        # Extract predictions and targets
        all_speed_errors = []
        all_turn_errors = []
        all_speed_targets = []
        all_turn_targets = []
        
        for result in detailed_results:
            pred = result['predictions'][0]  # First sample in batch
            target_speed = result['targets']['speed'][0] * 50.0  # Denormalize
            target_turn = result['targets']['turn'][0] * 45.0
            pred_speed = pred[:, 0] * 50.0
            pred_turn = pred[:, 1] * 45.0
            
            speed_errors = np.abs(pred_speed - target_speed)
            turn_errors = np.abs(pred_turn - target_turn)
            
            all_speed_errors.extend(speed_errors)
            all_turn_errors.extend(turn_errors)
            all_speed_targets.extend(target_speed)
            all_turn_targets.extend(target_turn)
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Speed error distribution
        axes[0, 0].hist(all_speed_errors, bins=50, alpha=0.7, color='blue')
        axes[0, 0].axvline(np.mean(all_speed_errors), color='red', linestyle='--', 
                          label=f'Mean: {np.mean(all_speed_errors):.2f} m/s')
        axes[0, 0].set_title('Speed Error Distribution', fontsize=14, fontweight='bold')
        axes[0, 0].set_xlabel('Absolute Error (m/s)')
        axes[0, 0].set_ylabel('Frequency')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Turn error distribution
        axes[0, 1].hist(all_turn_errors, bins=50, alpha=0.7, color='green')
        axes[0, 1].axvline(np.mean(all_turn_errors), color='red', linestyle='--',
                          label=f'Mean: {np.mean(all_turn_errors):.2f}°')
        axes[0, 1].set_title('Turn Error Distribution', fontsize=14, fontweight='bold')
        axes[0, 1].set_xlabel('Absolute Error (degrees)')
        axes[0, 1].set_ylabel('Frequency')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # Speed vs error scatter
        axes[1, 0].scatter(all_speed_targets, all_speed_errors, alpha=0.5, s=20)
        axes[1, 0].set_title('Speed Error vs Target Speed', fontsize=14, fontweight='bold')
        axes[1, 0].set_xlabel('Target Speed (m/s)')
        axes[1, 0].set_ylabel('Absolute Error (m/s)')
        axes[1, 0].grid(True, alpha=0.3)
        
        # Turn vs error scatter
        axes[1, 1].scatter(all_turn_targets, all_turn_errors, alpha=0.5, s=20, color='orange')
        axes[1, 1].set_title('Turn Error vs Target Turn', fontsize=14, fontweight='bold')
        axes[1, 1].set_xlabel('Target Turn (degrees)')
        axes[1, 1].set_ylabel('Absolute Error (degrees)')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save:
            plt.savefig(os.path.join(self.save_dir, 'error_analysis.png'), 
                       dpi=300, bbox_inches='tight')
        if show:
            plt.show()
        else:
            plt.close(fig)
        
    def plot_metrics_comparison(self, final_metrics, save=True, show=False):
        """Plot final test metrics"""
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        
        # Speed metrics
        speed_metrics = ['speed_mae', 'speed_rmse']
        speed_values = [final_metrics[m] for m in speed_metrics]
        speed_labels = ['MAE', 'RMSE']
        
        axes[0].bar(speed_labels, speed_values, color=['skyblue', 'lightcoral'])
        axes[0].set_title('Speed Prediction Metrics', fontsize=14, fontweight='bold')
        axes[0].set_ylabel('Error (m/s)')
        axes[0].grid(True, alpha=0.3, axis='y')
        
        # Add accuracy text
        axes[0].text(0.5, 0.95, f"Accuracy: {final_metrics['speed_accuracy']:.1%}", 
                    transform=axes[0].transAxes, ha='center', va='top',
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        # Turn metrics
        turn_metrics = ['turn_mae', 'turn_rmse']
        turn_values = [final_metrics[m] for m in turn_metrics]
        turn_labels = ['MAE', 'RMSE']
        
        axes[1].bar(turn_labels, turn_values, color=['lightgreen', 'lightsalmon'])
        axes[1].set_title('Turn Prediction Metrics', fontsize=14, fontweight='bold')
        axes[1].set_ylabel('Error (degrees)')
        axes[1].grid(True, alpha=0.3, axis='y')
        
        # Add accuracy text
        axes[1].text(0.5, 0.95, f"Accuracy: {final_metrics['turn_accuracy']:.1%}", 
                    transform=axes[1].transAxes, ha='center', va='top',
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        plt.tight_layout()
        
        if save:
            plt.savefig(os.path.join(self.save_dir, 'final_metrics.png'), 
                       dpi=300, bbox_inches='tight')
        if show:
            plt.show()
        else:
            plt.close(fig)

# Legacy function compatibility
def plot_predictions(model, test_dataset, device, num_samples=50):
    """Legacy compatibility function"""
    visualizer = ImprovedVisualizer()
    visualizer.plot_predictions_comparison(model, test_dataset, device, num_samples)

def plot_test_bev_maps(test_dataset, num_samples=5):
    """Legacy compatibility function"""
    indices = np.random.choice(len(test_dataset), min(num_samples, len(test_dataset)), replace=False)
    
    for idx in indices:
        sample = test_dataset[idx]
        bev_map = sample['bev_map'].cpu().numpy()
        
        # Denormalize for display
        mean = np.array([0.485, 0.456, 0.406]).reshape(3, 1, 1)
        std = np.array([0.229, 0.224, 0.225]).reshape(3, 1, 1)
        bev_map = bev_map * std + mean
        bev_map = np.clip(bev_map, 0, 1)
        bev_map = np.transpose(bev_map, (1, 2, 0))
        
        plt.figure(figsize=(8, 8))
        plt.imshow(bev_map)
        plt.title(f"Test Sample {idx + 1} - BEV Image Map", fontsize=14, fontweight='bold')
        plt.axis("off")
        plt.show()

def plot_epoch_losses(history):
    """Legacy compatibility function"""
    visualizer = ImprovedVisualizer()
    visualizer.plot_training_history(history)

def plot_loss_by_bins(values, losses, value_type="speed"):
    """Enhanced loss by bins visualization"""
    values = np.array(values)
    losses = np.array(losses)

    # Define bins based on value type
    if value_type == "speed":
        bins = np.array([0, 5, 10, 15, 20, 25, 30])
        color = "orange"
        unit = "m/s"
    else:  # turn
        bins = np.array([-45, -20, -10, -5, 0, 5, 10, 20, 45])
        color = "purple"
        unit = "degrees"

    bin_indices = np.digitize(values, bins)
    bin_avg_losses = []
    bin_labels = []
    bin_counts = []

    for i in range(1, len(bins)):
        bin_losses = losses[bin_indices == i]
        if len(bin_losses) > 0:
            avg_loss = np.mean(bin_losses)
            bin_avg_losses.append(avg_loss)
            bin_labels.append(f"{bins[i - 1]}-{bins[i]}")
            bin_counts.append(len(bin_losses))
        else:
            bin_avg_losses.append(0)
            bin_labels.append(f"{bins[i - 1]}-{bins[i]}")
            bin_counts.append(0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Loss by bins
    bars = ax1.bar(bin_labels, bin_avg_losses, color=color, alpha=0.7)
    ax1.set_title(f'Average Loss by {value_type.capitalize()} Bins', 
                  fontsize=14, fontweight='bold')
    ax1.set_xlabel(f'{value_type.capitalize()} Range ({unit})')
    ax1.set_ylabel('Average Loss')
    ax1.tick_params(axis='x', rotation=45)
    ax1.grid(True, alpha=0.3, axis='y')
    
    # Add count annotations
    for bar, count in zip(bars, bin_counts):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height + height*0.01,
                f'n={count}', ha='center', va='bottom', fontsize=9)
    
    # Sample count by bins
    ax2.bar(bin_labels, bin_counts, color=color, alpha=0.5)
    ax2.set_title(f'Sample Count by {value_type.capitalize()} Bins',
                  fontsize=14, fontweight='bold')
    ax2.set_xlabel(f'{value_type.capitalize()} Range ({unit})')
    ax2.set_ylabel('Number of Samples')
    ax2.tick_params(axis='x', rotation=45)
    ax2.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.show()