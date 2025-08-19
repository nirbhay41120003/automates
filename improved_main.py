"""
Improved Autonomous Vehicle Control System
==========================================

This is a complete redesign of the autonomous vehicle control system with best practices:

1. Multi-modal fusion architecture (Video + Sensors + BEV Maps)
2. Proper temporal alignment and data preprocessing
3. Advanced training techniques with comprehensive evaluation
4. Robust error handling and validation
5. Comprehensive visualization and analysis

Date: August 2025
"""

import os
import sys
import torch
import random
import numpy as np
import pandas as pd
import argparse
from pathlib import Path

# Import our improved modules
from config import config
from improved_model import ImprovedAutoDriveModel, count_parameters
from improved_dataset import create_data_loaders
from improved_trainer import train_model, test_model
from plot import ImprovedVisualizer
from generateMaps import generate_all_maps

def set_seed(seed=42):
    """Set random seeds for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

def get_paired_files(video_dir, csv_dir):
    """Get paired video and CSV files"""
    print("🔍 Searching for data files...")
    
    # Get all files
    video_files = sorted([f for f in os.listdir(video_dir) if f.endswith('.mp4')])
    csv_files = sorted([f for f in os.listdir(csv_dir) if f.endswith('.csv')])
    
    print(f"Found {len(video_files)} video files and {len(csv_files)} CSV files")
    
    # Pair files based on matching base names
    paired_files = []
    for video_file in video_files:
        base_name = os.path.splitext(video_file)[0]
        csv_file = f"{base_name}.csv"
        
        if csv_file in csv_files:
            video_path = os.path.join(video_dir, video_file)
            csv_path = os.path.join(csv_dir, csv_file)
            paired_files.append((video_path, csv_path))
    
    print(f"Successfully paired {len(paired_files)} files")
    return paired_files

def analyze_dataset(paired_files, variation_threshold=5.0):
    """Analyze dataset characteristics for better understanding"""
    print("\n📊 Analyzing dataset characteristics...")
    
    stats = {
        'total_files': len(paired_files),
        'high_variation': 0,
        'low_variation': 0,
        'speed_stats': [],
        'turn_stats': [],
        'valid_files': []
    }
    
    for video_path, csv_path in paired_files:
        try:
            df = pd.read_csv(csv_path)
            
            # Check if file has required columns and sufficient data
            required_cols = ['speed', 'turn', 'bearing', 'altitude', 'latitude', 'longitude']
            if not all(col in df.columns for col in required_cols):
                continue
                
            if len(df) < config.sensor_sequence_length + config.prediction_horizon:
                continue
            
            # Calculate variation
            speed_std = df['speed'].std()
            turn_std = df['turn'].std()
            
            stats['speed_stats'].append({
                'mean': df['speed'].mean(),
                'std': speed_std,
                'min': df['speed'].min(),
                'max': df['speed'].max()
            })
            
            stats['turn_stats'].append({
                'mean': df['turn'].mean(),
                'std': turn_std,
                'min': df['turn'].min(),
                'max': df['turn'].max()
            })
            
            # Classify by variation
            if speed_std > variation_threshold or turn_std > variation_threshold:
                stats['high_variation'] += 1
            else:
                stats['low_variation'] += 1
                
            stats['valid_files'].append((video_path, csv_path))
            
        except Exception as e:
            print(f"⚠️  Error analyzing {csv_path}: {e}")
            continue
    
    # Print statistics
    print(f"📈 Dataset Analysis Results:")
    print(f"   Total files: {stats['total_files']}")
    print(f"   Valid files: {len(stats['valid_files'])}")
    print(f"   High variation: {stats['high_variation']}")
    print(f"   Low variation: {stats['low_variation']}")
    
    if stats['speed_stats']:
        speed_means = [s['mean'] for s in stats['speed_stats']]
        turn_means = [s['mean'] for s in stats['turn_stats']]
        print(f"   Speed range: {min(speed_means):.1f} - {max(speed_means):.1f} m/s")
        print(f"   Turn range: {min(turn_means):.1f} - {max(turn_means):.1f} degrees")
    
    # Fallback: if strict checks yield no files, return all pairs and let the dataset handle leniency
    if len(stats['valid_files']) == 0:
        print("⚠️  Strict analysis found 0 valid files; falling back to all paired files for lenient loading.")
        return paired_files
    return stats['valid_files']

def main():
    """Main execution function with improved workflow"""
    parser = argparse.ArgumentParser(description='Improved Autonomous Vehicle Control System')
    parser.add_argument('--mode', choices=['train', 'test', 'generate_maps'], default='train',
                       help='Mode to run the system in')
    parser.add_argument('--checkpoint', type=str, help='Path to model checkpoint for testing')
    parser.add_argument('--subset_size', type=int, default=1000, 
                       help='Number of samples to use (for debugging)')
    parser.add_argument('--generate_plots', action='store_true', 
                       help='Generate comprehensive plots')
    
    args = parser.parse_args()
    
    print("🚗 Improved Autonomous Vehicle Control System")
    print("=" * 50)
    
    # Set seed for reproducibility
    set_seed(42)
    
    # Setup device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🖥️  Using device: {device}")
    if torch.cuda.is_available():
        print(f"   GPU: {torch.cuda.get_device_name()}")
        print(f"   Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f}GB")
    
    # Get paired files
    paired_files = get_paired_files(config.video_dir, config.csv_dir)
    if not paired_files:
        print("❌ No paired files found. Please check your data directories.")
        return
    
    # Analyze and filter dataset
    valid_files = analyze_dataset(paired_files)
    
    # Use subset for development/debugging
    if args.subset_size and args.subset_size < len(valid_files):
        print(f"🎯 Using subset of {args.subset_size} files for development")
        random.shuffle(valid_files)
        valid_files = valid_files[:args.subset_size]
    
    if args.mode == 'generate_maps':
        print("\n🗺️  Generating BEV maps...")
        csv_paths = [csv_path for _, csv_path in valid_files]
        generate_all_maps(csv_paths, save_dir=config.img_map_dir)
        print("✅ BEV map generation completed!")
        return
    
    # Generate BEV maps if they don't exist
    print("\n🗺️  Checking BEV maps...")
    csv_paths = [csv_path for _, csv_path in valid_files]
    missing_maps = []
    
    for csv_path in csv_paths:
        csv_name = os.path.splitext(os.path.basename(csv_path))[0]
        map_path = os.path.join(config.img_map_dir, f"{csv_name}.png")
        if not os.path.exists(map_path):
            missing_maps.append(csv_path)
    
    if missing_maps:
        print(f"Generating {len(missing_maps)} missing BEV maps...")
        generate_all_maps(missing_maps, save_dir=config.img_map_dir)
    else:
        print("✅ All BEV maps already exist")
    
    # Create data loaders
    print("\n📦 Creating data loaders...")
    video_paths = [video_path for video_path, _ in valid_files]
    train_loader, val_loader, test_loader, train_dataset, val_dataset, test_dataset = create_data_loaders(
        video_paths, csv_paths, config.img_map_dir
    )
    
    if len(train_dataset) == 0:
        print("❌ No valid training samples found. Please check your data.")
        return
    
    print(f"✅ Data loaders created:")
    print(f"   Train samples: {len(train_dataset)}")
    print(f"   Validation samples: {len(val_dataset)}")
    print(f"   Test samples: {len(test_dataset)}")
    
    # Create model
    print("\n🧠 Initializing improved model...")
    model = ImprovedAutoDriveModel().to(device)
    
    print(f"✅ Model created with {count_parameters(model):,} trainable parameters")
    print(f"   Video frames per sample: {config.video_frames_per_sample}")
    print(f"   Sensor sequence length: {config.sensor_sequence_length}")
    print(f"   Prediction horizon: {config.prediction_horizon}")
    
    # Initialize visualizer
    visualizer = ImprovedVisualizer(save_dir='improved_plots')
    
    if args.mode == 'train':
        print("\n🏋️  Starting training...")
        
        # Train the model
        history = train_model(model, train_loader, val_loader, device)
        
        # Plot training history
        if args.generate_plots:
            print("\n📊 Generating training plots...")
            visualizer.plot_training_history(history)
        
        print("✅ Training completed!")
    
    elif args.mode == 'test':
        if not args.checkpoint:
            # Look for best model
            checkpoint_path = 'checkpoints/best_model.pth'
            if not os.path.exists(checkpoint_path):
                print("❌ No checkpoint found. Please train the model first or provide --checkpoint")
                return
        else:
            checkpoint_path = args.checkpoint
        
        print(f"\n🧪 Testing model with checkpoint: {checkpoint_path}")

        # Test the model
        final_metrics, detailed_results = test_model(model, test_loader, device, checkpoint_path)

        if args.generate_plots:
            print("\n📊 Generating test plots...")

            # Plot predictions comparison with per-sample MAE vs global averages
            visualizer.plot_predictions_comparison(model, test_dataset, device, num_samples=5, global_metrics=final_metrics)

            # Plot error analysis
            visualizer.plot_error_analysis(detailed_results)

            # Plot final metrics
            visualizer.plot_metrics_comparison(final_metrics)

        print("✅ Testing completed!")
    print("Note: Reported 'accuracy' is tolerance-based for regression (not classification).")
    
    print("\n🎉 All operations completed successfully!")
    print("\nKey Improvements Made:")
    print("✅ Multi-modal fusion architecture with attention mechanisms")
    print("✅ Proper temporal alignment between video and sensor data")
    print("✅ Advanced data preprocessing and augmentation")
    print("✅ Comprehensive loss function with smoothness regularization")
    print("✅ Robust training with early stopping and learning rate scheduling")
    print("✅ Detailed evaluation metrics and visualization")
    print("✅ Better error handling and data validation")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n⚠️  Training interrupted by user")
    except Exception as e:
        print(f"\n❌ Error occurred: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
