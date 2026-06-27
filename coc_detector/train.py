"""
Clash of Clans Air Defense Detector Training Script
Simple and reliable training with minimal screenshots needed
"""

import os
from pathlib import Path
from ultralytics import YOLO
import torch

def setup_directories():
    """Create necessary directory structure"""
    dirs = [
        'dataset/images/train',
        'dataset/images/val',
        'dataset/labels/train',
        'dataset/labels/val'
    ]
    for dir_path in dirs:
        Path(dir_path).mkdir(parents=True, exist_ok=True)
    print("✓ Directory structure created")

def create_dataset_yaml():
    """Create dataset configuration file"""
    yaml_content = """path: dataset
train: images/train
val: images/val

nc: 1
names: ['air_defense']
"""
    with open('dataset.yaml', 'w') as f:
        f.write(yaml_content)
    print("✓ Dataset configuration created")

def train_model(epochs=100, img_size=640, batch_size=8):
    """Train the air defense detector"""
    
    # Check GPU availability
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\n🎮 Using device: {device}")
    if device == 'cuda':
        print(f"   GPU: {torch.cuda.get_device_name(0)}")
        print(f"   VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    
    # Load YOLOv8 nano model (fastest, great for small objects)
    print("\n📦 Loading YOLOv8 nano model...")
    model = YOLO('yolov8n.pt')
    
    # Training parameters optimized for minimal data
    print(f"\n🚀 Starting training...")
    print(f"   Epochs: {epochs}")
    print(f"   Image size: {img_size}")
    print(f"   Batch size: {batch_size}")
    
    results = model.train(
        data='dataset.yaml',
        epochs=epochs,
        imgsz=img_size,
        batch=batch_size,
        device=device,
        
        # Data augmentation - crucial for small datasets
        hsv_h=0.015,      # Hue variation
        hsv_s=0.7,        # Saturation variation
        hsv_v=0.4,        # Value/brightness variation
        degrees=10,       # Random rotation
        translate=0.1,    # Random translation
        scale=0.5,        # Random scaling
        flipud=0.5,       # Flip up-down
        fliplr=0.5,       # Flip left-right
        mosaic=1.0,       # Mosaic augmentation (combines 4 images)
        mixup=0.1,        # Mix images together
        
        # Training settings
        patience=50,      # Early stopping patience
        save=True,
        exist_ok=True,
        pretrained=True,
        optimizer='Adam',
        lr0=0.001,        # Initial learning rate
        lrf=0.01,         # Final learning rate
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=3,
        box=7.5,          # Box loss weight
        cls=0.5,          # Classification loss weight
        
        # For small datasets
        close_mosaic=10,  # Disable mosaic in last N epochs
        amp=True,         # Automatic mixed precision
        
        project='runs/train',
        name='air_defense_detector'
    )
    
    print("\n✓ Training complete!")
    print(f"   Best model saved to: runs/train/air_defense_detector/weights/best.pt")
    
    return results

def validate_setup():
    """Check if dataset is ready"""
    train_imgs = list(Path('dataset/images/train').glob('*.jpg')) + \
                 list(Path('dataset/images/train').glob('*.png'))
    train_labels = list(Path('dataset/labels/train').glob('*.txt'))
    
    val_imgs = list(Path('dataset/images/val').glob('*.jpg')) + \
               list(Path('dataset/images/val').glob('*.png'))
    val_labels = list(Path('dataset/labels/val').glob('*.txt'))
    
    print("\n📊 Dataset Status:")
    print(f"   Training images: {len(train_imgs)}")
    print(f"   Training labels: {len(train_labels)}")
    print(f"   Validation images: {len(val_imgs)}")
    print(f"   Validation labels: {len(val_labels)}")
    
    if len(train_imgs) == 0:
        print("\n⚠️  No training images found!")
        print("   Please add screenshots to dataset/images/train/")
        print("   and labels to dataset/labels/train/")
        return False
    
    if len(val_imgs) == 0:
        print("\n⚠️  No validation images found!")
        print("   Please add screenshots to dataset/images/val/")
        print("   and labels to dataset/labels/val/")
        return False
    
    if len(train_imgs) != len(train_labels):
        print(f"\n⚠️  Mismatch: {len(train_imgs)} images but {len(train_labels)} labels in training set")
        return False
    
    print("\n✓ Dataset is ready for training!")
    return True

if __name__ == "__main__":
    print("=" * 60)
    print("🎯 Clash of Clans Air Defense Detector Training")
    print("=" * 60)
    
    # Setup
    setup_directories()
    create_dataset_yaml()
    
    # Validate
    if not validate_setup():
        print("\n❌ Please prepare your dataset first (see labeling_instructions.txt)")
        exit(1)
    
    # Train
    try:
        train_model(
            epochs=100,      # Increase if you have more data
            img_size=640,    # Standard size
            batch_size=8     # Adjust based on your VRAM
        )
    except KeyboardInterrupt:
        print("\n\n⚠️  Training interrupted by user")
    except Exception as e:
        print(f"\n\n❌ Error during training: {e}")
        raise