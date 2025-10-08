#!/usr/bin/env python3
"""
FIXED YOLO Segmentation Training for Trunk Detection
"""

from ultralytics import YOLO
import yaml
from pathlib import Path
import argparse
import torch

def train_yolo_segmentation_fixed(
    model_name: str = "yolo11l-seg.pt",
    dataset_path: str = "/home/utkarsh/trunk_dataset",
    epochs: int = 100,  # Reduced epochs for testing
    imgsz: int = 640,
    batch: int = 16,  # Reduced batch size
    device: int = 0,
    project: str = "trunk_segmentation_fixed",
    name: str = "yolo_trunk_fixed"
):
    """
    Fixed YOLO segmentation training - addresses NaN segmentation loss
    """
    
    # Load pretrained YOLO segmentation model
    print(f"📦 Loading {model_name}...")
    model = YOLO(model_name)
    
    # LESS aggressive freezing - only freeze backbone
    print(f"🔒 Freezing backbone only...")
    freeze_count = 0
    total_count = 0
    
    for k, v in model.model.named_parameters():
        total_count += 1
        # Only freeze backbone layers (not detection/segmentation heads)
        if any(x in k for x in ['model.0', 'model.1', 'model.2', 'model.3', 'model.4', 'model.5', 'model.6', 'model.7', 'model.8', 'model.9']):
            v.requires_grad = False
            freeze_count += 1
        else:
            v.requires_grad = True
    
    print(f"   Frozen {freeze_count}/{total_count} parameters")
    
    # Validate data.yaml
    data_yaml = Path(dataset_path) / "data.yaml"
    if not data_yaml.exists():
        print(f"❌ data.yaml not found at {data_yaml}")
        return
    
    with open(data_yaml, 'r') as f:
        data_config = yaml.safe_load(f)
    
    print(f"🎯 Training Configuration:")
    print(f"   Model: {model_name}")
    print(f"   Dataset: {data_yaml}")
    print(f"   Classes: {data_config['names']}")
    print(f"   Epochs: {epochs}")
    print(f"   Batch size: {batch}")
    print(f"   Device: cuda:{device}")
    
    # FIXED training parameters
    print(f"🚀 Starting FIXED training...")
    results = model.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        project=project,
        name=name,
        exist_ok=True,
        
        # Conservative training parameters to avoid NaN
        patience=50,  # More patience
        save=True,
        save_period=5,
        
        # Reduced augmentation to avoid extreme cases
        augment=False,  # Turn off augmentation initially
        
        # Conservative optimization
        optimizer='SGD',  # Use SGD instead of AdamW (more stable)
        lr0=0.001,  # Much lower learning rate
        lrf=0.1,  # Higher final LR factor
        momentum=0.9,
        weight_decay=0.0001,  # Lower weight decay
        
        # CRITICAL: Balanced loss weights
        box=1.0,  # Default box loss weight
        cls=1.0,  # Default class loss weight
        dfl=1.0,  # Default distribution focal loss
        
        # Stability settings
        verbose=True,
        plots=True,
        amp=False,  # Turn off Automatic Mixed Precision (can cause NaN)
        
        # Single class
        single_cls=True,
        
        # Additional stability
        save_json=False,  # Reduce I/O during training
    )
    
    print(f"✅ Training complete!")
    return model, results

def main():
    # Kill existing processes first
    
    print(f"🔧 Starting FIXED YOLO training...")
    print(f"🎯 Key fixes:")
    print(f"   ✓ Disabled AMP (prevents NaN)")
    print(f"   ✓ Lower learning rate (0.001)")
    print(f"   ✓ SGD optimizer (more stable)")
    print(f"   ✓ Balanced loss weights")
    print(f"   ✓ Reduced batch size")
    print(f"   ✓ Less aggressive freezing")
    
    model, results = train_yolo_segmentation_fixed()

if __name__ == "__main__":
    main()
