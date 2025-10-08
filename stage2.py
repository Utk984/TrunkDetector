#!/usr/bin/env python3
"""
YOLOv11 Stage 2 Training: Simple Fine-tuning with Focus Options
Implements gradual backbone unfreezing and continual learning
Author: Utkarsh Agarwal
"""

from ultralytics import YOLO
from pathlib import Path
import yaml
import torch
import argparse
import random
import shutil
import os
import numpy as np
from typing import Optional, Tuple, Dict

class Stage2Trainer:
    """
    Simple YOLO trainer with gradual unfreezing and continual learning
    """
    
    def __init__(self, 
                 stage1_model_path: str,
                 dataset_path: str,
                 dataset1_path: Optional[str] = None,
                 project: str = "runs",
                 name: str = "stage2"):
        """
        Initialize Stage 2 trainer
        
        Args:
            stage1_model_path: Path to pre-trained Stage 1 model
            dataset_path: Path to Stage 2 dataset
            dataset1_path: Optional path to Stage 1 dataset for continual learning
            project: Project directory for saving results
            name: Experiment name
        """
        self.stage1_model_path = stage1_model_path
        self.dataset_path = dataset_path
        self.dataset1_path = dataset1_path
        self.project = project
        self.name = name
        self.model = None
        
    def setup_continual_learning(self, 
                                continual_ratio: float = 0.1,
                                output_dir: str = "/tmp/continual_dataset_precision") -> str:
        """
        Setup continual learning dataset (same as stage2.py)
        """
        if not self.dataset1_path:
            return str(Path(self.dataset_path) / "data.yaml")
            
        print(f"\n🔄 Setting up Continual Learning for Precision Training...")
        
        # Count dataset2 training images
        dataset2_train_images = list(Path(self.dataset_path).glob("train/images/*"))
        dataset2_train_count = len([f for f in dataset2_train_images 
                                  if f.suffix.lower() in ['.jpg', '.jpeg', '.png']])
        
        # Calculate sample count
        sample_count = int(dataset2_train_count * continual_ratio)
        print(f"   📊 Dataset2 training images: {dataset2_train_count}")
        print(f"   🎯 Sampling {sample_count} images from Dataset1 ({continual_ratio:.1%})")
        
        # Get dataset1 images
        dataset1_train_images = list(Path(self.dataset1_path).glob("images/train/*"))
        dataset1_images = [f for f in dataset1_train_images 
                          if f.suffix.lower() in ['.jpg', '.jpeg', '.png']]
        
        if len(dataset1_images) < sample_count:
            print(f"   ⚠️  Warning: Only {len(dataset1_images)} images available")
            sample_count = len(dataset1_images)
        
        # Random sampling
        random.seed(42)
        sampled_images = random.sample(dataset1_images, sample_count)
        
        # Create output directory
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Copy dataset2 structure
        for split in ['train', 'val', 'test']:
            (output_path / split / 'images').mkdir(parents=True, exist_ok=True)
            (output_path / split / 'labels').mkdir(parents=True, exist_ok=True)
            
            src_images = Path(self.dataset_path) / split / 'images'
            src_labels = Path(self.dataset_path) / split / 'labels'
            
            if src_images.exists():
                for img_file in src_images.glob('*'):
                    if img_file.suffix.lower() in ['.jpg', '.jpeg', '.png']:
                        shutil.copy2(img_file, output_path / split / 'images' / img_file.name)
                        
                        label_file = src_labels / (img_file.stem + '.txt')
                        if label_file.exists():
                            shutil.copy2(label_file, output_path / split / 'labels' / label_file.name)
        
        # Add sampled dataset1 images
        added_count = 0
        for img_file in sampled_images:
            try:
                shutil.copy2(img_file, output_path / 'train' / 'images' / img_file.name)
                label_file = Path(self.dataset1_path) / 'labels' / 'train' / (img_file.stem + '.txt')
                if label_file.exists():
                    shutil.copy2(label_file, output_path / 'train' / 'labels' / label_file.name)
                    added_count += 1
            except Exception as e:
                print(f"   ❌ Error: {e}")
        
        print(f"   ✅ Added {added_count} images from Dataset1")
        
        # Create yaml config
        combined_yaml = output_path / 'data.yaml'
        yaml_content = f"""# Precision-Focused Combined Dataset
path: {output_path}
train: train/images
val: val/images  
test: test/images

nc: 1
names: ['trunk']
"""
        
        with open(combined_yaml, 'w') as f:
            f.write(yaml_content)
        
        return str(combined_yaml)
    
    def gradual_unfreezing(self, unfreeze_ratio: float = 0.3) -> Tuple[int, int]:
        """
        Gradually unfreeze layers: detection head + last N% of backbone layers
        
        Args:
            unfreeze_ratio: Ratio of backbone layers to unfreeze (from the end)
        
        Returns:
            Tuple of (frozen_count, unfrozen_count)
        """
        print(f"\n🔓 Gradual Unfreezing Strategy:")
        print(f"   • Detection head: Fully unfrozen")
        print(f"   • Backbone: Last {unfreeze_ratio:.0%} layers unfrozen")
        
        # First, collect all backbone layer names (excluding head/detect)
        backbone_layers = []
        head_layers = []
        
        for name, param in self.model.model.named_parameters():
            if any(key in name for key in ['head', 'detect', 'cls', 'bbox', 'seg']):
                head_layers.append((name, param))
            else:
                backbone_layers.append((name, param))
        
        # Calculate how many backbone layers to unfreeze
        num_backbone_to_unfreeze = int(len(backbone_layers) * unfreeze_ratio)
        
        freeze_count = 0
        unfreeze_count = 0
        
        # Freeze early backbone layers
        for i, (name, param) in enumerate(backbone_layers):
            if i < len(backbone_layers) - num_backbone_to_unfreeze:
                param.requires_grad = False
                freeze_count += 1
            else:
                param.requires_grad = True
                unfreeze_count += 1
                print(f"   🔓 Unfrozen backbone: {name}")
        
        # Unfreeze all head/detection layers
        for name, param in head_layers:
            param.requires_grad = True
            unfreeze_count += 1
        
        print(f"\n   📊 Layer Statistics:")
        print(f"   ❄️  Frozen layers: {freeze_count}")
        print(f"   🔥 Unfrozen layers: {unfreeze_count}")
        print(f"   📈 Unfrozen ratio: {unfreeze_count/(freeze_count+unfreeze_count):.1%}")
        
        return freeze_count, unfreeze_count
    
    def get_focus_config(self, focus_mode: str = "f1") -> Dict:
        """
        Get simple focus configurations
        
        Focus modes:
        - precision: High precision (conservative)
        - recall: High recall (aggressive) 
        - f1: Balanced F1 score
        """
        configs = {
            "precision": {
                "box": 0.8,      # Lower box loss
                "cls": 1.5,      # Higher classification (more conservative)
                "dfl": 1.0,      # Standard DFL
                "conf_threshold": 0.35,
                "description": "High precision - conservative detection"
            },
            "recall": {
                "box": 1.2,      # Higher box loss
                "cls": 0.8,      # Lower classification (less conservative)
                "dfl": 1.5,      # Higher DFL for better localization
                "conf_threshold": 0.15,
                "description": "High recall - aggressive detection"
            },
            "f1": {
                "box": 1.0,      # Balanced box loss
                "cls": 1.0,      # Balanced classification
                "dfl": 1.0,      # Standard DFL
                "conf_threshold": 0.25,
                "description": "Balanced F1 - optimal precision-recall"
            }
        }
        
        config = configs.get(focus_mode, configs["f1"])
        print(f"\n⚙️  Focus Mode: {focus_mode}")
        print(f"   📝 {config['description']}")
        print(f"   • Box Loss Weight: {config['box']}")
        print(f"   • Cls Loss Weight: {config['cls']}")
        print(f"   • DFL Loss Weight: {config['dfl']}")
        print(f"   • Confidence Threshold: {config['conf_threshold']}")
        
        return config
    
    def train(self, 
             epochs: int = 1000,
             imgsz: int = 896,
             batch: int = -1,
             device: int = 0,
             use_amp: bool = True,
             enable_continual: bool = True,
             continual_ratio: float = 0.1,
             unfreeze_ratio: float = 0.3,
             focus_mode: str = "f1",
             iou_threshold: float = 0.7):
        """
        Train with focus configuration
        
        Args:
            epochs: Number of training epochs
            imgsz: Image size
            batch: Batch size (-1 for auto)
            device: GPU device
            use_amp: Use automatic mixed precision
            enable_continual: Enable continual learning
            continual_ratio: Ratio of Stage 1 images to include
            unfreeze_ratio: Ratio of backbone layers to unfreeze
            focus_mode: Focus mode (precision/recall/f1)
            iou_threshold: IoU threshold for NMS
        """
        print(f"\n🎯 Stage 2 YOLOv11 Training - {focus_mode.upper()} Focus")
        print(f"━" * 60)
        
        # Load model
        if not Path(self.stage1_model_path).exists():
            raise FileNotFoundError(f"❌ Model not found: {self.stage1_model_path}")
        
        print(f"📦 Loading Stage 1 model...")
        self.model = YOLO(self.stage1_model_path)
        
        # Gradual unfreezing
        freeze_count, unfreeze_count = self.gradual_unfreezing(unfreeze_ratio)
        
        # Setup dataset
        if enable_continual and self.dataset1_path:
            data_yaml = self.setup_continual_learning(continual_ratio)
        else:
            data_yaml = str(Path(self.dataset_path) / "data.yaml")
        
        # Get focus configuration
        focus_config = self.get_focus_config(focus_mode)
        
        # Training hyperparameters
        print(f"\n🚀 Starting Training...")
        print(f"   • IoU Threshold: {iou_threshold}")
        print(f"   • Learning Rate: Optimized for stability")
        print(f"   • Augmentations: Moderate\n")
        
        results = self.model.train(
            data=data_yaml,
            epochs=epochs,
            imgsz=imgsz,
            batch=batch,
            device=device,
            project=self.project,
            name=self.name,
            exist_ok=True,
            
            # Precision-focused optimization
            optimizer='AdamW',
            lr0=0.0005,           # Lower learning rate for precision
            lrf=0.005,            # Very small final LR
            momentum=0.937,       # Higher momentum for stability
            weight_decay=0.001,   # Higher weight decay
            cos_lr=True,
            warmup_epochs=5,      # Longer warmup
            warmup_momentum=0.8,
            warmup_bias_lr=0.01,
            
            # Loss weights from focus configuration
            box=focus_config['box'],
            cls=focus_config['cls'],
            dfl=focus_config['dfl'],
            
            # Moderate augmentations
            augment=True,
            mosaic=0.5,           # Reduced mosaic
            close_mosaic=150,     # Close mosaic earlier
            mixup=0.1,            # Light mixup
            copy_paste=0.0,       # No copy-paste
            degrees=5.0,          # Minimal rotation
            translate=0.1,        # Minimal translation
            scale=0.3,            # Reduced scaling
            shear=2.0,            # Minimal shear
            perspective=0.0,      # No perspective
            flipud=0.0,           # No vertical flip
            fliplr=0.5,           # Horizontal flip only
            bgr=0.0,              # No BGR augmentation
            hsv_h=0.01,           # Minimal HSV augmentation
            hsv_s=0.5,
            hsv_v=0.3,
            crop_fraction=0.9,    # Minimal cropping
            auto_augment='',      # No auto augment
            erasing=0.0,          # No random erasing
            
            # Training settings
            amp=use_amp,
            fraction=1.0,         # Use full dataset
            profile=False,
            freeze=None,          # We handle freezing manually
            multi_scale=False,    # No multi-scale for consistency
            overlap_mask=True,
            mask_ratio=4,
            dropout=0.1,          # Light dropout
            val=True,
            save=True,
            save_period=25,
            cache=False,
            patience=50,          # Patience for convergence
            workers=8,
            resume=False,
            nbs=64,
            
            # Metrics and validation
            plots=True,
            verbose=True,
            seed=42,
            deterministic=False,
            single_cls=True,      # Single class detection
            rect=False,           # No rectangular training
            label_smoothing=0.05, # Light label smoothing
            save_json=True,
            save_hybrid=False,
            conf=focus_config['conf_threshold'],  # Confidence threshold from focus
            iou=iou_threshold,    # IoU threshold
            max_det=300,
            vid_stride=1,
            stream_buffer=False,
            visualize=False,
            agnostic_nms=False,
            classes=None,
            retina_masks=False,
            embed=None,
            show_labels=True,
            show_conf=True,
            show_boxes=True,
            line_width=None,
        )
        
        print(f"\n✅ Training Complete!")
        print(f"📈 Model optimized for {focus_mode} focus")
        print(f"📁 Weights saved: {self.project}/{self.name}/weights/best.pt\n")
        
        return self.model, results


def main():
    """
    Main training pipeline for Stage 2 YOLO training
    """
    parser = argparse.ArgumentParser(description="Stage 2 YOLOv11 Training")
    
    # Model and dataset paths
    parser.add_argument("--stage1-model", type=str, 
                       default="/home/utkarsh/yolo_training/runs/stage1_trunk_closeup/weights/best.pt",
                       help="Path to Stage 1 model weights")
    parser.add_argument("--dataset2", type=str,
                       default="/data/utk/delhi_trunk_dataset",
                       help="Path to Stage 2 dataset")
    parser.add_argument("--dataset1", type=str,
                       default="/data/utk/trunk_dataset",
                       help="Path to Stage 1 dataset for continual learning")
    
    # Training parameters
    parser.add_argument("--epochs", type=int, default=500,
                       help="Number of training epochs")
    parser.add_argument("--batch", type=int, default=-1,
                       help="Batch size (-1 for auto)")
    parser.add_argument("--imgsz", type=int, default=896,
                       help="Image size")
    parser.add_argument("--device", type=int, default=0,
                       help="GPU device")
    
    # Focus parameters
    parser.add_argument("--focus", type=str, default="f1",
                       choices=["precision", "recall", "f1"],
                       help="Training focus mode")
    parser.add_argument("--unfreeze-ratio", type=float, default=0.1,
                       help="Ratio of backbone layers to unfreeze")
    parser.add_argument("--iou-threshold", type=float, default=0.7,
                       help="IoU threshold for NMS")
    
    # Continual learning
    parser.add_argument("--no-continual", action="store_true",
                       help="Disable continual learning")
    parser.add_argument("--continual-ratio", type=float, default=0.1,
                       help="Ratio of Stage 1 images to include")
    
    # Experiment naming
    parser.add_argument("--project", type=str, default="runs",
                       help="Project directory")
    parser.add_argument("--name", type=str, default="stage2",
                       help="Experiment name")
    
    args = parser.parse_args()
    
    print(f"🎯 Stage 2 YOLOv11 Training Pipeline")
    print(f"=" * 60)
    print(f"   Focus Mode: {args.focus}")
    print(f"   Unfreeze Ratio: {args.unfreeze_ratio:.1%} of backbone")
    print(f"   Continual Learning: {'Enabled' if not args.no_continual else 'Disabled'}")
    print(f"=" * 60)
    
    # Initialize trainer
    trainer = Stage2Trainer(
        stage1_model_path=args.stage1_model,
        dataset_path=args.dataset2,
        dataset1_path=args.dataset1 if not args.no_continual else None,
        project=args.project,
        name=args.name
    )
    
    # Check GPU availability
    device = args.device if torch.cuda.is_available() else "cpu"
    use_amp = torch.cuda.is_available()
    
    if device == "cpu":
        print("\n⚠️  Warning: CUDA not available, training on CPU (will be slow)")
    else:
        print(f"\n✅ Using GPU {device} with AMP enabled")
    
    # Train model
    model, results = trainer.train(
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        use_amp=use_amp,
        enable_continual=not args.no_continual,
        continual_ratio=args.continual_ratio,
        unfreeze_ratio=args.unfreeze_ratio,
        focus_mode=args.focus,
        iou_threshold=args.iou_threshold
    )


if __name__ == "__main__":
    main()
