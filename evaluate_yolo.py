#!/usr/bin/env python3
"""
YOLO Evaluation Script for Trunk Segmentation
Simple evaluation on test set with metrics generation
"""

from ultralytics import YOLO
import cv2
import numpy as np
from pathlib import Path
import argparse
import os
from tqdm import tqdm
import yaml
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import Polygon

def calculate_metrics(pred_mask, gt_mask):
    """Calculate IoU, Dice, Precision, Recall"""
    pred_mask = pred_mask.astype(bool)
    gt_mask = gt_mask.astype(bool)
    
    intersection = np.logical_and(pred_mask, gt_mask).sum()
    union = np.logical_or(pred_mask, gt_mask).sum()
    
    if union == 0:
        iou = 1.0 if intersection == 0 else 0.0
    else:
        iou = intersection / union
    
    dice = 2 * intersection / (pred_mask.sum() + gt_mask.sum()) if (pred_mask.sum() + gt_mask.sum()) > 0 else 0.0
    
    precision = intersection / pred_mask.sum() if pred_mask.sum() > 0 else 0.0
    recall = intersection / gt_mask.sum() if gt_mask.sum() > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    
    return {
        'iou': iou,
        'dice': dice,
        'precision': precision,
        'recall': recall,
        'f1': f1
    }

def load_yolo_mask(label_path, img_shape):
    """Convert YOLO polygon format to binary mask"""
    h, w = img_shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    
    if not Path(label_path).exists():
        return mask
    
    with open(label_path, 'r') as f:
        lines = f.readlines()
    
    for line in lines:
        parts = line.strip().split()
        if len(parts) < 7:  # Need at least class + 3 points (6 coords)
            continue
        
        class_id = int(parts[0])
        if class_id != 0:  # Only trunk class
            continue
        
        # Get polygon points
        coords = [float(x) for x in parts[1:]]
        points = []
        
        for i in range(0, len(coords), 2):
            if i + 1 < len(coords):
                x = int(coords[i] * w)
                y = int(coords[i + 1] * h)
                points.append([x, y])
        
        if len(points) >= 3:
            points = np.array(points, dtype=np.int32)
            cv2.fillPoly(mask, [points], 1)
    
    return mask

def visualize_predictions(img, pred_mask, gt_mask, img_name, save_dir):
    """Visualize false positives and false negatives"""
    # Create figure with subplots
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle(f'Analysis for {img_name}', fontsize=16)
    
    # Convert BGR to RGB for matplotlib
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Predicted mask overlay
    axes[0, 0].imshow(img_rgb)
    pred_overlay = np.zeros((*img_rgb.shape[:2], 4))
    pred_overlay[:, :, 0] = pred_mask  # Red channel for predictions
    pred_overlay[:, :, 3] = pred_mask * 0.5  # Alpha channel
    axes[0, 0].imshow(pred_overlay)
    axes[0, 0].set_title('Predicted Mask (Red)')
    axes[0, 0].axis('off')
    
    # Ground truth overlay
    axes[0, 1].imshow(img_rgb)
    gt_overlay = np.zeros((*img_rgb.shape[:2], 4))
    gt_overlay[:, :, 1] = gt_mask  # Green channel for ground truth
    gt_overlay[:, :, 3] = gt_mask * 0.5  # Alpha channel
    axes[0, 1].imshow(gt_overlay)
    axes[0, 1].set_title('Ground Truth (Green)')
    axes[0, 1].axis('off')
    
    # False positives (predicted but not in ground truth)
    pred_bool = pred_mask.astype(bool)
    gt_bool = gt_mask.astype(bool)
    fp_mask = np.logical_and(pred_bool, ~gt_bool)
    axes[1, 0].imshow(img_rgb)
    fp_overlay = np.zeros((*img_rgb.shape[:2], 4))
    fp_overlay[:, :, 0] = fp_mask  # Red channel for false positives
    fp_overlay[:, :, 3] = fp_mask * 0.7  # Alpha channel
    axes[1, 0].imshow(fp_overlay)
    axes[1, 0].set_title(f'False Positives (Red) - {fp_mask.sum()} pixels')
    axes[1, 0].axis('off')
    
    # False negatives (ground truth but not predicted)
    fn_mask = np.logical_and(gt_bool, ~pred_bool)
    axes[1, 1].imshow(img_rgb)
    fn_overlay = np.zeros((*img_rgb.shape[:2], 4))
    fn_overlay[:, :, 2] = fn_mask  # Blue channel for false negatives
    fn_overlay[:, :, 3] = fn_mask * 0.7  # Alpha channel
    axes[1, 1].imshow(fn_overlay)
    axes[1, 1].set_title(f'False Negatives (Blue) - {fn_mask.sum()} pixels')
    axes[1, 1].axis('off')
    
    plt.tight_layout()
    
    # Save the plot
    save_path = save_dir / f'{img_name}_analysis.png'
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    return fp_mask.sum(), fn_mask.sum()

def evaluate_model(model_path, dataset_path, visualize=False, max_visualizations=10):
    """
    Evaluate YOLO model on test set and return metrics
    """
    print(f"🔍 Evaluating {Path(model_path).name}")
    print(f"📁 Dataset: {dataset_path}")
    
    # Load model
    model = YOLO(model_path)
    
    # Load dataset
    dataset_path = Path(dataset_path)
    data_yaml = dataset_path / 'data.yaml'
    
    if not data_yaml.exists():
        print(f"❌ data.yaml not found at {data_yaml}")
        return None
    
    with open(data_yaml, 'r') as f:
        data_config = yaml.safe_load(f)
    
    # Get test images
    test_img_dir = dataset_path / 'test' / 'images'
    test_label_dir = dataset_path / 'test' / 'labels'
    
    if not test_img_dir.exists():
        print(f"❌ Test images not found at {test_img_dir}")
        return None
    
    test_images = list(test_img_dir.glob('*.jpg')) + list(test_img_dir.glob('*.png'))
    
    if not test_images:
        print(f"❌ No test images found")
        return None
    
    print(f"📊 Found {len(test_images)} test images")
    
    # Create visualization directory if needed
    if visualize:
        viz_dir = Path("evaluation_visualizations")
        viz_dir.mkdir(exist_ok=True)
        print(f"📊 Visualizations will be saved to: {viz_dir}")
    
    # Evaluate each image
    all_metrics = []
    fp_counts = []
    fn_counts = []
    visualization_count = 0
    
    for img_path in tqdm(test_images, desc="Processing"):
        # Load image
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        
        h, w = img.shape[:2]
        
        # Load ground truth mask
        label_path = test_label_dir / f"{img_path.stem}.txt"
        gt_mask = load_yolo_mask(label_path, img.shape)
        
        if gt_mask.sum() == 0:
            continue  # Skip if no ground truth
        
        # Run YOLO prediction
        results = model(str(img_path), conf=0.1, verbose=False)
        
        # Get predicted mask
        pred_mask = np.zeros((h, w), dtype=np.uint8)
        
        if results and len(results) > 0 and hasattr(results[0], 'masks') and results[0].masks is not None:
            masks_data = results[0].masks.data.cpu().numpy()
            
            # Get class predictions
            if hasattr(results[0], 'boxes') and results[0].boxes is not None:
                classes = results[0].boxes.cls.cpu().numpy()
                trunk_indices = (classes == 0)  # Trunk class is 0
                
                if np.any(trunk_indices):
                    trunk_masks = masks_data[trunk_indices]
                    
                    # Combine trunk masks
                    for mask in trunk_masks:
                        if mask.shape != (h, w):
                            mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
                        # Convert mask to binary and combine
                        binary_mask = (mask > 0.5).astype(np.uint8)
                        pred_mask = np.maximum(pred_mask, binary_mask)
        
        # Calculate metrics
        metrics = calculate_metrics(pred_mask, gt_mask)
        all_metrics.append(metrics)
        
        # Calculate false positives and false negatives
        pred_bool = pred_mask.astype(bool)
        gt_bool = gt_mask.astype(bool)
        fp_mask = np.logical_and(pred_bool, ~gt_bool)
        fn_mask = np.logical_and(gt_bool, ~pred_bool)
        
        fp_count = fp_mask.sum()
        fn_count = fn_mask.sum()
        fp_counts.append(fp_count)
        fn_counts.append(fn_count)
        
        # Visualize if requested and we haven't exceeded the limit
        if visualize and visualization_count < max_visualizations:
            fp_pixels, fn_pixels = visualize_predictions(
                img, pred_mask, gt_mask, img_path.stem, viz_dir
            )
            visualization_count += 1
    
    if not all_metrics:
        print(f"❌ No valid predictions made")
        return None
    
    # Calculate average metrics
    avg_metrics = {
        'iou': np.mean([m['iou'] for m in all_metrics]),
        'dice': np.mean([m['dice'] for m in all_metrics]),
        'precision': np.mean([m['precision'] for m in all_metrics]),
        'recall': np.mean([m['recall'] for m in all_metrics]),
        'f1': np.mean([m['f1'] for m in all_metrics]),
        'avg_fp_pixels': np.mean(fp_counts),
        'avg_fn_pixels': np.mean(fn_counts),
        'total_fp_pixels': np.sum(fp_counts),
        'total_fn_pixels': np.sum(fn_counts)
    }
    
    print(f"\n📊 Results:")
    print(f"   Images evaluated: {len(all_metrics)}")
    print(f"   Average IoU: {avg_metrics['iou']:.4f}")
    print(f"   Average Dice: {avg_metrics['dice']:.4f}")
    print(f"   Average Precision: {avg_metrics['precision']:.4f}")
    print(f"   Average Recall: {avg_metrics['recall']:.4f}")
    print(f"   Average F1: {avg_metrics['f1']:.4f}")
    
    if visualize:
        print(f"\n📊 Generated {visualization_count} visualization plots")
    
    return avg_metrics

def main():
    parser = argparse.ArgumentParser(description="Evaluate YOLO model on test set")
    
    parser.add_argument('model_path', type=str, 
                       help='Path to trained YOLO model (.pt file)')
    parser.add_argument('--visualize', action='store_true',
                       help='Generate visualization plots for false positives and false negatives')
    parser.add_argument('--max-viz', type=int, default=0,
                       help='Maximum number of images to visualize (default: 10)')
    parser.add_argument('--dataset', type=str, default="/data/utk/delhi_trunk_dataset",
                       help='Path to dataset directory (default: /data/utk/delhi_trunk_dataset)')
    
    args = parser.parse_args()
    
    print(f"🤖 YOLO Model Evaluation")
    print(f"========================")
    print(f"Model: {args.model_path}")
    print(f"Dataset: {args.dataset}")
    if args.visualize:
        print(f"Visualization: Enabled (max {args.max_viz} images)")
    print()
    
    # Evaluate model
    metrics = evaluate_model(args.model_path, args.dataset, 
                           visualize=args.visualize, max_visualizations=args.max_viz)
    
    if metrics:
        print(f"\n✅ Evaluation complete!")
        if args.visualize:
            print(f"📊 Check the 'evaluation_visualizations' folder for plots")
    else:
        print(f"\n❌ Evaluation failed!")

if __name__ == "__main__":
    main()
