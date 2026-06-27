"""
Air Defense Detection Script
Use this to detect air defenses in new screenshots after training
"""

from ultralytics import YOLO
import cv2
from pathlib import Path
import torch

def detect_air_defenses(image_path, model_path='runs/train/air_defense_detector/weights/best.pt', 
                       conf_threshold=0.25, save_results=True):
    """
    Detect air defenses in a screenshot
    
    Args:
        image_path: Path to the screenshot
        model_path: Path to trained model
        conf_threshold: Confidence threshold (0-1)
        save_results: Whether to save annotated image
    """
    
    # Check if model exists
    if not Path(model_path).exists():
        print(f"❌ Model not found: {model_path}")
        print("   Please train the model first using train_air_defense.py")
        return None
    
    # Load model
    print(f"📦 Loading model from {model_path}")
    model = YOLO(model_path)
    
    # Check GPU
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"🎮 Using device: {device}")
    
    # Run detection
    print(f"🔍 Analyzing {image_path}...")
    results = model.predict(
        source=image_path,
        conf=conf_threshold,
        device=device,
        save=save_results,
        project='runs/detect',
        name='air_defense_results',
        exist_ok=True
    )
    
    # Parse results
    result = results[0]
    detections = []
    
    for box in result.boxes:
        conf = float(box.conf[0])
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        
        detections.append({
            'confidence': conf,
            'bbox': (x1, y1, x2, y2),
            'center': ((x1 + x2) // 2, (y1 + y2) // 2)
        })
    
    # Print results
    print(f"\n✓ Found {len(detections)} air defense(s)")
    for i, det in enumerate(detections, 1):
        conf = det['confidence']
        x, y = det['center']
        print(f"   #{i}: Confidence {conf:.2%}, Center at ({x}, {y})")
    
    if save_results:
        output_path = f"runs/detect/air_defense_results/{Path(image_path).name}"
        print(f"\n💾 Results saved to: {output_path}")
    
    return detections

def batch_detect(folder_path, model_path='runs/train/air_defense_detector/weights/best.pt', 
                conf_threshold=0.25):
    """Detect air defenses in multiple screenshots"""
    
    folder = Path(folder_path)
    images = list(folder.glob('*.jpg')) + list(folder.glob('*.png'))
    
    if not images:
        print(f"❌ No images found in {folder_path}")
        return
    
    print(f"📁 Processing {len(images)} images from {folder_path}\n")
    
    all_results = {}
    for img_path in images:
        print(f"\n{'='*60}")
        detections = detect_air_defenses(img_path, model_path, conf_threshold)
        all_results[img_path.name] = detections
    
    # Summary
    print(f"\n{'='*60}")
    print("📊 SUMMARY")
    print(f"{'='*60}")
    total_detections = sum(len(dets) if dets else 0 for dets in all_results.values())
    print(f"Total images: {len(images)}")
    print(f"Total air defenses detected: {total_detections}")
    
    return all_results

if __name__ == "__main__":
    import sys
    
    print("=" * 60)
    print("🎯 Air Defense Detector")
    print("=" * 60)
    
    if len(sys.argv) < 2:
        print("\nUsage:")
        print("  Single image:  python detect_air_defense.py <image_path>")
        print("  Batch process: python detect_air_defense.py <folder_path>")
        print("\nExamples:")
        print("  python detect_air_defense.py screenshot1.jpg")
        print("  python detect_air_defense.py screenshots/")
        sys.exit(1)
    
    target = sys.argv[1]
    conf = float(sys.argv[2]) if len(sys.argv) > 2 else 0.25
    
    if Path(target).is_file():
        detect_air_defenses(target, conf_threshold=conf)
    elif Path(target).is_dir():
        batch_detect(target, conf_threshold=conf)
    else:
        print(f"❌ Not found: {target}")