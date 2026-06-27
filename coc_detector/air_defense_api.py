"""
Air Defense Detection API
Easy-to-use module for detecting air defenses from PIL images
"""

from ultralytics import YOLO
from PIL import Image
import numpy as np
import torch
from pathlib import Path
from typing import List, Dict, Union, Tuple


class AirDefenseDetector:
    """
    Air Defense Detector API
    
    Usage:
        from air_defense_api import AirDefenseDetector
        
        detector = AirDefenseDetector('runs/train/air_defense_detector/weights/best.pt')
        results = detector.detect(pil_image)
        
        for detection in results:
            x1, y1, x2, y2 = detection['bbox']
            confidence = detection['confidence']
    """
    
    def __init__(self, model_path: str = 'runs/train/air_defense_detector/weights/best.pt'):
        """
        Initialize the detector
        
        Args:
            model_path: Path to trained YOLOv8 model (.pt file)
        """
        if not Path(model_path).exists():
            raise FileNotFoundError(
                f"Model not found: {model_path}\n"
                "Please train the model first using train_air_defense.py"
            )
        
        self.model = YOLO(model_path)
        # Let YOLO handle device selection automatically - it works better
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    def detect(self, 
               image: Union[Image.Image, str, List[Image.Image], List[str]], 
               conf_threshold: float = 0.25,
               iou_threshold: float = 0.45) -> Union[List[Dict], List[List[Dict]]]:
        """
        Detect air defenses in PIL image(s) or file path(s)
        
        Args:
            image: PIL Image, file path (str), or list of either
            conf_threshold: Confidence threshold (0-1), lower = more detections
            iou_threshold: IoU threshold for NMS (0-1)
        
        Returns:
            Single image: List of detections, each containing:
                - 'bbox': (x1, y1, x2, y2) - Rectangle coordinates
                - 'confidence': float - Detection confidence (0-1)
                - 'center': (x, y) - Center point of detection
                - 'area': int - Area of bounding box in pixels
            
            Multiple images: List of lists (one list per image)
        
        Example:
            results = detector.detect('screenshot.png', conf_threshold=0.3)
            # OR
            results = detector.detect(pil_image, conf_threshold=0.3)
            
            for det in results:
                x1, y1, x2, y2 = det['bbox']
                conf = det['confidence']
                print(f"Air defense at ({x1}, {y1}, {x2}, {y2}) with {conf:.2%} confidence")
        """
        # Handle single image vs batch
        is_single_image = isinstance(image, (Image.Image, str))
        
        # Convert string paths to PIL images if needed
        if isinstance(image, str):
            # Single file path
            image = Image.open(image)
        elif isinstance(image, list) and len(image) > 0 and isinstance(image[0], str):
            # List of file paths
            image = [Image.open(path) for path in image]
        
        # YOLO can handle PIL images directly - don't convert to numpy!
        # Pass single image directly, not in a list
        if is_single_image:
            results = self.model.predict(
                image,  # Pass directly, not [image]
                conf=conf_threshold,
                iou=iou_threshold,
                device=self.device,
                verbose=False
            )
        else:
            results = self.model.predict(
                image,  # Already a list
                conf=conf_threshold,
                iou=iou_threshold,
                device=self.device,
                verbose=False
            )
        
        # Parse results
        all_detections = []
        for result in results:
            detections = []
            for box in result.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
                confidence = float(box.conf[0].cpu().numpy())
                
                detection = {
                    'bbox': (x1, y1, x2, y2),
                    'confidence': confidence,
                    'center': ((x1 + x2) // 2, (y1 + y2) // 2),
                    'area': (x2 - x1) * (y2 - y1)
                }
                detections.append(detection)
            
            all_detections.append(detections)
        
        # Return single list if single image was provided
        if is_single_image:
            return all_detections[0]
        else:
            return all_detections
    
    def detect_batch(self, 
                     images: List[Image.Image], 
                     conf_threshold: float = 0.25,
                     iou_threshold: float = 0.45) -> List[List[Dict]]:
        """
        Detect air defenses in multiple images (explicit batch processing)
        
        Args:
            images: List of PIL Images
            conf_threshold: Confidence threshold (0-1)
            iou_threshold: IoU threshold for NMS (0-1)
        
        Returns:
            List of detection lists (one per image)
        """
        return self.detect(images, conf_threshold, iou_threshold)
    
    def get_best_detection(self, 
                          image: Image.Image, 
                          conf_threshold: float = 0.25) -> Union[Dict, None]:
        """
        Get the single best (highest confidence) detection from an image
        
        Args:
            image: PIL Image
            conf_threshold: Minimum confidence threshold
        
        Returns:
            Single detection dict with highest confidence, or None if no detections
        """
        detections = self.detect(image, conf_threshold)
        
        if not detections:
            return None
        
        # Return detection with highest confidence
        return max(detections, key=lambda x: x['confidence'])
    
    def count_air_defenses(self, 
                          image: Image.Image, 
                          conf_threshold: float = 0.25) -> int:
        """
        Count number of air defenses detected in image
        
        Args:
            image: PIL Image
            conf_threshold: Minimum confidence threshold
        
        Returns:
            Number of air defenses detected
        """
        detections = self.detect(image, conf_threshold)
        return len(detections)
    
    def get_info(self) -> Dict:
        """
        Get information about the detector
        
        Returns:
            Dict with model info, device, etc.
        """
        return {
            'device': self.device,
            'model_path': str(self.model.model_path) if hasattr(self.model, 'model_path') else 'unknown',
            'cuda_available': torch.cuda.is_available(),
            'gpu_name': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        }


# Convenience function for quick usage
def detect_air_defenses(image: Union[Image.Image, List[Image.Image]], 
                       model_path: str = 'runs/train/air_defense_detector/weights/best.pt',
                       conf_threshold: float = 0.25) -> Union[List[Dict], List[List[Dict]]]:
    """
    Convenience function for quick detection without creating detector object
    
    Args:
        image: PIL Image or list of PIL Images
        model_path: Path to trained model
        conf_threshold: Confidence threshold (0-1)
    
    Returns:
        Detection results (same format as AirDefenseDetector.detect())
    
    Example:
        from PIL import Image
        from air_defense_api import detect_air_defenses
        
        img = Image.open('screenshot.jpg')
        results = detect_air_defenses(img, conf_threshold=0.3)
    """
    detector = AirDefenseDetector(model_path)
    return detector.detect(image, conf_threshold)


if __name__ == "__main__":
    # Example usage
    print("=" * 60)
    print("🎯 Air Defense Detection API - Example Usage")
    print("=" * 60)
    print()
    print("Example 1: Basic usage")
    print("-" * 60)
    print("""
from PIL import Image
from air_defense_api import AirDefenseDetector

# Initialize detector
detector = AirDefenseDetector('runs/train/air_defense_detector/weights/best.pt')

# Load image
image = Image.open('screenshot.jpg')

# Detect air defenses
results = detector.detect(image, conf_threshold=0.25)

# Process results
for detection in results:
    x1, y1, x2, y2 = detection['bbox']
    confidence = detection['confidence']
    center_x, center_y = detection['center']
    
    print(f"Air defense found at ({x1}, {y1}, {x2}, {y2})")
    print(f"  Confidence: {confidence:.2%}")
    print(f"  Center: ({center_x}, {center_y})")
    """)
    
    print()
    print("Example 2: Batch processing")
    print("-" * 60)
    print("""
from PIL import Image
from air_defense_api import AirDefenseDetector

detector = AirDefenseDetector()

# Load multiple images
images = [
    Image.open('screenshot1.jpg'),
    Image.open('screenshot2.jpg'),
    Image.open('screenshot3.jpg')
]

# Detect in all images
all_results = detector.detect(images)

# Process each image's results
for i, results in enumerate(all_results):
    print(f"Image {i+1}: Found {len(results)} air defenses")
    for det in results:
        print(f"  - Confidence: {det['confidence']:.2%}")
    """)
    
    print()
    print("Example 3: Quick detection (convenience function)")
    print("-" * 60)
    print("""
from PIL import Image
from air_defense_api import detect_air_defenses

image = Image.open('screenshot.jpg')
results = detect_air_defenses(image, conf_threshold=0.3)

print(f"Found {len(results)} air defenses")
    """)
    
    print()
    print("Example 4: Get only the best detection")
    print("-" * 60)
    print("""
from PIL import Image
from air_defense_api import AirDefenseDetector

detector = AirDefenseDetector()
image = Image.open('screenshot.jpg')

# Get highest confidence detection only
best = detector.get_best_detection(image)

if best:
    print(f"Best detection: {best['confidence']:.2%} at {best['center']}")
else:
    print("No air defenses found")
    """)
    
    print()
    print("Example 5: Count air defenses")
    print("-" * 60)
    print("""
from PIL import Image
from air_defense_api import AirDefenseDetector

detector = AirDefenseDetector()
image = Image.open('screenshot.jpg')

count = detector.count_air_defenses(image, conf_threshold=0.25)
print(f"Total air defenses: {count}")
    """)
    
    print()
    print("=" * 60)
    print("📝 Return Format")
    print("=" * 60)
    print("""
Each detection is a dictionary with:
{
    'bbox': (x1, y1, x2, y2),  # Top-left and bottom-right corners
    'confidence': 0.89,         # Confidence score (0-1)
    'center': (512, 384),       # Center point (x, y)
    'area': 12345               # Bounding box area in pixels
}
    """)
