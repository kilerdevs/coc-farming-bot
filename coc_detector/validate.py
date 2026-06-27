"""
Dataset Validation Script
Run this before training to catch common issues
"""

from pathlib import Path
import cv2

def validate_dataset():
    """Comprehensive dataset validation"""
    
    issues = []
    warnings = []
    
    print("=" * 60)
    print("🔍 Dataset Validation")
    print("=" * 60)
    
    # Check directory structure
    print("\n[1/5] Checking directory structure...")
    required_dirs = [
        'dataset/images/train',
        'dataset/images/val',
        'dataset/labels/train',
        'dataset/labels/val'
    ]
    
    for dir_path in required_dirs:
        if not Path(dir_path).exists():
            issues.append(f"Missing directory: {dir_path}")
        else:
            print(f"  ✓ {dir_path}")
    
    if issues:
        print("\n❌ Directory structure issues found:")
        for issue in issues:
            print(f"  - {issue}")
        return False
    
    # Count files
    print("\n[2/5] Counting files...")
    train_imgs = list(Path('dataset/images/train').glob('*.jpg')) + \
                 list(Path('dataset/images/train').glob('*.png'))
    train_labels = list(Path('dataset/labels/train').glob('*.txt'))
    val_imgs = list(Path('dataset/images/val').glob('*.jpg')) + \
               list(Path('dataset/images/val').glob('*.png'))
    val_labels = list(Path('dataset/labels/val').glob('*.txt'))
    
    print(f"  Training images: {len(train_imgs)}")
    print(f"  Training labels: {len(train_labels)}")
    print(f"  Validation images: {len(val_imgs)}")
    print(f"  Validation labels: {len(val_labels)}")
    
    # Check minimum requirements
    if len(train_imgs) < 10:
        warnings.append(f"Only {len(train_imgs)} training images. Recommended: 15+ for best results")
    if len(val_imgs) < 3:
        warnings.append(f"Only {len(val_imgs)} validation images. Recommended: 5+ for best results")
    
    # Check image-label matching
    print("\n[3/5] Checking image-label pairs...")
    train_missing = []
    for img_path in train_imgs:
        label_path = Path('dataset/labels/train') / (img_path.stem + '.txt')
        if not label_path.exists():
            train_missing.append(img_path.name)
    
    val_missing = []
    for img_path in val_imgs:
        label_path = Path('dataset/labels/val') / (img_path.stem + '.txt')
        if not label_path.exists():
            val_missing.append(img_path.name)
    
    if train_missing:
        issues.append(f"Training images without labels: {', '.join(train_missing[:5])}")
        if len(train_missing) > 5:
            issues.append(f"  ... and {len(train_missing) - 5} more")
    else:
        print("  ✓ All training images have labels")
    
    if val_missing:
        issues.append(f"Validation images without labels: {', '.join(val_missing[:5])}")
        if len(val_missing) > 5:
            issues.append(f"  ... and {len(val_missing) - 5} more")
    else:
        print("  ✓ All validation images have labels")
    
    # Validate label format
    print("\n[4/5] Validating label format...")
    label_issues = []
    
    for label_path in (train_labels + val_labels)[:10]:  # Check first 10
        with open(label_path, 'r') as f:
            lines = f.readlines()
            for i, line in enumerate(lines):
                parts = line.strip().split()
                if len(parts) != 5:
                    label_issues.append(f"{label_path.name} line {i+1}: Expected 5 values, got {len(parts)}")
                else:
                    try:
                        class_id = int(parts[0])
                        if class_id != 0:
                            label_issues.append(f"{label_path.name} line {i+1}: Class ID should be 0, got {class_id}")
                        
                        coords = [float(x) for x in parts[1:]]
                        for coord in coords:
                            if not (0 <= coord <= 1):
                                label_issues.append(f"{label_path.name} line {i+1}: Coordinates must be 0-1")
                                break
                    except ValueError:
                        label_issues.append(f"{label_path.name} line {i+1}: Invalid number format")
    
    if label_issues:
        print(f"  ⚠️  Found {len(label_issues)} label format issues (showing first 5):")
        for issue in label_issues[:5]:
            print(f"     - {issue}")
        warnings.extend(label_issues)
    else:
        print("  ✓ Label format looks good")
    
    # Check image quality
    print("\n[5/5] Checking image quality...")
    for img_path in (train_imgs + val_imgs)[:5]:  # Check first 5
        img = cv2.imread(str(img_path))
        if img is None:
            issues.append(f"Cannot read image: {img_path.name}")
        else:
            h, w = img.shape[:2]
            if w < 100 or h < 100:
                warnings.append(f"{img_path.name}: Very small ({w}x{h}). May affect detection quality")
    
    print("  ✓ Image quality check complete")
    
    # Summary
    print("\n" + "=" * 60)
    print("📊 VALIDATION SUMMARY")
    print("=" * 60)
    
    if issues:
        print("\n❌ CRITICAL ISSUES (must fix before training):")
        for issue in issues:
            print(f"  - {issue}")
        print("\nPlease fix these issues before training.")
        return False
    else:
        print("\n✓ No critical issues found!")
    
    if warnings:
        print(f"\n⚠️  WARNINGS ({len(warnings)} total, showing first 5):")
        for warning in warnings[:5]:
            print(f"  - {warning}")
        print("\nThese won't prevent training but may affect quality.")
    else:
        print("\n✓ No warnings!")
    
    # Recommendations
    print("\n💡 RECOMMENDATIONS:")
    total_imgs = len(train_imgs) + len(val_imgs)
    
    if total_imgs < 20:
        print(f"  - You have {total_imgs} images total. Consider adding more for better accuracy.")
        print(f"  - Target: 20-25 images minimum, 50+ for best results")
    elif total_imgs < 50:
        print(f"  - You have {total_imgs} images. This should work well!")
        print(f"  - For even better results, consider adding more to reach 50+")
    else:
        print(f"  - Excellent! You have {total_imgs} images. This should train very well!")
    
    ratio = len(train_imgs) / (len(train_imgs) + len(val_imgs)) if (len(train_imgs) + len(val_imgs)) > 0 else 0
    if ratio < 0.75:
        print(f"  - Training/validation ratio is {ratio:.1%}. Consider moving more images to training.")
    elif ratio > 0.9:
        print(f"  - Training/validation ratio is {ratio:.1%}. Consider adding more validation images.")
    else:
        print(f"  - Training/validation ratio ({ratio:.1%}) looks good!")
    
    print("\n✓ Dataset is ready for training!")
    print("  Run: python train_air_defense.py")
    
    return True

if __name__ == "__main__":
    print()
    success = validate_dataset()
    print("\n" + "=" * 60)
    
    if success:
        print("🎯 Ready to train! Run: python train_air_defense.py")
    else:
        print("⚠️  Please fix the issues above before training")
    print("=" * 60)
    print()