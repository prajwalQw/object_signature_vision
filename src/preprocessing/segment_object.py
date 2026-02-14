import os
import cv2
import argparse
import numpy as np

# =========================================================
# SEGMENTATION QUALITY THRESHOLDS
# =========================================================
# These ensure we only accept clean object masks during training
MIN_CONTOUR_AREA = 2000      # Reject tiny blobs
MIN_SOLIDITY = 0.7           # Reject irregular/finger-like shapes
MIN_EXTENT = 0.4             # Reject sparse contours
MAX_CONTOURS_ALLOWED = 1     # Only ONE main object allowed

# GrabCut parameters
GRABCUT_ITERATIONS = 5       # More iterations = better segmentation


def validate_mask_quality(mask):
    """
    Enforce foreground purity - reject masks with hands/fingers/noise
    
    WHY: This is the CRITICAL defense against learning hands or background.
    We check geometric properties that objects have but hands/fingers don't.
    
    Returns: (is_valid, reason)
    """
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if not contours:
        return False, "No contour found"
    
    # Check 1: Only ONE main contour allowed
    # WHY: Multiple contours = fingers + object, or noise
    significant_contours = [c for c in contours if cv2.contourArea(c) > MIN_CONTOUR_AREA]
    
    if len(significant_contours) == 0:
        return False, "No significant contour (too small)"
    
    if len(significant_contours) > MAX_CONTOURS_ALLOWED:
        return False, f"Multiple contours detected ({len(significant_contours)}). Likely fingers/hands present."
    
    # Work with the largest contour
    cnt = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(cnt)
    
    # Check 2: Minimum area
    # WHY: Tiny objects are usually noise or partial captures
    if area < MIN_CONTOUR_AREA:
        return False, f"Contour too small ({area:.0f} < {MIN_CONTOUR_AREA})"
    
    # Check 3: Solidity (area / convex hull area)
    # WHY: Fingers have low solidity (lots of concavity)
    # Objects are typically more compact/solid
    hull = cv2.convexHull(cnt)
    hull_area = cv2.contourArea(hull)
    solidity = area / (hull_area + 1e-6)
    
    if solidity < MIN_SOLIDITY:
        return False, f"Low solidity ({solidity:.2f}). Shape too irregular (fingers?)."
    
    # Check 4: Extent (area / bounding box area)
    # WHY: Thin finger-like shapes have low extent
    x, y, w, h = cv2.boundingRect(cnt)
    bbox_area = w * h
    extent = area / (bbox_area + 1e-6)
    
    if extent < MIN_EXTENT:
        return False, f"Low extent ({extent:.2f}). Shape too sparse."
    
    return True, "Valid object mask"


def grabcut_segmentation(img):
    """
    Use GrabCut with automatic ROI initialization
    
    WHY: GrabCut provides much better object/background separation than
    simple thresholding. It learns color models and refines boundaries.
    
    The ROI is the entire image since we already cropped to ROI during capture.
    """
    h, w = img.shape[:2]
    
    # Initialize mask
    mask = np.zeros((h, w), np.uint8)
    
    # Background and foreground models (required by GrabCut)
    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    
    # Use center 80% as probable foreground
    # Edges are likely to be background artifacts from cropping
    margin = 0.1
    x1 = int(w * margin)
    y1 = int(h * margin)
    x2 = int(w * (1 - margin))
    y2 = int(h * (1 - margin))
    
    rect = (x1, y1, x2 - x1, y2 - y1)
    
    # Run GrabCut
    # WHY: Multiple iterations improve segmentation quality
    cv2.grabCut(
        img, 
        mask, 
        rect, 
        bgd_model, 
        fgd_model, 
        GRABCUT_ITERATIONS, 
        cv2.GC_INIT_WITH_RECT
    )
    
    # Create binary mask (foreground only)
    # GrabCut outputs: 0=BG, 1=FG, 2=Probable BG, 3=Probable FG
    binary_mask = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype('uint8')
    
    return binary_mask


def segment_object(object_name):
    input_dir = os.path.join("data", "processed", object_name)
    output_dir = os.path.join("data", "masks", object_name)

    if not os.path.exists(input_dir):
        print(f"❌ Processed images not found: {input_dir}")
        return

    os.makedirs(output_dir, exist_ok=True)

    images = [f for f in os.listdir(input_dir) if f.endswith("_nobg.png")]

    if not images:
        print("❌ No processed images found for segmentation")
        return

    print(f"✂️ Segmenting {len(images)} images with GrabCut...")
    print("=" * 60)

    valid_count = 0
    rejected_count = 0

    for img_name in images:
        img_path = os.path.join(input_dir, img_name)
        img = cv2.imread(img_path)

        if img is None:
            print(f"⚠️ Skipping unreadable image: {img_name}")
            continue

        # Apply GrabCut segmentation
        mask = grabcut_segmentation(img)
        
        # Morphological cleanup
        # WHY: Remove small holes and smooth edges
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
        
        # CRITICAL: Validate mask quality
        # This is where we reject hands, fingers, and bad captures
        is_valid, reason = validate_mask_quality(mask)
        
        if not is_valid:
            print(f"❌ REJECTED {img_name}: {reason}")
            rejected_count += 1
            continue
        
        # Mask passed all quality checks - save it
        out_name = img_name.replace("_nobg.png", "_mask.png")
        out_path = os.path.join(output_dir, out_name)

        cv2.imwrite(out_path, mask)
        print(f"✅ Valid mask saved: {out_path}")
        valid_count += 1

    print("=" * 60)
    print(f"🎯 Segmentation completed")
    print(f"   Valid masks: {valid_count}")
    print(f"   Rejected: {rejected_count}")
    
    if valid_count < 3:
        print("\n⚠️  WARNING: Too few valid samples!")
        print("   Ensure object is clearly visible and hands are outside ROI")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Segment object with GrabCut and quality validation")
    parser.add_argument("--object", required=True, help="Object name (e.g., apple)")
    args = parser.parse_args()

    segment_object(args.object)