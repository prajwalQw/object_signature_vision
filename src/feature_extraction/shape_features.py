import os
import cv2
import numpy as np
import argparse

def extract_shape_features(object_name):
    mask_dir = os.path.join("data", "masks", object_name)
    feature_dir = os.path.join("features", object_name)

    if not os.path.exists(mask_dir):
        print(f"❌ Mask folder not found: {mask_dir}")
        return

    os.makedirs(feature_dir, exist_ok=True)

    masks = [f for f in os.listdir(mask_dir) if f.endswith("_mask.png")]

    if not masks:
        print("❌ No mask images found")
        return

    all_features = []
    processed_count = 0

    print(f"🔍 Extracting shape features from {len(masks)} masks...")
    print("=" * 60)

    for mask_name in masks:
        mask_path = os.path.join(mask_dir, mask_name)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

        if mask is None:
            print(f"⚠️ Skipping unreadable mask: {mask_name}")
            continue

        # Find contours
        # WHY: Shape features are INHERENTLY mask-based
        # We compute geometry from the validated object mask
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            print(f"⚠️ No contour found in {mask_name}")
            continue

        cnt = max(contours, key=cv2.contourArea)

        # Shape descriptors - all computed from mask contour
        area = cv2.contourArea(cnt)
        perimeter = cv2.arcLength(cnt, True)

        x, y, w, h = cv2.boundingRect(cnt)
        aspect_ratio = w / float(h)

        rect_area = w * h
        extent = area / rect_area if rect_area > 0 else 0

        hull = cv2.convexHull(cnt)
        hull_area = cv2.contourArea(hull)
        solidity = area / hull_area if hull_area > 0 else 0

        moments = cv2.moments(cnt)
        hu = cv2.HuMoments(moments).flatten()

        feature_vector = [
            area,
            perimeter,
            aspect_ratio,
            extent,
            solidity,
            *hu
        ]

        all_features.append(feature_vector)
        processed_count += 1
        print(f"✅ Processed: {mask_name}")

    if processed_count == 0:
        print("❌ No valid masks processed")
        return

    all_features = np.array(all_features, dtype=np.float32)

    out_path = os.path.join(feature_dir, "shape.npy")
    np.save(out_path, all_features)

    print("=" * 60)
    print(f"✅ Shape features saved to {out_path}")
    print(f"📊 Feature shape: {all_features.shape}")
    print(f"   Processed {processed_count} masks")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract shape features from validated object masks")
    parser.add_argument("--object", required=True, help="Object name (e.g., apple)")
    args = parser.parse_args()

    extract_shape_features(args.object)