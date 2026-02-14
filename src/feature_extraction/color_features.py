import os
import cv2
import numpy as np
import argparse

def extract_color_features(object_name):
    img_dir = os.path.join("data", "processed", object_name)
    mask_dir = os.path.join("data", "masks", object_name)
    feature_dir = os.path.join("features", object_name)

    if not os.path.exists(img_dir) or not os.path.exists(mask_dir):
        print("❌ Required folders not found")
        print("   Ensure segment_object.py completed successfully")
        return

    os.makedirs(feature_dir, exist_ok=True)

    images = [f for f in os.listdir(img_dir) if f.endswith("_nobg.png")]

    if not images:
        print("❌ No processed images found")
        return

    all_features = []
    processed_count = 0

    print(f"🎨 Extracting color features from {len(images)} images...")
    print("=" * 60)

    for img_name in images:
        img_path = os.path.join(img_dir, img_name)
        mask_name = img_name.replace("_nobg.png", "_mask.png")
        mask_path = os.path.join(mask_dir, mask_name)

        # Check mask exists (might be rejected during segmentation)
        if not os.path.exists(mask_path):
            print(f"⚠️ Skipping {img_name}: No mask (rejected during segmentation)")
            continue

        img = cv2.imread(img_path)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

        if img is None or mask is None:
            print(f"⚠️ Skipping {img_name}")
            continue

        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

        # CRITICAL: Compute HSV histogram ONLY on masked pixels
        # WHY: Background colors must never influence the learned signature
        # The mask ensures we analyze only object pixels
        hist = cv2.calcHist(
            [hsv],
            channels=[0, 1],
            mask=mask,  # This is the key - only object pixels counted
            histSize=[30, 32],
            ranges=[0, 180, 0, 256]
        )

        hist = cv2.normalize(hist, hist).flatten()
        all_features.append(hist)
        processed_count += 1
        print(f"✅ Processed: {img_name}")

    if processed_count == 0:
        print("❌ No valid samples processed")
        return

    all_features = np.array(all_features, dtype=np.float32)

    out_path = os.path.join(feature_dir, "color.npy")
    np.save(out_path, all_features)

    print("=" * 60)
    print(f"✅ Color features saved to {out_path}")
    print(f"📊 Feature shape: {all_features.shape}")
    print(f"   Processed {processed_count} masked images")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract color features from MASKED object images")
    parser.add_argument("--object", required=True, help="Object name (e.g., apple)")
    args = parser.parse_args()

    extract_color_features(args.object)