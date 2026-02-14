import os
import cv2
import numpy as np
import argparse
from skimage.feature import local_binary_pattern

def extract_texture_features(object_name):
    img_dir = os.path.join("data", "processed", object_name)
    mask_dir = os.path.join("data", "masks", object_name)
    feature_dir = os.path.join("features", object_name)

    if not os.path.exists(img_dir) or not os.path.exists(mask_dir):
        print("❌ Required folders not found")
        return

    os.makedirs(feature_dir, exist_ok=True)

    images = [f for f in os.listdir(img_dir) if f.endswith("_nobg.png")]

    if not images:
        print("❌ No processed images found")
        return

    all_features = []
    processed_count = 0

    print(f"🧵 Extracting texture features from {len(images)} images...")
    print("=" * 60)

    for img_name in images:
        img_path = os.path.join(img_dir, img_name)
        mask_name = img_name.replace("_nobg.png", "_mask.png")
        mask_path = os.path.join(mask_dir, mask_name)

        # Check mask exists
        if not os.path.exists(mask_path):
            print(f"⚠️ Skipping {img_name}: No mask")
            continue

        img = cv2.imread(img_path)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

        if img is None or mask is None:
            print(f"⚠️ Skipping {img_name}")
            continue

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # CRITICAL: Apply mask to grayscale BEFORE LBP computation
        # WHY: LBP must analyze only object texture, not background
        gray_masked = cv2.bitwise_and(gray, gray, mask=mask)

        # LBP parameters
        radius = 2
        n_points = 8 * radius

        # Compute LBP on masked image
        lbp = local_binary_pattern(
            gray_masked,
            n_points,
            radius,
            method="uniform"
        )

        # CRITICAL: Histogram computed ONLY from masked pixels
        # WHY: We extract texture ONLY from object, never from background
        # This is enforced by lbp[mask > 0] indexing
        n_bins = 59
        hist, _ = np.histogram(
            lbp[mask > 0],  # Only pixels where mask is non-zero
            bins=n_bins,
            range=(0, n_bins)
        )
        
        hist = hist.astype("float")
        hist /= (hist.sum() + 1e-6)  # normalize

        all_features.append(hist)
        processed_count += 1
        print(f"✅ Processed: {img_name}")

    if processed_count == 0:
        print("❌ No valid samples processed")
        return

    all_features = np.array(all_features, dtype=np.float32)

    out_path = os.path.join(feature_dir, "texture.npy")
    np.save(out_path, all_features)

    print("=" * 60)
    print(f"✅ Texture features saved to {out_path}")
    print(f"📊 Feature shape: {all_features.shape}")
    print(f"   Processed {processed_count} masked images")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract texture features from MASKED object images")
    parser.add_argument("--object", required=True, help="Object name (e.g., apple)")
    args = parser.parse_args()

    extract_texture_features(args.object)