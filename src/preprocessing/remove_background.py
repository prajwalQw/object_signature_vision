import os
import cv2
import argparse
from rembg import remove

def remove_background(object_name):
    input_dir = os.path.join("data", "raw", object_name)
    output_dir = os.path.join("data", "processed", object_name)

    if not os.path.exists(input_dir):
        print(f"❌ Input folder not found: {input_dir}")
        return

    os.makedirs(output_dir, exist_ok=True)

    images = [f for f in os.listdir(input_dir) if f.lower().endswith((".jpg", ".png"))]

    if not images:
        print("❌ No images found for background removal")
        return

    print(f"🧹 Removing background for {len(images)} images...")

    for img_name in images:
        img_path = os.path.join(input_dir, img_name)
        img = cv2.imread(img_path)

        if img is None:
            print(f"⚠️ Skipping unreadable image: {img_name}")
            continue

        # rembg expects RGB
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        result = remove(img_rgb)

        # Convert back to BGR for OpenCV saving
        result_bgr = cv2.cvtColor(result, cv2.COLOR_RGB2BGR)

        out_name = os.path.splitext(img_name)[0] + "_nobg.png"
        out_path = os.path.join(output_dir, out_name)

        cv2.imwrite(out_path, result_bgr)
        print(f"✅ Saved: {out_path}")

    print("🎯 Background removal completed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Remove background from object images")
    parser.add_argument("--object", required=True, help="Object name (e.g., apple)")
    args = parser.parse_args()

    remove_background(args.object)