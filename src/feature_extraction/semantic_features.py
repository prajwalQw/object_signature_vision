import os
import argparse
import numpy as np
import torch
import clip
from PIL import Image
import cv2

def extract_semantic_features(object_name):
    img_dir = os.path.join("data", "processed", object_name)
    mask_dir = os.path.join("data", "masks", object_name)  # CRITICAL: Load masks
    feature_dir = os.path.join("features", object_name)

    if not os.path.exists(img_dir):
        print(f"❌ Processed images not found: {img_dir}")
        return
    
    if not os.path.exists(mask_dir):
        print(f"❌ Masks not found: {mask_dir}")
        print("   Run segment_object.py first")
        return

    os.makedirs(feature_dir, exist_ok=True)

    images = [f for f in os.listdir(img_dir) if f.endswith("_nobg.png")]

    if not images:
        print("❌ No processed images found")
        return

    device = "cpu"
    model, preprocess = clip.load("ViT-B/32", device=device)
    model.eval()

    all_embeddings = []
    processed_count = 0

    print(f"🧠 Extracting semantic features from {len(images)} images...")
    print("=" * 60)

    with torch.no_grad():
        for img_name in images:
            img_path = os.path.join(img_dir, img_name)
            mask_name = img_name.replace("_nobg.png", "_mask.png")
            mask_path = os.path.join(mask_dir, mask_name)
            
            # Check if corresponding mask exists
            if not os.path.exists(mask_path):
                print(f"⚠️ Skipping {img_name}: No corresponding mask (likely rejected)")
                continue
            
            # Load image and mask
            img = cv2.imread(img_path)
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            
            if img is None or mask is None:
                print(f"⚠️ Skipping {img_name}: Failed to load")
                continue
            
            # CRITICAL: Zero out all background pixels
            # WHY: CLIP must see ONLY the object, never background/hands
            # This creates a black background with only the object visible
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            
            # Create 3-channel mask
            mask_3ch = cv2.cvtColor(mask, cv2.COLOR_GRAY2RGB)
            
            # Apply mask - background becomes black (0,0,0)
            masked_img = cv2.bitwise_and(img_rgb, mask_3ch)
            
            # Convert to PIL for CLIP
            image = Image.fromarray(masked_img)
            image_input = preprocess(image).unsqueeze(0).to(device)

            # Extract CLIP embedding from MASKED image
            embedding = model.encode_image(image_input)
            embedding = embedding / embedding.norm(dim=-1, keepdim=True)

            all_embeddings.append(embedding.cpu().numpy().flatten())
            processed_count += 1
            print(f"✅ Processed: {img_name}")

    if processed_count == 0:
        print("❌ No valid samples processed")
        return

    all_embeddings = np.array(all_embeddings, dtype=np.float32)

    out_path = os.path.join(feature_dir, "semantic.npy")
    np.save(out_path, all_embeddings)

    print("=" * 60)
    print(f"✅ Semantic features saved to {out_path}")
    print(f"📊 Feature shape: {all_embeddings.shape}")
    print(f"   Processed {processed_count} masked images")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract semantic features from MASKED images using CLIP")
    parser.add_argument("--object", required=True, help="Object name (e.g., apple)")
    args = parser.parse_args()

    extract_semantic_features(args.object)