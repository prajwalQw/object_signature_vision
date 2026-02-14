import cv2
import os
import argparse

# =========================================================
# ROI CONFIGURATION - CRITICAL FOR HAND/BACKGROUND REJECTION
# =========================================================
# These values define a center rectangle where ONLY the object should be placed
# Hands may appear outside this ROI but will NOT be saved
ROI_WIDTH_RATIO = 0.4   # 40% of frame width
ROI_HEIGHT_RATIO = 0.4  # 40% of frame height

def get_roi_bounds(frame_shape):
    """
    Calculate center ROI bounds to enforce object-only capture
    
    WHY: This prevents hands, fingers, and background from entering training data.
    The user must place the object inside this box. Anything outside is ignored.
    """
    h, w = frame_shape[:2]
    
    roi_w = int(w * ROI_WIDTH_RATIO)
    roi_h = int(h * ROI_HEIGHT_RATIO)
    
    # Center the ROI
    x1 = (w - roi_w) // 2
    y1 = (h - roi_h) // 2
    x2 = x1 + roi_w
    y2 = y1 + roi_h
    
    return x1, y1, x2, y2


def capture_images(object_name, camera_id=0, save_count=4):
    save_dir = os.path.join("data", "raw", object_name)
    os.makedirs(save_dir, exist_ok=True)

    cap = cv2.VideoCapture(camera_id)

    if not cap.isOpened():
        print("❌ Error: Camera not accessible")
        return

    print("📸 Live camera started")
    print("=" * 60)
    print("⚠️  IMPORTANT: Place object INSIDE the green box")
    print("⚠️  Keep hands OUTSIDE the box")
    print("=" * 60)
    print("➡ Press SPACE to capture image")
    print("➡ Press Q to quit")

    captured = 0
    
    # Get first frame to determine ROI
    ret, frame = cap.read()
    if not ret:
        print("❌ Failed to read initial frame")
        return
    
    x1, y1, x2, y2 = get_roi_bounds(frame.shape)

    while True:
        ret, frame = cap.read()
        if not ret:
            print("❌ Failed to read frame")
            break

        display = frame.copy()
        
        # Draw ROI rectangle - this is where the object MUST be
        cv2.rectangle(display, (x1, y1), (x2, y2), (0, 255, 0), 3)
        
        # Add instruction overlay
        cv2.putText(
            display,
            "Place object INSIDE box (hands outside)",
            (20, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )
        
        cv2.putText(
            display,
            f"Captured: {captured}/{save_count}",
            (20, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

        cv2.imshow("Live Capture - ROI Mode", display)
        key = cv2.waitKey(1) & 0xFF

        if key == ord(' '):
            # CRITICAL: Save ONLY the ROI region, not the full frame
            # This physically prevents hands and background from being saved
            roi_frame = frame[y1:y2, x1:x2].copy()
            
            filename = f"angle_{captured * 90}.jpg"
            filepath = os.path.join(save_dir, filename)
            cv2.imwrite(filepath, roi_frame)
            
            print(f"✅ Saved ROI crop: {filepath}")
            print(f"   Size: {roi_frame.shape[1]}x{roi_frame.shape[0]}")
            captured += 1

            if captured >= save_count:
                print("🎯 Required images captured")
                print("=" * 60)
                print("✅ All captures contain ONLY the ROI region")
                print("✅ Hands and background excluded by design")
                print("=" * 60)
                break

        elif key == ord('q'):
            print("🛑 Capture stopped by user")
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Capture object images with ROI enforcement")
    parser.add_argument("--object", required=True, help="Object name (e.g., apple)")
    parser.add_argument("--camera", type=int, default=0, help="Camera ID (default 0)")
    args = parser.parse_args()

    capture_images(args.object, args.camera)