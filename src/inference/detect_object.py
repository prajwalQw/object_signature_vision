import cv2
import os
import json
import numpy as np
import torch
import clip
from PIL import Image
from skimage.feature import local_binary_pattern

# =========================================================
# GLOBAL CONFIG
# =========================================================
DEVICE = "cpu"

FINAL_SCORE_THRESHOLD = 0.80      # 80% confidence required
SEMANTIC_THRESHOLD = 0.70         # semantic must agree
FOREGROUND_RATIO_MIN = 0.02       # minimum foreground (too little = empty)
FOREGROUND_RATIO_MAX = 0.85       # maximum foreground (too much = background)
MIN_CONTOUR_AREA = 2000           # minimum object size in pixels
FRAME_SKIP = 10                   # recognition FPS control

# =========================================================
# HAND/FINGER REJECTION THRESHOLDS (CRITICAL)
# =========================================================
# These geometric properties distinguish objects from hands/fingers
MIN_SOLIDITY_DETECT = 0.60        # Fingers have low solidity (concave)
MIN_EXTENT_DETECT = 0.40          # Thin shapes (fingers) have low extent
MAX_ASPECT_RATIO = 3.5            # Reject very elongated shapes
MIN_CIRCULARITY = 0.15            # Extremely non-circular = likely fingers

# =========================================================
# LOAD MODELS ONCE (CRITICAL FOR PERFORMANCE)
# =========================================================
CLIP_MODEL, CLIP_PREPROCESS = clip.load("ViT-B/32", device=DEVICE)
CLIP_MODEL.eval()

# =========================================================
# UTILITY FUNCTIONS
# =========================================================
def cosine_similarity(a, b):
    if a is None or b is None:
        return 0.0
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-6))


def extract_semantic(img):
    with torch.no_grad():
        image = Image.fromarray(img).convert("RGB")
        inp = CLIP_PREPROCESS(image).unsqueeze(0)
        emb = CLIP_MODEL.encode_image(inp)
        emb = emb / emb.norm(dim=-1, keepdim=True)
    return emb.cpu().numpy().flatten()


def extract_color(img, mask):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist(
        [hsv], [0, 1], mask,
        [30, 32], [0, 180, 0, 256]
    )
    return cv2.normalize(hist, hist).flatten()


def extract_texture(img, mask):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.bitwise_and(gray, gray, mask=mask)

    lbp = local_binary_pattern(gray, 16, 2, method="uniform")
    hist, _ = np.histogram(lbp[mask > 0], bins=59, range=(0, 59))

    hist = hist.astype("float")
    return hist / (hist.sum() + 1e-6)


def extract_shape(mask):
    contours, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if not contours:
        return None

    cnt = max(contours, key=cv2.contourArea)

    area = cv2.contourArea(cnt)
    peri = cv2.arcLength(cnt, True)

    x, y, w, h = cv2.boundingRect(cnt)
    aspect = w / float(h + 1e-6)

    extent = area / (w * h + 1e-6)

    hull = cv2.convexHull(cnt)
    solidity = area / (cv2.contourArea(hull) + 1e-6)

    hu = cv2.HuMoments(cv2.moments(cnt)).flatten()

    return np.array([area, peri, aspect, extent, solidity, *hu], dtype=np.float32)


def is_hand_or_finger(mask):
    """
    CRITICAL HAND/FINGER REJECTION LOGIC
    
    WHY: This function prevents hands and fingers from being detected as objects.
    
    Hands and fingers have distinctive geometric properties:
    1. Low solidity (lots of concavity between fingers)
    2. Low extent (don't fill bounding box well)
    3. Extreme aspect ratios (fingers are long and thin)
    4. Complex perimeter relative to area
    
    Returns: (is_hand, reason)
    """
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if not contours:
        return True, "No contour"
    
    cnt = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(cnt)
    peri = cv2.arcLength(cnt, True)
    
    # Check 1: Minimum area
    if area < MIN_CONTOUR_AREA:
        return True, f"Too small ({area:.0f})"
    
    # Check 2: Solidity (compactness)
    # WHY: Hands have fingers spread out, creating concave regions
    # Objects are typically more convex/solid
    hull = cv2.convexHull(cnt)
    hull_area = cv2.contourArea(hull)
    solidity = area / (hull_area + 1e-6)
    
    if solidity < MIN_SOLIDITY_DETECT:
        return True, f"Low solidity ({solidity:.2f}) - likely fingers"
    
    # Check 3: Extent (how well it fills bounding box)
    # WHY: Fingers don't fill their bounding box well
    x, y, w, h = cv2.boundingRect(cnt)
    bbox_area = w * h
    extent = area / (bbox_area + 1e-6)
    
    if extent < MIN_EXTENT_DETECT:
        return True, f"Low extent ({extent:.2f}) - sparse shape"
    
    # Check 4: Aspect ratio
    # WHY: Fingers are very elongated (high aspect ratio)
    aspect = max(w, h) / float(min(w, h) + 1e-6)
    
    if aspect > MAX_ASPECT_RATIO:
        return True, f"Extreme aspect ratio ({aspect:.1f}) - elongated"
    
    # Check 5: Circularity (4π*area / perimeter²)
    # WHY: Fingers have complex perimeter relative to area
    circularity = 4 * np.pi * area / (peri * peri + 1e-6)
    
    if circularity < MIN_CIRCULARITY:
        return True, f"Too irregular ({circularity:.2f})"
    
    # Passed all checks - not a hand/finger
    return False, "Valid object shape"


def improved_foreground_mask(frame):
    """
    Enhanced background removal for detection
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    
    mask1 = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
        cv2.THRESH_BINARY, 21, 5
    )
    
    s_channel = hsv[:, :, 1]
    _, mask2 = cv2.threshold(s_channel, 30, 255, cv2.THRESH_BINARY)
    
    mask = cv2.bitwise_or(mask1, mask2)
    
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)
    
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if not contours:
        return np.zeros_like(gray)
    
    valid_contours = [cnt for cnt in contours if cv2.contourArea(cnt) > MIN_CONTOUR_AREA]
    
    if not valid_contours:
        return np.zeros_like(gray)
    
    mask = np.zeros_like(gray)
    largest_contour = max(valid_contours, key=cv2.contourArea)
    cv2.drawContours(mask, [largest_contour], -1, 255, -1)
    
    return mask


def is_valid_foreground(mask, frame_shape):
    """
    Validate foreground mask quality
    """
    foreground_ratio = np.count_nonzero(mask) / mask.size
    
    if foreground_ratio < FOREGROUND_RATIO_MIN:
        return False
    
    if foreground_ratio > FOREGROUND_RATIO_MAX:
        return False
    
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return False
    
    largest = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(largest)
    
    if area < MIN_CONTOUR_AREA:
        return False
    
    x, y, w, h = cv2.boundingRect(largest)
    bbox_area = w * h
    extent = area / (bbox_area + 1e-6)
    
    if extent < 0.3:
        return False
    
    return True


# =========================================================
# MAIN DETECTION LOOP
# =========================================================
def detect():
    # Load signatures
    signatures = []
    for f in os.listdir("signatures"):
        if f.endswith("_signature.json"):
            with open(os.path.join("signatures", f)) as jf:
                signatures.append(json.load(jf))

    if not signatures:
        print("❌ No signatures found")
        return

    cap = cv2.VideoCapture(0)
    frame_id = 0
    last_label = "Detecting..."

    print("🎥 Live Object Recognition (Press Q to quit)")
    print("=" * 60)
    print("✅ Hand/finger rejection: ACTIVE")
    print("✅ Background rejection: ACTIVE")
    print("✅ Confidence threshold: 80%")
    print("=" * 60)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_id += 1
        display = frame.copy()

        # Get foreground mask
        mask = improved_foreground_mask(frame)
        
        # Validate if this is a real object (not background)
        if not is_valid_foreground(mask, frame.shape):
            last_label = "Unknown"
        else:
            # CRITICAL: Check if this is a hand/finger BEFORE feature extraction
            # WHY: No point computing features if we know it's a hand
            is_hand, hand_reason = is_hand_or_finger(mask)
            
            if is_hand:
                last_label = "Unknown"  # Don't show the reason to user
                # Optionally log for debugging:
                # print(f"Frame {frame_id}: Rejected - {hand_reason}")
            else:
                # Not a hand - proceed with recognition
                if frame_id % FRAME_SKIP == 0:
                    sem = extract_semantic(frame)
                    col = extract_color(frame, mask)
                    tex = extract_texture(frame, mask)
                    shp = extract_shape(mask)

                    if shp is None or col is None or tex is None or sem is None:
                        last_label = "Unknown"
                    else:
                        best_score = 0.0
                        best_object = "Unknown"

                        for sig in signatures:
                            s_sem = cosine_similarity(
                                sem, np.array(sig["semantic"]["mean"])
                            )
                            if s_sem < SEMANTIC_THRESHOLD:
                                continue

                            s_col = cosine_similarity(
                                col, np.array(sig["color"]["mean"])
                            )
                            s_tex = cosine_similarity(
                                tex, np.array(sig["texture"]["mean"])
                            )
                            s_shp = cosine_similarity(
                                shp, np.array(sig["shape"]["mean"])
                            )

                            score = (
                                0.40 * s_sem +
                                0.25 * s_shp +
                                0.20 * s_col +
                                0.15 * s_tex
                            )

                            if score > best_score:
                                best_score = score
                                best_object = sig["object_name"]

                        # Final threshold check
                        if best_score < FINAL_SCORE_THRESHOLD:
                            last_label = "Unknown"
                        else:
                            # Only show object name (no confidence score)
                            last_label = best_object

        # Display
        cv2.putText(
            display,
            last_label,
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

        cv2.imshow("Object Recognition", display)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    detect()