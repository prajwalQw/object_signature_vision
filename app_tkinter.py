import sys
import os
import tkinter as tk
from tkinter import ttk, messagebox, scrolledtext
import cv2
from PIL import Image, ImageTk
import json
import numpy as np
import torch
import clip
from skimage.feature import local_binary_pattern
import time
from datetime import datetime
import threading
import warnings
warnings.filterwarnings("ignore")

# Suppress Windows asyncio errors
if sys.platform == 'win32':
    import asyncio
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

    import asyncio.proactor_events
    original_call_connection_lost = asyncio.proactor_events._ProactorBasePipeTransport._call_connection_lost

    def patched_call_connection_lost(self, exc):
        try:
            original_call_connection_lost(self, exc)
        except Exception:
            pass

    asyncio.proactor_events._ProactorBasePipeTransport._call_connection_lost = patched_call_connection_lost

# =========================================================
# CONFIGURATION
# =========================================================
DEVICE = "cpu"
print("Loading CLIP model...")
CLIP_MODEL, CLIP_PREPROCESS = clip.load("ViT-B/32", device=DEVICE)
CLIP_MODEL.eval()
print("✅ CLIP loaded")

CONFIG = {
    "final_score_threshold": 0.35,
    "foreground_ratio_threshold": 0.005,
    "frame_skip": 3,
    "weights": {
        "semantic": 0.55,
        "shape": 0.20,
        "color": 0.15,
        "texture": 0.10
    }
}

current_signatures = {}
camera_lock = threading.Lock()
is_recognizing = False

# =========================================================
# CAMERA HANDLER
# =========================================================
class CameraHandler:
    def __init__(self):
        self.cap = None
        self.frame = None
        self.running = False
        self.thread = None

    def start(self):
        global is_recognizing
        with camera_lock:
            if self.running:
                return True

            if self.cap:
                self.cap.release()

            self.cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
            if not self.cap.isOpened():
                self.cap = cv2.VideoCapture(0)

            if not self.cap.isOpened():
                return False

            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            self.cap.set(cv2.CAP_PROP_FPS, 30)
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

            for _ in range(5):
                ret, _ = self.cap.read()
                if not ret:
                    return False

            self.running = True
            is_recognizing = True
            self.thread = threading.Thread(target=self._capture_loop, daemon=True)
            self.thread.start()
            return True

    def _capture_loop(self):
        while self.running and is_recognizing:
            with camera_lock:
                if self.cap and self.cap.isOpened():
                    ret, frame = self.cap.read()
                    if ret and frame is not None:
                        self.frame = frame
            time.sleep(0.025)

    def get_frame(self):
        with camera_lock:
            return self.frame.copy() if self.frame is not None else None

    def stop(self):
        global is_recognizing
        is_recognizing = False
        self.running = False

        if self.thread:
            self.thread.join(timeout=0.5)

        with camera_lock:
            if self.cap:
                self.cap.release()
            self.cap = None
            self.frame = None

camera = CameraHandler()

# =========================================================
# PREPROCESSING & FEATURES
# =========================================================
def enhanced_background_removal(frame):
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    l, a, b = cv2.split(lab)
    h, s, v = cv2.split(hsv)

    _, mask_a = cv2.threshold(a, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    _, mask_s = cv2.threshold(s, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    mask = cv2.bitwise_or(mask_a, mask_s)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=3)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        largest = max(contours, key=cv2.contourArea)
        if cv2.contourArea(largest) > 1000:
            mask = np.zeros_like(mask)
            cv2.drawContours(mask, [largest], -1, 255, -1)
        else:
            mask = np.zeros_like(mask)

    return mask

def grabcut_segment(img):
    h, w = img.shape[:2]

    mask = np.zeros((h, w), np.uint8)
    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)

    margin = 0.1
    rect = (
        int(w * margin),
        int(h * margin),
        int(w * (1 - 2 * margin)),
        int(h * (1 - 2 * margin))
    )

    cv2.grabCut(
        img,
        mask,
        rect,
        bgd_model,
        fgd_model,
        5,
        cv2.GC_INIT_WITH_RECT
    )

    mask = np.where(
        (mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD),
        255,
        0
    ).astype("uint8")

    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)

    return mask

def is_valid_training_mask(mask):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        return False

    cnt = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(cnt)

    if area < 2000:
        return False

    hull = cv2.convexHull(cnt)
    hull_area = cv2.contourArea(hull)
    solidity = area / (hull_area + 1e-6)

    x, y, w, h = cv2.boundingRect(cnt)
    extent = area / (w * h + 1e-6)

    if solidity < 0.7 or extent < 0.4:
        return False

    return True

def extract_semantic_features(img_rgb):
    try:
        with torch.no_grad():
            image = Image.fromarray(img_rgb).convert("RGB")
            inp = CLIP_PREPROCESS(image).unsqueeze(0).to(DEVICE)
            emb = CLIP_MODEL.encode_image(inp)
            emb = emb / emb.norm(dim=-1, keepdim=True)
        return emb.cpu().numpy().flatten()
    except:
        return None

def extract_color_features(img_bgr, mask):
    try:
        hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], mask, [45, 48], [0, 180, 0, 256])
        hist = cv2.normalize(hist, hist).flatten()
        return hist
    except:
        return None

def extract_texture_features(img_bgr, mask):
    try:
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        gray_masked = cv2.bitwise_and(gray, gray, mask=mask)

        lbp1 = local_binary_pattern(gray_masked, 8, 1, method="uniform")
        lbp2 = local_binary_pattern(gray_masked, 16, 2, method="uniform")

        hist1, _ = np.histogram(lbp1[mask > 0], bins=10, range=(0, 10))
        hist2, _ = np.histogram(lbp2[mask > 0], bins=18, range=(0, 18))

        hist = np.concatenate([hist1, hist2])
        hist = hist.astype("float") / (hist.sum() + 1e-6)
        return hist
    except:
        return None

def extract_shape_features(mask):
    try:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None

        cnt = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(cnt)
        perimeter = cv2.arcLength(cnt, True)

        x, y, w, h = cv2.boundingRect(cnt)
        aspect_ratio = float(w) / h if h > 0 else 0
        extent = area / (w * h) if (w * h) > 0 else 0

        hull = cv2.convexHull(cnt)
        hull_area = cv2.contourArea(hull)
        solidity = area / hull_area if hull_area > 0 else 0

        circularity = 4 * np.pi * area / (perimeter * perimeter) if perimeter > 0 else 0

        return np.array([area, perimeter, aspect_ratio, extent, solidity, circularity])
    except:
        return None

def cosine_similarity(a, b):
    a = np.array(a).flatten()
    b = np.array(b).flatten()

    if len(a) != len(b):
        return 0.0

    dot = np.dot(a, b)
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)

    if norm_a == 0 or norm_b == 0:
        return 0.0

    return dot / (norm_a * norm_b)

# =========================================================
# CAPTURE TRAINING IMAGES
# =========================================================
def capture_training_images(object_name, num_images):
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        return None, "Cannot access camera"

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    images = []
    window_name = f"Training: {object_name}"

    while len(images) < num_images:
        ret, frame = cap.read()
        if not ret:
            break

        display = frame.copy()
        h, w = display.shape[:2]

        x1, y1 = w // 4, h // 4
        x2, y2 = 3 * w // 4, 3 * h // 4
        cv2.rectangle(display, (x1, y1), (x2, y2), (0, 255, 0), 2)

        cv2.putText(
            display,
            f"Valid: {len(images)}/{num_images}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )
        cv2.putText(
            display,
            "SPACE: Capture | Q: Quit",
            (20, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        cv2.imshow(window_name, display)
        key = cv2.waitKey(1) & 0xFF

        if key == ord(" "):
            roi = frame[y1:y2, x1:x2]
            mask = grabcut_segment(roi)

            if not is_valid_training_mask(mask):
                print("Rejected sample (hand/background)")
                continue

            masked = cv2.bitwise_and(roi, roi, mask=mask)
            images.append(masked.copy())
            print(f"Accepted sample {len(images)}")
        elif key == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()

    if len(images) < 3:
        return None, f"Need at least 3 valid samples, got {len(images)}"

    return images, f"Captured {len(images)} clean samples"

def process_and_extract_features(images):
    all_features = {"semantic": [], "color": [], "texture": [], "shape": []}

    for img in images:
        try:
            mask = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            _, mask = cv2.threshold(mask, 1, 255, cv2.THRESH_BINARY)

            frame_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            semantic = extract_semantic_features(frame_rgb)
            color = extract_color_features(img, mask)
            texture = extract_texture_features(img, mask)
            shape = extract_shape_features(mask)

            if all([semantic is not None, color is not None, texture is not None, shape is not None]):
                all_features["semantic"].append(semantic)
                all_features["color"].append(color)
                all_features["texture"].append(texture)
                all_features["shape"].append(shape)

        except Exception as e:
            print(f"Error processing image: {e}")
            continue

    return all_features

def build_signature(object_name, features):
    if not features["semantic"]:
        return None

    signature = {
        "object_name": object_name,
        "timestamp": datetime.now().isoformat(),
        "num_samples": len(features["semantic"])
    }

    for feat_type in ["semantic", "color", "texture", "shape"]:
        if features[feat_type]:
            feat_array = np.array(features[feat_type])
            signature[feat_type] = {
                "mean": feat_array.mean(axis=0).tolist(),
                "std": feat_array.std(axis=0).tolist(),
                "dim": feat_array.shape[1]
            }

    return signature

def train_object(object_name, num_images):
    if not object_name or object_name.strip() == "":
        return "❌ Please enter an object name"

    object_name = object_name.strip().lower().replace(" ", "_")
    num_images = int(num_images)

    if num_images < 3:
        return "❌ Need at least 3 images"

    try:
        images, status = capture_training_images(object_name, num_images)
        if images is None:
            return f"❌ {status}"

        features = process_and_extract_features(images)
        num_valid = len(features["semantic"])

        if num_valid < 3:
            return f"❌ Only {num_valid} valid images. Need at least 3."

        signature = build_signature(object_name, features)
        if signature is None:
            return "❌ Failed to build signature"

        os.makedirs("signatures", exist_ok=True)
        sig_path = os.path.join("signatures", f"{object_name}_signature.json")
        with open(sig_path, "w") as f:
            json.dump(signature, f, indent=2)

        current_signatures[object_name] = signature

        return f"✅ Training complete!\n📊 {num_valid} images processed\n💾 Saved: {sig_path}"

    except Exception as e:
        return f"❌ Training failed: {str(e)}"

# =========================================================
# RECOGNITION
# =========================================================
def load_all_signatures():
    global current_signatures
    current_signatures = {}

    if not os.path.exists("signatures"):
        return "No signatures"

    for filename in os.listdir("signatures"):
        if filename.endswith("_signature.json"):
            try:
                with open(os.path.join("signatures", filename)) as f:
                    sig = json.load(f)
                    current_signatures[sig["object_name"]] = sig
            except:
                continue

    return f"Loaded: {', '.join(current_signatures.keys())}"

def recognize_frame(frame):
    try:
        mask = enhanced_background_removal(frame)
        foreground_ratio = np.count_nonzero(mask) / mask.size

        if foreground_ratio < CONFIG["foreground_ratio_threshold"]:
            return None, 0.0, {}

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        semantic = extract_semantic_features(frame_rgb)
        color = extract_color_features(frame, mask)
        texture = extract_texture_features(frame, mask)
        shape = extract_shape_features(mask)

        if any(f is None for f in [semantic, color, texture, shape]):
            return None, 0.0, {}

        best_score = 0.0
        best_object = None
        all_scores = {}

        for obj_name, sig in current_signatures.items():
            s_sem = cosine_similarity(semantic, sig["semantic"]["mean"])
            s_color = cosine_similarity(color, sig["color"]["mean"])
            s_texture = cosine_similarity(texture, sig["texture"]["mean"])
            s_shape = cosine_similarity(shape, sig["shape"]["mean"])

            score = (
                CONFIG["weights"]["semantic"] * s_sem +
                CONFIG["weights"]["shape"] * s_shape +
                CONFIG["weights"]["color"] * s_color +
                CONFIG["weights"]["texture"] * s_texture
            )

            all_scores[obj_name] = score

            if score > best_score:
                best_score = score
                best_object = obj_name

        if best_score < CONFIG["final_score_threshold"]:
            return None, best_score, all_scores

        return best_object, best_score, all_scores

    except Exception as e:
        print(f"Recognition error: {e}")
        return None, 0.0, {}

class ObjectRecognitionUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Object Recognition System")
        self.root.geometry("1200x800")
        self.root.resizable(True, True)

        # Modern color scheme - Dark theme
        self.colors = {
            'bg': '#0f172a',
            'card': '#1e293b',
            'accent': '#3b82f6',
            'accent_hover': '#2563eb',
            'success': '#10b981',
            'warning': '#f59e0b',
            'danger': '#ef4444',
            'text': '#f8fafc',
            'text_secondary': '#94a3b8',
            'border': '#334155'
        }

        self.root.configure(bg=self.colors['bg'])

        load_all_signatures()

        self.create_ui()

        self.camera_thread = None
        self.recognition_active = False

    def create_ui(self):
        """Create the main UI with modern styling"""

        # Main container
        main_container = tk.Frame(self.root, bg=self.colors['bg'])
        main_container.pack(fill="both", expand=True, padx=20, pady=20)

        # Header
        header_frame = tk.Frame(main_container, bg=self.colors['bg'])
        header_frame.pack(fill="x", pady=(0, 20))

        title_label = tk.Label(header_frame, 
                              text="Object Recognition System",
                              font=('Helvetica', 24, 'bold'),
                              bg=self.colors['bg'],
                              fg=self.colors['text'])
        title_label.pack(anchor="w")

        subtitle_label = tk.Label(header_frame,
                                 text="AI-powered real-time object detection",
                                 font=('Helvetica', 11),
                                 bg=self.colors['bg'],
                                 fg=self.colors['text_secondary'])
        subtitle_label.pack(anchor="w", pady=(5, 0))

        # Custom styled Notebook
        self.notebook = ttk.Notebook(main_container)
        self.notebook.pack(fill="both", expand=True)

        # Style the notebook
        style = ttk.Style()
        style.theme_use('clam')
        style.configure('TNotebook', background=self.colors['bg'], tabmargins=[2, 5, 2, 0])
        style.configure('TNotebook.Tab', 
                       background=self.colors['card'],
                       foreground=self.colors['text_secondary'],
                       padding=[25, 12],
                       font=('Helvetica', 10, 'bold'))
        style.map('TNotebook.Tab',
                 background=[('selected', self.colors['accent'])],
                 foreground=[('selected', self.colors['text'])],
                 expand=[('selected', [1, 1, 1, 0])])

        # Train tab
        self.train_frame = tk.Frame(self.notebook, bg=self.colors['bg'])
        self.notebook.add(self.train_frame, text="  📚  Train  ")
        self.create_train_tab()

        # Recognize tab
        self.recognize_frame = tk.Frame(self.notebook, bg=self.colors['bg'])
        self.notebook.add(self.recognize_frame, text="  🔍  Recognize  ")
        self.create_recognize_tab()

    def create_train_tab(self):
        """Create modern training tab"""
        # Card container
        card = tk.Frame(self.train_frame, bg=self.colors['card'], padx=40, pady=40)
        card.pack(fill="both", expand=True, padx=20, pady=20)

        # Icon and title
        header = tk.Frame(card, bg=self.colors['card'])
        header.pack(fill="x", pady=(0, 30))

        icon_label = tk.Label(header, text="📚", font=('Helvetica', 48), bg=self.colors['card'])
        icon_label.pack()

        title = tk.Label(header, text="Train New Object", 
                        font=('Helvetica', 20, 'bold'),
                        bg=self.colors['card'],
                        fg=self.colors['text'])
        title.pack(pady=(15, 5))

        desc = tk.Label(header, 
                       text="Capture multiple images to teach the system a new object",
                       font=('Helvetica', 11),
                       bg=self.colors['card'],
                       fg=self.colors['text_secondary'])
        desc.pack()

        # Form container
        form_frame = tk.Frame(card, bg=self.colors['card'])
        form_frame.pack(fill="x", pady=30)

        # Object name input
        name_frame = tk.Frame(form_frame, bg=self.colors['card'])
        name_frame.pack(fill="x", pady=10)

        name_label = tk.Label(name_frame, text="Object Name", 
                             font=('Helvetica', 11, 'bold'),
                             bg=self.colors['card'],
                             fg=self.colors['text'])
        name_label.pack(anchor="w")

        self.obj_name_entry = tk.Entry(name_frame, 
                                      font=('Helvetica', 12),
                                      bg=self.colors['border'],
                                      fg=self.colors['text_secondary'],
                                      insertbackground=self.colors['text'],
                                      relief='flat',
                                      bd=12)
        self.obj_name_entry.pack(fill="x", pady=(8, 0), ipady=3)
        self.obj_name_entry.insert(0, "e.g., coffee_mug, smartphone, keys")

        # Clear placeholder on focus
        def on_focus_in(event):
            if self.obj_name_entry.get() == "e.g., coffee_mug, smartphone, keys":
                self.obj_name_entry.delete(0, 'end')
                self.obj_name_entry.config(fg=self.colors['text'])

        def on_focus_out(event):
            if self.obj_name_entry.get() == "":
                self.obj_name_entry.insert(0, "e.g., coffee_mug, smartphone, keys")
                self.obj_name_entry.config(fg=self.colors['text_secondary'])

        self.obj_name_entry.bind('<FocusIn>', on_focus_in)
        self.obj_name_entry.bind('<FocusOut>', on_focus_out)

        # Number of images
        num_frame = tk.Frame(form_frame, bg=self.colors['card'])
        num_frame.pack(fill="x", pady=10)

        num_label = tk.Label(num_frame, text="Number of Images", 
                            font=('Helvetica', 11, 'bold'),
                            bg=self.colors['card'],
                            fg=self.colors['text'])
        num_label.pack(anchor="w")

        self.num_images_var = tk.IntVar(value=8)
        num_spinbox = tk.Spinbox(num_frame, from_=3, to=20, 
                                textvariable=self.num_images_var,
                                font=('Helvetica', 12),
                                bg=self.colors['border'],
                                fg=self.colors['text'],
                                buttonbackground=self.colors['accent'],
                                relief='flat',
                                bd=8)
        num_spinbox.pack(fill="x", pady=(8, 0), ipady=3)

        # Train button
        self.train_btn = tk.Button(card, 
                                  text="Start Training",
                                  command=self.start_training,
                                  font=('Helvetica', 13, 'bold'),
                                  bg=self.colors['accent'],
                                  fg=self.colors['text'],
                                  activebackground=self.colors['accent_hover'],
                                  activeforeground=self.colors['text'],
                                  relief='flat',
                                  padx=40,
                                  pady=14,
                                  cursor='hand2')
        self.train_btn.pack(pady=20)

        # Status area
        status_frame = tk.Frame(card, bg=self.colors['card'])
        status_frame.pack(fill="both", expand=True, pady=(10, 0))

        status_label = tk.Label(status_frame, text="Status Log",
                               font=('Helvetica', 11, 'bold'),
                               bg=self.colors['card'],
                               fg=self.colors['text'])
        status_label.pack(anchor="w")

        self.train_status = scrolledtext.ScrolledText(status_frame, 
                                                      height=10,
                                                      bg=self.colors['bg'],
                                                      fg=self.colors['text_secondary'],
                                                      font=('Consolas', 10),
                                                      relief='flat',
                                                      padx=12,
                                                      pady=12,
                                                      insertbackground=self.colors['text'])
        self.train_status.pack(fill="both", expand=True, pady=(8, 0))

    def create_recognize_tab(self):
        """Create modern recognition tab"""
        # Main content area
        content = tk.Frame(self.recognize_frame, bg=self.colors['bg'])
        content.pack(fill="both", expand=True, padx=20, pady=20)

        # Control bar
        control_bar = tk.Frame(content, bg=self.colors['card'], padx=25, pady=18)
        control_bar.pack(fill="x", pady=(0, 20))

        control_title = tk.Label(control_bar, text="🔍 Live Recognition",
                                font=('Helvetica', 15, 'bold'),
                                bg=self.colors['card'],
                                fg=self.colors['text'])
        control_title.pack(side="left")

        # Button container
        btn_container = tk.Frame(control_bar, bg=self.colors['card'])
        btn_container.pack(side="right")

        self.start_btn = tk.Button(btn_container,
                                  text="▶  Start",
                                  command=self.start_recognition,
                                  font=('Helvetica', 11, 'bold'),
                                  bg=self.colors['success'],
                                  fg=self.colors['text'],
                                  activebackground='#059669',
                                  relief='flat',
                                  padx=25,
                                  pady=10,
                                  cursor='hand2')
        self.start_btn.pack(side="left", padx=5)

        self.stop_btn = tk.Button(btn_container,
                                 text="⏹  Stop",
                                 command=self.stop_recognition,
                                 font=('Helvetica', 11, 'bold'),
                                 bg=self.colors['warning'],
                                 fg=self.colors['text'],
                                 activebackground='#d97706',
                                 relief='flat',
                                 padx=25,
                                 pady=10,
                                 cursor='hand2',
                                 state="disabled")
        self.stop_btn.pack(side="left", padx=5)

        # Main split view
        main_split = tk.Frame(content, bg=self.colors['bg'])
        main_split.pack(fill="both", expand=True)

        # Left: Video feed
        video_card = tk.Frame(main_split, bg=self.colors['card'], padx=20, pady=20)
        video_card.pack(side="left", fill="both", expand=True)

        video_header = tk.Frame(video_card, bg=self.colors['card'])
        video_header.pack(fill="x", pady=(0, 15))

        video_title = tk.Label(video_header, text="Camera Feed",
                              font=('Helvetica', 13, 'bold'),
                              bg=self.colors['card'],
                              fg=self.colors['text'])
        video_title.pack(side="left")

        self.status_indicator = tk.Label(video_header, text="● Offline",
                                        font=('Helvetica', 10),
                                        bg=self.colors['card'],
                                        fg=self.colors['text_secondary'])
        self.status_indicator.pack(side="right")

        # Video display
        self.video_frame = tk.Frame(video_card, bg=self.colors['bg'], height=480)
        self.video_frame.pack(fill="both", expand=True)
        self.video_frame.pack_propagate(False)

        self.video_label = tk.Label(self.video_frame, bg=self.colors['bg'])
        self.video_label.pack(fill="both", expand=True)

        # Placeholder text
        self.placeholder_label = tk.Label(self.video_frame,
                                         text="📷\nCamera feed will appear here",
                                         font=('Helvetica', 14),
                                         bg=self.colors['bg'],
                                         fg=self.colors['text_secondary'],
                                         justify='center')
        self.placeholder_label.place(relx=0.5, rely=0.5, anchor='center')

        # Right: Results panel
        results_card = tk.Frame(main_split, bg=self.colors['card'], padx=25, pady=25, width=320)
        results_card.pack(side="right", fill="y", padx=(20, 0))
        results_card.pack_propagate(False)

        # Results header
        results_header = tk.Frame(results_card, bg=self.colors['card'])
        results_header.pack(fill="x", pady=(0, 25))

        results_title = tk.Label(results_header, text="Detection Result",
                                font=('Helvetica', 15, 'bold'),
                                bg=self.colors['card'],
                                fg=self.colors['text'])
        results_title.pack(anchor="w")

        # Detection display
        self.detection_frame = tk.Frame(results_card, bg=self.colors['bg'], padx=25, pady=35)
        self.detection_frame.pack(fill="x", pady=(0, 25))

        self.detection_icon = tk.Label(self.detection_frame,
                                      text="🔍",
                                      font=('Helvetica', 52),
                                      bg=self.colors['bg'],
                                      fg=self.colors['text_secondary'])
        self.detection_icon.pack()

        self.detection_label = tk.Label(self.detection_frame,
                                       text="Waiting...",
                                       font=('Helvetica', 17, 'bold'),
                                       bg=self.colors['bg'],
                                       fg=self.colors['text_secondary'])
        self.detection_label.pack(pady=(15, 0))

        self.detection_subtext = tk.Label(self.detection_frame,
                                         text="Point camera at an object",
                                         font=('Helvetica', 10),
                                         bg=self.colors['bg'],
                                         fg=self.colors['text_secondary'])
        self.detection_subtext.pack()

        # Divider
        divider = tk.Frame(results_card, bg=self.colors['border'], height=2)
        divider.pack(fill="x", pady=25)

        # Object name display
        name_section = tk.Frame(results_card, bg=self.colors['card'])
        name_section.pack(fill="x")

        name_label = tk.Label(name_section, text="Detected Object",
                             font=('Helvetica', 11),
                             bg=self.colors['card'],
                             fg=self.colors['text_secondary'])
        name_label.pack(anchor="w")

        self.detected_name = tk.Label(name_section,
                                     text="—",
                                     font=('Helvetica', 22, 'bold'),
                                     bg=self.colors['card'],
                                     fg=self.colors['text'])
        self.detected_name.pack(anchor="w", pady=(8, 0))

    def start_training(self):
        """Start training in a separate thread"""
        obj_name = self.obj_name_entry.get()

        # Check if placeholder
        if obj_name == "e.g., coffee_mug, smartphone, keys":
            obj_name = ""

        num_images = self.num_images_var.get()

        if not obj_name or obj_name.strip() == "":
            messagebox.showerror("Error", "Enter object name")
            return

        self.train_btn.config(state="disabled", text="Training...")
        self.train_status.delete("1.0", "end")
        self.train_status.insert("end", "Starting training session...\n")
        self.train_status.insert("end", f"Object: {obj_name}\n")
        self.train_status.insert("end", f"Images to capture: {num_images}\n\n")

        def train_thread():
            result = train_object(obj_name, num_images)
            self.train_status.insert("end", f"\n{result}")
            self.train_btn.config(state="normal", text="Start Training")

        thread = threading.Thread(target=train_thread, daemon=True)
        thread.start()

    def start_recognition(self):
        """Start recognition"""
        if not current_signatures:
            messagebox.showerror("Error", "No trained objects. Train an object first.")
            return

        self.recognition_active = True
        self.start_btn.config(state="disabled")
        self.stop_btn.config(state="normal")
        self.status_indicator.config(text="● Live", fg=self.colors['success'])
        self.placeholder_label.place_forget()

        def recognize_thread():
            if not camera.start():
                self.update_detection_status("error", "Cannot access camera")
                self.recognition_active = False
                self.start_btn.config(state="normal")
                self.stop_btn.config(state="disabled")
                self.status_indicator.config(text="● Offline", fg=self.colors['text_secondary'])
                return

            frame_count = 0
            last_result = (None, 0.0, {})

            try:
                while self.recognition_active:
                    frame = camera.get_frame()
                    if frame is None:
                        time.sleep(0.03)
                        continue

                    frame_count += 1

                    if frame_count % CONFIG["frame_skip"] == 0:
                        obj_name, confidence, all_scores = recognize_frame(frame)
                        last_result = (obj_name, confidence, all_scores)

                    obj_name, confidence, all_scores = last_result
                    display = frame.copy()

                    if obj_name is None:
                        self.update_detection_status("waiting")
                    else:
                        self.update_detection_status("detected", obj_name)
                        # Draw label on frame - only object name, no confidence
                        cv2.putText(display, str(obj_name), (20, 60), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3)

                    # Update UI
                    display_rgb = cv2.cvtColor(display, cv2.COLOR_BGR2RGB)
                    self.update_video_frame(display_rgb)

                    time.sleep(0.03)

            except Exception as e:
                self.update_detection_status("error", str(e))
            finally:
                camera.stop()
                self.recognition_active = False
                self.start_btn.config(state="normal")
                self.stop_btn.config(state="disabled")
                self.status_indicator.config(text="● Offline", fg=self.colors['text_secondary'])
                self.update_detection_status("offline")

        self.camera_thread = threading.Thread(target=recognize_thread, daemon=True)
        self.camera_thread.start()

    def stop_recognition(self):
        """Stop recognition"""
        self.recognition_active = False
        self.stop_btn.config(state="disabled")
        self.start_btn.config(state="normal")

    def update_detection_status(self, status, message=""):
        """Update the detection status display"""
        if status == "waiting":
            self.detection_icon.config(text="🔍", fg=self.colors['text_secondary'])
            self.detection_label.config(text="Waiting...", fg=self.colors['text_secondary'])
            self.detection_subtext.config(text="Point camera at an object")
            self.detected_name.config(text="—", fg=self.colors['text'])
        elif status == "detected":
            self.detection_icon.config(text="✓", fg=self.colors['success'])
            self.detection_label.config(text="Object Detected", fg=self.colors['success'])
            self.detection_subtext.config(text="Recognition successful")
            self.detected_name.config(text=message.replace("_", " ").title(), fg=self.colors['success'])
        elif status == "error":
            self.detection_icon.config(text="✗", fg=self.colors['danger'])
            self.detection_label.config(text="Error", fg=self.colors['danger'])
            self.detection_subtext.config(text=message)
            self.detected_name.config(text="—", fg=self.colors['text'])
        elif status == "offline":
            self.detection_icon.config(text="🔍", fg=self.colors['text_secondary'])
            self.detection_label.config(text="Offline", fg=self.colors['text_secondary'])
            self.detection_subtext.config(text="Press Start to begin")
            self.detected_name.config(text="—", fg=self.colors['text'])

    def update_video_frame(self, cv_image):
        """Update video frame in UI"""
        try:
            # Resize for display
            h, w = cv_image.shape[:2]
            aspect_ratio = w / h

            # Get frame dimensions
            frame_w = self.video_frame.winfo_width()
            frame_h = self.video_frame.winfo_height()

            if frame_w > 1 and frame_h > 1:
                # Calculate size to fit within frame while maintaining aspect ratio
                if frame_w / frame_h > aspect_ratio:
                    display_h = frame_h - 10
                    display_w = int(display_h * aspect_ratio)
                else:
                    display_w = frame_w - 10
                    display_h = int(display_w / aspect_ratio)

                cv_image_resized = cv2.resize(cv_image, (display_w, display_h))
            else:
                cv_image_resized = cv2.resize(cv_image, (640, 480))

            # Convert to PIL and then to PhotoImage
            image_pil = Image.fromarray(cv_image_resized)
            photo = ImageTk.PhotoImage(image_pil)

            self.video_label.config(image=photo)
            self.video_label.image = photo

        except Exception as e:
            print(f"Error updating frame: {e}")


if __name__ == "__main__":
    root = tk.Tk()
    app = ObjectRecognitionUI(root)
    root.mainloop()