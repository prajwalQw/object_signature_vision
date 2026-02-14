# ObjectSignature Vision

A CPU-first, signature-based object recognition app with a Tkinter UI.

This project trains custom objects from your webcam and recognizes them live by matching multi-feature signatures (semantic + shape + color + texture).

## Why this name
Recommended GitHub repo name: `objectsignature-vision`

Reason: it directly reflects how the system works (object signatures) and is short, searchable, and professional.

## Current implementation (as in this repo)
- UI: `app_tkinter.py` (Tkinter desktop app)
- Camera capture: OpenCV (`cv2.VideoCapture`)
- Semantic features: CLIP `ViT-B/32` (CPU)
- Additional features: shape, color histogram (HSV), texture (LBP)
- Training output: JSON signature files in `signatures/`
- Recognition: weighted similarity scoring + confidence threshold

## How it works

### 1) Train object
1. Open **Train** tab.
2. Enter object name and number of images (minimum 3).
3. Press **Start Training**.
4. In camera window, keep object in center box.
5. Press `Space` to capture samples, `Q` to quit.
6. App validates masks and saves signature as:
   - `signatures/<object_name>_signature.json`

### 2) Recognize object
1. Open **Recognize** tab.
2. Press **Start**.
3. App loads all signatures from `signatures/`.
4. Live camera frames are processed and matched.
5. If score passes threshold, object name is shown.
6. Press **Stop** to end recognition.

## Recognition pipeline
- Foreground estimation (`enhanced_background_removal`)
- Feature extraction per frame:
  - semantic (CLIP embedding)
  - color (HSV histogram)
  - texture (LBP histogram)
  - shape (contour-based geometry)
- Weighted score (default):
  - semantic: `0.55`
  - shape: `0.20`
  - color: `0.15`
  - texture: `0.10`
- Decision threshold:
  - `final_score_threshold = 0.35`

## Requirements
From `requirements.txt`:
- `opencv-python`
- `numpy`
- `torch>=2.0.0`
- `transformers>=4.30.0`
- `Pillow`
- `scikit-image`

Also required by code:
- `clip` (OpenAI CLIP Python package)

## Setup (Windows)
```powershell
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt
pip install git+https://github.com/openai/CLIP.git
```

## Run
```powershell
python app_tkinter.py
```

## Project files you will use most
- `app_tkinter.py` - main app (training + recognition UI)
- `signatures/` - learned object signatures
- `requirements.txt` - Python dependencies

## Notes
- This is not YOLO-style object detection.
- It is best described as custom object recognition via signature matching.
- Accuracy depends on training sample quality and lighting consistency.
