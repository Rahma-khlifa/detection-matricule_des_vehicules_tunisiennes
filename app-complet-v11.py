# app.py - Systeme de Detection de Plaques Tunisiennes
# YOLO + OCR (Tesseract/CRNN) avec Design Tunisien Premium
# Version corrigee avec vrai drapeau tunisien

import streamlit as st
import cv2
import numpy as np
import tempfile
import os
from PIL import Image
import re

# OCR / CRNN imports
import torch
import torch.nn as nn
from torchvision import transforms
import string
import pytesseract

try:
    from bidi.algorithm import get_display
    import arabic_reshaper
except Exception:
    get_display = None
    arabic_reshaper = None

from ultralytics import YOLO

# ================== CONFIG ==================
VEHICLE_MODEL_PATH = r"C:/Users/user/Downloads/app complet/best-new-veh.pt"
PLATE_MODEL_PATH = r"C:/Users/user/Downloads/app complet/mat-best-of-the-best.pt"
DEFAULT_CRNN_PATH = r"C:/Users/user/Downloads/app complet/best_crnn_tesseract_model.pth"
pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

# ================== FORMATAGE PLAQUE TUNISIENNE ==================
def parse_tunisian_plate(text):
    """
    Parse le texte OCR et retourne les parties séparées: (left_numbers, arabic_text, right_numbers)
    Exemple: 168T2315 -> ('168', 'تونس', '2315')
    """
    if not text:
        return None, None, None
    
    clean_text = text.strip().upper()
    match = re.match(r'^(\d+)T(\d+)$', clean_text)
    
    if match:
        left_numbers = match.group(1)
        right_numbers = match.group(2)
        arabic_tunisia = "تونس"
        return left_numbers, arabic_tunisia, right_numbers
    
    return None, None, None

def format_tunisian_plate(text):
    """
    Transforme le texte OCR: remplace 'T' par 'تونس'
    Exemple: 168T2315 -> 168 تونس 2315
    """
    if not text:
        return text, text
    
    clean_text = text.strip().upper()
    match = re.match(r'^(\d+)T(\d+)$', clean_text)
    
    if match:
        left_numbers = match.group(1)
        right_numbers = match.group(2)
        arabic_tunisia = "تونس"
        display_text = f"{left_numbers} {arabic_tunisia} {right_numbers}"
        
        if arabic_reshaper and get_display:
            try:
                reshaped = arabic_reshaper.reshape(arabic_tunisia)
                arabic_display = get_display(reshaped)
                display_formatted = f"{left_numbers} {arabic_display} {right_numbers}"
            except:
                display_formatted = display_text
        else:
            display_formatted = display_text
        
        return display_formatted, clean_text
    
    return text, text

# ================== UTILITAIRES IMAGE ==================
def crop_img(img, box):
    x1, y1, x2, y2 = map(int, box)
    h, w = img.shape[:2]
    x1 = max(0, min(w-1, x1))
    x2 = max(0, min(w, x2))
    y1 = max(0, min(h-1, y1))
    y2 = max(0, min(h, y2))
    return img[y1:y2, x1:x2].copy()

def enhance_plate_for_ocr(img):
    try:
        img = cv2.resize(img, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    except:
        pass
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.bilateralFilter(gray, 11, 17, 17)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(6, 6))
    gray = clahe.apply(gray)
    return gray

# ================== TESSERACT OCR ==================
def segment_plate(gray):
    h, w = gray.shape
    left = gray[:, :int(w * 0.30)]
    center = gray[:, int(w * 0.30):int(w * 0.50)]
    right = gray[:, int(w * 0.50):]
    return left, center, right

def ocr_numbers(img):
    results = []
    config = '--psm 7 --oem 3 -c tessedit_char_whitelist=0123456789'
    try:
        text1 = pytesseract.image_to_string(img, lang='eng', config=config)
        results.append(text1.strip())
    except:
        pass
    try:
        thresh = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
        text2 = pytesseract.image_to_string(thresh, lang='eng', config=config)
        results.append(text2.strip())
    except:
        pass
    try:
        inv = cv2.bitwise_not(img)
        text3 = pytesseract.image_to_string(inv, lang='eng', config=config)
        results.append(text3.strip())
    except:
        pass
    valid_results = [r for r in results if r and re.match(r'^\d+$', r)]
    if not valid_results:
        return ""
    return max(valid_results, key=len)

def ocr_arabic_letters(img):
    results = []
    config = '--psm 7 --oem 3'
    try:
        text1 = pytesseract.image_to_string(img, lang='ara', config=config)
        text1 = re.sub(r'[^\u0600-\u06FF\s]', '', text1)
        results.append(text1.strip())
    except:
        pass
    try:
        thresh = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
        text2 = pytesseract.image_to_string(thresh, lang='ara', config=config)
        text2 = re.sub(r'[^\u0600-\u06FF\s]', '', text2)
        results.append(text2.strip())
    except:
        pass
    try:
        inv = cv2.bitwise_not(img)
        text3 = pytesseract.image_to_string(inv, lang='ara', config=config)
        text3 = re.sub(r'[^\u0600-\u06FF\s]', '', text3)
        results.append(text3.strip())
    except:
        pass
    valid_results = [r for r in results if r and len(r) > 0]
    if not valid_results:
        return ""
    return max(valid_results, key=len)

def validate_plate_format(left, center, right):
    left_clean = re.sub(r'\D', '', left)
    if len(left_clean) == 4:
        left_clean = left_clean[1:]
    elif len(left_clean) > 4:
        left_clean = left_clean[-3:]
    center_clean = re.sub(r'[^\u0600-\u06FF]', '', center)
    right_clean = re.sub(r'\D', '', right)
    if len(right_clean) > 5:
        right_clean = right_clean[1:]
    return left_clean, center_clean, right_clean

def recognize_tunisian_plate_tesseract(plate_bgr):
    gray = enhance_plate_for_ocr(plate_bgr)
    left, center, right = segment_plate(gray)
    left_txt = ocr_numbers(left)
    center_txt = ocr_arabic_letters(center)
    right_txt = ocr_numbers(right)
    left_clean, center_clean, right_clean = validate_plate_format(left_txt, center_txt, right_txt)
    center_display = ""
    if center_clean and arabic_reshaper and get_display:
        try:
            reshaped = arabic_reshaper.reshape(center_clean)
            center_display = get_display(reshaped)
        except:
            center_display = center_clean
    else:
        center_display = center_clean
    parts = []
    if left_clean:
        parts.append(left_clean)
    if center_display:
        parts.append(center_display)
    if right_clean:
        parts.append(right_clean)
    final = " ".join(parts)
    debug_info = {
        'left_raw': left_txt,
        'center_raw': center_txt,
        'right_raw': right_txt,
        'left_clean': left_clean,
        'center_clean': center_clean,
        'center_display': center_display,
        'right_clean': right_clean,
        'final': final
    }
    return final, gray, (left, center, right), debug_info

# ================== CRNN MODEL ==================
IMG_HEIGHT = 32
IMG_WIDTH = 128
CHARACTERS = string.digits + 'T'
NUM_CLASSES = len(CHARACTERS) + 1

class CRNN(nn.Module):
    def __init__(self, img_height, num_classes, hidden_size=256, num_layers=2):
        super(CRNN, self).__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, padding=1),
            nn.ReLU(True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.ReLU(True),
            nn.MaxPool2d((2, 1), (2, 1)),
            nn.Conv2d(256, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.ReLU(True),
            nn.MaxPool2d((2, 1), (2, 1)),
            nn.Conv2d(512, 512, kernel_size=2, padding=0),
            nn.BatchNorm2d(512),
            nn.ReLU(True),
        )
        self.rnn = nn.LSTM(input_size=512, hidden_size=hidden_size, num_layers=num_layers, bidirectional=True, batch_first=True)
        self.fc = nn.Linear(hidden_size * 2, num_classes)

    def forward(self, x):
        conv = self.cnn(x)
        conv = conv.squeeze(2)
        conv = conv.permute(0, 2, 1)
        rnn_out, _ = self.rnn(conv)
        output = self.fc(rnn_out)
        output = output.permute(1, 0, 2)
        return output

def decode_predictions(outputs):
    _, preds = outputs.max(2)
    preds = preds.transpose(1, 0).contiguous()
    decoded = []
    for pred in preds:
        chars = []
        prev_char = -1
        for idx in pred:
            idx = idx.item()
            if idx != 0 and idx != prev_char:
                chars.append(CHARACTERS[idx - 1])
            prev_char = idx
        decoded.append(''.join(chars))
    return decoded

@st.cache_resource
def load_crnn_model(model_path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CRNN(IMG_HEIGHT, NUM_CLASSES, hidden_size=256, num_layers=2)
    checkpoint = torch.load(model_path, map_location=device)
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    model.to(device)
    model.eval()
    return model, device

def predict_crnn_image(model, device, image_bgr):
    original = image_bgr.copy()
    if len(original.shape) == 2:
        original = cv2.cvtColor(original, cv2.COLOR_GRAY2BGR)
    elif original.shape[2] == 4:
        original = cv2.cvtColor(original, cv2.COLOR_RGBA2BGR)
    image_rgb = cv2.cvtColor(original, cv2.COLOR_BGR2RGB)
    image_resized = cv2.resize(image_rgb, (IMG_WIDTH, IMG_HEIGHT))
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    image_tensor = transform(image_resized).unsqueeze(0).to(device)
    with torch.no_grad():
        outputs = model(image_tensor)
        crnn_pred = decode_predictions(outputs)[0]
    preprocessed = enhance_plate_for_ocr(original)
    return crnn_pred, "", preprocessed

# ================== YOLO MODELS ==================
@st.cache_resource
def load_yolo_models(veh_path, plate_path):
    try:
        vehicle_model = YOLO(veh_path)
    except Exception as e:
        st.error(f"Erreur modele vehicule: {e}")
        vehicle_model = None
    try:
        plate_model = YOLO(plate_path)
    except Exception as e:
        st.error(f"Erreur modele plaque: {e}")
        plate_model = None
    return vehicle_model, plate_model

# ================== PIPELINE ==================
def process_image_with_choice(image_np, vehicle_model, plate_model, ocr_choice, crnn_model_device=None):
    if vehicle_model is None or plate_model is None:
        return [], image_np, 0

    v_results = vehicle_model.predict(image_np, conf=0.25, verbose=False)
    v_boxes = v_results[0].boxes
    vehicles_boxes = v_boxes.xyxy.cpu().numpy() if v_boxes is not None else np.array([])

    output = []
    annotated = image_np.copy()

    for box in vehicles_boxes:
        x1, y1, x2, y2 = map(int, box[:4])
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (220, 38, 38), 3)

    for vbox in vehicles_boxes:
        vehicle_crop = crop_img(image_np, vbox)
        p_results = plate_model.predict(vehicle_crop, conf=0.25, verbose=False)
        p_boxes = p_results[0].boxes
        plate_boxes = p_boxes.xyxy.cpu().numpy() if p_boxes is not None else np.array([])

        for pbox in plate_boxes:
            plate_crop = crop_img(vehicle_crop, pbox)
            ocr_text = ""
            ocr_text_display = ""
            ocr_text_raw = ""
            ocr_img = enhance_plate_for_ocr(plate_crop)
            ocr_debug = None
            plate_left = ""
            plate_center = ""
            plate_right = ""

            if ocr_choice == "Tesseract":
                try:
                    ocr_text, _, _, ocr_debug = recognize_tunisian_plate_tesseract(plate_crop)
                    ocr_text_display = ocr_text
                    ocr_text_raw = ocr_text
                    if ocr_debug:
                        plate_left = ocr_debug.get('left_clean', '')
                        plate_center = ocr_debug.get('center_display', '') or ocr_debug.get('center_clean', '')
                        plate_right = ocr_debug.get('right_clean', '')
                except Exception as e:
                    ocr_debug = {"error": str(e)}
            else:
                try:
                    model, device = crnn_model_device
                    crnn_pred, _, preproc = predict_crnn_image(model, device, plate_crop)
                    ocr_text_raw = crnn_pred
                    ocr_text_display, _ = format_tunisian_plate(crnn_pred)
                    ocr_text = ocr_text_display
                    ocr_img = preproc
                    ocr_debug = {"raw_crnn": crnn_pred, "formatted": ocr_text_display}
                    left, center, right = parse_tunisian_plate(crnn_pred)
                    if left and center and right:
                        plate_left = left
                        plate_center = center
                        plate_right = right
                except Exception as e:
                    ocr_debug = {"error": str(e)}

            output.append({
                "vehicle_img": vehicle_crop,
                "plate_img": plate_crop,
                "ocr_img": ocr_img,
                "ocr_text": ocr_text,
                "ocr_text_raw": ocr_text_raw,
                "ocr_text_display": ocr_text_display,
                "ocr_debug": ocr_debug,
                "plate_left": plate_left,
                "plate_center": plate_center,
                "plate_right": plate_right
            })

            vx1, vy1, _, _ = map(int, vbox[:4])
            px1, py1, px2, py2 = map(int, pbox[:4])
            cv2.rectangle(annotated, (vx1 + px1, vy1 + py1), (vx1 + px2, vy1 + py2), (245, 158, 11), 3)

    return output, annotated, len(vehicles_boxes)

# ================== STREAMLIT CONFIG ==================
st.set_page_config(
    page_title="Tunisian Plate Recognition",
    layout="wide",
    page_icon="🇹🇳",
    initial_sidebar_state="expanded"
)

# ================== CSS PREMIUM ==================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&family=Tajawal:wght@400;500;700;800&family=Space+Grotesk:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

:root {
    --tn-red: #E70013;
    --tn-red-light: #FF1A2E;
    --tn-red-dark: #B8000F;
    --tn-gold: #D4AF37;
    --tn-gold-light: #F4D160;
    --bg-primary: #030711;
    --bg-secondary: #0A0F1C;
    --bg-card: #111827;
    --bg-elevated: #1F2937;
    --text-primary: #F9FAFB;
    --text-secondary: #9CA3AF;
    --text-muted: #6B7280;
    --border-subtle: rgba(255, 255, 255, 0.08);
    --border-accent: rgba(231, 0, 19, 0.3);
    --glass-bg: rgba(17, 24, 39, 0.9);
}

* { font-family: 'Inter', sans-serif; }

.stApp {
    background: var(--bg-primary) !important;
    background-image: 
        radial-gradient(ellipse 100% 80% at 50% -30%, rgba(231, 0, 19, 0.12), transparent),
        radial-gradient(ellipse 50% 50% at 90% 10%, rgba(212, 175, 55, 0.08), transparent) !important;
}

#MainMenu, footer, header, .stDeployButton { visibility: hidden; display: none; }

/* ===== HERO HEADER ===== */
.hero-container {
    position: relative;
    padding: 4rem 2rem;
    margin-bottom: 2rem;
    text-align: center;
    overflow: hidden;
}

.hero-container::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0; bottom: 0;
    background: radial-gradient(ellipse at 50% 0%, rgba(231, 0, 19, 0.15) 0%, transparent 60%);
    pointer-events: none;
}

.hero-container::after {
    content: '';
    position: absolute;
    bottom: 0; left: 10%; right: 10%;
    height: 1px;
    background: linear-gradient(90deg, transparent, rgba(212, 175, 55, 0.5), transparent);
}

/* DRAPEAU TUNISIEN AUTHENTIQUE */
.flag-wrapper {
    display: flex;
    justify-content: center;
    margin-bottom: 2rem;
    position: relative;
    z-index: 2;
}

.tunisian-flag {
    width: 120px;
    height: 120px;
    border-radius: 50%;
    background: linear-gradient(145deg, #D4AF37, #F4D160, #D4AF37);
    padding: 5px;
    box-shadow: 
        0 0 50px rgba(231, 0, 19, 0.5),
        0 0 100px rgba(231, 0, 19, 0.25),
        0 20px 60px rgba(0, 0, 0, 0.4);
    animation: pulse-glow 4s ease-in-out infinite;
    display: flex;
    align-items: center;
    justify-content: center;
}

.tunisian-flag-inner {
    width: 100%;
    height: 100%;
    border-radius: 50%;
    overflow: hidden;
    display: flex;
    align-items: center;
    justify-content: center;
}

.tunisian-flag-inner svg {
    width: 100%;
    height: 100%;
}

@keyframes pulse-glow {
    0%, 100% { 
        box-shadow: 0 0 50px rgba(231, 0, 19, 0.5), 0 0 100px rgba(231, 0, 19, 0.25), 0 20px 60px rgba(0, 0, 0, 0.4);
        transform: scale(1);
    }
    50% { 
        box-shadow: 0 0 70px rgba(231, 0, 19, 0.6), 0 0 120px rgba(231, 0, 19, 0.3), 0 25px 70px rgba(0, 0, 0, 0.5);
        transform: scale(1.02);
    }
}

.hero-title-en {
    font-family: 'Inter', sans-serif;
    font-size: 2.75rem;
    font-weight: 800;
    color: var(--text-primary);
    margin: 0;
    letter-spacing: -0.03em;
    position: relative;
    z-index: 2;
}

.hero-title-ar {
    font-family: 'Tajawal', sans-serif;
    font-size: 2rem;
    font-weight: 700;
    background: linear-gradient(135deg, var(--tn-gold), var(--tn-gold-light));
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin: 0.75rem 0;
    direction: rtl;
    position: relative;
    z-index: 2;
}

.hero-subtitle {
    font-size: 1.1rem;
    color: var(--text-secondary);
    margin: 1rem 0 2rem;
    position: relative;
    z-index: 2;
}

.tech-badges {
    display: flex;
    justify-content: center;
    gap: 0.75rem;
    flex-wrap: wrap;
    position: relative;
    z-index: 2;
}

.tech-badge {
    background: var(--glass-bg);
    border: 1px solid var(--border-subtle);
    border-radius: 50px;
    padding: 0.6rem 1.25rem;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.8rem;
    font-weight: 500;
    color: var(--text-secondary);
    backdrop-filter: blur(10px);
    transition: all 0.3s ease;
}

.tech-badge:hover {
    border-color: var(--tn-gold);
    color: var(--tn-gold);
    transform: translateY(-2px);
}

.tech-badge.primary {
    background: linear-gradient(135deg, var(--tn-red), var(--tn-red-dark));
    border-color: var(--tn-red);
    color: white;
    font-weight: 600;
}

/* ===== STATS GRID ===== */
.stats-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 1.25rem;
    margin: 2rem 0;
}

.stat-card {
    background: var(--bg-card);
    border: 1px solid var(--border-subtle);
    border-radius: 20px;
    padding: 1.75rem;
    text-align: center;
    position: relative;
    overflow: hidden;
    transition: all 0.4s ease;
}

.stat-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 3px;
    background: linear-gradient(90deg, var(--tn-red), var(--tn-gold));
    opacity: 0;
    transition: opacity 0.3s ease;
}

.stat-card:hover {
    transform: translateY(-5px);
    border-color: var(--border-accent);
    box-shadow: 0 25px 50px -12px rgba(0, 0, 0, 0.5);
}

.stat-card:hover::before { opacity: 1; }

.stat-value {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 2.5rem;
    font-weight: 700;
    color: var(--text-primary);
    margin-bottom: 0.5rem;
}

.stat-label {
    font-size: 0.875rem;
    color: var(--text-muted);
    text-transform: uppercase;
    letter-spacing: 0.05em;
}

/* ===== SECTION HEADERS ===== */
.section-header {
    display: flex;
    align-items: center;
    gap: 1rem;
    margin: 2.5rem 0 1.5rem;
}

.section-icon {
    width: 48px;
    height: 48px;
    background: linear-gradient(135deg, var(--tn-red), var(--tn-gold));
    border-radius: 14px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 1.25rem;
    color: white;
}

.section-title {
    font-family: 'Inter', sans-serif;
    font-size: 1.5rem;
    font-weight: 700;
    color: var(--text-primary);
    margin: 0;
}

.section-subtitle {
    font-size: 0.875rem;
    color: var(--text-muted);
    margin: 0.25rem 0 0;
}

/* ===== UPLOAD ZONE ===== */
.upload-zone {
    background: var(--bg-card);
    border: 2px dashed var(--border-subtle);
    border-radius: 24px;
    padding: 4rem 2rem;
    text-align: center;
    transition: all 0.3s ease;
    margin: 1.5rem 0;
}

.upload-zone:hover {
    border-color: var(--tn-red);
    background: rgba(231, 0, 19, 0.03);
}

.upload-icon {
    width: 80px;
    height: 80px;
    background: var(--bg-elevated);
    border-radius: 50%;
    display: flex;
    align-items: center;
    justify-content: center;
    margin: 0 auto 1.5rem;
    font-size: 2rem;
    border: 2px solid var(--border-subtle);
}

.upload-title {
    font-size: 1.25rem;
    font-weight: 600;
    color: var(--text-primary);
    margin-bottom: 0.5rem;
}

.upload-subtitle {
    font-size: 0.875rem;
    color: var(--text-muted);
}

.format-badges {
    display: flex;
    justify-content: center;
    gap: 0.5rem;
    margin-top: 1.25rem;
}

.format-badge {
    background: var(--bg-elevated);
    border: 1px solid var(--border-subtle);
    border-radius: 8px;
    padding: 0.35rem 0.75rem;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.7rem;
    color: var(--text-secondary);
}

/* ===== PLATE RESULT ===== */
.plate-result-container {
    background: linear-gradient(135deg, var(--bg-secondary), var(--bg-card));
    border: 2px solid var(--tn-red);
    border-radius: 24px;
    padding: 2.5rem;
    margin: 1.5rem 0;
    text-align: center;
    position: relative;
    overflow: hidden;
}

.plate-result-container::before {
    content: '';
    position: absolute;
    top: -50%; left: -50%;
    width: 200%; height: 200%;
    background: conic-gradient(from 0deg, transparent, rgba(231, 0, 19, 0.08), transparent, rgba(212, 175, 55, 0.08), transparent);
    animation: rotate-bg 10s linear infinite;
    z-index: 0;
}

@keyframes rotate-bg {
    100% { transform: rotate(360deg); }
}

.plate-result-content {
    position: relative;
    z-index: 1;
}

.plate-label {
    font-size: 0.875rem;
    font-weight: 500;
    color: var(--text-muted);
    text-transform: uppercase;
    letter-spacing: 0.1em;
    margin-bottom: 1rem;
}

.plate-display {
    background: linear-gradient(135deg, var(--bg-primary), var(--bg-secondary));
    border: 3px solid var(--tn-red);
    border-radius: 16px;
    padding: 1.5rem 2.5rem;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    gap: 1rem;
    margin: 0.5rem 0;
    box-shadow: 
        0 0 0 1px rgba(231, 0, 19, 0.3),
        0 15px 40px rgba(0, 0, 0, 0.5),
        inset 0 1px 0 rgba(255, 255, 255, 0.05);
}

.plate-text {
    font-family: 'JetBrains Mono', 'Tajawal', monospace;
    font-size: 2.25rem;
    font-weight: 700;
    color: var(--text-primary);
    letter-spacing: 0.1em;
}

/* Nouveau style pour affichage structuré de la plaque: chiffres gauche - تونس - chiffres droite */
.plate-text-structured {
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 0.75rem;
    direction: ltr;
}

.plate-number {
    font-family: 'JetBrains Mono', monospace;
    font-size: 2.25rem;
    font-weight: 700;
    color: var(--text-primary);
    letter-spacing: 0.05em;
}

.plate-arabic {
    font-family: 'Tajawal', sans-serif;
    font-size: 2rem;
    font-weight: 700;
    color: var(--text-primary);
    direction: rtl;
}

.ocr-badge {
    display: inline-flex;
    align-items: center;
    gap: 0.5rem;
    background: linear-gradient(135deg, var(--tn-red), var(--tn-red-dark));
    color: white;
    padding: 0.6rem 1.5rem;
    border-radius: 50px;
    font-weight: 600;
    font-size: 0.875rem;
    margin-top: 1.25rem;
    box-shadow: 0 8px 25px rgba(231, 0, 19, 0.35);
}

.raw-text {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.8rem;
    color: var(--text-muted);
    margin-top: 1rem;
    padding: 0.5rem 1rem;
    background: var(--bg-primary);
    border-radius: 8px;
    display: inline-block;
}

/* ===== RESULT CARD ===== */
.result-card {
    background: var(--bg-card);
    border: 1px solid var(--border-subtle);
    border-radius: 20px;
    padding: 1.5rem;
    margin-bottom: 1.5rem;
    position: relative;
}

.result-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 3px;
    background: linear-gradient(90deg, var(--tn-red), var(--tn-gold));
    border-radius: 20px 20px 0 0;
}

.result-header {
    display: flex;
    align-items: center;
    gap: 0.75rem;
    margin-bottom: 1rem;
}

.result-number {
    width: 36px;
    height: 36px;
    background: linear-gradient(135deg, var(--tn-red), var(--tn-gold));
    border-radius: 10px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-weight: 700;
    font-size: 0.9rem;
    color: white;
}

.result-title {
    font-size: 1.125rem;
    font-weight: 600;
    color: var(--text-primary);
}

.image-box {
    background: var(--bg-secondary);
    border: 1px solid var(--border-subtle);
    border-radius: 12px;
    overflow: hidden;
}

.image-label {
    background: var(--bg-elevated);
    padding: 0.6rem 1rem;
    font-size: 0.75rem;
    font-weight: 600;
    color: var(--text-muted);
    text-transform: uppercase;
    letter-spacing: 0.05em;
    border-bottom: 1px solid var(--border-subtle);
}

/* ===== SIDEBAR ===== */
[data-testid="stSidebar"] {
    background: var(--bg-secondary) !important;
    border-right: 1px solid var(--border-subtle) !important;
}

.sidebar-header {
    background: linear-gradient(135deg, var(--tn-red), var(--tn-red-dark));
    border-radius: 16px;
    padding: 1.5rem;
    margin-bottom: 1.5rem;
    text-align: center;
}

.sidebar-header h3 {
    font-size: 1.125rem;
    font-weight: 700;
    color: white;
    margin: 0;
}

.sidebar-section {
    background: var(--bg-card);
    border: 1px solid var(--border-subtle);
    border-radius: 14px;
    padding: 1rem;
    margin-bottom: 1rem;
}

.sidebar-section-title {
    font-size: 0.7rem;
    font-weight: 600;
    color: var(--text-muted);
    text-transform: uppercase;
    letter-spacing: 0.1em;
    margin-bottom: 0.75rem;
}

.sidebar-flag {
    text-align: center;
    padding: 1.5rem;
    background: linear-gradient(135deg, rgba(231, 0, 19, 0.1), rgba(212, 175, 55, 0.1));
    border-radius: 16px;
    border: 1px solid rgba(231, 0, 19, 0.2);
    margin-top: 1rem;
}

.sidebar-tn-code {
    font-size: 2.5rem;
    font-weight: 800;
    color: var(--tn-red);
    margin-bottom: 0.5rem;
}

.sidebar-tn-arabic {
    font-family: 'Tajawal', sans-serif;
    font-size: 1.125rem;
    font-weight: 600;
    color: var(--tn-gold);
    direction: rtl;
}

.sidebar-tn-en {
    font-size: 0.75rem;
    color: var(--text-muted);
    margin-top: 0.25rem;
}

/* ===== FOOTER ===== */
.app-footer {
    background: var(--bg-card);
    border: 1px solid var(--border-subtle);
    border-radius: 20px;
    padding: 2rem;
    margin-top: 3rem;
    text-align: center;
}

.footer-divider {
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 1rem;
    margin-bottom: 1rem;
}

.footer-line {
    width: 60px;
    height: 2px;
    background: var(--tn-red);
    border-radius: 1px;
}

.footer-star {
    color: var(--tn-gold);
    font-size: 1.25rem;
}

.footer-title {
    font-size: 1rem;
    font-weight: 600;
    color: var(--text-primary);
    margin-bottom: 0.25rem;
}

.footer-arabic {
    font-family: 'Tajawal', sans-serif;
    font-size: 1.125rem;
    font-weight: 600;
    color: var(--tn-gold);
    direction: rtl;
}

.footer-credits {
    font-size: 0.75rem;
    color: var(--text-muted);
    margin-top: 1rem;
}

/* ===== SCROLLBAR ===== */
::-webkit-scrollbar { width: 8px; height: 8px; }
::-webkit-scrollbar-track { background: var(--bg-primary); }
::-webkit-scrollbar-thumb { background: var(--tn-red); border-radius: 4px; }
::-webkit-scrollbar-thumb:hover { background: var(--tn-gold); }
</style>
""", unsafe_allow_html=True)

# ================== HERO HEADER AVEC VRAI DRAPEAU TUNISIEN ==================
st.markdown("""
<div class="hero-container">
    <div class="flag-wrapper">
        <div class="tunisian-flag">
            <div class="tunisian-flag-inner">
                <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 360 240">
                    <!-- Fond rouge -->
                    <rect width="360" height="240" fill="#E70013"/>
                    <!-- Cercle blanc central -->
                    <circle cx="180" cy="120" r="60" fill="#FFFFFF"/>
                    <!-- Croissant rouge (cercle exterieur) -->
                    <circle cx="180" cy="120" r="45" fill="#E70013"/>
                    <!-- Partie blanche du croissant -->
                    <circle cx="190" cy="120" r="36" fill="#FFFFFF"/>
                    <!-- Etoile rouge a 5 branches -->
                    <polygon points="180,90 186,108 205,108 190,119 196,138 180,127 164,138 170,119 155,108 174,108" fill="#E70013"/>
                </svg>
            </div>
        </div>
    </div>
    <h1 class="hero-title-en">Tunisian License Plate Recognition</h1>
    <div class="hero-title-ar">نظام التعرف على لوحات السيارات التونسية</div>
    <p class="hero-subtitle">Advanced AI-Powered Vehicle Detection and OCR System</p>
    <div class="tech-badges">
        <span class="tech-badge primary">YOLOv8</span>
        <span class="tech-badge">CRNN</span>
        <span class="tech-badge">Tesseract</span>
        <span class="tech-badge">PyTorch</span>
        <span class="tech-badge">OpenCV</span>
    </div>
</div>
""", unsafe_allow_html=True)

# ================== SIDEBAR ==================
with st.sidebar:
    st.markdown("""
    <div class="sidebar-header">
        <h3>Configuration Panel</h3>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("""
    <div class="sidebar-section">
        <div class="sidebar-section-title">Detection Settings</div>
    </div>
    """, unsafe_allow_html=True)
    
    vehicle_conf = st.slider("Vehicle Confidence", 0.1, 0.9, 0.25, 0.05)
    plate_conf = st.slider("Plate Confidence", 0.1, 0.9, 0.25, 0.05)
    
    st.markdown("---")
    
    st.markdown("""
    <div class="sidebar-section">
        <div class="sidebar-section-title">OCR Engine</div>
    </div>
    """, unsafe_allow_html=True)
    
    ocr_choice = st.selectbox(
        "Select Engine",
        ["CRNN (Recommended)", "Tesseract"],
        help="CRNN is optimized for Tunisian plates"
    )
    
    if ocr_choice.startswith("CRNN"):
        st.markdown("---")
        crnn_model_path = st.text_input("CRNN Model Path", value=DEFAULT_CRNN_PATH)
    else:
        crnn_model_path = DEFAULT_CRNN_PATH
    
    st.markdown("---")
    
    st.markdown("""
    <div class="sidebar-flag">
        <div class="sidebar-tn-code">TN</div>
        <div class="sidebar-tn-arabic">الجمهورية التونسية</div>
        <div class="sidebar-tn-en">Republic of Tunisia</div>
    </div>
    """, unsafe_allow_html=True)

# ================== LOAD MODELS ==================
with st.spinner("Loading YOLO models..."):
    vehicle_model, plate_model = load_yolo_models(VEHICLE_MODEL_PATH, PLATE_MODEL_PATH)

crnn_state = None
if ocr_choice.startswith("CRNN"):
    try:
        if crnn_model_path:
            crnn_state = load_crnn_model(crnn_model_path)
            st.sidebar.success("CRNN model loaded successfully")
        else:
            st.sidebar.warning("CRNN model path required")
    except Exception as e:
        st.sidebar.error(f"CRNN Error: {e}")
        crnn_state = None

# ================== UPLOAD SECTION ==================
st.markdown("""
<div class="section-header">
    <div class="section-icon">+</div>
    <div>
        <h2 class="section-title">Upload Image</h2>
        <p class="section-subtitle">Select a vehicle image for plate recognition</p>
    </div>
</div>
""", unsafe_allow_html=True)

uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png"],
    label_visibility="collapsed"
)

if uploaded_file:
    tfile = tempfile.NamedTemporaryFile(delete=False)
    tfile.write(uploaded_file.read())
    tfile.close()
    image_np = cv2.imread(tfile.name)
    os.unlink(tfile.name)

    if image_np is None:
        st.error("Unable to read the image.")
    else:
        st.markdown("""
        <div class="section-header">
            <div class="section-icon">IMG</div>
            <div>
                <h2 class="section-title">Original Image</h2>
                <p class="section-subtitle">Uploaded source image</p>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        st.image(cv2.cvtColor(image_np, cv2.COLOR_BGR2RGB), use_container_width=True)

        st.markdown("""
        <div class="section-header">
            <div class="section-icon">AI</div>
            <div>
                <h2 class="section-title">Detection Results</h2>
                <p class="section-subtitle">AI-powered vehicle and plate detection</p>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        with st.spinner("Analyzing image with AI..."):
            crnn_model_device = crnn_state if crnn_state is not None else None
            results, annotated_img, nb_veh = process_image_with_choice(
                image_np, vehicle_model, plate_model, 
                "CRNN" if ocr_choice.startswith("CRNN") else "Tesseract", 
                crnn_model_device=crnn_model_device
            )

        nb_plates = len(results)
        ocr_engine = "CRNN" if ocr_choice.startswith("CRNN") else "Tesseract"
        
        st.markdown(f"""
        <div class="stats-grid">
            <div class="stat-card">
                <div class="stat-value">{nb_veh}</div>
                <div class="stat-label">Vehicles Detected</div>
            </div>
            <div class="stat-card">
                <div class="stat-value">{nb_plates}</div>
                <div class="stat-label">Plates Found</div>
            </div>
            <div class="stat-card">
                <div class="stat-value">{ocr_engine}</div>
                <div class="stat-label">OCR Engine</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.image(cv2.cvtColor(annotated_img, cv2.COLOR_BGR2RGB), caption="Detection overlay", use_container_width=True)

        if results:
            for idx, result in enumerate(results):
                st.markdown(f"""
                <div class="result-card">
                    <div class="result-header">
                        <div class="result-number">{idx + 1}</div>
                        <div class="result-title">Detection Result</div>
                    </div>
                </div>
                """, unsafe_allow_html=True)
                
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.markdown('<div class="image-label">VEHICLE CROP</div>', unsafe_allow_html=True)
                    st.image(cv2.cvtColor(result["vehicle_img"], cv2.COLOR_BGR2RGB), use_container_width=True)
                
                with col2:
                    st.markdown('<div class="image-label">PLATE CROP</div>', unsafe_allow_html=True)
                    st.image(cv2.cvtColor(result["plate_img"], cv2.COLOR_BGR2RGB), use_container_width=True)
                
                with col3:
                    st.markdown('<div class="image-label">OCR PREPROCESSING</div>', unsafe_allow_html=True)
                    ocr_img = result["ocr_img"]
                    if len(ocr_img.shape) == 2:
                        st.image(ocr_img, use_container_width=True, clamp=True)
                    else:
                        st.image(cv2.cvtColor(ocr_img, cv2.COLOR_BGR2RGB), use_container_width=True)

                plate_left = result.get("plate_left", "")
                plate_center = result.get("plate_center", "")
                plate_right = result.get("plate_right", "")
                raw_text = result.get("ocr_text_raw", "")
                display_text = result.get("ocr_text_display") or result.get("ocr_text") or "(Not detected)"
                
                # Si on a les parties séparées, on utilise l'affichage structuré
                if plate_left and plate_center and plate_right:
                    st.markdown(f"""
                    <div class="plate-result-container">
                        <div class="plate-result-content">
                            <div class="plate-label">Tunisian License Plate</div>
                            <div class="plate-display">
                                <div class="plate-text-structured">
                                    <span class="plate-number">{plate_left}</span>
                                    <span class="plate-arabic">{plate_center}</span>
                                    <span class="plate-number">{plate_right}</span>
                                </div>
                            </div>
                            <div class="ocr-badge">Processed with {ocr_engine}</div>
                            <div class="raw-text">Raw: {raw_text}</div>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    # Fallback: affichage simple si parsing échoué
                    st.markdown(f"""
                    <div class="plate-result-container">
                        <div class="plate-result-content">
                            <div class="plate-label">Tunisian License Plate</div>
                            <div class="plate-display">
                                <div class="plate-text">{display_text}</div>
                            </div>
                            <div class="ocr-badge">Processed with {ocr_engine}</div>
                            <div class="raw-text">Raw: {raw_text}</div>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

                if result.get("ocr_debug"):
                    with st.expander("OCR Debug Information"):
                        st.json(result["ocr_debug"])
        else:
            st.warning("No plates detected on the vehicles in this image.")

else:
    st.markdown("""
    <div class="upload-zone">
        <div class="upload-icon">CAM</div>
        <div class="upload-title">Drop your image here</div>
        <div class="upload-subtitle">or click to browse files</div>
        <div class="format-badges">
            <span class="format-badge">.JPG</span>
            <span class="format-badge">.JPEG</span>
            <span class="format-badge">.PNG</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

# ================== FOOTER ==================
st.markdown("""
<div class="app-footer">
    <div class="footer-divider">
        <div class="footer-line"></div>
        <div class="footer-star">★</div>
        <div class="footer-line"></div>
    </div>
    <div class="footer-title">Tunisian License Plate Recognition System</div>
    <div class="footer-arabic">نظام التعرف على لوحات السيارات التونسية</div>
    <div class="footer-credits">Built with Streamlit | YOLOv8 + Tesseract/CRNN | 2024</div>
</div>
""", unsafe_allow_html=True)
