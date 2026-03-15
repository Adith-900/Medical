import torch
import cv2
import numpy as np
import segmentation_models_pytorch as smp
import time

# ==================== CONFIGURATION ====================
MODEL_PATH = "research_model_t4_max.pth"

# Post-Processing Filter Parameters (DIAGNOSTIC MODE)
CONFIDENCE_THRESHOLD = 0.85      # Starting at 85% - middle ground
MIN_CONTOUR_AREA = 1000          # Slightly reduced
BORDER_MARGIN = 20               # Reduced margin
ENABLE_BORDER_REJECTION = False  # Start with OFF for testing
MAX_DETECTIONS = 3               # Allow up to 3 detections

# Advanced Filtering
ASPECT_RATIO_MIN = 0.4           # More lenient
ASPECT_RATIO_MAX = 2.5           # More lenient
ENABLE_ASPECT_FILTER = False     # Start with OFF for testing

# Debug Mode
SHOW_DEBUG_INFO = True           # Show why detections are filtered

# Visualization Parameters
OVERLAY_ALPHA = 0.4
BOX_COLOR = (0, 255, 0)
FILL_COLOR = (0, 0, 255)
BOX_THICKNESS = 2

# Camera Settings
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
CAMERA_INDEX = 0

# ==================== MODEL INITIALIZATION ====================
print("=" * 60)
print("🧠 AR Brain Tumor Segmentation - DIAGNOSTIC MODE")
print("=" * 60)
print("🔧 Initializing U-Net++ with EfficientNet-B3 backbone...")

model = smp.UnetPlusPlus(
    encoder_name="efficientnet-b3",
    encoder_weights=None,
    in_channels=3,
    classes=1
)

# Load trained weights
try:
    state_dict = torch.load(MODEL_PATH, map_location=torch.device('cpu'))
    model.load_state_dict(state_dict)
    print("✅ Model loaded successfully!")
    print(f"📊 Configuration:")
    print(f"   • Confidence Threshold: {CONFIDENCE_THRESHOLD * 100}%")
    print(f"   • Min Contour Area: {MIN_CONTOUR_AREA} pixels")
    print(f"   • Border Rejection: {'ENABLED' if ENABLE_BORDER_REJECTION else 'DISABLED'}")
    print(f"   • Aspect Ratio Filter: {'ENABLED' if ENABLE_ASPECT_FILTER else 'DISABLED'}")
    print(f"   • Debug Mode: {'ON' if SHOW_DEBUG_INFO else 'OFF'}")
except FileNotFoundError:
    print(f"❌ CRITICAL ERROR: Model file '{MODEL_PATH}' not found.")
    exit(1)
except Exception as e:
    print(f"❌ ERROR loading model: {e}")
    exit(1)

model.eval()

# ==================== CAMERA SETUP ====================
print("\n📷 Initializing camera...")
cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)

if not cap.isOpened():
    print("❌ ERROR: Cannot access camera.")
    exit(1)

MEAN = np.array([0.485, 0.456, 0.406])
STD = np.array([0.229, 0.224, 0.225])

print("✅ Camera active!")
print("\n" + "=" * 60)
print("📋 CONTROLS:")
print("   Q: Quit | B: Border Filter | A: Aspect Filter")
print("   +/-: Adjust threshold | D: Toggle debug info")
print("=" * 60 + "\n")

fps_start_time = time.time()
fps_frame_count = 0
current_fps = 0

# Debug counters
debug_stats = {
    'total_contours': 0,
    'filtered_area': 0,
    'filtered_border': 0,
    'filtered_aspect': 0,
    'passed': 0
}

# ==================== MAIN LOOP ====================
while True:
    ret, frame = cap.read()
    if not ret:
        continue

    # Calculate FPS
    fps_frame_count += 1
    if fps_frame_count >= 30:
        fps_end_time = time.time()
        current_fps = fps_frame_count / (fps_end_time - fps_start_time)
        fps_start_time = time.time()
        fps_frame_count = 0

    # --- PREPROCESSING ---
    img_resized = cv2.resize(frame, (256, 256))
    img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    img_norm = (img_rgb - MEAN) / STD
    img_tensor = torch.tensor(img_norm.transpose(2, 0, 1), dtype=torch.float32).unsqueeze(0)

    # --- INFERENCE ---
    with torch.no_grad():
        pred_logits = model(img_tensor)
        pred_prob = torch.sigmoid(pred_logits).numpy().squeeze()
        mask = (pred_prob > CONFIDENCE_THRESHOLD).astype(np.uint8)

    # Get max confidence in entire prediction
    global_max_confidence = np.max(pred_prob)

    # Reset debug stats for this frame
    debug_stats = {
        'total_contours': 0,
        'filtered_area': 0,
        'filtered_border': 0,
        'filtered_aspect': 0,
        'passed': 0
    }

    # --- POST-PROCESSING ---
    detection_count = 0
    max_confidence = 0
    valid_detections = []
    
    if np.sum(mask) > 0:
        mask_full = cv2.resize(mask, (frame.shape[1], frame.shape[0]), 
                              interpolation=cv2.INTER_NEAREST)
        contours, _ = cv2.findContours(mask_full, cv2.RETR_EXTERNAL, 
                                      cv2.CHAIN_APPROX_SIMPLE)
        pred_prob_full = cv2.resize(pred_prob, (frame.shape[1], frame.shape[0]))
        
        debug_stats['total_contours'] = len(contours)
        
        for cnt in contours:
            contour_area = cv2.contourArea(cnt)
            x, y, w, h = cv2.boundingRect(cnt)
            region_confidence = np.max(pred_prob_full[y:y+h, x:x+w])
            
            # Debug visualization for filtered contours
            filter_reason = None
            
            # FILTER 1: Area
            if contour_area < MIN_CONTOUR_AREA:
                debug_stats['filtered_area'] += 1
                filter_reason = f"AREA: {int(contour_area)}<{MIN_CONTOUR_AREA}"
                if SHOW_DEBUG_INFO:
                    cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 0, 255), 1)
                    cv2.putText(frame, filter_reason, (x, y-5),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0, 0, 255), 1)
                continue
            
            # FILTER 2: Border
            if ENABLE_BORDER_REJECTION:
                touches_left = x < BORDER_MARGIN
                touches_right = (x + w) > (frame.shape[1] - BORDER_MARGIN)
                touches_top = y < BORDER_MARGIN
                touches_bottom = (y + h) > (frame.shape[0] - BORDER_MARGIN)
                
                if any([touches_left, touches_right, touches_top, touches_bottom]):
                    debug_stats['filtered_border'] += 1
                    filter_reason = "BORDER"
                    if SHOW_DEBUG_INFO:
                        cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 1)
                        cv2.putText(frame, filter_reason, (x, y-5),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 0, 0), 1)
                    continue
            
            # FILTER 3: Aspect Ratio
            if ENABLE_ASPECT_FILTER:
                aspect_ratio = w / float(h) if h > 0 else 0
                if aspect_ratio < ASPECT_RATIO_MIN or aspect_ratio > ASPECT_RATIO_MAX:
                    debug_stats['filtered_aspect'] += 1
                    filter_reason = f"ASPECT: {aspect_ratio:.2f}"
                    if SHOW_DEBUG_INFO:
                        cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 255, 0), 1)
                        cv2.putText(frame, filter_reason, (x, y-5),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 0), 1)
                    continue
            
            # PASSED all filters
            debug_stats['passed'] += 1
            valid_detections.append({
                'contour': cnt,
                'bbox': (x, y, w, h),
                'area': contour_area,
                'confidence': region_confidence,
                'aspect_ratio': w / float(h) if h > 0 else 0
            })
        
        # Sort and limit detections
        valid_detections.sort(key=lambda d: d['confidence'], reverse=True)
        valid_detections = valid_detections[:MAX_DETECTIONS]
        
        # Draw valid detections
        overlay = frame.copy()
        draw_overlay = False
        
        for detection in valid_detections:
            draw_overlay = True
            detection_count += 1
            
            cnt = detection['contour']
            x, y, w, h = detection['bbox']
            region_confidence = detection['confidence']
            max_confidence = max(max_confidence, region_confidence)
            
            cv2.drawContours(overlay, [cnt], -1, FILL_COLOR, -1)
            cv2.rectangle(frame, (x, y), (x + w, y + h), BOX_COLOR, BOX_THICKNESS)
            
            label = f"TUMOR ({int(region_confidence * 100)}%)"
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
            cv2.rectangle(frame, (x, y - label_size[1] - 10), 
                         (x + label_size[0], y), BOX_COLOR, -1)
            cv2.putText(frame, label, (x, y - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
        
        if draw_overlay:
            cv2.addWeighted(overlay, OVERLAY_ALPHA, frame, 1 - OVERLAY_ALPHA, 0, frame)
    
    # --- STATUS HUD ---
    hud_height = 170 if SHOW_DEBUG_INFO else 130
    hud = np.zeros((hud_height, frame.shape[1], 3), dtype=np.uint8)
    cv2.addWeighted(hud, 0.6, frame[0:hud_height, :], 0.4, 0, frame[0:hud_height, :])
    
    cv2.putText(frame, f"FPS: {current_fps:.1f}", (10, 25),
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(frame, f"Threshold: {int(CONFIDENCE_THRESHOLD * 100)}%", (10, 50),
               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.putText(frame, f"Max Pred Confidence: {int(global_max_confidence * 100)}%", (10, 70),
               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
    cv2.putText(frame, f"Border: {'ON' if ENABLE_BORDER_REJECTION else 'OFF'} | Aspect: {'ON' if ENABLE_ASPECT_FILTER else 'OFF'}", 
               (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    # Debug info
    if SHOW_DEBUG_INFO:
        cv2.putText(frame, f"Debug: Found {debug_stats['total_contours']} contours", 
                   (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 200, 0), 1)
        cv2.putText(frame, f"Filtered: Area={debug_stats['filtered_area']} Border={debug_stats['filtered_border']} Aspect={debug_stats['filtered_aspect']}", 
                   (10, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 200, 0), 1)
        cv2.putText(frame, f"Passed: {debug_stats['passed']} | Showing: {detection_count}", 
                   (10, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
    
    if detection_count > 0:
        cv2.putText(frame, f"DETECTIONS: {detection_count}", (frame.shape[1] - 200, 25),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    else:
        cv2.putText(frame, "SCANNING...", (frame.shape[1] - 180, 25),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
    
    cv2.imshow("AR Brain Tumor Segmentation - DIAGNOSTIC MODE", frame)
    
    # --- KEYBOARD CONTROLS ---
    key = cv2.waitKey(1) & 0xFF
    
    if key == ord('q') or key == ord('Q'):
        break
    elif key == ord('b') or key == ord('B'):
        ENABLE_BORDER_REJECTION = not ENABLE_BORDER_REJECTION
        print(f"🔄 Border Rejection: {'ON' if ENABLE_BORDER_REJECTION else 'OFF'}")
    elif key == ord('a') or key == ord('A'):
        ENABLE_ASPECT_FILTER = not ENABLE_ASPECT_FILTER
        print(f"🔄 Aspect Filter: {'ON' if ENABLE_ASPECT_FILTER else 'OFF'}")
    elif key == ord('d') or key == ord('D'):
        SHOW_DEBUG_INFO = not SHOW_DEBUG_INFO
        print(f"🔄 Debug Info: {'ON' if SHOW_DEBUG_INFO else 'OFF'}")
    elif key == ord('+') or key == ord('='):
        CONFIDENCE_THRESHOLD = min(0.99, CONFIDENCE_THRESHOLD + 0.02)
        print(f"🔄 Threshold: {int(CONFIDENCE_THRESHOLD * 100)}%")
    elif key == ord('-') or key == ord('_'):
        CONFIDENCE_THRESHOLD = max(0.70, CONFIDENCE_THRESHOLD - 0.02)
        print(f"🔄 Threshold: {int(CONFIDENCE_THRESHOLD * 100)}%")

cap.release()
cv2.destroyAllWindows()
print("✅ Program terminated.")



