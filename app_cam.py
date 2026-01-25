import cv2
import numpy as np
import mediapipe as mp
from tensorflow.keras.models import load_model
import time

# --- Configuration ---
MODEL_PATH = 'asl_model.h5'
LABELS_PATH = 'labels.txt'
CONFIDENCE_THRESHOLD = 0.8
DEBOUNCE_FRAMES = 15
INACTIVITY_TIMEOUT = 10.0  # Seconds
IMG_SIZE = 224
PADDING = 20  # Padding around the hand crop

# --- Initialization ---
try:
    print(f"Loading model from {MODEL_PATH}...")
    model = load_model(MODEL_PATH)
    print("Model loaded successfully.")
    
    with open(LABELS_PATH, 'r') as f:
        labels = [line.strip() for line in f.readlines()]
    print(f"Loaded {len(labels)} labels: {labels}")
except Exception as e:
    print(f"Error loading model or labels: {e}")
    print("Please ensure you have run 'train_mobilenet.py' first.")
    exit(1)

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)

# --- State Variables ---
current_word = ""
full_sentence = ""
last_detected_letter = None
consistent_frame_count = 0
last_hand_time = time.time()  # Timestamp of last hand detection

cap = cv2.VideoCapture(0)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # Flip frame for mirror view
    frame = cv2.flip(frame, 1)
    h, w, c = frame.shape
    
    # Process with MediaPipe
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb_frame)

    hand_detected = False
    
    if results.multi_hand_landmarks:
        hand_detected = True
        last_hand_time = time.time() # Reset inactivity timer
        
        for hand_landmarks in results.multi_hand_landmarks:
            # Get Bounding Box
            x_min, y_min = w, h
            x_max, y_max = 0, 0
            
            for lm in hand_landmarks.landmark:
                x, y = int(lm.x * w), int(lm.y * h)
                x_min = min(x_min, x)
                y_min = min(y_min, y)
                x_max = max(x_max, x)
                y_max = max(y_max, y)
            
            # Add padding
            y_min = max(0, y_min - PADDING)
            y_max = min(h, y_max + PADDING)
            x_min = max(0, x_min - PADDING)
            x_max = min(w, x_max + PADDING)
            
            # Crop Hand ROI
            hand_roi = frame[y_min:y_max, x_min:x_max]
            
            if hand_roi.size > 0:
                # Preprocess for Model
                try:
                    img = cv2.resize(hand_roi, (IMG_SIZE, IMG_SIZE))
                    img = img / 255.0
                    img = np.expand_dims(img, axis=0)
                    
                    # Predict
                    prediction = model.predict(img, verbose=0)
                    idx = np.argmax(prediction)
                    confidence = prediction[0][idx]
                    predicted_char = labels[idx]
                    
                    # Logic: Confidence Threshold & Debounce
                    if confidence > CONFIDENCE_THRESHOLD:
                        if predicted_char == last_detected_letter:
                            consistent_frame_count += 1
                        else:
                            consistent_frame_count = 0
                            last_detected_letter = predicted_char
                        
                        # Register letter if consistent
                        if consistent_frame_count == DEBOUNCE_FRAMES:
                            # Avoid repeating the immediate last char in the word
                            if not current_word or current_word[-1] != predicted_char:
                                current_word += predicted_char
                                # Add visual feedback (flash or color change could be added here)
                    else:
                        consistent_frame_count = 0 
                        
                except Exception as e:
                    print(f"Prediction Error: {e}")

            # Draw Box & Landmarks
            cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)
            cv2.putText(frame, f"{last_detected_letter} ({int(confidence*100)}%)", 
                        (x_min, y_min - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            # mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

    # --- Inactivity Timer Logic ---
    time_elapsed = time.time() - last_hand_time
    time_remaining = max(0, INACTIVITY_TIMEOUT - time_elapsed)
    
    if time_elapsed > INACTIVITY_TIMEOUT and current_word:
        full_sentence += current_word + " "
        current_word = "" # Clear current word
        print(f"Word finalized. Sentence: {full_sentence}")

    # --- UI Overlay ---
    # 1. Info Panel
    cv2.rectangle(frame, (0, 0), (w, 100), (0, 0, 0), -1)
    
    # 2. Timer Bar
    bar_width = int((time_remaining / INACTIVITY_TIMEOUT) * w)
    bar_color = (0, 255, 255) if time_remaining > 3 else (0, 0, 255) # Yellow -> Red
    cv2.rectangle(frame, (0, 100), (bar_width, 105), bar_color, -1)
    
    # 3. Text
    cv2.putText(frame, f"Word: {current_word}", (20, 40), 
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    cv2.putText(frame, f"Sentence: {full_sentence}", (20, 80), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)

    # 4. Timer Text (Optional, mostly visual bar is enough)
    if not hand_detected and current_word:
         cv2.putText(frame, f"Finalizing in {int(time_remaining)}s...", (w - 250, 80), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)

    cv2.imshow('ASL Real-Time', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
