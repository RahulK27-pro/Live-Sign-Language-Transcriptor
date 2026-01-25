import os
# Force TensorFlow to use CPU only to avoid conflicts with MediaPipe/OpenCV on some systems
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

from keras.models import model_from_json
from keras.utils import to_categorical
from keras.layers import LSTM, Dense
from keras.callbacks import TensorBoard
import json
import numpy as np
import cv2
import sys

print("DEBUG: Keras imports successful")

from function import*
print("DEBUG: Imports from function.py successful")

print("DEBUG: All imports successful")

from keras.models import Sequential

try:
    # Build model architecture directly (Keras 3.x compatible)
    # This is the same architecture as in trainmodel.py
    print("DEBUG: Building model architecture...")
    model = Sequential([
        LSTM(64, return_sequences=True, activation='relu', input_shape=(30, 63)),
        LSTM(128, return_sequences=True, activation='relu'),
        LSTM(64, return_sequences=False, activation='relu'),
        Dense(64, activation='relu'),
        Dense(32, activation='relu'),
        Dense(len(actions), activation='softmax')
    ])
    
    print("DEBUG: Loading weights from model5.h5...")
    model.load_weights('model5.h5')
    
    model.compile(optimizer='Adam', loss='categorical_crossentropy', metrics=['categorical_accuracy'])
    print("DEBUG: Model loaded and compiled")
    
    colors = []
    for i in range(0,20):
        colors.append((245, 117, 16))
        
    def prob_viz(res, actions, input_frame, colors, threshold):
        output_frame = input_frame.copy()
        for num, prob in enumerate(res):
            if prob > threshold:
                cv2.rectangle(output_frame, (0,60+num*40), (int(prob*100), 90+num*40), colors[num], -1)
            cv2.putText(output_frame, actions[num], (0, 85+num*40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2, cv2.LINE_AA)
            
        return output_frame
    
    sequence = []
    sentence = []
    accuracy = []
    predictions = []
    threshold = 0.8
    
    print("DEBUG: Opening camera...")
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: Camera failed to open")
        exit(1)
    
    print("DEBUG: Starting MediaPipe loop...")
    with mp_hands.Hands(max_num_hands=4, 
                        min_detection_confidence=0.5,
                        min_tracking_confidence=0.5) as hands:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                print("DEBUG: Failed to read frame")
                break
            
            # print("DEBUG: Frame received") # Commented out to avoid spam
            
            cropped_frame = frame[40:400, 0:300]
            
            frame = cv2.rectangle(frame, (0,0), (300, 400), (255,255,255), 2)
            image, results = mediapipe_detection(cropped_frame, hands)
            
            keypoints = extract_keypoints(results)
            sequence.append(keypoints)
            sequence = sequence[-30:]
            
            if len(sequence) == 30:
                res = model.predict(np.expand_dims(sequence, axis=0), verbose=0)[0]
                predictions.append(np.argmax(res))
                # print(f"Raw probabilities: {res}, Predicted class: {actions[np.argmax(res)]}")
            
                if np.unique(predictions[-10:])[0] == np.argmax(res):
                    if res[np.argmax(res)] > threshold:
                        if len(sentence) > 0:
                            if actions[np.argmax(res)] != sentence[-1]:
                                sentence.append(actions[np.argmax(res)])
                                accuracy.append(str(res[np.argmax(res)]*100))
                        else:
                            sentence.append(actions[np.argmax(res)])
                            accuracy.append(str(res[np.argmax(res)]*100))
                if len(sentence)>1:
                    sentence = sentence[-1:]
                    accuracy = accuracy[-1:]
            
            cv2.rectangle(frame, (0,0), (300,400), (245, 117, 16), 2)
            output_text = 'output: ' + ' '.join(sentence) + ' '.join(accuracy)
            cv2.putText(frame, output_text, (3,30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255,255), 2, cv2.LINE_AA)
            cv2.imshow('open cv feed', frame)
            
            if cv2.waitKey(10) & 0xFF == ord('q'):
                print("DEBUG: 'q' pressed, exiting...")
                break
    
    cap.release()
    cv2.destroyAllWindows()
    print("DEBUG: Application finished cleanly")

except Exception as e:
    import traceback
    print("\nCRITICAL ERROR CAUGHT:", file=sys.stdout)
    print(f"Error Type: {type(e).__name__}", file=sys.stdout)
    print(f"Error Message: {e}", file=sys.stdout)
    print("Traceback:", file=sys.stdout)
    traceback.print_exc(file=sys.stdout)
    input("Press Enter to exit...")  # Keep window open