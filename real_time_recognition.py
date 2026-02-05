"""
Real-Time Sign Language Recognition with Ollama Integration
This script recognizes sign language gestures in real-time and converts them to fluent sentences.
"""

import cv2
import numpy as np
import os
import requests
import json
import pyttsx3
import time

# --- Dependency Imports with Graceful Fallback ---
print("Initializing components...", end=" ")

AI_AVAILABLE = False
MEDIAPIPE_AVAILABLE = False

try:
    import mediapipe as mp
    try:
        if not hasattr(mp, 'solutions'):
            raise AttributeError("mediapipe.solutions missing")
        mp_hands = mp.solutions.hands
        mp_drawing = mp.solutions.drawing_utils
        mp_drawing_styles = mp.solutions.drawing_styles
        MEDIAPIPE_AVAILABLE = True
        print("[OK] MediaPipe", end=" ")
    except AttributeError:
        print("[WARN] MediaPipe (Limited)", end=" ")
except ImportError:
    print("[MISSING] MediaPipe (Missing)", end=" ")

try:
    from tensorflow import keras
    AI_AVAILABLE = True
    print("[OK] TensorFlow", end=" ")
except ImportError:
    print("[MISSING] TensorFlow (Missing)", end=" ")
except Exception:
    print("[ERROR] TensorFlow (Error)", end=" ")

print("\n")
# -----------------------------------------------

# Initialize text-to-speech engine
try:
    tts_engine = pyttsx3.init()
except:
    tts_engine = None
    print("⚠️ Text-to-Speech unavailable")

# Configuration - must match your training data
ALPHABET = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 
            'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z']
NUMBERS = ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9']
PHRASES = ['Hello', 'Thanks', 'Please', 'Sorry', 'Yes', 'No', 
           'Help', 'Stop', 'Good', 'Bad', 'Friend', 'Family',
           'ILoveYou', 'Goodbye', 'Welcome']
ACTIONS = np.array(ALPHABET + NUMBERS + PHRASES)

SEQUENCE_LENGTH = 30
CONFIDENCE_THRESHOLD = 0.8
OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "llama3"

def extract_keypoints(results):
    if not MEDIAPIPE_AVAILABLE: return np.zeros(63)
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            keypoints = []
            for landmark in hand_landmarks.landmark:
                keypoints.extend([landmark.x, landmark.y, landmark.z])
            return np.array(keypoints)
    return np.zeros(21 * 3)

def load_model(model_path='signsync_model.h5'):
    if not AI_AVAILABLE:
        return None
    
    if not os.path.exists(model_path):
        print(f"[WARN] Model '{model_path}' not found - running in Demo Mode (No Predictions)")
        return None
    
    try:
        model = keras.models.load_model(model_path)
        print(f"[OK] Model loaded successfully")
        return model
    except Exception as e:
        print(f"[ERROR] Error loading model: {e}")
        return None

def check_ollama():
    try:
        requests.get("http://localhost:11434/", timeout=0.5)
        return True
    except:
        return False

def generate_sentence_with_ollama(words):
    if not words: return ""
    words_str = ' '.join(words)
    prompt = f"Convert these sign language words into a single fluent English sentence: {words_str}\n\nProvide ONLY the sentence, nothing else."
    
    try:
        response = requests.post(OLLAMA_URL, json={"model": OLLAMA_MODEL, "prompt": prompt, "stream": False}, timeout=5)
        if response.status_code == 200:
            return response.json().get('response', '').strip()
    except:
        pass
    return ' '.join(words)

def speak_text(text):
    if tts_engine:
        try:
            tts_engine.say(text)
            tts_engine.runAndWait()
        except: pass

def main():
    print("="*70)
    print("SIGN LANGUAGE RECOGNITION (SAFE MODE)")
    print("="*70)
    
    model = load_model()
    ollama_active = check_ollama()
    
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    
    sequence = []
    collected_words = []
    current_prediction = ""
    confidence = 0.0
    
    # Initialize Hands if available
    hands = None
    if MEDIAPIPE_AVAILABLE:
        hands = mp_hands.Hands(model_complexity=0, min_detection_confidence=0.5, min_tracking_confidence=0.5)

    print("\n🎥 Starting Camera...")
    print("Commands: [Space] Generate Sentence | [C] Clear | [Q] Quit\n")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break
        
        frame = cv2.flip(frame, 1)
        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image.flags.writeable = False
        
        results = None
        if hands:
            results = hands.process(image)
        
        image.flags.writeable = True
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        
        # Draw landmarks
        if results and results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                mp_drawing.draw_landmarks(image, hand_landmarks, mp_hands.HAND_CONNECTIONS,
                                        mp_drawing_styles.get_default_hand_landmarks_style(),
                                        mp_drawing_styles.get_default_hand_connections_style())

        # Logic only if AI is available
        if MEDIAPIPE_AVAILABLE and AI_AVAILABLE and model and results:
            keypoints = extract_keypoints(results)
            sequence.append(keypoints)
            sequence = sequence[-SEQUENCE_LENGTH:]
            
            if len(sequence) == SEQUENCE_LENGTH:
                try:
                    res = model.predict(np.expand_dims(sequence, axis=0), verbose=0)[0]
                    idx = np.argmax(res)
                    if res[idx] > CONFIDENCE_THRESHOLD:
                        current_prediction = ACTIONS[idx]
                        confidence = res[idx]
                        # Simple debounce
                        if not collected_words or collected_words[-1] != current_prediction:
                             if confidence > 0.9: # Stricter for demo
                                collected_words.append(current_prediction)
                except:
                    pass

        # --- UI DRAWING ---
        overlay = image.copy()
        cv2.rectangle(overlay, (0, 0), (image.shape[1], 80), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.7, image, 0.3, 0, image)
        
        status_text = "SYSTEM READY"
        color = (0, 255, 0)
        
        if not MEDIAPIPE_AVAILABLE:
            status_text = "[X] MEDIAPIPE MISSING"
            color = (0, 0, 255)
        elif not AI_AVAILABLE:
            status_text = "[!] AI BRAIN MISSING"
            color = (0, 165, 255)
            
        cv2.putText(image, status_text, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
        
        if collected_words:
            cv2.putText(image, " ".join(collected_words[-5:]), (20, image.shape[0]-30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

        cv2.imshow('SignSync', image)
        
        key = cv2.waitKey(10) & 0xFF
        if key == ord('q'): break
        if key == ord('c'): collected_words = []
        if key == ord(' '): 
            if ollama_active:
                sent = generate_sentence_with_ollama(collected_words)
                print(f"AI: {sent}")
                speak_text(sent)
                collected_words = []
            else:
                speak_text(" ".join(collected_words))
                collected_words = []

    cap.release()
    cv2.destroyAllWindows()
    if hands: hands.close()

if __name__ == "__main__":
    main()
