"""
Quick Test Script - Sign Language Hand Detection
Run this first to verify your camera and hand detection are working properly
Press 'q' to quit
"""

import cv2
import mediapipe as mp
import numpy as np

# Initialize MediaPipe Hands
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

def main():
    print("\n" + "="*60)
    print("HAND DETECTION TEST")
    print("="*60)
    print("This will test your camera and hand detection.")
    print("You should see:")
    print("  - Your video feed")
    print("  - Hand landmarks drawn on your hand")
    print("  - Landmark count displayed")
    print("\nPress 'q' to quit")
    print("="*60 + "\n")
    
    # Initialize webcam
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    
    with mp_hands.Hands(
        model_complexity=0,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
        max_num_hands=2  # Detect up to 2 hands for testing
    ) as hands:
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                print("Failed to grab frame")
                break
            
            # Flip frame horizontally
            frame = cv2.flip(frame, 1)
            
            # Convert to RGB
            image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image.flags.writeable = False
            
            # Process the image
            results = hands.process(image)
            
            # Convert back to BGR
            image.flags.writeable = True
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
            
            # Draw hand landmarks
            hand_count = 0
            if results.multi_hand_landmarks:
                hand_count = len(results.multi_hand_landmarks)
                for hand_landmarks in results.multi_hand_landmarks:
                    mp_drawing.draw_landmarks(
                        image,
                        hand_landmarks,
                        mp_hands.HAND_CONNECTIONS,
                        mp_drawing_styles.get_default_hand_landmarks_style(),
                        mp_drawing_styles.get_default_hand_connections_style()
                    )
            
            # Display info overlay
            overlay = image.copy()
            cv2.rectangle(overlay, (0, 0), (400, 100), (0, 0, 0), -1)
            cv2.addWeighted(overlay, 0.6, image, 0.4, 0, image)
            
            # Status text
            cv2.putText(image, 'HAND DETECTION TEST', (20, 35),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA)
            
            if hand_count > 0:
                cv2.putText(image, f'Hands Detected: {hand_count}', (20, 70),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)
                cv2.circle(image, (380, 70), 10, (0, 255, 0), -1)
            else:
                cv2.putText(image, 'No Hand Detected', (20, 70),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA)
                cv2.circle(image, (380, 70), 10, (0, 0, 255), -1)
            
            # Instructions
            cv2.putText(image, "Press 'q' to quit", (20, image.shape[0] - 20),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
            
            # Show the frame
            cv2.imshow('Hand Detection Test', image)
            
            # Quit on 'q'
            if cv2.waitKey(10) & 0xFF == ord('q'):
                break
    
    cap.release()
    cv2.destroyAllWindows()
    print("\n✓ Test complete!")
    print("If you saw your hand landmarks, you're ready to collect data!")
    print("\nRun: python sign_language_data_collector.py")

if __name__ == "__main__":
    main()
