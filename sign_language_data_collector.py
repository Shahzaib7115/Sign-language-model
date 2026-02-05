import cv2
import numpy as np
import os
import mediapipe as mp
import time

# Initialize MediaPipe Hands
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

# Configuration
# Comprehensive Sign Language Actions
# Alphabet (A-Z)
ALPHABET = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 
            'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z']

# Numbers (0-9)
NUMBERS = ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9']

# Common Phrases and Words
PHRASES = ['Hello', 'Thanks', 'Please', 'Sorry', 'Yes', 'No', 
           'Help', 'Stop', 'Good', 'Bad', 'Friend', 'Family',
           'ILoveYou', 'Goodbye', 'Welcome']

# Combine all actions
ACTIONS = np.array(ALPHABET + NUMBERS + PHRASES)

NUM_SEQUENCES = 30  # Number of sequences per action
SEQUENCE_LENGTH = 30  # Number of frames per sequence
DATA_PATH = os.path.join('MP_Data')

# Create directory structure
for action in ACTIONS:
    for sequence in range(NUM_SEQUENCES):
        try:
            os.makedirs(os.path.join(DATA_PATH, action, str(sequence)))
        except:
            pass

def extract_keypoints(results):
    """
    Extract hand landmarks and flatten them into a single array.
    Returns a flattened array of (x, y, z) coordinates for all 21 landmarks.
    If no hand is detected, returns zeros.
    """
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            # Extract x, y, z for all 21 landmarks
            keypoints = []
            for landmark in hand_landmarks.landmark:
                keypoints.extend([landmark.x, landmark.y, landmark.z])
            return np.array(keypoints)
    # Return zeros if no hand detected (21 landmarks × 3 coordinates = 63 values)
    return np.zeros(21 * 3)

def main():
    # Initialize webcam
    cap = cv2.VideoCapture(0)
    
    # Set camera resolution for better quality
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    
    # Initialize MediaPipe Hands with confidence thresholds
    with mp_hands.Hands(
        model_complexity=0,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
        max_num_hands=1  # Track one hand at a time
    ) as hands:
        
        # Loop through actions
        for action in ACTIONS:
            # Loop through sequences (videos)
            for sequence in range(NUM_SEQUENCES):
                # Loop through frames in each sequence
                for frame_num in range(SEQUENCE_LENGTH):
                    
                    # Read frame from webcam
                    ret, frame = cap.read()
                    if not ret:
                        print("Failed to grab frame")
                        break
                    
                    # Flip frame horizontally for mirror effect
                    frame = cv2.flip(frame, 1)
                    
                    # Convert BGR to RGB for MediaPipe
                    image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    image.flags.writeable = False
                    
                    # Process the image and detect hands
                    results = hands.process(image)
                    
                    # Convert back to BGR for OpenCV
                    image.flags.writeable = True
                    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
                    
                    # Draw hand landmarks on the image
                    if results.multi_hand_landmarks:
                        for hand_landmarks in results.multi_hand_landmarks:
                            mp_drawing.draw_landmarks(
                                image,
                                hand_landmarks,
                                mp_hands.HAND_CONNECTIONS,
                                mp_drawing_styles.get_default_hand_landmarks_style(),
                                mp_drawing_styles.get_default_hand_connections_style()
                            )
                    
                    # Display collection status on screen
                    # Add semi-transparent overlay for better text visibility
                    overlay = image.copy()
                    cv2.rectangle(overlay, (0, 0), (640, 120), (0, 0, 0), -1)
                    cv2.addWeighted(overlay, 0.6, image, 0.4, 0, image)
                    
                    # Display current action and sequence info
                    cv2.putText(image, f'ACTION: {action}', (20, 40),
                               cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)
                    cv2.putText(image, f'Sequence: {sequence + 1}/{NUM_SEQUENCES}', (20, 80),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
                    cv2.putText(image, f'Frame: {frame_num + 1}/{SEQUENCE_LENGTH}', (20, 115),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
                    
                    # Special handling for the first frame of each sequence
                    if frame_num == 0:
                        # Add "GET READY" message
                        cv2.putText(image, 'GET READY!', (400, 300),
                                   cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 255), 4, cv2.LINE_AA)
                        cv2.putText(image, f'Starting in...', (450, 380),
                                   cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2, cv2.LINE_AA)
                        cv2.imshow('Sign Language Data Collection', image)
                        cv2.waitKey(2000)  # Wait 2 seconds before starting sequence
                    else:
                        # Show "RECORDING" indicator
                        cv2.circle(image, (1200, 50), 20, (0, 0, 255), -1)
                        cv2.putText(image, 'REC', (1150, 60),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA)
                    
                    # Show the frame
                    cv2.imshow('Sign Language Data Collection', image)
                    
                    # Extract keypoints and save them
                    keypoints = extract_keypoints(results)
                    npy_path = os.path.join(DATA_PATH, action, str(sequence), str(frame_num))
                    np.save(npy_path, keypoints)
                    
                    # Break loop if 'q' is pressed
                    if cv2.waitKey(10) & 0xFF == ord('q'):
                        cap.release()
                        cv2.destroyAllWindows()
                        return
                
                # Show completion message after each sequence
                ret, frame = cap.read()
                if ret:
                    frame = cv2.flip(frame, 1)
                    cv2.putText(frame, f'Sequence {sequence + 1} Complete!', (350, 300),
                               cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3, cv2.LINE_AA)
                    cv2.putText(frame, 'Relax for 2 seconds...', (400, 380),
                               cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)
                    cv2.imshow('Sign Language Data Collection', image)
                    cv2.waitKey(2000)  # 2-second pause between sequences
        
        # Show final completion message
        ret, frame = cap.read()
        if ret:
            frame = cv2.flip(frame, 1)
            cv2.putText(frame, 'DATA COLLECTION COMPLETE!', (250, 300),
                       cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3, cv2.LINE_AA)
            cv2.putText(frame, 'Press any key to exit...', (380, 380),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.imshow('Sign Language Data Collection', frame)
            cv2.waitKey(3000)
    
    # Release resources
    cap.release()
    cv2.destroyAllWindows()
    print("\n" + "="*60)
    print("DATA COLLECTION COMPLETED SUCCESSFULLY!")
    print("="*60)
    print(f"Total sequences collected: {len(ACTIONS) * NUM_SEQUENCES}")
    print(f"Total frames collected: {len(ACTIONS) * NUM_SEQUENCES * SEQUENCE_LENGTH}")
    print(f"Data saved in: {os.path.abspath(DATA_PATH)}")
    print("="*60)

if __name__ == "__main__":
    print("\n" + "="*70)
    print("COMPREHENSIVE SIGN LANGUAGE DATASET COLLECTOR")
    print("="*70)
    print(f"Total Actions: {len(ACTIONS)}")
    print(f"  - Alphabet (A-Z): {len(ALPHABET)} letters")
    print(f"  - Numbers (0-9): {len(NUMBERS)} digits")
    print(f"  - Common Phrases: {len(PHRASES)} gestures")
    print(f"\nSequences per action: {NUM_SEQUENCES}")
    print(f"Frames per sequence: {SEQUENCE_LENGTH}")
    print(f"\nTotal sequences to collect: {len(ACTIONS) * NUM_SEQUENCES}")
    print(f"Total frames to collect: {len(ACTIONS) * NUM_SEQUENCES * SEQUENCE_LENGTH}")
    print(f"\nEstimated time: ~{int((len(ACTIONS) * NUM_SEQUENCES * (SEQUENCE_LENGTH * 0.033 + 2)) / 60)} minutes")
    print("\nActions to collect:")
    print(f"  Alphabet: {', '.join(ALPHABET)}")
    print(f"  Numbers: {', '.join(NUMBERS)}")
    print(f"  Phrases: {', '.join(PHRASES)}")
    print("\nInstructions:")
    print("- Position yourself in front of the camera")
    print("- You'll have 2 seconds to get ready before each sequence")
    print("- Perform the sign gesture clearly for 30 frames (~1 second)")
    print("- Press 'q' at any time to quit and save progress")
    print("="*70 + "\n")
    
    input("Press ENTER to start data collection...")
    main()
