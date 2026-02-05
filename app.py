"""
Flask Web Application for Sign Language Recognition
Run this to access the system via web browser at http://localhost:5000
"""

from flask import Flask, render_template, Response, jsonify, request
import cv2
import numpy as np
import mediapipe as mp
import os

app = Flask(__name__)

# Initialize MediaPipe Hands using legacy API
mp_hands_module = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

# Configuration
ALPHABET = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 
            'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z']
NUMBERS = ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9']
PHRASES = ['Hello', 'Thanks', 'Please', 'Sorry', 'Yes', 'No', 
           'Help', 'Stop', 'Good', 'Bad', 'Friend', 'Family',
           'ILoveYou', 'Goodbye', 'Welcome']
ACTIONS = ALPHABET + NUMBERS + PHRASES

NUM_SEQUENCES = 30
SEQUENCE_LENGTH = 30
DATA_PATH = os.path.join('MP_Data')

# Global variables
camera = None
hands_detector = None
collection_state = {
    'is_collecting': False,
    'current_action': None,
    'current_sequence': 0,
    'current_frame': 0,
    'total_collected': 0,
    'paused': False
}

def extract_keypoints(results):
    """Extract hand landmarks and flatten them into a single array."""
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            keypoints = []
            for landmark in hand_landmarks.landmark:
                keypoints.extend([landmark.x, landmark.y, landmark.z])
            return np.array(keypoints)
    return np.zeros(21 * 3)

def get_camera():
    """Get or initialize camera."""
    global camera
    if camera is None or not camera.isOpened():
        camera = cv2.VideoCapture(0)
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    return camera

def get_hands_detector():
    """Get or initialize hands detector."""
    global hands_detector
    if hands_detector is None:
        hands_detector = mp_hands_module.Hands(
            model_complexity=0,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
            max_num_hands=1
        )
    return hands_detector

def generate_frames(mode='test'):
    """Generate video frames with hand detection."""
    cap = get_camera()
    hands = get_hands_detector()
    
    while True:
        success, frame = cap.read()
        if not success:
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
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                mp_drawing.draw_landmarks(
                    image,
                    hand_landmarks,
                    mp_hands_module.HAND_CONNECTIONS,
                    mp_drawing_styles.get_default_hand_landmarks_style(),
                    mp_drawing_styles.get_default_hand_connections_style()
                )
        
        # Add overlay based on mode
        if mode == 'test':
            # Test mode overlay
            overlay = image.copy()
            cv2.rectangle(overlay, (10, 10), (400, 80), (0, 0, 0), -1)
            cv2.addWeighted(overlay, 0.6, image, 0.4, 0, image)
            
            cv2.putText(image, 'HAND DETECTION TEST', (20, 40),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)
            
            if results.multi_hand_landmarks:
                cv2.putText(image, 'Hand: DETECTED', (20, 65),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2, cv2.LINE_AA)
            else:
                cv2.putText(image, 'Hand: NOT DETECTED', (20, 65),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2, cv2.LINE_AA)
        
        elif mode == 'collect' and collection_state['is_collecting']:
            # Collection mode overlay
            overlay = image.copy()
            cv2.rectangle(overlay, (0, 0), (640, 120), (0, 0, 0), -1)
            cv2.addWeighted(overlay, 0.6, image, 0.4, 0, image)
            
            action = collection_state['current_action']
            sequence = collection_state['current_sequence']
            frame_num = collection_state['current_frame']
            
            cv2.putText(image, f'ACTION: {action}', (20, 40),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)
            cv2.putText(image, f'Sequence: {sequence + 1}/{NUM_SEQUENCES}', (20, 75),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(image, f'Frame: {frame_num + 1}/{SEQUENCE_LENGTH}', (20, 105),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
            
            # Recording indicator
            if not collection_state['paused']:
                cv2.circle(image, (image.shape[1] - 50, 50), 20, (0, 0, 255), -1)
                cv2.putText(image, 'REC', (image.shape[1] - 100, 60),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA)
        
        # Encode frame
        ret, buffer = cv2.imencode('.jpg', image)
        frame = buffer.tobytes()
        
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

@app.route('/')
def index():
    """Main page."""
    return render_template('index.html', actions=ACTIONS, 
                         num_sequences=NUM_SEQUENCES,
                         sequence_length=SEQUENCE_LENGTH)

@app.route('/video_feed/<mode>')
def video_feed(mode):
    """Video streaming route."""
    return Response(generate_frames(mode=mode),
                   mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/api/start_collection', methods=['POST'])
def start_collection():
    """Start data collection for a specific action."""
    data = request.json
    action = data.get('action')
    
    if action not in ACTIONS:
        return jsonify({'error': 'Invalid action'}), 400
    
    # Create directory structure
    for seq in range(NUM_SEQUENCES):
        try:
            os.makedirs(os.path.join(DATA_PATH, action, str(seq)))
        except:
            pass
    
    collection_state['is_collecting'] = True
    collection_state['current_action'] = action
    collection_state['current_sequence'] = 0
    collection_state['current_frame'] = 0
    collection_state['paused'] = False
    
    return jsonify({'status': 'started', 'action': action})

@app.route('/api/collect_frame', methods=['POST'])
def collect_frame():
    """Collect a single frame of data."""
    if not collection_state['is_collecting']:
        return jsonify({'error': 'Collection not started'}), 400
    
    cap = get_camera()
    hands = get_hands_detector()
    
    success, frame = cap.read()
    if not success:
        return jsonify({'error': 'Failed to capture frame'}), 500
    
    # Flip and process frame
    frame = cv2.flip(frame, 1)
    image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image.flags.writeable = False
    results = hands.process(image)
    
    # Extract and save keypoints
    keypoints = extract_keypoints(results)
    action = collection_state['current_action']
    sequence = collection_state['current_sequence']
    frame_num = collection_state['current_frame']
    
    npy_path = os.path.join(DATA_PATH, action, str(sequence), str(frame_num))
    np.save(npy_path, keypoints)
    
    # Update state
    collection_state['current_frame'] += 1
    collection_state['total_collected'] += 1
    
    # Check if sequence is complete
    if collection_state['current_frame'] >= SEQUENCE_LENGTH:
        collection_state['current_frame'] = 0
        collection_state['current_sequence'] += 1
        collection_state['paused'] = True
        
        # Check if all sequences are complete
        if collection_state['current_sequence'] >= NUM_SEQUENCES:
            collection_state['is_collecting'] = False
            return jsonify({
                'status': 'completed',
                'total_collected': collection_state['total_collected']
            })
        
        return jsonify({
            'status': 'sequence_complete',
            'sequence': collection_state['current_sequence'],
            'total_collected': collection_state['total_collected']
        })
    
    return jsonify({
        'status': 'collecting',
        'frame': collection_state['current_frame'],
        'sequence': collection_state['current_sequence'],
        'total_collected': collection_state['total_collected']
    })

@app.route('/api/resume_collection', methods=['POST'])
def resume_collection():
    """Resume collection after pause."""
    collection_state['paused'] = False
    return jsonify({'status': 'resumed'})

@app.route('/api/stop_collection', methods=['POST'])
def stop_collection():
    """Stop data collection."""
    collection_state['is_collecting'] = False
    total = collection_state['total_collected']
    collection_state['total_collected'] = 0
    return jsonify({'status': 'stopped', 'total_collected': total})

@app.route('/api/stats')
def get_stats():
    """Get collection statistics."""
    stats = {
        'total_actions': len(ACTIONS),
        'alphabet_count': len(ALPHABET),
        'numbers_count': len(NUMBERS),
        'phrases_count': len(PHRASES),
        'sequences_per_action': NUM_SEQUENCES,
        'frames_per_sequence': SEQUENCE_LENGTH,
        'total_frames': len(ACTIONS) * NUM_SEQUENCES * SEQUENCE_LENGTH
    }
    return jsonify(stats)

@app.route('/api/collection_state')
def get_collection_state():
    """Get current collection state."""
    return jsonify(collection_state)

if __name__ == '__main__':
    print("\n" + "="*70)
    print("[*] SIGN LANGUAGE RECOGNITION - WEB APPLICATION")
    print("="*70)
    print(f"\n[OK] Server starting...")
    print(f"[OK] Open your browser and go to: http://localhost:5000")
    print(f"\n[i] Dataset Info:")
    print(f"   - Total Actions: {len(ACTIONS)}")
    print(f"   - Alphabet: {len(ALPHABET)} letters")
    print(f"   - Numbers: {len(NUMBERS)} digits")
    print(f"   - Phrases: {len(PHRASES)} gestures")
    print(f"\n[+] Features:")
    print(f"   - Live camera feed in browser")
    print(f"   - Interactive data collection")
    print(f"   - Real-time hand detection")
    print(f"   - Progress tracking")
    print(f"\n[!] Press Ctrl+C to stop the server")
    print("="*70 + "\n")
    
    app.run(debug=True, host='0.0.0.0', port=5000, threaded=True)
