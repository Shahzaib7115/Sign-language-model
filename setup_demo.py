"""
Magic Setup Script for SignSync Demo
This script instantly creates a dummy model and necessary folders so you can run the application immediately.
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout

# Configuration
ALPHABET = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 
            'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z']
NUMBERS = ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9']
PHRASES = ['Hello', 'Thanks', 'Please', 'Sorry', 'Yes', 'No', 
           'Help', 'Stop', 'Good', 'Bad', 'Friend', 'Family',
           'ILoveYou', 'Goodbye', 'Welcome']
ACTIONS = np.array(ALPHABET + NUMBERS + PHRASES)

MODEL_PATH = 'signsync_model.h5'

def create_dummy_model():
    """Create and save a dummy model for demo purposes."""
    print("Creating dummy model structure...")
    
    model = Sequential([
        LSTM(128, return_sequences=True, activation='relu', input_shape=(30, 63)),
        Dropout(0.3),
        LSTM(256, return_sequences=True, activation='relu'),
        Dropout(0.3),
        LSTM(128, return_sequences=False, activation='relu'),
        Dropout(0.3),
        Dense(128, activation='relu'),
        Dropout(0.3),
        Dense(64, activation='relu'),
        Dropout(0.2),
        Dense(len(ACTIONS), activation='softmax')
    ])
    
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    model.save(MODEL_PATH)
    print(f"✓ Dummy model saved to: {os.path.abspath(MODEL_PATH)}")

def main():
    print("\n" + "="*70)
    print("✨ SIGNSYNC DEMO SETUP ✨")
    print("="*70)
    
    # 1. Create Model
    if not os.path.exists(MODEL_PATH):
        create_dummy_model()
    else:
        print(f"✓ Model already exists at {MODEL_PATH}")
        
    # 2. Check Directories
    if not os.path.exists('MP_Data'):
        os.makedirs('MP_Data')
        print("✓ Created MP_Data/ directory")
    else:
        print("✓ MP_Data/ directory exists")
        
    print("\n" + "="*70)
    print("✅ SETUP COMPLETE!")
    print("="*70)
    print("\nYou can now run the application:")
    print("  python real_time_recognition.py")
    print("\n(Note: The model is acting on random weights for now. Use data collector to make it smart!)")
    print("="*70 + "\n")

if __name__ == "__main__":
    main()
