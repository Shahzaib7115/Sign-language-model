"""
Sign Language LSTM Model Training Script
This script trains an LSTM neural network on the collected sign language dataset.
"""

import numpy as np
import os
from sklearn.model_selection import train_test_split
from tensorflow import keras
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import TensorBoard, EarlyStopping, ModelCheckpoint
from tensorflow.keras.utils import to_categorical
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
import datetime

# Configuration - must match data collection
ALPHABET = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 
            'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z']
NUMBERS = ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9']
PHRASES = ['Hello', 'Thanks', 'Please', 'Sorry', 'Yes', 'No', 
           'Help', 'Stop', 'Good', 'Bad', 'Friend', 'Family',
           'ILoveYou', 'Goodbye', 'Welcome']
ACTIONS = np.array(ALPHABET + NUMBERS + PHRASES)

NUM_SEQUENCES = 30
SEQUENCE_LENGTH = 30
DATA_PATH = 'MP_Data'

# Create label map
label_map = {label: num for num, label in enumerate(ACTIONS)}

def load_dataset():
    """Load the collected dataset from MP_Data folder."""
    print("\n" + "="*70)
    print("LOADING DATASET")
    print("="*70)
    
    sequences = []
    labels = []
    
    total_actions = len(ACTIONS)
    
    for action_idx, action in enumerate(ACTIONS):
        print(f"Loading action {action_idx + 1}/{total_actions}: {action}")
        
        for sequence in range(NUM_SEQUENCES):
            window = []
            
            for frame_num in range(SEQUENCE_LENGTH):
                # Load keypoints from .npy file
                npy_path = os.path.join(DATA_PATH, action, str(sequence), f"{frame_num}.npy")
                
                if os.path.exists(npy_path):
                    keypoints = np.load(npy_path)
                    window.append(keypoints)
                else:
                    print(f"  ⚠ Warning: Missing file {npy_path}")
                    # Use zeros if file is missing
                    window.append(np.zeros(63))
            
            # Only add if we have the full sequence
            if len(window) == SEQUENCE_LENGTH:
                sequences.append(window)
                labels.append(label_map[action])
    
    print(f"\n✓ Loaded {len(sequences)} sequences")
    print(f"✓ Total actions: {len(ACTIONS)}")
    print("="*70)
    
    return np.array(sequences), np.array(labels)

def create_model(input_shape, num_classes):
    """Build the LSTM neural network."""
    print("\n" + "="*70)
    print("BUILDING LSTM MODEL")
    print("="*70)
    
    model = Sequential([
        # First LSTM layer
        LSTM(128, return_sequences=True, activation='relu', 
             input_shape=input_shape),
        Dropout(0.3),
        
        # Second LSTM layer
        LSTM(256, return_sequences=True, activation='relu'),
        Dropout(0.3),
        
        # Third LSTM layer
        LSTM(128, return_sequences=False, activation='relu'),
        Dropout(0.3),
        
        # Dense layers
        Dense(128, activation='relu'),
        Dropout(0.3),
        
        Dense(64, activation='relu'),
        Dropout(0.2),
        
        # Output layer
        Dense(num_classes, activation='softmax')
    ])
    
    print(f"[OK] Model created with input shape: {input_shape}")
    print(f"[OK] Output classes: {num_classes}")
    print("="*70)
    
    return model

def plot_training_history(history):
    """Plot training and validation accuracy/loss."""
    print("\nGenerating training history plots...")
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    # Accuracy plot
    ax1.plot(history.history['accuracy'], label='Training Accuracy', linewidth=2)
    ax1.plot(history.history['val_accuracy'], label='Validation Accuracy', linewidth=2)
    ax1.set_title('Model Accuracy', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Accuracy', fontsize=12)
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)
    
    # Loss plot
    ax2.plot(history.history['loss'], label='Training Loss', linewidth=2)
    ax2.plot(history.history['val_loss'], label='Validation Loss', linewidth=2)
    ax2.set_title('Model Loss', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Loss', fontsize=12)
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('training_history.png', dpi=300, bbox_inches='tight')
    print("[OK] Training history saved as 'training_history.png'")
    plt.show()

def plot_confusion_matrix(y_true, y_pred, actions):
    """Plot confusion matrix."""
    print("\nGenerating confusion matrix...")
    
    # Calculate confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    
    # Create figure
    plt.figure(figsize=(20, 18))
    
    # Plot heatmap
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=actions, yticklabels=actions,
                cbar_kws={'label': 'Count'})
    
    plt.title('Confusion Matrix - Sign Language Recognition', 
              fontsize=16, fontweight='bold', pad=20)
    plt.xlabel('Predicted Label', fontsize=12, fontweight='bold')
    plt.ylabel('True Label', fontsize=12, fontweight='bold')
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    
    plt.tight_layout()
    plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
    print("✓ Confusion matrix saved as 'confusion_matrix.png'")
    plt.show()

def main():
    print("\n" + "="*70)
    print("SIGN LANGUAGE LSTM MODEL TRAINING")
    print("="*70)
    print(f"Total actions to train: {len(ACTIONS)}")
    print(f"Sequences per action: {NUM_SEQUENCES}")
    print(f"Frames per sequence: {SEQUENCE_LENGTH}")
    print(f"Expected total sequences: {len(ACTIONS) * NUM_SEQUENCES}")
    print("="*70)
    
    # Load dataset
    X, y = load_dataset()
    
    if len(X) == 0:
        print("\n❌ ERROR: No data found!")
        print("Please run 'sign_language_data_collector.py' first to collect data.")
        return
    
    print(f"\nDataset shape: {X.shape}")
    print(f"Labels shape: {y.shape}")
    
    # Convert labels to categorical (one-hot encoding)
    y_categorical = to_categorical(y, num_classes=len(ACTIONS))
    
    # Split data into training and testing sets
    print("\n" + "="*70)
    print("SPLITTING DATASET")
    print("="*70)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_categorical, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"Training set: {X_train.shape[0]} sequences")
    print(f"Testing set: {X_test.shape[0]} sequences")
    print(f"Training split: {(X_train.shape[0] / len(X)) * 100:.1f}%")
    print(f"Testing split: {(X_test.shape[0] / len(X)) * 100:.1f}%")
    print("="*70)
    
    # Create model
    model = create_model(
        input_shape=(SEQUENCE_LENGTH, 63),  # 30 frames, 63 keypoints (21 landmarks × 3 coords)
        num_classes=len(ACTIONS)
    )
    
    # Compile model
    print("\n" + "="*70)
    print("COMPILING MODEL")
    print("="*70)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.0001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    print("✓ Model compiled with Adam optimizer")
    print("✓ Loss function: categorical_crossentropy")
    print("="*70)
    
    # Display model summary
    print("\nMODEL ARCHITECTURE:")
    print("-" * 70)
    model.summary()
    print("-" * 70)
    
    # Setup callbacks
    log_dir = os.path.join('logs', 'fit', datetime.datetime.now().strftime("%Y%m%d-%H%M%S"))
    
    callbacks = [
        TensorBoard(log_dir=log_dir, histogram_freq=1),
        EarlyStopping(monitor='val_loss', patience=20, restore_best_weights=True, verbose=1),
        ModelCheckpoint('best_model.h5', monitor='val_accuracy', save_best_only=True, verbose=1)
    ]
    
    # Train model
    print("\n" + "="*70)
    print("TRAINING MODEL")
    print("="*70)
    print("Training for 200 epochs with early stopping...")
    print("This may take a while depending on your hardware.")
    print("="*70 + "\n")
    
    history = model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=200,
        batch_size=32,
        callbacks=callbacks,
        verbose=1
    )
    
    # Save final model
    print("\n" + "="*70)
    print("SAVING MODEL")
    print("="*70)
    model.save('signsync_model.h5')
    print("[OK] Model saved as 'signsync_model.h5'")
    print("="*70)
    
    # Evaluate model
    print("\n" + "="*70)
    print("EVALUATING MODEL")
    print("="*70)
    
    # Get predictions
    y_pred_probs = model.predict(X_test)
    y_pred = np.argmax(y_pred_probs, axis=1)
    y_true = np.argmax(y_test, axis=1)
    
    # Calculate accuracy
    test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose=0)
    print(f"\nTest Accuracy: {test_accuracy * 100:.2f}%")
    print(f"Test Loss: {test_loss:.4f}")
    
    # Print classification report
    print("\nCLASSIFICATION REPORT:")
    print("-" * 70)
    print(classification_report(y_true, y_pred, target_names=ACTIONS, zero_division=0))
    print("-" * 70)
    
    # Plot training history
    plot_training_history(history)
    
    # Plot confusion matrix
    plot_confusion_matrix(y_true, y_pred, ACTIONS)
    
    print("\n" + "="*70)
    print("TRAINING COMPLETE!")
    print("="*70)
    print(f"[OK] Final model saved: signsync_model.h5")
    print(f"[OK] Best model saved: best_model.h5")
    print(f"[OK] Training history plot: training_history.png")
    print(f"[OK] Confusion matrix: confusion_matrix.png")
    print(f"[OK] TensorBoard logs: {log_dir}")
    print("\nYou can now use the model for real-time recognition!")
    print("Run: python real_time_recognition.py")
    print("="*70 + "\n")

if __name__ == "__main__":
    main()
